# each model-see combo gets its own directory of the form

#   results/run_id/
#   ├── metadata.json
#   ├── configuration.yaml
#   ├── checkpoint.pkl
#   ├── history.npz
#   ├── snapshots/
#   │   ├── epoch_0000.npz
#   │   └── epoch_0010.npz
#   └── final_result.npz

import numpy as np
from pathlib import Path
import json, os, random, pickle, tempfile

def create_run_directory(
    base_directory: str | Path,
    run_id: str,
) -> Path:
    """Create the directory used to store one training run."""

    run_directory = Path(base_directory) / run_id

    run_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    (run_directory / "snapshots").mkdir()

    return run_directory

def _atomic_save_npz(path: Path, **arrays) -> None:
    """Atomically save NumPy arrays."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = tempfile.NamedTemporaryFile(
        dir=path.parent,
        suffix=".tmp",
        delete=False,
    )

    temporary_path = Path(temporary_file.name)
    temporary_file.close()

    try:
        with temporary_path.open("wb") as file:
            np.savez_compressed(file, **arrays)

        os.replace(temporary_path, path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

def save_history(
    run_directory: str | Path,
    history: dict[str, list[float]],
) -> None:
    """Save all scalar training histories."""

    run_directory = Path(run_directory)

    arrays = {
        name: np.asarray(values)
        for name, values in history.items()
    }

    _atomic_save_npz(
        run_directory / "history.npz",
        **arrays,
    )

def save_snapshot(
    run_directory: str | Path,
    snapshot,
) -> None:
    """Save one detailed training snapshot."""

    path = (
        Path(run_directory)
        / "snapshots"
        / f"epoch_{snapshot.epoch:04d}.npz"
    )

    arrays = {
        "epoch": np.asarray(snapshot.epoch),
        "loss": np.asarray(snapshot.loss),
        "weights": np.asarray(snapshot.weights),
    }

    if snapshot.gradients is not None:
        arrays["gradients"] = np.asarray(
            snapshot.gradients
        )

    for name in ("train_scores", "validation_scores"):
        scores = getattr(snapshot, name, None)

        if scores is not None:
            arrays[name] = np.asarray(scores, dtype=float)

    _atomic_save_npz(path, **arrays)

def save_checkpoint(
    run_directory: str | Path,
    parameters,
    optimiser,
    completed_epoch: int,
    history: dict[str, list[float]],
) -> None:
    """Atomically save the current resumable training state."""

    run_directory = Path(run_directory)
    checkpoint_path = run_directory / "checkpoint.pkl"

    checkpoint = {
        "parameters": np.asarray(
            parameters,
            dtype=float,
        ),
        "optimiser": optimiser,
        "completed_epoch": completed_epoch,
        "history": history,
        "numpy_random_state": np.random.get_state(),
        "python_random_state": random.getstate(),
    }

    temporary_file = tempfile.NamedTemporaryFile(
        dir=run_directory,
        suffix=".tmp",
        delete=False,
    )

    temporary_path = Path(temporary_file.name)
    temporary_file.close()

    try:
        with temporary_path.open("wb") as file:
            pickle.dump(
                checkpoint,
                file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        os.replace(
            temporary_path,
            checkpoint_path,
        )

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

def load_checkpoint(
    checkpoint_path: str | Path,
) -> dict:
    """Load a trusted training checkpoint."""

    with Path(checkpoint_path).open("rb") as file:
        checkpoint = pickle.load(file)

    np.random.set_state(
        checkpoint["numpy_random_state"]
    )

    random.setstate(
        checkpoint["python_random_state"]
    )

    return checkpoint

def save_metadata(
    run_directory: str | Path,
    metadata: dict,
) -> None:
    """Atomically save experiment metadata."""

    path = Path(run_directory) / "metadata.json"

    temporary_path = path.with_suffix(".tmp")

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=4,
                default=str,
            )

        os.replace(temporary_path, path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()