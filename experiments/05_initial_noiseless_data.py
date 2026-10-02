"""Run the small-sample noiseless VQC study using the existing project APIs."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pennylane as qml

from src.evaluation.classification import evaluate_binary_classifier
from src.evaluation.generalisation import calc_gap, calc_margins, summarise_margins
from src.evaluation.trainability import calculate_loss_progress_metrics, detect_convergence
from src.models.quantum.ansatze import initialise_parameters
from src.models.quantum.vqc import create_vqc
from src.training.optimisation import create_optimiser
from src.training.persistence import create_run_directory, save_metadata
from src.training.trainer import convert_binary_labels, predict_batch, train_old
from src.utils.metadata import collect_environment_metadata


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def prepare_fixed_small_split(cfg: dict[str, Any]):
    """Make one stratified split, fitted/scaled from training data only."""
    frame = pd.read_csv(cfg["path"], header=None)
    label_col = int(cfg.get("label_column", -1)) % frame.shape[1]
    y = frame.iloc[:, label_col].to_numpy(dtype=int)
    X = frame.drop(columns=frame.columns[label_col]).to_numpy(dtype=float)
    indices = np.arange(len(y))

    remaining, test_idx = train_test_split(
        indices, test_size=int(cfg["test_size"]),
        random_state=int(cfg["split_seed"]), stratify=y,
    )
    train_idx, val_idx = train_test_split(
        remaining, train_size=int(cfg["train_size"]),
        test_size=int(cfg["validation_size"]),
        random_state=int(cfg["split_seed"]) + 1, stratify=y[remaining],
    )

    for name, idx in (("Train", train_idx), ("Validation", val_idx), ("Test", test_idx)):
        counts = np.bincount(y[idx], minlength=2)
        print(f"{name}: total={len(idx)}, non-pulsars={counts[0]}, pulsars={counts[1]}")

    
    scaler = StandardScaler().fit(X[train_idx])
    clip = float(cfg.get("angle_clip", 3.0))

    def transform(idx: np.ndarray) -> np.ndarray:
        return np.clip(scaler.transform(X[idx]), -clip, clip) * np.pi / clip

    return {
        "X_train": transform(train_idx), "y_train": y[train_idx],
        "X_val": transform(val_idx), "y_val": y[val_idx],
        "X_test": transform(test_idx), "y_test": y[test_idx],
        "train_indices": train_idx, "validation_indices": val_idx,
        "test_indices": test_idx, "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    }


def plain(value: Any) -> Any:
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(plain(payload), indent=2), encoding="utf-8")
    temporary.replace(path)


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if header:
            writer.writeheader()
        writer.writerow({k: plain(v) for k, v in row.items()})


def run_one(
    cfg: dict[str, Any], data: dict[str, np.ndarray], depth: int, seed: int
) -> dict[str, Any] | None:
    exp, model_cfg = cfg["experiment"], cfg["model"]
    train_cfg, eval_cfg = cfg["training"], cfg["evaluation"]
    parent = Path(exp["output_directory"]) / f"depth_{depth}"
    run_dir = parent / f"seed_{seed}"
    if exp.get("skip_completed_runs", True) and (run_dir / "run_summary.json").exists():
        print(f"Skipping completed depth={depth}, seed={seed}")
        return None
    if not run_dir.exists():
        run_dir = Path(create_run_directory(parent, f"seed_{seed}"))
    checkpoint = run_dir / "checkpoint.json"

    metadata = {
        "status": "running", "experiment": exp["name"], "depth": depth,
        "seed": seed, "data": cfg["data"], "model": model_cfg,
        "training": train_cfg, "evaluation": eval_cfg,
        "environment": collect_environment_metadata(),
    }
    save_metadata(run_dir, metadata)

    n_qubits = int(model_cfg["n_qubits"])

    device = qml.device(
        model_cfg["device_name"],
        wires=n_qubits,
        shots=model_cfg.get("shots"),
    )

    model = create_vqc(
        n_qubits=n_qubits,
        output_wire=int(model_cfg["output_wire"]),
        device=device,
        diff_method=model_cfg["diff_method"],
    )
    weights = initialise_parameters(
        depth=depth, n_qubits=int(model_cfg["n_qubits"]), seed=seed,
        variance=float(model_cfg["initialisation_variance"]),
    )
    optimiser = create_optimiser(
        train_cfg["optimiser"], learning_rate=float(train_cfg["learning_rate"])
    )

    started = time.perf_counter()
    try:
        result = train_old(
            model=model, weights=weights, x_train=data["X_train"],
            y_train=convert_binary_labels(data["y_train"]), optimiser=optimiser,
            epochs=int(train_cfg["epochs"]),
            snapshot_every=int(train_cfg["snapshot_every"]),
            capture_final_gradient=bool(train_cfg["capture_final_gradient"]),
            run_directory=run_dir,
            checkpoint_every=int(train_cfg["checkpoint_every"]),
            resume_from=checkpoint if checkpoint.exists() else None,
            log_every=10, verbose=True,
            x_test=data["X_test"],
            y_test=convert_binary_labels(data["y_test"]),
            track_metrics=True,
        )
        runtime = time.perf_counter() - started
        scores = {
            key: np.asarray(predict_batch(model, result.weights, data[f"X_{key}"]))
            for key in ("train", "val", "test")
        }
        metrics = {
            key: evaluate_binary_classifier(scores[key], data[f"y_{key}"])
            for key in ("train", "val", "test")
        }
        margins = summarise_margins(
            calc_margins(convert_binary_labels(data["y_test"]), scores["test"]),
            boundary_tolerance=float(eval_cfg["boundary_tolerance"]),
        )
        losses = np.asarray(result.history["train_loss"], dtype=float)
        progress = calculate_loss_progress_metrics(losses)
        convergence = detect_convergence(
            losses, tolerance=float(eval_cfg["convergence_tolerance"]),
            patience=int(eval_cfg["convergence_patience"]),
        )

        np.savez_compressed(
            run_dir / "predictions.npz", train_scores=scores["train"],
            validation_scores=scores["val"], test_scores=scores["test"],
            y_train=data["y_train"], y_validation=data["y_val"],
            y_test=data["y_test"],
        )
        np.savez_compressed(
            run_dir / "final_state.npz", weights=np.asarray(result.weights),
            loss_history=losses,
        )
        history = getattr(result, "history", getattr(result, "snapshots", []))
        atomic_json(run_dir / "history.json", {"history": plain(history)})
        row = {
            "depth": depth, "seed": seed, "runtime_seconds": runtime,
            "n_train": len(data["y_train"]), "n_validation": len(data["y_val"]),
            "n_test": len(data["y_test"]),
            **{f"train_{k}": v for k, v in metrics["train"].items()},
            **{f"validation_{k}": v for k, v in metrics["val"].items()},
            **{f"test_{k}": v for k, v in metrics["test"].items()},
            "accuracy_gap": calc_gap(
                metrics["train"]["accuracy"], metrics["test"]["accuracy"]
            ),
            "loss_gap": calc_gap(metrics["train"]["mse"], metrics["test"]["mse"]),
            **{f"margin_{k}": v for k, v in plain(margins).items()},
            **{f"loss_{k}": v for k, v in plain(progress).items()},
            **{f"convergence_{k}": v for k, v in plain(convergence).items()},
            "run_directory": str(run_dir),
        }
        atomic_json(run_dir / "run_summary.json", row)
        save_metadata(run_dir, {**metadata, "status": "completed", **row})
        return row
    except Exception as error:
        save_metadata(run_dir, {**metadata, "status": "failed", "error": repr(error)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/initial_noiseless_data.yaml"),
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = prepare_fixed_small_split(cfg["data"])
    output = Path(cfg["experiment"]["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "fixed_split.npz", **data)
    for depth in cfg["model"]["depths"]:
        for seed in cfg["model"]["seeds"]:
            print(f"Running depth={depth}, seed={seed}")
            row = run_one(cfg, data, int(depth), int(seed))
            if row:
                append_csv(Path(cfg["experiment"]["summary_file"]), row)


if __name__ == "__main__":
    main()
