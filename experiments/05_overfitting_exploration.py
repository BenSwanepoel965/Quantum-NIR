"""Noiseless overfitting sweep with fixed holdouts and sampled training sets.

Run from any working directory; YAML paths are relative to the repository root.
Use --prepare-only to validate configuration and save splits without training.
Run identities include training size, sampling seed, depth and initialisation seed.
Only checkpoints with matching configuration and data fingerprints are resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pennylane as qml
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.evaluation.classification import evaluate_binary_classifier
from src.evaluation.generalisation import calc_margins, summarise_margins
from src.evaluation.trainability import calculate_loss_progress_metrics, detect_convergence
from src.models.quantum.ansatze import initialise_parameters
from src.models.quantum.vqc import create_vqc
from src.training.optimisation import create_optimiser
from src.training.persistence import _atomic_save_npz, load_checkpoint, save_metadata
from src.training.trainer import convert_binary_labels, predict_batch, train
from src.utils.metadata import collect_environment_metadata


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def plain(value):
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


def fingerprint(arrays):
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        array = np.ascontiguousarray(value)
        digest.update(f"{name}:{array.shape}:{array.dtype}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_or_check_arrays(path, arrays):
    """Never replace a different split underneath existing runs."""
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if fingerprint(dict(saved)) != fingerprint(arrays):
                raise ValueError(f"Data differ from {path}; choose a new output directory.")
    else:
        _atomic_save_npz(path, **arrays)


def load_config(path):
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    for section in ("experiment", "data", "model", "training", "evaluation"):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    data, model, training = cfg["data"], cfg["model"], cfg["training"]
    for values, minimum in (
        (data["train_sizes"], 2), (data["training_sample_seeds"], 0),
        (model["depths"], 1), (model["seeds"], 0),
    ):
        if not values or len(values) != len(set(values)):
            raise ValueError("Sweep lists must be nonempty and contain unique values.")
        if any(type(v) is not int or v < minimum for v in values):
            raise ValueError(f"Sweep values must be integers >= {minimum}.")
    for value in (data["validation_size"], data["test_size"], training["epochs"],
                  training["evaluation_every"], training["checkpoint_every"],
                  training.get("log_every", 10)):
        if type(value) is not int or value <= 0:
            raise ValueError("Split sizes and training intervals must be positive integers.")
    if not np.isfinite(data["angle_clip"]) or data["angle_clip"] <= 0:
        raise ValueError("angle_clip must be finite and positive.")
    if cfg["evaluation"]["classification_threshold"] != 0.0:
        raise ValueError("The current trainer requires classification_threshold: 0.0.")
    if model.get("shots") is not None:
        raise ValueError("This noiseless screening runner requires shots: null.")
    return cfg


def prepare_holdouts(cfg):
    frame = pd.read_csv(resolve_path(cfg["path"]), header=None)
    label_column = int(cfg.get("label_column", -1)) % frame.shape[1]
    labels = frame.iloc[:, label_column].to_numpy(dtype=float)
    X = frame.drop(columns=frame.columns[label_column]).to_numpy(dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(labels).all():
        raise ValueError("The source dataset contains nonfinite values.")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected both binary classes encoded as 0 and 1.")
    y = labels.astype(int)
    pool, test_idx = train_test_split(
        np.arange(len(y)), test_size=cfg["test_size"],
        random_state=cfg["split_seed"], stratify=y,
    )
    pool, val_idx = train_test_split(
        pool, test_size=cfg["validation_size"],
        random_state=cfg["split_seed"] + 1, stratify=y[pool],
    )
    if max(cfg["train_sizes"]) >= len(pool):
        raise ValueError("Training sizes must be smaller than the remaining pool.")
    return X, y, pool, val_idx, test_idx


def prepare_training_subset(X, y, pool, val_idx, test_idx, size, seed, clip):
    train_idx, _ = train_test_split(
        pool, train_size=size, random_state=seed, stratify=y[pool],
    )
    scaler = StandardScaler().fit(X[train_idx])
    arrays = {"scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
              "angle_clip": np.asarray(clip)}
    for split, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        if len(np.unique(y[indices])) != 2:
            raise ValueError(f"Both classes must be represented in {split}.")
        arrays[f"X_{split}"] = np.clip(scaler.transform(X[indices]), -clip, clip) * np.pi / clip
        arrays[f"y_{split}"] = y[indices]
        arrays[f"{split}_indices"] = indices
    return arrays


def run_one(cfg, data, data_path, size, sample_seed, depth, seed, environment):
    exp, model_cfg, training, evaluation = (
        cfg[k] for k in ("experiment", "model", "training", "evaluation")
    )
    run_dir = (resolve_path(exp["output_directory"]) / f"train_{size}"
               / f"sample_seed_{sample_seed}" / f"depth_{depth}" / f"seed_{seed}")
    summary_path = run_dir / "run_summary.json"
    metadata_path = run_dir / "metadata.json"
    identity = {
        "schema_version": 1, "train_size": size, "training_sample_seed": sample_seed,
        "depth": depth, "seed": seed, "data_fingerprint": fingerprint(data),
        "model": {k: v for k, v in model_cfg.items() if k not in ("depths", "seeds")},
        "training": training, "evaluation": evaluation,
    }
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old.get("identity") != identity:
            raise ValueError(f"Configuration mismatch at {run_dir}; use a new output directory.")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"Cannot reuse a nonempty run without metadata: {run_dir}")
    if summary_path.exists():
        if exp.get("skip_completed_runs", True):
            print(f"Skipping completed {run_dir.relative_to(resolve_path(exp['output_directory']))}")
            return json.loads(summary_path.read_text(encoding="utf-8"))
        raise ValueError("Completed run exists; choose a new output directory to rerun it.")

    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"status": "running", "experiment": exp["name"], "identity": identity,
                "configuration": cfg, "data_path": str(data_path), "environment": environment}
    save_metadata(run_dir, metadata)
    started = perf_counter()
    try:
        device = qml.device(model_cfg["device_name"], wires=model_cfg["n_qubits"], shots=None)
        model = create_vqc(n_qubits=model_cfg["n_qubits"], device=device,
                           output_wire=model_cfg["output_wire"], diff_method=model_cfg["diff_method"])
        checkpoint_path = run_dir / "checkpoint.pkl"
        checkpoint = load_checkpoint(checkpoint_path) if checkpoint_path.exists() else None
        epochs = training["epochs"]
        completed = int(checkpoint["completed_epoch"]) if checkpoint is not None else 0
        if completed > epochs:
            raise ValueError("Checkpoint exceeds the configured epoch budget.")
        if checkpoint is not None and completed == epochs:
            # Recover finalisation after interruption without invoking train() again.
            weights, history = checkpoint["parameters"], checkpoint["history"]
            snapshot_path = run_dir / "snapshots" / f"epoch_{epochs:04d}.npz"
            with np.load(snapshot_path) as snapshot:
                if not np.array_equal(snapshot["weights"], weights):
                    raise ValueError("Final snapshot and checkpoint weights disagree.")
                train_scores = snapshot["train_scores"].copy()
                val_scores = snapshot["validation_scores"].copy()
            training_seconds = 0.0
        else:
            result = train(
                model=model,
                weights=initialise_parameters(depth=depth, n_qubits=model_cfg["n_qubits"],
                                              seed=seed, variance=model_cfg["initialisation_variance"]),
                x_train=data["X_train"], y_train=convert_binary_labels(data["y_train"]),
                optimiser=create_optimiser(training["optimiser"], float(training["learning_rate"])),
                epochs=epochs, evaluation_every=training["evaluation_every"],
                checkpoint_every=training["checkpoint_every"], log_every=training.get("log_every", 10),
                capture_final_gradient=training.get("capture_final_gradient", False),
                run_directory=run_dir, resume_from=checkpoint_path if checkpoint is not None else None,
                x_val=data["X_val"], y_val=convert_binary_labels(data["y_val"]), verbose=True,
            )
            weights, history = result.weights, result.history
            final_snapshot = result.snapshots[epochs]
            train_scores, val_scores = final_snapshot.train_scores, final_snapshot.validation_scores
            training_seconds = result.runtime_seconds

        evaluation_start = perf_counter()
        scores = {"train": train_scores, "validation": val_scores,
                  "test": np.asarray(predict_batch(model, weights, data["X_test"]), dtype=float)}
        targets = {"train": data["y_train"], "validation": data["y_val"], "test": data["y_test"]}
        metrics = {s: evaluate_binary_classifier(v, targets[s]) for s, v in scores.items()}
        final_evaluation_seconds = perf_counter() - evaluation_start
        row = {
            "train_size": size, "training_sample_seed": sample_seed, "depth": depth, "seed": seed,
            "split_seed": cfg["data"]["split_seed"], "epochs": epochs,
            "run_directory": str(run_dir), "data_path": str(data_path),
            "data_fingerprint": identity["data_fingerprint"], "resumed_from_epoch": completed,
            "training_session_seconds": training_seconds,
            "final_evaluation_seconds": final_evaluation_seconds,
            "recorded_epoch_seconds": float(np.sum(history["epoch_time_seconds"])),
        }
        for split in scores:
            row[f"n_{split}"] = len(targets[split])
            row[f"n_{split}_positive"] = int(np.sum(targets[split] == 1))
            row.update({f"{split}_{k}": v for k, v in metrics[split].items()})
            margins = summarise_margins(calc_margins(convert_binary_labels(targets[split]), scores[split]),
                                       boundary_tolerance=evaluation["boundary_tolerance"])
            row.update({f"{split}_margin_{k}": v for k, v in margins.items()})
        for split in ("validation", "test"):
            for metric in ("accuracy", "balanced_accuracy", "recall", "mse"):
                # All gaps use train minus held-out; a negative MSE gap means worse held-out loss.
                row[f"train_{split}_{metric}_gap"] = metrics["train"][metric] - metrics[split][metric]
        progress = calculate_loss_progress_metrics(np.asarray(history["train_loss"]))
        convergence = detect_convergence(np.asarray(history["train_loss"]),
                                         tolerance=evaluation["convergence_tolerance"],
                                         patience=evaluation["convergence_patience"])
        row.update({f"loss_{k}": v for k, v in plain(progress).items()})
        row.update({f"convergence_{k}": v for k, v in plain(convergence).items()})
        best = int(np.argmin(history["validation_mse"]))
        row["best_validation_mse_epoch"] = history["validation_epoch"][best]
        row["best_validation_mse"] = history["validation_mse"][best]
        _atomic_save_npz(run_dir / "predictions.npz", epoch=np.asarray(epochs),
                         **{f"{s}_scores": v for s, v in scores.items()},
                         **{f"y_{s}": v for s, v in targets.items()})
        _atomic_save_npz(run_dir / "final_state.npz", weights=np.asarray(weights),
                         loss_history=np.asarray(history["train_loss"]))
        save_metadata(run_dir, {**metadata, "status": "completed", **plain(row)})
        row["session_runtime_seconds"] = perf_counter() - started
        # Completion marker is written last; CSV can always be rebuilt from these records.
        save_metadata_file(summary_path, row)
        return plain(row)
    except Exception as error:
        save_metadata(run_dir, {**metadata, "status": "failed", "error": repr(error)})
        raise


def save_metadata_file(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(plain(payload), indent=2), encoding="utf-8")
    temporary.replace(path)


def rebuild_summary(output, summary_path):
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(output.glob("train_*/sample_seed_*/depth_*/seed_*/run_summary.json"))]
    if rows:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = summary_path.with_suffix(".tmp")
        pd.DataFrame(rows).sort_values(["train_size", "training_sample_seed", "depth", "seed"]).to_csv(
            temporary, index=False)
        temporary.replace(summary_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/experiments/overfitting_exploration.yaml")
    parser.add_argument("--prepare-only", action="store_true", help="Save splits without training.")
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config))
    output = resolve_path(cfg["experiment"]["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    X, y, pool, val_idx, test_idx = prepare_holdouts(cfg["data"])
    if X.shape[1] != cfg["model"]["n_qubits"]:
        raise ValueError("Angle encoding requires one input feature per qubit.")
    save_or_check_arrays(output / "holdout_indices.npz", {
        "training_pool_indices": pool, "validation_indices": val_idx, "test_indices": test_idx,
    })
    total = np.prod([len(cfg["data"]["train_sizes"]), len(cfg["data"]["training_sample_seeds"]),
                     len(cfg["model"]["depths"]), len(cfg["model"]["seeds"])])
    print(f"Configured runs: {total}; output: {output}", flush=True)
    environment = collect_environment_metadata()
    for size in cfg["data"]["train_sizes"]:
        for sample_seed in cfg["data"]["training_sample_seeds"]:
            data = prepare_training_subset(X, y, pool, val_idx, test_idx, size, sample_seed,
                                           cfg["data"]["angle_clip"])
            data_path = output / "splits" / f"train_{size}" / f"sample_seed_{sample_seed}.npz"
            save_or_check_arrays(data_path, data)
            counts = {s: np.bincount(data[f"y_{s}"], minlength=2).tolist() for s in ("train", "val", "test")}
            print(f"Train size={size}, sampling seed={sample_seed}; [negative, positive]: {counts}")
            if args.prepare_only:
                continue
            for depth in cfg["model"]["depths"]:
                for seed in cfg["model"]["seeds"]:
                    print(f"Running n={size}, sample={sample_seed}, depth={depth}, seed={seed}", flush=True)
                    run_one(cfg, data, data_path, size, sample_seed, depth, seed, environment)
                    rebuild_summary(output, resolve_path(cfg["experiment"]["summary_file"]))


if __name__ == "__main__":
    main()
