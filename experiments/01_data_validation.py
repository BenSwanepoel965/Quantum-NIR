from pathlib import Path
import sys

import numpy as np


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import (
    load_yaml_config,
    save_processed_dataset,
    load_processed_dataset,
    save_split_indices,
    load_split_indices,
)
from src.data.synthetic import generate_synthetic_dataset
from src.data.loaders import load_real_dataset
from src.data.preprocessing import preprocess_dataset


# ---------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------

def load_dataset_from_config(
    config_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Load a dataset according to the supplied YAML configuration.

    Synthetic datasets are generated from configuration.
    Real datasets are loaded from disk.

    Returns
    -------
    X : np.ndarray
        Raw feature matrix.

    y : np.ndarray
        Raw target vector.

    config : dict
        Loaded dataset configuration.
    """
    config = load_yaml_config(config_path)

    dataset_type = config["dataset"]["type"]

    if dataset_type == "synthetic":
        X, y = generate_synthetic_dataset(config)

    elif dataset_type == "real":
        X, y = load_real_dataset(
            config,
            project_root=PROJECT_ROOT,
        )

    else:
        raise ValueError(
            f"Unsupported dataset type '{dataset_type}'. "
            "Expected 'synthetic' or 'real'."
        )

    return X, y, config


# ---------------------------------------------------------------------
# Raw data validation
# ---------------------------------------------------------------------

def validate_raw_data(
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> None:
    """
    Validate the raw feature matrix and target vector.
    """
    expected_features = config["dataset"]["n_features"]
    expected_classes = config["dataset"]["n_classes"]

    if X.ndim != 2:
        raise ValueError(
            f"Expected X to be two-dimensional, received {X.shape}."
        )

    if y.ndim != 1:
        raise ValueError(
            f"Expected y to be one-dimensional, received {y.shape}."
        )

    if len(X) != len(y):
        raise ValueError(
            "X and y contain different numbers of observations."
        )

    if X.shape[1] != expected_features:
        raise ValueError(
            f"Expected {expected_features} features, "
            f"but found {X.shape[1]}."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Raw feature matrix contains missing or non-finite values."
        )

    if not np.isfinite(y).all():
        raise ValueError(
            "Raw target vector contains missing or non-finite values."
        )

    observed_classes = np.unique(y)

    if len(observed_classes) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} classes, "
            f"but found {len(observed_classes)}."
        )


# ---------------------------------------------------------------------
# Processed data validation
# ---------------------------------------------------------------------

def validate_processed_data(
    processed: dict,
    y: np.ndarray,
    config: dict,
) -> None:
    """
    Validate train/validation/test splits produced by preprocessing.
    """
    X_train = processed["X_train"]
    X_val = processed["X_val"]
    X_test = processed["X_test"]

    y_train = processed["y_train"]
    y_val = processed["y_val"]
    y_test = processed["y_test"]

    train_indices = processed["train_indices"]
    val_indices = processed["val_indices"]
    test_indices = processed["test_indices"]

    # -------------------------------------------------------------
    # Check feature dimensions
    # -------------------------------------------------------------

    expected_features = config["dataset"]["n_features"]

    for split_name, X_split in {
        "train": X_train,
        "validation": X_val,
        "test": X_test,
    }.items():

        if X_split.shape[1] != expected_features:
            raise ValueError(
                f"{split_name} split has {X_split.shape[1]} features. "
                f"Expected {expected_features}."
            )

    # -------------------------------------------------------------
    # Check feature/target lengths
    # -------------------------------------------------------------

    for split_name, X_split, y_split in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:

        if len(X_split) != len(y_split):
            raise ValueError(
                f"{split_name} split contains mismatched "
                "feature and target lengths."
            )

    # -------------------------------------------------------------
    # Check that split indices do not overlap
    # -------------------------------------------------------------

    train_set = set(train_indices)
    val_set = set(val_indices)
    test_set = set(test_indices)

    if not train_set.isdisjoint(val_set):
        raise ValueError(
            "Training and validation indices overlap."
        )

    if not train_set.isdisjoint(test_set):
        raise ValueError(
            "Training and test indices overlap."
        )

    if not val_set.isdisjoint(test_set):
        raise ValueError(
            "Validation and test indices overlap."
        )

    # -------------------------------------------------------------
    # Check that all observations are accounted for
    # -------------------------------------------------------------

    all_indices = train_set | val_set | test_set

    if len(all_indices) != len(y):
        raise ValueError(
            "Train/validation/test splits do not account "
            "for every observation."
        )

    # -------------------------------------------------------------
    # Check class proportions are approximately preserved
    # -------------------------------------------------------------

    if config["split"]["stratify"]:
        overall_classes, overall_counts = np.unique(
            y,
            return_counts=True,
        )

        overall_proportions = (
            overall_counts / overall_counts.sum()
        )

        for split_name, y_split in {
            "train": y_train,
            "validation": y_val,
            "test": y_test,
        }.items():

            split_classes, split_counts = np.unique(
                y_split,
                return_counts=True,
            )

            if not np.array_equal(
                split_classes,
                overall_classes,
            ):
                raise ValueError(
                    f"{split_name} split does not contain "
                    "the same classes as the full dataset."
                )

            split_proportions = (
                split_counts / split_counts.sum()
            )

            if not np.allclose(
                split_proportions,
                overall_proportions,
                atol=0.05,
            ):
                raise ValueError(
                    f"{split_name} class proportions differ "
                    "substantially from the full dataset."
                )


# ---------------------------------------------------------------------
# Standardisation validation
# ---------------------------------------------------------------------

def validate_standardisation(
    processed: dict,
) -> None:
    """
    Check that the training features have approximately zero mean
    and unit standard deviation after StandardScaler.
    """
    scaler = processed["scaler"]

    if scaler is None:
        return

    X_train = processed["X_train"]

    feature_means = X_train.mean(axis=0)
    feature_stds = X_train.std(axis=0)

    if not np.allclose(
        feature_means,
        0.0,
        atol=1e-10,
    ):
        raise ValueError(
            "Training data does not have approximately zero mean."
        )

    if not np.allclose(
        feature_stds,
        1.0,
        atol=1e-10,
    ):
        raise ValueError(
            "Training data does not have approximately unit "
            "standard deviation."
        )


# ---------------------------------------------------------------------
# Reproducibility validation
# ---------------------------------------------------------------------

def validate_reproducibility(
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> None:
    """
    Confirm that preprocessing with a fixed seed produces
    identical train/validation/test splits.
    """
    processed_1 = preprocess_dataset(
        X,
        y,
        config,
    )

    processed_2 = preprocess_dataset(
        X,
        y,
        config,
    )

    arrays_to_compare = [
        "X_train",
        "X_val",
        "X_test",
        "y_train",
        "y_val",
        "y_test",
        "train_indices",
        "val_indices",
        "test_indices",
    ]

    for key in arrays_to_compare:

        if not np.array_equal(
            processed_1[key],
            processed_2[key],
        ):
            raise ValueError(
                f"Preprocessing is not reproducible for '{key}'."
            )

def save_validated_dataset(
    processed: dict,
    config: dict,
) -> None:
    """
    Save processed arrays and split indices for a validated dataset.
    """
    dataset_name = config["dataset"]["name"]

    save_processed_dataset(
        processed=processed,
        dataset_name=dataset_name,
        project_root=PROJECT_ROOT,
    )

    save_split_indices(
        processed=processed,
        dataset_name=dataset_name,
        project_root=PROJECT_ROOT,
    )

def validate_saved_data(
    processed: dict,
    config: dict,
) -> None:
    """
    Confirm that saved arrays can be reloaded without modification.
    """
    dataset_name = config["dataset"]["name"]

    saved_processed = load_processed_dataset(
        dataset_name=dataset_name,
        project_root=PROJECT_ROOT,
    )

    saved_splits = load_split_indices(
        dataset_name=dataset_name,
        project_root=PROJECT_ROOT,
    )

    for key in [
        "X_train",
        "X_val",
        "X_test",
        "y_train",
        "y_val",
        "y_test",
    ]:
        if not np.array_equal(
            processed[key],
            saved_processed[key],
        ):
            raise ValueError(
                f"Saved processed array '{key}' does not "
                "match the original."
            )

    for key in [
        "train_indices",
        "val_indices",
        "test_indices",
    ]:
        if not np.array_equal(
            processed[key],
            saved_splits[key],
        ):
            raise ValueError(
                f"Saved split array '{key}' does not "
                "match the original."
            )

# ---------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------

def print_validation_report(
    X: np.ndarray,
    y: np.ndarray,
    processed: dict,
    config: dict,
) -> None:
    """
    Print a concise summary of the validated dataset.
    """
    dataset_name = config["dataset"]["name"]

    print()
    print("=" * 60)
    print(f"Dataset: {dataset_name}")
    print("=" * 60)

    print("\nRaw data")
    print("-" * 60)
    print(f"Samples:  {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Classes:  {np.unique(y).tolist()}")

    print("\nSplits")
    print("-" * 60)
    print(f"Train:      {len(processed['y_train'])}")
    print(f"Validation: {len(processed['y_val'])}")
    print(f"Test:       {len(processed['y_test'])}")

    print("\nClass proportions")
    print("-" * 60)

    for split_name, y_split in {
        "Full": y,
        "Train": processed["y_train"],
        "Validation": processed["y_val"],
        "Test": processed["y_test"],
    }.items():

        classes, counts = np.unique(
            y_split,
            return_counts=True,
        )

        proportions = counts / counts.sum()

        class_summary = {
            int(label): round(float(proportion), 4)
            for label, proportion in zip(
                classes,
                proportions,
            )
        }

        print(
            f"{split_name:<10}: {class_summary}"
        )

    if processed["scaler"] is not None:

        print("\nTraining standardisation")
        print("-" * 60)

        means = processed["X_train"].mean(axis=0)
        stds = processed["X_train"].std(axis=0)

        print(
            "Mean:",
            np.round(means, 6),
        )

        print(
            "Std: ",
            np.round(stds, 6),
        )

    print("\nValidation status")
    print("-" * 60)
    print("Raw data:        PASS")
    print("Processed data:  PASS")
    print("Standardisation: PASS")
    print("Reproducibility: PASS")
    print("Saved processed data: PASS")
    print("Saved split indices:  PASS")
    print()


# ---------------------------------------------------------------------
# Full dataset validation
# ---------------------------------------------------------------------

def validate_dataset(
    config_path: str | Path,
) -> None:
    """
    Run the complete data validation pipeline for one dataset.
    """
    X, y, config = load_dataset_from_config(
        config_path,
    )

    validate_raw_data(
        X,
        y,
        config,
    )

    processed = preprocess_dataset(
        X,
        y,
        config,
    )

    validate_processed_data(
        processed,
        y,
        config,
    )

    validate_standardisation(
        processed,
    )

    validate_reproducibility(
        X,
        y,
        config,
    )

    save_validated_dataset(
        processed,
        config,
    )

    validate_saved_data(
        processed,
        config,
    )

    print_validation_report(
        X,
        y,
        processed,
        config,
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    """
    Validate all currently supported datasets.
    """
    config_paths = [
        PROJECT_ROOT
        / "configs"
        / "datasets"
        / "two_moons.yaml",

        PROJECT_ROOT
        / "configs"
        / "datasets"
        / "htru2.yaml",
    ]

    for config_path in config_paths:

        try:
            validate_dataset(
                config_path,
            )

        except Exception as error:

            print()
            print("=" * 60)
            print(
                f"VALIDATION FAILED: {config_path.name}"
            )
            print("=" * 60)
            print(error)
            print()

            raise

if __name__ == "__main__":
    main()