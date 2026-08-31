from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def preprocess_dataset(
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> dict[str, Any]:
    """
    Split and standardise a dataset according to the supplied configuration.

    Parameters
    ----------
    X : np.ndarray
        Raw feature matrix with shape (n_samples, n_features).

    y : np.ndarray
        Target vector with shape (n_samples,).

    config : dict
        Dataset configuration loaded from YAML.

    Returns
    -------
    dict
        Dictionary containing:
        - X_train
        - X_val
        - X_test
        - y_train
        - y_val
        - y_test
        - train_indices
        - val_indices
        - test_indices
        - scaler
    """
    _validate_inputs(X, y)
    _validate_split_config(config)

    split_config = config["split"]
    preprocessing_config = config["preprocessing"]

    train_size = split_config["train_size"]
    val_size = split_config["val_size"]
    test_size = split_config["test_size"]
    split_seed = split_config["split_seed"]
    stratify = split_config["stratify"]

    indices = np.arange(len(y))

    stratify_target = y if stratify else None

    (
        X_train,
        X_temp,
        y_train,
        y_temp,
        train_indices,
        temp_indices,
    ) = train_test_split(
        X,
        y,
        indices,
        train_size=train_size,
        random_state=split_seed,
        stratify=stratify_target,
    )

    remaining_fraction = val_size + test_size
    relative_val_size = val_size / remaining_fraction

    temp_stratify_target = y_temp if stratify else None

    (
        X_val,
        X_test,
        y_val,
        y_test,
        val_indices,
        test_indices,
    ) = train_test_split(
        X_temp,
        y_temp,
        temp_indices,
        train_size=relative_val_size,
        random_state=split_seed,
        stratify=temp_stratify_target,
    )

    scaler = _build_scaler(preprocessing_config)

    if scaler is not None:
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

    if preprocessing_config.get("angle_encoding", False):
        X_train, X_val, X_test = map_features_to_angles(X_train, X_val, X_test)

    _validate_processed_splits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
        "scaler": scaler,
    }


def _build_scaler(preprocessing_config: dict):
    """
    Construct the scaler specified in the preprocessing configuration.
    """
    scaler_name = preprocessing_config["scaler"]

    scalers = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "none": None,
    }

    if scaler_name not in scalers:
        supported = ", ".join(scalers.keys())
        raise ValueError(
            f"Unsupported scaler '{scaler_name}'. "
            f"Supported scalers: {supported}"
        )

    scaler_class = scalers[scaler_name]

    if scaler_class is None:
        return None

    return scaler_class()

def map_features_to_angles(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    clip: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map features to angles using limits fitted on training data only."""

    feature_min = X_train.min(axis=0)
    feature_range = X_train.max(axis=0) - feature_min

    constant_features = feature_range == 0

    angle_scale = np.divide(
        2.0 * np.pi,
        feature_range,
        out=np.zeros_like(feature_range, dtype=float),
        where=~constant_features,
    )

    def transform(X: np.ndarray) -> np.ndarray:
        X_mapped = (
            (X - feature_min) * angle_scale
            - np.pi
        )

        # Constant training features contain no usable variation.
        X_mapped[:, constant_features] = 0.0

        if clip:
            X_mapped = np.clip(
                X_mapped,
                -np.pi,
                np.pi,
            )

        return X_mapped

    return (
        transform(X_train),
        transform(X_val),
        transform(X_test),
    )


def _validate_inputs(
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    """
    Validate the raw feature matrix and target vector.
    """
    if X.ndim != 2:
        raise ValueError(
            f"Expected X to be two-dimensional, received shape {X.shape}."
        )

    if y.ndim != 1:
        raise ValueError(
            f"Expected y to be one-dimensional, received shape {y.shape}."
        )

    if len(X) != len(y):
        raise ValueError(
            f"X and y contain different numbers of observations: "
            f"{len(X)} and {len(y)}."
        )

    if len(X) == 0:
        raise ValueError(
            "Dataset contains no observations."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Feature matrix contains missing or non-finite values."
        )

    if not np.isfinite(y).all():
        raise ValueError(
            "Target vector contains missing or non-finite values."
        )


def _validate_split_config(config: dict) -> None:
    """
    Validate train, validation and test proportions.
    """
    split_config = config["split"]

    train_size = split_config["train_size"]
    val_size = split_config["val_size"]
    test_size = split_config["test_size"]

    split_sizes = {
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
    }

    for name, value in split_sizes.items():
        if not 0 < value < 1:
            raise ValueError(
                f"{name} must lie between 0 and 1, received {value}."
            )

    total = train_size + val_size + test_size

    if not np.isclose(total, 1.0):
        raise ValueError(
            f"Split proportions must sum to 1.0, received {total}."
        )


def _validate_processed_splits(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """
    Perform basic validation of the processed train/validation/test splits.
    """
    splits = {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test),
    }

    for split_name, (X_split, y_split) in splits.items():
        if len(X_split) != len(y_split):
            raise ValueError(
                f"{split_name} feature and target arrays have "
                f"different lengths."
            )

        if len(X_split) == 0:
            raise ValueError(
                f"{split_name} split contains no observations."
            )

        if not np.isfinite(X_split).all():
            raise ValueError(
                f"{split_name} feature matrix contains "
                f"missing or non-finite values."
            )
