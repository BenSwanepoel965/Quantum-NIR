from pathlib import Path

import numpy as np
import pandas as pd


def load_real_dataset(
    config: dict,
    project_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a real-world dataset according to the supplied configuration.

    Parameters
    ----------
    config : dict
        Dataset configuration loaded from a YAML file.

    project_root : str | Path | None
        Root directory of the project. Used to resolve relative data paths.
        If None, the current working directory is used.

    Returns
    -------
    X : np.ndarray
        Feature matrix with shape (n_samples, n_features).

    y : np.ndarray
        Target vector with shape (n_samples,).
    """
    dataset_name = config["dataset"]["name"]

    loaders = {
        "htru2": _load_htru2,
    } # at the moment, htru2 is the only real dataset supported, but this dict can be extended to include more real dataset loaders in the future, time depending

    if dataset_name not in loaders:
        supported = ", ".join(loaders.keys())

        raise ValueError(
            f"Unsupported real dataset '{dataset_name}'. "
            f"Supported datasets: {supported}"
        )

    X, y = loaders[dataset_name](
        config=config,
        project_root=project_root,
    )

    _validate_real_dataset(X, y, config)

    return X, y


def _load_htru2(
    config: dict,
    project_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the raw HTRU-2 pulsar classification dataset.
    """
    if project_root is None:
        project_root = Path.cwd()
    else:
        project_root = Path(project_root)

    source = config["source"]

    data_path = project_root / source["raw_path"]

    if not data_path.exists():
        raise FileNotFoundError(
            f"HTRU-2 dataset not found: {data_path}"
        )

    feature_names = config["features"]["names"]
    target_name = config["target"]["name"]

    column_names = feature_names + [target_name]

    header = 0 if source["has_header"] else None

    df = pd.read_csv(
        data_path,
        sep=source["delimiter"],
        header=header,
        names=None if source["has_header"] else column_names,
    )

    if source["has_header"]:
        expected_columns = set(column_names)

        missing_columns = expected_columns - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"Dataset is missing expected columns: "
                f"{sorted(missing_columns)}"
            )

    X = df[feature_names].to_numpy(dtype=float)
    y = df[target_name].to_numpy()

    return X, y


def _validate_real_dataset(
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> None:
    """
    Perform basic structural validation of a loaded real dataset.
    """
    expected_features = config["dataset"]["n_features"]
    expected_classes = config["dataset"]["n_classes"]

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

    if X.shape[1] != expected_features:
        raise ValueError(
            f"Expected {expected_features} features, "
            f"but found {X.shape[1]}."
        )

    if len(X) == 0:
        raise ValueError(
            "Loaded dataset contains no observations."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Feature matrix contains missing or non-finite values."
        )

    if not np.isfinite(y).all():
        raise ValueError(
            "Target vector contains missing or non-finite values."
        )

    observed_classes = np.unique(y)

    if len(observed_classes) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} classes, "
            f"but found {len(observed_classes)}: {observed_classes}."
        )

    expected_labels = {
        config["target"]["values"]["negative"],
        config["target"]["values"]["positive"],
    }

    observed_labels = set(observed_classes.tolist())

    if observed_labels != expected_labels:
        raise ValueError(
            f"Expected target labels {sorted(expected_labels)}, "
            f"but found {sorted(observed_labels)}."
        )