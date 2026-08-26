import numpy as np
from pathlib import Path

import yaml


def load_yaml_config(config_path: str | Path) -> dict:
    """
    Load a YAML configuration file and return its contents as a dictionary.

    Parameters
    ----------
    config_path : str | Path
        Path to the YAML configuration file.

    Returns
    -------
    dict
        Parsed YAML configuration.
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    if config_path.suffix not in {".yaml", ".yml"}:
        raise ValueError(
            f"Expected a YAML file, received: {config_path.suffix}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config is None:
        raise ValueError(
            f"Configuration file is empty: {config_path}"
        )

    if not isinstance(config, dict):
        raise ValueError(
            "Top-level YAML configuration must be a dictionary."
        )

    return config

def save_processed_dataset(
    processed: dict,
    dataset_name: str,
    project_root: str | Path,
) -> None:
    """
    Save processed train/validation/test feature and target arrays.

    Parameters
    ----------
    processed : dict
        Dictionary returned by preprocess_dataset().

    dataset_name : str
        Name of the dataset, e.g. "two_moons" or "htru2".

    project_root : str | Path
        Root directory of the project.
    """
    project_root = Path(project_root)

    output_dir = (
        project_root
        / "data"
        / "processed"
        / dataset_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    arrays = {
        "X_train": processed["X_train"],
        "X_val": processed["X_val"],
        "X_test": processed["X_test"],
        "y_train": processed["y_train"],
        "y_val": processed["y_val"],
        "y_test": processed["y_test"],
    }

    for name, array in arrays.items():
        np.save(
            output_dir / f"{name}.npy",
            array,
        )

def load_processed_dataset(
    dataset_name: str,
    project_root: str | Path,
) -> dict:
    """
    Load previously saved processed train/validation/test arrays.

    Returns
    -------
    dict
        Dictionary containing processed feature and target arrays.
    """
    project_root = Path(project_root)

    input_dir = (
        project_root
        / "data"
        / "processed"
        / dataset_name
    )

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Processed dataset directory not found: {input_dir}"
        )

    array_names = [
        "X_train",
        "X_val",
        "X_test",
        "y_train",
        "y_val",
        "y_test",
    ]

    processed = {}

    for name in array_names:
        file_path = input_dir / f"{name}.npy"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Processed data file not found: {file_path}"
            )

        processed[name] = np.load(file_path)

    return processed

def save_split_indices(
    processed: dict,
    dataset_name: str,
    project_root: str | Path,
) -> None:
    """
    Save train/validation/test indices for a dataset.
    """
    project_root = Path(project_root)

    output_dir = (
        project_root
        / "data"
        / "splits"
        / dataset_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    indices = {
        "train_indices": processed["train_indices"],
        "val_indices": processed["val_indices"],
        "test_indices": processed["test_indices"],
    }

    for name, array in indices.items():
        np.save(
            output_dir / f"{name}.npy",
            array,
        )

def load_split_indices(
    dataset_name: str,
    project_root: str | Path,
) -> dict:
    """
    Load previously saved train/validation/test indices.

    Returns
    -------
    dict
        Dictionary containing train, validation and test indices.
    """
    project_root = Path(project_root)

    input_dir = (
        project_root
        / "data"
        / "splits"
        / dataset_name
    )

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Split directory not found: {input_dir}"
        )

    index_names = [
        "train_indices",
        "val_indices",
        "test_indices",
    ]

    splits = {}

    for name in index_names:
        file_path = input_dir / f"{name}.npy"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Split file not found: {file_path}"
            )

        splits[name] = np.load(file_path)

    return splits

