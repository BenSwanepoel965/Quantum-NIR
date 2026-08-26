import numpy as np
from sklearn.datasets import make_moons


def generate_synthetic_dataset(config: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic dataset according to the supplied configuration.

    Parameters
    ----------
    config : dict
        Dataset configuration loaded from a YAML file.

    Returns
    -------
    X : np.ndarray
        Feature matrix with shape (n_samples, n_features).

    y : np.ndarray
        Target vector with shape (n_samples,).
    """
    dataset_name = config["dataset"]["name"]

    generators = {
        "two_moons": _generate_two_moons,
    } # this dict can/will be extended to include more synthetic dataset generators in the future, time depending

    if dataset_name not in generators:
        supported = ", ".join(generators.keys())
        raise ValueError(
            f"Unsupported synthetic dataset '{dataset_name}'. "
            f"Supported datasets: {supported}"
        )

    X, y = generators[dataset_name](config)

    _validate_dataset(X, y, config)

    return X, y


def _generate_two_moons(
    config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate the two-moons dataset from its configuration.
    """
    generation = config["generation"]

    X, y = make_moons(
        n_samples=generation["n_samples"],
        noise=generation["feature_noise"],
        random_state=generation["generation_seed"],
        shuffle=generation["shuffle"],
    )

    return X, y


def _validate_dataset(
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> None:
    """
    Perform basic validation of the generated dataset.
    """
    expected_samples = config["generation"]["n_samples"]
    expected_features = config["dataset"]["n_features"]
    expected_classes = config["dataset"]["n_classes"]

    if X.shape != (expected_samples, expected_features):
        raise ValueError(
            f"Unexpected feature shape. "
            f"Expected {(expected_samples, expected_features)}, "
            f"received {X.shape}."
        )

    if y.shape != (expected_samples,):
        raise ValueError(
            f"Unexpected target shape. "
            f"Expected {(expected_samples,)}, received {y.shape}."
        )

    observed_classes = np.unique(y)

    if len(observed_classes) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} classes, "
            f"but found {len(observed_classes)}."
        )