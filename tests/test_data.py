from pathlib import Path
import sys

import numpy as np
import pytest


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
from src.data.preprocessing import map_features_to_angles


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def two_moons_config() -> dict:
    """
    Load the canonical Two Moons dataset configuration.
    """
    config_path = (
        PROJECT_ROOT
        / "configs"
        / "datasets"
        / "two_moons.yaml"
    )

    return load_yaml_config(config_path)


@pytest.fixture
def two_moons_data(
    two_moons_config: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate the canonical Two Moons dataset.
    """
    return generate_synthetic_dataset(two_moons_config)


@pytest.fixture
def processed_two_moons(
    two_moons_data,
    two_moons_config,
) -> dict:
    """
    Generate and preprocess the canonical Two Moons dataset.
    """
    X, y = two_moons_data

    return preprocess_dataset(
        X,
        y,
        two_moons_config,
    )


# ---------------------------------------------------------------------
# Synthetic data tests
# ---------------------------------------------------------------------

def test_two_moons_shape(
    two_moons_data,
    two_moons_config,
) -> None:
    """
    Two Moons should have the configured number of samples and features.
    """
    X, y = two_moons_data

    expected_samples = (
        two_moons_config["generation"]["n_samples"]
    )

    expected_features = (
        two_moons_config["dataset"]["n_features"]
    )

    assert X.shape == (
        expected_samples,
        expected_features,
    )

    assert y.shape == (
        expected_samples,
    )


def test_two_moons_classes(
    two_moons_data,
    two_moons_config,
) -> None:
    """
    Two Moons should contain the configured number of classes.
    """
    _, y = two_moons_data

    observed_classes = np.unique(y)

    expected_classes = (
        two_moons_config["dataset"]["n_classes"]
    )

    assert len(observed_classes) == expected_classes


def test_two_moons_generation_is_reproducible(
    two_moons_config,
) -> None:
    """
    Fixed generation seed should reproduce the same dataset.
    """
    X_1, y_1 = generate_synthetic_dataset(
        two_moons_config
    )

    X_2, y_2 = generate_synthetic_dataset(
        two_moons_config
    )

    assert np.array_equal(X_1, X_2)
    assert np.array_equal(y_1, y_2)


# ---------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------

def test_preprocessing_split_sizes(
    processed_two_moons,
    two_moons_config,
) -> None:
    """
    Train/validation/test sizes should match the configured proportions.
    """
    processed = processed_two_moons

    n_samples = (
        two_moons_config["generation"]["n_samples"]
    )

    split_config = two_moons_config["split"]

    expected_train = round(
        n_samples * split_config["train_size"]
    )

    expected_val = round(
        n_samples * split_config["val_size"]
    )

    expected_test = round(
        n_samples * split_config["test_size"]
    )

    assert len(processed["y_train"]) == expected_train
    assert len(processed["y_val"]) == expected_val
    assert len(processed["y_test"]) == expected_test


def test_split_indices_do_not_overlap(
    processed_two_moons,
) -> None:
    """
    No observation may belong to more than one split.
    """
    processed = processed_two_moons

    train_indices = set(
        processed["train_indices"].tolist()
    )

    val_indices = set(
        processed["val_indices"].tolist()
    )

    test_indices = set(
        processed["test_indices"].tolist()
    )

    assert train_indices.isdisjoint(val_indices)
    assert train_indices.isdisjoint(test_indices)
    assert val_indices.isdisjoint(test_indices)


def test_split_indices_cover_all_samples(
    processed_two_moons,
    two_moons_data,
) -> None:
    """
    Every original observation should appear in exactly one split.
    """
    _, y = two_moons_data

    processed = processed_two_moons

    all_indices = set(
        processed["train_indices"].tolist()
    )

    all_indices.update(
        processed["val_indices"].tolist()
    )

    all_indices.update(
        processed["test_indices"].tolist()
    )

    assert len(all_indices) == len(y)

    assert all_indices == set(
        range(len(y))
    )


def test_training_data_is_standardised(
    processed_two_moons,
) -> None:
    """
    StandardScaler should produce approximately zero-mean,
    unit-variance training features.
    """
    X_train = processed_two_moons["X_train"]

    means = X_train.mean(axis=0)
    stds = X_train.std(axis=0)

    assert np.allclose(
        means,
        0.0,
        atol=1e-10,
    )

    assert np.allclose(
        stds,
        1.0,
        atol=1e-10,
    )


def test_scaler_is_fitted_on_training_data_only(
    two_moons_data,
    processed_two_moons,
) -> None:
    """
    Scaler statistics should match the raw training observations,
    not statistics calculated from the complete dataset.
    """
    X, _ = two_moons_data

    processed = processed_two_moons

    train_indices = processed["train_indices"]

    raw_X_train = X[train_indices]

    expected_mean = raw_X_train.mean(axis=0)

    scaler = processed["scaler"]

    assert scaler is not None

    assert np.allclose(
        scaler.mean_,
        expected_mean,
    )


def test_stratification_preserves_classes(
    processed_two_moons,
) -> None:
    """
    Every stratified split should contain both classes.
    """
    processed = processed_two_moons

    expected_classes = {0, 1}

    for key in [
        "y_train",
        "y_val",
        "y_test",
    ]:
        observed_classes = set(
            np.unique(processed[key]).tolist()
        )

        assert observed_classes == expected_classes


def test_preprocessing_is_reproducible(
    two_moons_data,
    two_moons_config,
) -> None:
    """
    Fixed split seed should produce identical preprocessing outputs.
    """
    X, y = two_moons_data

    processed_1 = preprocess_dataset(
        X,
        y,
        two_moons_config,
    )

    processed_2 = preprocess_dataset(
        X,
        y,
        two_moons_config,
    )

    keys = [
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

    for key in keys:
        assert np.array_equal(
            processed_1[key],
            processed_2[key],
        )


# ---------------------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------------------

def test_processed_dataset_save_load_round_trip(
    processed_two_moons,
    tmp_path,
) -> None:
    """
    Saved processed arrays should reload without modification.
    """
    dataset_name = "test_dataset"

    save_processed_dataset(
        processed=processed_two_moons,
        dataset_name=dataset_name,
        project_root=tmp_path,
    )

    loaded = load_processed_dataset(
        dataset_name=dataset_name,
        project_root=tmp_path,
    )

    keys = [
        "X_train",
        "X_val",
        "X_test",
        "y_train",
        "y_val",
        "y_test",
    ]

    for key in keys:
        assert np.array_equal(
            processed_two_moons[key],
            loaded[key],
        )


def test_split_indices_save_load_round_trip(
    processed_two_moons,
    tmp_path,
) -> None:
    """
    Saved split indices should reload without modification.
    """
    dataset_name = "test_dataset"

    save_split_indices(
        processed=processed_two_moons,
        dataset_name=dataset_name,
        project_root=tmp_path,
    )

    loaded = load_split_indices(
        dataset_name=dataset_name,
        project_root=tmp_path,
    )

    keys = [
        "train_indices",
        "val_indices",
        "test_indices",
    ]

    for key in keys:
        assert np.array_equal(
            processed_two_moons[key],
            loaded[key],
        )


# ---------------------------------------------------------------------
# HTRU-2 loader test
# ---------------------------------------------------------------------

def test_htru2_loader() -> None:
    """
    HTRU-2 should load with 8 features and a binary target.

    The test is skipped if the raw dataset is not present because
    raw data may intentionally be excluded from version control.
    """
    config_path = (
        PROJECT_ROOT
        / "configs"
        / "datasets"
        / "htru2.yaml"
    )

    config = load_yaml_config(config_path)

    raw_path = (
        PROJECT_ROOT
        / config["source"]["raw_path"]
    )

    if not raw_path.exists():
        pytest.skip(
            "HTRU-2 raw dataset is not available locally."
        )

    X, y = load_real_dataset(
        config,
        project_root=PROJECT_ROOT,
    )

    assert X.ndim == 2
    assert y.ndim == 1

    assert X.shape[1] == 8

    assert len(X) == len(y)

    assert set(
        np.unique(y).tolist()
    ) == {0, 1}

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()


# ---------------------------------------------------------------------
# Mapping features to angles test
# ---------------------------------------------------------------------

def test_angle_mapping_maps_training_extrema_to_bounds():
    """Training minima and maxima should map to -pi and pi."""
    X_train = np.array(
        [
            [-2.0, 10.0],
            [0.0, 15.0],
            [2.0, 20.0],
        ]
    )
    X_val = np.array([[0.0, 15.0]])
    X_test = np.array([[1.0, 17.5]])

    X_train_mapped, _, _ = map_features_to_angles(
        X_train,
        X_val,
        X_test,
    )

    np.testing.assert_allclose(
        X_train_mapped[0],
        np.array([-np.pi, -np.pi]),
    )
    np.testing.assert_allclose(
        X_train_mapped[-1],
        np.array([np.pi, np.pi]),
    )


def test_angle_mapping_maps_training_midpoints_to_zero():
    """The midpoint of each training feature range should map to zero."""
    X_train = np.array(
        [
            [-2.0, 10.0],
            [0.0, 15.0],
            [2.0, 20.0],
        ]
    )
    X_val = np.array([[0.0, 15.0]])
    X_test = np.array([[0.0, 15.0]])

    X_train_mapped, _, _ = map_features_to_angles(
        X_train,
        X_val,
        X_test,
    )

    np.testing.assert_allclose(
        X_train_mapped[1],
        np.array([0.0, 0.0]),
        atol=1e-12,
    )


def test_angle_mapping_uses_training_limits_for_all_splits():
    """Validation and test data should use limits fitted on training data."""
    X_train = np.array(
        [
            [0.0],
            [10.0],
        ]
    )
    X_val = np.array(
        [
            [5.0],
            [20.0],
        ]
    )
    X_test = np.array(
        [
            [-10.0],
            [7.5],
        ]
    )

    X_train_mapped, X_val_mapped, X_test_mapped = (
        map_features_to_angles(
            X_train,
            X_val,
            X_test,
        )
    )

    np.testing.assert_allclose(
        X_train_mapped,
        np.array(
            [
                [-np.pi],
                [np.pi],
            ]
        ),
    )

    np.testing.assert_allclose(
        X_val_mapped,
        np.array(
            [
                [0.0],
                [np.pi],
            ]
        ),
    )

    np.testing.assert_allclose(
        X_test_mapped,
        np.array(
            [
                [-np.pi],
                [np.pi / 2],
            ]
        ),
    )


def test_angle_mapping_clips_values_outside_training_range():
    """Out-of-range validation and test values should be clipped."""
    X_train = np.array(
        [
            [-2.0],
            [2.0],
        ]
    )
    X_val = np.array(
        [
            [-3.0],
            [3.0],
        ]
    )
    X_test = np.array(
        [
            [-4.0],
            [4.0],
        ]
    )

    _, X_val_mapped, X_test_mapped = map_features_to_angles(
        X_train,
        X_val,
        X_test,
        clip=True,
    )

    expected = np.array(
        [
            [-np.pi],
            [np.pi],
        ]
    )

    np.testing.assert_allclose(X_val_mapped, expected)
    np.testing.assert_allclose(X_test_mapped, expected)


def test_angle_mapping_can_disable_clipping():
    """Out-of-range values should remain unbounded when clipping is disabled."""
    X_train = np.array(
        [
            [0.0],
            [10.0],
        ]
    )
    X_val = np.array([[15.0]])
    X_test = np.array([[-5.0]])

    _, X_val_mapped, X_test_mapped = map_features_to_angles(
        X_train,
        X_val,
        X_test,
        clip=False,
    )

    np.testing.assert_allclose(
        X_val_mapped,
        np.array([[2.0 * np.pi]]),
    )
    np.testing.assert_allclose(
        X_test_mapped,
        np.array([[-2.0 * np.pi]]),
    )

    assert X_val_mapped[0, 0] > np.pi
    assert X_test_mapped[0, 0] < -np.pi


def test_angle_mapping_maps_constant_features_to_zero():
    """Features that are constant in training data should map to zero."""
    X_train = np.array(
        [
            [5.0, 0.0],
            [5.0, 5.0],
            [5.0, 10.0],
        ]
    )
    X_val = np.array([[6.0, 2.5]])
    X_test = np.array([[4.0, 7.5]])

    X_train_mapped, X_val_mapped, X_test_mapped = (
        map_features_to_angles(
            X_train,
            X_val,
            X_test,
        )
    )

    np.testing.assert_allclose(
        X_train_mapped[:, 0],
        np.zeros(3),
    )
    np.testing.assert_allclose(
        X_val_mapped[:, 0],
        np.zeros(1),
    )
    np.testing.assert_allclose(
        X_test_mapped[:, 0],
        np.zeros(1),
    )

    assert np.all(np.isfinite(X_train_mapped))
    assert np.all(np.isfinite(X_val_mapped))
    assert np.all(np.isfinite(X_test_mapped))


def test_angle_mapping_preserves_split_shapes():
    """Mapping should not change the shape of any dataset split."""
    X_train = np.array(
        [
            [-2.0, 10.0],
            [0.0, 15.0],
            [2.0, 20.0],
        ]
    )
    X_val = np.array(
        [
            [-1.0, 12.5],
            [1.0, 17.5],
        ]
    )
    X_test = np.array([[0.5, 16.0]])

    X_train_mapped, X_val_mapped, X_test_mapped = (
        map_features_to_angles(
            X_train,
            X_val,
            X_test,
        )
    )

    assert X_train_mapped.shape == X_train.shape
    assert X_val_mapped.shape == X_val.shape
    assert X_test_mapped.shape == X_test.shape


def test_angle_mapping_does_not_modify_input_arrays():
    """Mapping should return new arrays without modifying its inputs."""
    X_train = np.array(
        [
            [-2.0, 10.0],
            [2.0, 20.0],
        ]
    )
    X_val = np.array([[3.0, 25.0]])
    X_test = np.array([[-3.0, 5.0]])

    X_train_original = X_train.copy()
    X_val_original = X_val.copy()
    X_test_original = X_test.copy()

    map_features_to_angles(
        X_train,
        X_val,
        X_test,
    )

    np.testing.assert_array_equal(
        X_train,
        X_train_original,
    )
    np.testing.assert_array_equal(
        X_val,
        X_val_original,
    )
    np.testing.assert_array_equal(
        X_test,
        X_test_original,
    )


def test_angle_mapping_outputs_are_within_bounds():
    """Clipping should keep every transformed split inside [-pi, pi]."""
    X_train = np.array(
        [
            [-2.0, 10.0],
            [2.0, 20.0],
        ]
    )
    X_val = np.array(
        [
            [-10.0, 5.0],
            [10.0, 25.0],
        ]
    )
    X_test = np.array(
        [
            [-5.0, 30.0],
            [5.0, 0.0],
        ]
    )

    mapped_splits = map_features_to_angles(
        X_train,
        X_val,
        X_test,
        clip=True,
    )

    for X_mapped in mapped_splits:
        assert np.all(X_mapped >= -np.pi)
        assert np.all(X_mapped <= np.pi)