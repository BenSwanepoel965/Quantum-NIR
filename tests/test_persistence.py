"""Tests for training-result persistence and checkpointing."""

import random
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

import src.training.persistence as persistence

from src.training.persistence import (
    create_run_directory,
    load_checkpoint,
    save_checkpoint,
    save_history,
    save_snapshot,
)
from src.training.trainer import TrainingSnapshot


# ---------------------------------------------------------------------------
# Run-directory tests
# ---------------------------------------------------------------------------


def test_create_run_directory_creates_expected_structure(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="test_run",
    )

    assert run_directory == tmp_path / "test_run"
    assert run_directory.exists()
    assert run_directory.is_dir()

    snapshots_directory = (
        run_directory / "snapshots"
    )

    assert snapshots_directory.exists()
    assert snapshots_directory.is_dir()


def test_create_run_directory_creates_parent_directories(
    tmp_path,
):
    base_directory = (
        tmp_path
        / "nested"
        / "results"
    )

    run_directory = create_run_directory(
        base_directory=base_directory,
        run_id="test_run",
    )

    assert run_directory.exists()
    assert (
        run_directory / "snapshots"
    ).exists()


def test_create_run_directory_rejects_existing_run(
    tmp_path,
):
    create_run_directory(
        base_directory=tmp_path,
        run_id="duplicate_run",
    )

    with pytest.raises(FileExistsError):
        create_run_directory(
            base_directory=tmp_path,
            run_id="duplicate_run",
        )


# ---------------------------------------------------------------------------
# History-saving tests
# ---------------------------------------------------------------------------


def test_save_history_creates_npz_file(tmp_path):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="history_run",
    )

    history = {
        "loss": [1.0, 0.8, 0.6],
        "gradient_norm": [0.5, 0.3],
        "update_norm": [0.1, 0.08],
    }

    save_history(
        run_directory=run_directory,
        history=history,
    )

    history_path = run_directory / "history.npz"

    assert history_path.exists()
    assert history_path.is_file()


def test_saved_history_contains_expected_values(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="history_values_run",
    )

    history = {
        "loss": [1.0, 0.8, 0.6],
        "gradient_norm": [0.5, 0.3],
        "update_norm": [0.1, 0.08],
    }

    save_history(
        run_directory=run_directory,
        history=history,
    )

    with np.load(
        run_directory / "history.npz"
    ) as saved_history:
        assert set(saved_history.files) == set(
            history.keys()
        )

        for name, expected_values in history.items():
            np.testing.assert_allclose(
                saved_history[name],
                np.asarray(expected_values),
            )


def test_save_history_replaces_previous_history(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="history_replace_run",
    )

    save_history(
        run_directory=run_directory,
        history={
            "loss": [1.0, 0.8],
        },
    )

    save_history(
        run_directory=run_directory,
        history={
            "loss": [1.0, 0.8, 0.6],
        },
    )

    with np.load(
        run_directory / "history.npz"
    ) as saved_history:
        np.testing.assert_allclose(
            saved_history["loss"],
            np.array([1.0, 0.8, 0.6]),
        )


def test_failed_history_save_preserves_previous_file(
    tmp_path,
    monkeypatch,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="atomic_history_run",
    )

    original_history = {
        "loss": [1.0, 0.8],
    }

    save_history(
        run_directory=run_directory,
        history=original_history,
    )

    def failing_save(*args, **kwargs):
        raise OSError("Simulated saving failure.")

    monkeypatch.setattr(
        persistence.np,
        "savez_compressed",
        failing_save,
    )

    with pytest.raises(OSError):
        save_history(
            run_directory=run_directory,
            history={
                "loss": [1.0, 0.8, 0.6],
            },
        )

    # The earlier valid file must still be readable.
    with np.load(
        run_directory / "history.npz"
    ) as saved_history:
        np.testing.assert_allclose(
            saved_history["loss"],
            np.array([1.0, 0.8]),
        )


def test_history_save_leaves_no_temporary_files(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="clean_history_run",
    )

    save_history(
        run_directory=run_directory,
        history={
            "loss": [1.0, 0.8],
        },
    )

    temporary_files = list(
        run_directory.glob("*.tmp")
    )

    assert temporary_files == []


# ---------------------------------------------------------------------------
# Snapshot-saving tests
# ---------------------------------------------------------------------------


def test_save_snapshot_creates_expected_file(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="snapshot_run",
    )

    snapshot = TrainingSnapshot(
        epoch=3,
        loss=0.4,
        weights=np.array([0.1, 0.2]),
        gradients=np.array([-0.3, 0.4]),
    )

    save_snapshot(
        run_directory=run_directory,
        snapshot=snapshot,
    )

    snapshot_path = (
        run_directory
        / "snapshots"
        / "epoch_0003.npz"
    )

    assert snapshot_path.exists()
    assert snapshot_path.is_file()


def test_saved_snapshot_contains_expected_values(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="snapshot_values_run",
    )

    snapshot = TrainingSnapshot(
        epoch=7,
        loss=0.25,
        weights=np.array(
            [
                [0.1, 0.2],
                [0.3, 0.4],
            ]
        ),
        gradients=np.array(
            [
                [-0.1, 0.05],
                [0.02, -0.03],
            ]
        ),
    )

    save_snapshot(
        run_directory=run_directory,
        snapshot=snapshot,
    )

    snapshot_path = (
        run_directory
        / "snapshots"
        / "epoch_0007.npz"
    )

    with np.load(snapshot_path) as saved_snapshot:
        assert int(saved_snapshot["epoch"]) == 7
        assert float(saved_snapshot["loss"]) == pytest.approx(
            0.25
        )

        np.testing.assert_allclose(
            saved_snapshot["weights"],
            snapshot.weights,
        )

        assert snapshot.gradients is not None

        np.testing.assert_allclose(
            saved_snapshot["gradients"],
            np.asarray(snapshot.gradients),
        )


def test_snapshot_without_gradient_omits_gradient_array(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="snapshot_without_gradient_run",
    )

    snapshot = TrainingSnapshot(
        epoch=10,
        loss=0.2,
        weights=np.array([0.5, 0.6]),
        gradients=None,
    )

    save_snapshot(
        run_directory=run_directory,
        snapshot=snapshot,
    )

    snapshot_path = (
        run_directory
        / "snapshots"
        / "epoch_0010.npz"
    )

    with np.load(snapshot_path) as saved_snapshot:
        assert "epoch" in saved_snapshot.files
        assert "loss" in saved_snapshot.files
        assert "weights" in saved_snapshot.files
        assert "gradients" not in saved_snapshot.files


def test_save_snapshot_replaces_same_epoch_file(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="snapshot_replace_run",
    )

    first_snapshot = TrainingSnapshot(
        epoch=2,
        loss=0.8,
        weights=np.array([0.1]),
        gradients=np.array([-0.5]),
    )

    second_snapshot = TrainingSnapshot(
        epoch=2,
        loss=0.6,
        weights=np.array([0.2]),
        gradients=np.array([-0.3]),
    )

    save_snapshot(
        run_directory=run_directory,
        snapshot=first_snapshot,
    )

    save_snapshot(
        run_directory=run_directory,
        snapshot=second_snapshot,
    )

    snapshot_path = (
        run_directory
        / "snapshots"
        / "epoch_0002.npz"
    )

    with np.load(snapshot_path) as saved_snapshot:
        assert float(saved_snapshot["loss"]) == pytest.approx(
            0.6
        )

        np.testing.assert_allclose(
            saved_snapshot["weights"],
            np.array([0.2]),
        )

        np.testing.assert_allclose(
            saved_snapshot["gradients"],
            np.array([-0.3]),
        )


# ---------------------------------------------------------------------------
# Checkpoint tests
# ---------------------------------------------------------------------------


def test_save_checkpoint_creates_checkpoint_file(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="checkpoint_run",
    )

    optimiser = qml.GradientDescentOptimizer(
        stepsize=0.1
    )

    save_checkpoint(
        run_directory=run_directory,
        parameters=np.array([0.2, 0.4]),
        optimiser=optimiser,
        completed_epoch=3,
        history={
            "loss": [1.0, 0.8, 0.6, 0.5],
        },
    )

    checkpoint_path = (
        run_directory / "checkpoint.pkl"
    )

    assert checkpoint_path.exists()
    assert checkpoint_path.is_file()


def test_load_checkpoint_restores_saved_values(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="checkpoint_values_run",
    )

    optimiser = qml.GradientDescentOptimizer(
        stepsize=0.05
    )

    expected_history = {
        "loss": [1.0, 0.7, 0.5],
        "gradient_norm": [0.4, 0.3],
    }

    save_checkpoint(
        run_directory=run_directory,
        parameters=np.array([0.3, -0.2]),
        optimiser=optimiser,
        completed_epoch=2,
        history=expected_history,
    )

    checkpoint = load_checkpoint(
        run_directory / "checkpoint.pkl"
    )

    np.testing.assert_allclose(
        checkpoint["parameters"],
        np.array([0.3, -0.2]),
    )

    assert checkpoint["completed_epoch"] == 2
    assert checkpoint["history"] == expected_history

    loaded_optimiser = checkpoint["optimiser"]

    assert isinstance(
        loaded_optimiser,
        qml.GradientDescentOptimizer,
    )
    assert loaded_optimiser.stepsize == pytest.approx(
        0.05
    )


def test_checkpoint_restores_random_states(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="random_state_run",
    )

    original_numpy_state = np.random.get_state()
    original_python_state = random.getstate()

    try:
        np.random.seed(123)
        random.seed(456)

        save_checkpoint(
            run_directory=run_directory,
            parameters=np.array([0.1]),
            optimiser=qml.GradientDescentOptimizer(
                stepsize=0.1
            ),
            completed_epoch=1,
            history={
                "loss": [1.0, 0.8],
            },
        )

        expected_numpy_values = np.random.random(4)
        expected_python_values = [
            random.random()
            for _ in range(4)
        ]

        # Move both generators to unrelated states.
        np.random.seed(999)
        random.seed(999)

        load_checkpoint(
            run_directory / "checkpoint.pkl"
        )

        actual_numpy_values = np.random.random(4)
        actual_python_values = [
            random.random()
            for _ in range(4)
        ]

        np.testing.assert_allclose(
            actual_numpy_values,
            expected_numpy_values,
        )

        np.testing.assert_allclose(
            actual_python_values,
            expected_python_values,
        )

    finally:
        np.random.set_state(original_numpy_state)
        random.setstate(original_python_state)


def test_checkpoint_replaces_previous_checkpoint(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="checkpoint_replace_run",
    )

    optimiser = qml.GradientDescentOptimizer(
        stepsize=0.1
    )

    save_checkpoint(
        run_directory=run_directory,
        parameters=np.array([0.1]),
        optimiser=optimiser,
        completed_epoch=1,
        history={
            "loss": [1.0, 0.8],
        },
    )

    save_checkpoint(
        run_directory=run_directory,
        parameters=np.array([0.3]),
        optimiser=optimiser,
        completed_epoch=2,
        history={
            "loss": [1.0, 0.8, 0.6],
        },
    )

    checkpoint = load_checkpoint(
        run_directory / "checkpoint.pkl"
    )

    assert checkpoint["completed_epoch"] == 2

    np.testing.assert_allclose(
        checkpoint["parameters"],
        np.array([0.3]),
    )

    assert checkpoint["history"] == {
        "loss": [1.0, 0.8, 0.6],
    }


def test_failed_checkpoint_save_preserves_previous_checkpoint(
    tmp_path,
    monkeypatch,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="atomic_checkpoint_run",
    )

    optimiser = qml.GradientDescentOptimizer(
        stepsize=0.1
    )

    save_checkpoint(
        run_directory=run_directory,
        parameters=np.array([0.1]),
        optimiser=optimiser,
        completed_epoch=1,
        history={
            "loss": [1.0, 0.8],
        },
    )

    def failing_pickle_dump(*args, **kwargs):
        raise OSError(
            "Simulated checkpoint failure."
        )

    monkeypatch.setattr(
        persistence.pickle,
        "dump",
        failing_pickle_dump,
    )

    with pytest.raises(OSError):
        save_checkpoint(
            run_directory=run_directory,
            parameters=np.array([0.3]),
            optimiser=optimiser,
            completed_epoch=2,
            history={
                "loss": [1.0, 0.8, 0.6],
            },
        )

    checkpoint = load_checkpoint(
        run_directory / "checkpoint.pkl"
    )

    assert checkpoint["completed_epoch"] == 1

    np.testing.assert_allclose(
        checkpoint["parameters"],
        np.array([0.1]),
    )


def test_checkpoint_save_leaves_no_temporary_files(
    tmp_path,
):
    run_directory = create_run_directory(
        base_directory=tmp_path,
        run_id="clean_checkpoint_run",
    )

    save_checkpoint(
        run_directory=run_directory,
        parameters=np.array([0.1]),
        optimiser=qml.GradientDescentOptimizer(
            stepsize=0.1
        ),
        completed_epoch=1,
        history={
            "loss": [1.0, 0.8],
        },
    )

    temporary_files = list(
        run_directory.glob("*.tmp")
    )

    assert temporary_files == []