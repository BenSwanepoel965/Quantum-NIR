import numpy as np
import pytest

from src.evaluation.trainability import (
    GradientMetrics,
    WeightUpdateMetrics,
    LossProgressMetrics,
    ConvergenceMetrics,
    flatten_gradient,
    calculate_gradient_metrics,
    calc_weight_update_metrics,
    calculate_epoch_improvements,
    calculate_loss_progress_metrics,
    detect_convergence,
)


# ============================================================
# flatten_gradient()
# ============================================================

def test_flatten_gradient_returns_one_dimensional_array():
    gradient = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ]
    )

    result = flatten_gradient(gradient)

    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    assert result.shape == (8,)

    np.testing.assert_allclose(
        result,
        np.arange(1.0, 9.0),
    )


def test_flatten_gradient_preserves_scalar_values():
    gradient = np.array(
        [
            [1.5, -2.0],
            [0.0, 4.5],
        ]
    )

    result = flatten_gradient(gradient)

    np.testing.assert_allclose(
        result,
        np.array([1.5, -2.0, 0.0, 4.5]),
    )


# ============================================================
# calculate_gradient_metrics()
# ============================================================

def test_calculate_gradient_metrics():
    gradient = np.array([1.0, -2.0, 3.0])

    result = calculate_gradient_metrics(gradient)

    assert isinstance(result, GradientMetrics)

    assert result.norm == pytest.approx(
        np.sqrt(14.0)
    )
    assert result.rms == pytest.approx(
        np.sqrt(14.0 / 3.0)
    )
    assert result.mean_absolute == pytest.approx(2.0)
    assert result.minimum == pytest.approx(-2.0)
    assert result.maximum == pytest.approx(3.0)
    assert result.maximum_absolute == pytest.approx(3.0)

    # Keep this assertion if variance was added to GradientMetrics.
    assert result.variance == pytest.approx(
        np.var(gradient)
    )


def test_calculate_gradient_metrics_for_zero_gradient():
    gradient = np.zeros((2, 3))

    result = calculate_gradient_metrics(gradient)

    assert result.norm == pytest.approx(0.0)
    assert result.rms == pytest.approx(0.0)
    assert result.mean_absolute == pytest.approx(0.0)
    assert result.minimum == pytest.approx(0.0)
    assert result.maximum == pytest.approx(0.0)
    assert result.maximum_absolute == pytest.approx(0.0)
    assert result.variance == pytest.approx(0.0)


def test_gradient_metrics_accept_multidimensional_gradient():
    gradient = np.array(
        [
            [[1.0, -1.0], [2.0, -2.0]],
            [[3.0, -3.0], [4.0, -4.0]],
        ]
    )

    result = calculate_gradient_metrics(gradient)

    flattened = gradient.reshape(-1)

    assert result.norm == pytest.approx(
        np.linalg.norm(flattened)
    )
    assert result.rms == pytest.approx(
        np.sqrt(np.mean(flattened**2))
    )
    assert result.variance == pytest.approx(
        np.var(flattened)
    )


# ============================================================
# calc_weight_update_metrics()
# ============================================================

def test_calc_weight_update_metrics():
    previous_weights = np.array([1.0, 2.0, 3.0])
    current_weights = np.array([1.5, 1.5, 4.0])

    result = calc_weight_update_metrics(
        previous_weights,
        current_weights,
    )

    expected_update = np.array([0.5, -0.5, 1.0])

    assert isinstance(result, WeightUpdateMetrics)

    assert result.norm == pytest.approx(
        np.linalg.norm(expected_update)
    )
    assert result.rms == pytest.approx(
        np.sqrt(np.mean(expected_update**2))
    )
    assert result.mean_absolute == pytest.approx(
        np.mean(np.abs(expected_update))
    )
    assert result.maximum_absolute == pytest.approx(1.0)


def test_weight_update_metrics_for_unchanged_weights():
    weights = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    result = calc_weight_update_metrics(
        weights,
        weights.copy(),
    )

    assert result.norm == pytest.approx(0.0)
    assert result.rms == pytest.approx(0.0)
    assert result.mean_absolute == pytest.approx(0.0)
    assert result.maximum_absolute == pytest.approx(0.0)


def test_weight_update_metrics_accept_multidimensional_weights():
    previous_weights = np.zeros((2, 2, 2))
    current_weights = np.ones((2, 2, 2))

    result = calc_weight_update_metrics(
        previous_weights,
        current_weights,
    )

    assert result.norm == pytest.approx(np.sqrt(8.0))
    assert result.rms == pytest.approx(1.0)
    assert result.mean_absolute == pytest.approx(1.0)
    assert result.maximum_absolute == pytest.approx(1.0)


# ============================================================
# calculate_epoch_improvements()
# ============================================================

def test_calculate_epoch_improvements():
    loss_history = [1.0, 0.8, 0.85, 0.6]

    best_loss, best_epoch, improvements = (
        calculate_epoch_improvements(loss_history)
    )

    assert best_loss == pytest.approx(0.6)
    assert best_epoch == 3

    np.testing.assert_allclose(
        improvements,
        np.array([-0.2, 0.05, -0.25]),
    )


def test_best_epoch_is_first_occurrence_of_best_loss():
    loss_history = [1.0, 0.5, 0.5, 0.6]

    best_loss, best_epoch, _ = (
        calculate_epoch_improvements(loss_history)
    )

    assert best_loss == pytest.approx(0.5)
    assert best_epoch == 1


# ============================================================
# calculate_loss_progress_metrics()
# ============================================================

def test_calculate_loss_progress_metrics():
    loss_history = [1.0, 0.8, 0.85, 0.6]

    result = calculate_loss_progress_metrics(
        loss_history
    )

    expected_improvements = np.array(
        [-0.2, 0.05, -0.25]
    )

    assert isinstance(result, LossProgressMetrics)

    assert result.initial_loss == pytest.approx(1.0)
    assert result.final_loss == pytest.approx(0.6)
    assert result.best_loss == pytest.approx(0.6)
    assert result.best_epoch == 3
    assert result.total_reduction == pytest.approx(0.4)
    assert result.relative_reduction == pytest.approx(0.4)

    assert result.mean_epoch_improvement == pytest.approx(
        np.mean(expected_improvements)
    )
    assert result.median_epoch_improvement == pytest.approx(
        np.median(expected_improvements)
    )

    assert result.improving_epoch_fraction == pytest.approx(
        2.0 / 3.0
    )
    assert result.worsening_epoch_fraction == pytest.approx(
        1.0 / 3.0
    )


def test_loss_progress_when_loss_does_not_change():
    loss_history = [0.5, 0.5, 0.5, 0.5]

    result = calculate_loss_progress_metrics(
        loss_history
    )

    assert result.total_reduction == pytest.approx(0.0)
    assert result.relative_reduction == pytest.approx(0.0)
    assert result.mean_epoch_improvement == pytest.approx(0.0)
    assert result.median_epoch_improvement == pytest.approx(0.0)
    assert result.improving_epoch_fraction == pytest.approx(0.0)
    assert result.worsening_epoch_fraction == pytest.approx(0.0)


def test_relative_loss_reduction_with_zero_initial_loss():
    loss_history = [0.0, 0.0, 0.0]

    result = calculate_loss_progress_metrics(
        loss_history
    )

    assert result.relative_reduction == pytest.approx(0.0)


def test_loss_progress_can_identify_worsening_training():
    loss_history = [0.5, 0.6, 0.7, 0.8]

    result = calculate_loss_progress_metrics(
        loss_history
    )

    assert result.total_reduction == pytest.approx(-0.3)
    assert result.relative_reduction == pytest.approx(-0.6)
    assert result.improving_epoch_fraction == pytest.approx(0.0)
    assert result.worsening_epoch_fraction == pytest.approx(1.0)


# ============================================================
# detect_convergence()
# ============================================================

def test_detect_convergence_after_patience_period():
    loss_history = [
        1.0,
        0.8,
        0.7,
        0.70005,
        0.70008,
        0.70010,
    ]

    result = detect_convergence(
        loss_history,
        tolerance=1e-4,
        patience=3,
    )

    assert isinstance(result, ConvergenceMetrics)
    assert result.converged is True
    assert result.convergence_epoch == 5
    assert result.plateau_start_epoch == 2
    assert result.loss_at_convergence == pytest.approx(
        0.70010
    )
    assert result.epochs_without_improvement == 3


def test_detect_convergence_returns_false_without_plateau():
    loss_history = [1.0, 0.8, 0.6, 0.4]

    result = detect_convergence(
        loss_history,
        tolerance=1e-4,
        patience=2,
    )

    assert result.converged is False
    assert result.convergence_epoch is None
    assert result.plateau_start_epoch is None
    assert result.loss_at_convergence is None
    assert result.epochs_without_improvement == 0


def test_convergence_counter_resets_after_large_change():
    loss_history = [
        1.0,
        0.90000,
        0.90001,
        0.80000,
        0.80001,
        0.80002,
    ]

    result = detect_convergence(
        loss_history,
        tolerance=1e-4,
        patience=3,
    )

    assert result.converged is False
    assert result.convergence_epoch is None
    assert result.plateau_start_epoch is None
    assert result.loss_at_convergence is None
    assert result.epochs_without_improvement == 2


def test_convergence_occurs_exactly_at_patience():
    loss_history = [
        1.0,
        1.00001,
        1.00002,
    ]

    result = detect_convergence(
        loss_history,
        tolerance=1e-4,
        patience=2,
    )

    assert result.converged is True
    assert result.convergence_epoch == 2
    assert result.plateau_start_epoch == 0
    assert result.epochs_without_improvement == 2