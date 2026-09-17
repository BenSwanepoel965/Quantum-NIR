import numpy as np
import pytest

from src.evaluation.classification import evaluate_binary_classifier
from src.evaluation.generalisation import (
    MetricSummary,
    calc_gap,
    calc_margins,
    summarise_margins,
    summarise_metrics,
    calc_pred_stability,
    calc_paired_differences,
)


# ============================================================
# Generalisation gaps
# ============================================================


def test_calc_gap_positive():
    gap = calc_gap(training=0.90, test=0.75)

    assert gap == pytest.approx(0.15)


def test_calc_gap_negative():
    gap = calc_gap(training=0.70, test=0.80)

    assert gap == pytest.approx(-0.10)


def test_calc_gap_zero():
    gap = calc_gap(training=0.80, test=0.80)

    assert gap == pytest.approx(0.0)


# ============================================================
# Classification margins
# ============================================================


def test_calc_margins():
    targets = np.array([1.0, 1.0, -1.0, -1.0])
    predictions = np.array([0.8, -0.2, -0.7, 0.4])

    margins = calc_margins(targets, predictions)

    expected = np.array([0.8, -0.2, 0.7, -0.4])

    np.testing.assert_allclose(margins, expected)


def test_positive_margin_represents_correct_prediction():
    targets = np.array([1.0, -1.0])
    predictions = np.array([0.7, -0.6])

    margins = calc_margins(targets, predictions)

    assert np.all(margins > 0)


def test_negative_margin_represents_incorrect_prediction():
    targets = np.array([1.0, -1.0])
    predictions = np.array([-0.7, 0.6])

    margins = calc_margins(targets, predictions)

    assert np.all(margins < 0)


def test_summarise_margins():
    margins = np.array([-0.5, -0.05, 0.0, 0.05, 0.8])

    summary = summarise_margins(
        margins,
        boundary_tolerance=0.1,
    )

    assert summary["mean"] == pytest.approx(np.mean(margins))
    assert summary["median"] == pytest.approx(np.median(margins))
    assert summary["lower_quartile"] == pytest.approx(
        np.percentile(margins, 25)
    )
    assert summary["upper_quartile"] == pytest.approx(
        np.percentile(margins, 75)
    )

    # Two margins are negative: -0.5 and -0.05.
    assert summary["negative_fraction"] == pytest.approx(2 / 5)

    # -0.05, 0.0 and 0.05 lie strictly inside (-0.1, 0.1).
    assert summary["boundary_fraction"] == pytest.approx(3 / 5)


def test_margin_equal_to_boundary_tolerance_is_not_included():
    margins = np.array([-0.1, 0.0, 0.1])

    summary = summarise_margins(
        margins,
        boundary_tolerance=0.1,
    )

    # The implementation uses < rather than <=.
    assert summary["boundary_fraction"] == pytest.approx(1 / 3)


def test_all_positive_margins_have_zero_negative_fraction():
    margins = np.array([0.1, 0.3, 0.7])

    summary = summarise_margins(margins)

    assert summary["negative_fraction"] == pytest.approx(0.0)


# ============================================================
# Aggregation across seeds
# ============================================================


def test_summarise_metrics_returns_summary_for_each_metric():
    run_metrics = [
        {
            "test_accuracy": 0.70,
            "accuracy_gap": 0.10,
        },
        {
            "test_accuracy": 0.80,
            "accuracy_gap": 0.05,
        },
        {
            "test_accuracy": 0.90,
            "accuracy_gap": 0.00,
        },
    ]

    summaries = summarise_metrics(run_metrics)

    assert set(summaries.keys()) == {
        "test_accuracy",
        "accuracy_gap",
    }

    assert isinstance(summaries["test_accuracy"], MetricSummary)
    assert isinstance(summaries["accuracy_gap"], MetricSummary)


def test_summarise_metrics_calculates_correct_statistics():
    run_metrics = [
        {"test_accuracy": 0.70},
        {"test_accuracy": 0.80},
        {"test_accuracy": 0.90},
    ]

    summary = summarise_metrics(run_metrics)["test_accuracy"]

    values = np.array([0.70, 0.80, 0.90])
    expected_mean = np.mean(values)
    expected_std = np.std(values)

    expected_ci_lower = (
        expected_mean
        - 1.96 * expected_std / np.sqrt(len(values))
    )
    expected_ci_upper = (
        expected_mean
        + 1.96 * expected_std / np.sqrt(len(values))
    )

    assert summary.mean == pytest.approx(expected_mean)
    assert summary.median == pytest.approx(0.80)
    assert summary.std_dev == pytest.approx(expected_std)
    assert summary.min == pytest.approx(0.70)
    assert summary.max == pytest.approx(0.90)
    assert summary.CI_lower == pytest.approx(expected_ci_lower)
    assert summary.CI_upper == pytest.approx(expected_ci_upper)


def test_summarise_metrics_handles_multiple_generalisation_metrics():
    run_metrics = [
        {
            "mean_margin": 0.20,
            "median_margin": 0.25,
            "negative_fraction": 0.30,
        },
        {
            "mean_margin": 0.40,
            "median_margin": 0.45,
            "negative_fraction": 0.10,
        },
    ]

    summaries = summarise_metrics(run_metrics)

    assert summaries["mean_margin"].mean == pytest.approx(0.30)
    assert summaries["median_margin"].mean == pytest.approx(0.35)
    assert summaries["negative_fraction"].mean == pytest.approx(0.20)


def test_summarise_metrics_zero_variation():
    run_metrics = [
        {"test_accuracy": 0.80},
        {"test_accuracy": 0.80},
        {"test_accuracy": 0.80},
    ]

    summary = summarise_metrics(run_metrics)["test_accuracy"]

    assert summary.mean == pytest.approx(0.80)
    assert summary.std_dev == pytest.approx(0.0)
    assert summary.CI_lower == pytest.approx(0.80)
    assert summary.CI_upper == pytest.approx(0.80)


# ============================================================
# Prediction stability
# ============================================================


def test_calc_pred_stability_identifies_class_disagreement():
    prediction_matrix = np.array(
        [
            [0.8, -0.6, 0.1, -0.1],
            [0.6, -0.4, -0.2, -0.2],
            [0.7, -0.5, 0.3, -0.3],
        ]
    )

    result = calc_pred_stability(prediction_matrix)

    # Only the third observation changes assigned class.
    assert result["unstable_fraction"] == pytest.approx(1 / 4)


def test_calc_pred_stability_score_statistics():
    prediction_matrix = np.array(
        [
            [0.8, -0.6, 0.1],
            [0.6, -0.4, -0.2],
            [0.7, -0.5, 0.3],
        ]
    )

    result = calc_pred_stability(prediction_matrix)

    score_stability = np.std(
        prediction_matrix,
        axis=0,
        ddof=1,
    )

    assert result["mean_score_stability"] == pytest.approx(
        np.mean(score_stability)
    )
    assert result["median_score_stability"] == pytest.approx(
        np.median(score_stability)
    )
    assert result["max_score_stability"] == pytest.approx(
        np.max(score_stability)
    )


def test_calc_pred_stability_class_statistics():
    prediction_matrix = np.array(
        [
            [0.8, -0.6, 0.1],
            [0.6, -0.4, -0.2],
            [0.7, -0.5, 0.3],
        ]
    )

    result = calc_pred_stability(prediction_matrix)

    prediction_classes = prediction_matrix >= 0
    class_stability = np.std(
        prediction_classes,
        axis=0,
    )

    assert result["mean_class_stability"] == pytest.approx(
        np.mean(class_stability)
    )
    assert result["median_class_stability"] == pytest.approx(
        np.median(class_stability)
    )
    assert result["max_class_stability"] == pytest.approx(
        np.max(class_stability)
    )


def test_calc_pred_stability_all_classes_stable():
    prediction_matrix = np.array(
        [
            [0.8, -0.6, 0.2],
            [0.5, -0.3, 0.4],
            [0.7, -0.9, 0.1],
        ]
    )

    result = calc_pred_stability(prediction_matrix)

    assert result["unstable_fraction"] == pytest.approx(0.0)
    assert result["mean_class_stability"] == pytest.approx(0.0)
    assert result["max_class_stability"] == pytest.approx(0.0)

    # Scores vary despite every seed assigning the same classes.
    assert result["mean_score_stability"] > 0.0


def test_calc_pred_stability_identical_predictions():
    prediction_matrix = np.array(
        [
            [0.8, -0.6, 0.2],
            [0.8, -0.6, 0.2],
            [0.8, -0.6, 0.2],
        ]
    )

    result = calc_pred_stability(prediction_matrix)

    assert result["mean_score_stability"] == pytest.approx(0.0)
    assert result["median_score_stability"] == pytest.approx(0.0)
    assert result["max_score_stability"] == pytest.approx(0.0)
    assert result["unstable_fraction"] == pytest.approx(0.0)


# ============================================================
# Paired comparisons
# ============================================================


def test_calc_paired_differences_higher_is_better():
    reference = {
        1: 0.70,
        2: 0.80,
        3: 0.90,
    }

    comparison = {
        1: 0.80,
        2: 0.75,
        3: 0.90,
    }

    result = calc_paired_differences(
        reference,
        comparison,
        objective="higher",
    )

    expected_differences = np.array([0.10, -0.05, 0.00])

    np.testing.assert_allclose(
        result["differences"],
        expected_differences,
    )

    assert result["improvement_fraction"] == pytest.approx(1 / 3)
    assert result["worsening_fraction"] == pytest.approx(1 / 3)
    assert result["tie_fraction"] == pytest.approx(1 / 3)


def test_calc_paired_differences_lower_is_better():
    reference = {
        1: 0.50,
        2: 0.40,
        3: 0.30,
    }

    comparison = {
        1: 0.40,
        2: 0.45,
        3: 0.30,
    }

    result = calc_paired_differences(
        reference,
        comparison,
        objective="lower",
    )

    expected_differences = np.array([-0.10, 0.05, 0.00])

    np.testing.assert_allclose(
        result["differences"],
        expected_differences,
    )

    assert result["improvement_fraction"] == pytest.approx(1 / 3)
    assert result["worsening_fraction"] == pytest.approx(1 / 3)
    assert result["tie_fraction"] == pytest.approx(1 / 3)


def test_calc_paired_differences_summary():
    reference = {
        1: 0.70,
        2: 0.75,
        3: 0.80,
    }

    comparison = {
        1: 0.75,
        2: 0.75,
        3: 0.90,
    }

    result = calc_paired_differences(
        reference,
        comparison,
        objective="higher",
    )

    differences = np.array([0.05, 0.00, 0.10])
    summary = result["summary"]

    expected_mean = np.mean(differences)
    expected_std = np.std(differences, ddof=1)

    expected_ci_lower = (
        expected_mean
        - 1.96 * expected_std / np.sqrt(len(differences))
    )
    expected_ci_upper = (
        expected_mean
        + 1.96 * expected_std / np.sqrt(len(differences))
    )

    assert isinstance(summary, MetricSummary)
    assert summary.mean == pytest.approx(expected_mean)
    assert summary.median == pytest.approx(np.median(differences))
    assert summary.std_dev == pytest.approx(expected_std)
    assert summary.min == pytest.approx(np.min(differences))
    assert summary.max == pytest.approx(np.max(differences))
    assert summary.CI_lower == pytest.approx(expected_ci_lower)
    assert summary.CI_upper == pytest.approx(expected_ci_upper)


def test_calc_paired_differences_sorts_seeds_before_pairing():
    reference = {
        3: 0.80,
        1: 0.60,
        2: 0.70,
    }

    comparison = {
        2: 0.75,
        3: 0.90,
        1: 0.65,
    }

    result = calc_paired_differences(
        reference,
        comparison,
        objective="higher",
    )

    expected_differences = np.array([0.05, 0.05, 0.10])

    np.testing.assert_allclose(
        result["differences"],
        expected_differences,
    )


def test_calc_paired_differences_rejects_mismatched_seeds():
    reference = {
        1: 0.70,
        2: 0.80,
    }

    comparison = {
        1: 0.75,
        3: 0.85,
    }

    with pytest.raises(
        ValueError,
        match="Reference and comparison seeds must match",
    ):
        calc_paired_differences(
            reference,
            comparison,
            objective="higher",
        )


# ============================================================
# Average precision integration
# ============================================================


def test_evaluate_binary_classifier_returns_average_precision():
    scores = np.array([-0.9, -0.5, 0.4, 0.8])
    targets = np.array([0, 0, 1, 1])

    metrics = evaluate_binary_classifier(scores, targets)

    assert "average_precision" in metrics
    assert metrics["average_precision"] == pytest.approx(1.0)


def test_average_precision_accepts_signed_targets():
    scores = np.array([-0.9, -0.5, 0.4, 0.8])
    targets = np.array([-1, -1, 1, 1])

    metrics = evaluate_binary_classifier(scores, targets)

    assert metrics["average_precision"] == pytest.approx(1.0)


def test_average_precision_uses_continuous_score_ranking():
    targets = np.array([1, 0, 1, 0])

    well_ranked_scores = np.array([0.9, 0.1, 0.8, 0.2])
    poorly_ranked_scores = np.array([0.1, 0.9, 0.2, 0.8])

    well_ranked_metrics = evaluate_binary_classifier(
        well_ranked_scores,
        targets,
    )
    poorly_ranked_metrics = evaluate_binary_classifier(
        poorly_ranked_scores,
        targets,
    )

    assert (
        well_ranked_metrics["average_precision"]
        > poorly_ranked_metrics["average_precision"]
    )