import numpy as np
from dataclasses import dataclass

@dataclass
class MetricSummary:
    mean: float
    median :float
    std_dev: float
    min: float
    max: float
    CI_upper: float
    CI_lower: float

@dataclass
class GeneralisationMetrics:
    training_accuracy: float
    training_loss: float
    test_accuracy: float
    test_loss: float
    accuracy_gap: float
    loss_gap: float
    mean_margin: float
    median_margin: float
    lower_quartile: float
    upper_quartile: float
    negative_fraction: float
    boundary_fraction: float

def calc_gap(training, test):
    return training - test

def calc_margins(targets, predictions) -> np.ndarray:
    return np.multiply(targets, predictions)

def summarise_margins(margins, boundary_tolerance=0.1):
    mean_margin = np.mean(margins)
    median_margin = np.median(margins)
    lower_quartile = np.percentile(margins, 25)
    upper_quartile = np.percentile(margins, 75)
    negative_margin_fraction = np.mean(margins < 0)
    boundary_fraction = np.mean(np.abs(margins) < boundary_tolerance)
    return {
        "mean": mean_margin,
        "median": median_margin,
        "lower_quartile": lower_quartile,
        "upper_quartile": upper_quartile,
        "negative_fraction": negative_margin_fraction,
        "boundary_fraction": boundary_fraction
    }

def summarise_metrics(run_metric: list[dict]) -> dict[str, MetricSummary]:
    summary = {}
    for metric in run_metric[0].keys():
        values = np.array([run[metric] for run in run_metric])
        mean = np.mean(values)
        median = np.median(values)
        std_dev = np.std(values)
        min_val = np.min(values)
        max_val = np.max(values)
        CI_upper = mean + 1.96 * (std_dev / np.sqrt(len(values)))
        CI_lower = mean - 1.96 * (std_dev / np.sqrt(len(values)))
        summary[metric] = MetricSummary(
            mean=mean,
            median=median,
            std_dev=std_dev,
            min=min_val,
            max=max_val,
            CI_upper=CI_upper,
            CI_lower=CI_lower
        )
    return summary

def calc_pred_stability(prediction_matrix: np.ndarray) -> dict[str, float]:
    """
    Calculate the stability of predictions across multiple runs.

    Args:
        prediction_matrix (np.ndarray): A 2D array where each row corresponds to a run and each column corresponds to a sample.
        The shape is (number of seeds, number of test observations)

    for each test observation, calculate the standard deviation across seeds. this produces one stability value per obsevation. then calculate mean prediction std dev, median prediction std dev, maximum prediction std dev, fraction of observations with unstable class assignments.

    useful class-disagreement measure is Di = Indicator(not all seeds agree on the class assignment for observation i). Then the fraction of observations with Di=1 is a useful measure of class disagreement.

    Returns:
        dict: A dictionary containing the mean stability and standard deviation of stability.
    """
    # Calculate the standard deviation of predictions across seeds for each observation
    prediction_classes = prediction_matrix >= 0
    score_stability_per_observation = np.std(prediction_matrix, axis=0, ddof=1)
    class_stability_per_observation = np.std(prediction_classes, axis=0, ddof=1)

    # Calculate score summary statistics
    mean_score_stability = np.mean(score_stability_per_observation)
    median_score_stability = np.median(score_stability_per_observation)
    max_score_stability = np.max(score_stability_per_observation)

    # Calculate class summary statistics
    class_stability = np.std(prediction_classes, axis=0)
    mean_class_stability = np.mean(class_stability)
    median_class_stability = np.median(class_stability)
    max_class_stability = np.max(class_stability)

    # Calculate the fraction of observations with unstable class assignments
    unstable_fraction = np.mean(class_stability_per_observation > 0)

    return {
        "mean_score_stability": mean_score_stability,
        "median_score_stability": median_score_stability,
        "max_score_stability": max_score_stability,
        "mean_class_stability": mean_class_stability,
        "median_class_stability": median_class_stability,
        "max_class_stability": max_class_stability,
        "unstable_fraction": unstable_fraction
    }

def calc_paired_differences(reference_values: dict[int, float], comparison_values: dict[int, float], objective: str = "higher") -> dict:
    """
    Calculate the paired differences between two sets of values.

    Args:
        reference_values (dict[int, float]): A dictionary containing reference values with integer keys.
        comparison_values (dict[int, float]): A dictionary containing comparison values with integer keys.

    Returns:
        dict[int, float]: A dictionary containing the paired differences for each key.
    """

    if set(reference_values) != set(comparison_values):
        raise ValueError("Reference and comparison seeds must match.")

    seeds = sorted(reference_values)

    differences = np.array([
        comparison_values[seed] - reference_values[seed]
        for seed in seeds
    ])

    difference_summary = MetricSummary(
        mean = np.mean(differences),
        median = np.median(differences),
        std_dev = np.std(differences, ddof=1),
        min = np.min(differences),
        max = np.max(differences),
        CI_lower = np.mean(differences) - 1.96 * (np.std(differences, ddof=1) / np.sqrt(len(differences))),
        CI_upper = np.mean(differences) + 1.96 * (np.std(differences, ddof=1) / np.sqrt(len(differences))),
    )

    if objective == "higher":
        improved = differences > 0
        worsened = differences < 0
    elif objective == "lower":
        improved = differences < 0
        worsened = differences > 0

    improvement_fraction = np.mean(improved)
    worsening_fraction = np.mean(worsened)
    tie_fraction = np.mean(np.isclose(differences, 0))

    return {
        "differences": differences,
        "summary": difference_summary,
        "improvement_fraction": float(improvement_fraction),
        "worsening_fraction": float(worsening_fraction),
        "tie_fraction": float(tie_fraction),
    }