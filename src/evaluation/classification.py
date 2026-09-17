from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score


def prepare_scores(scores: ArrayLike) -> NDArray[np.float64]:
    """Validate and flatten model prediction scores.

    Accepts scores with shape (n_samples,) or (n_samples, 1).

    Parameters
    ----------
    scores:
        Continuous model outputs.

    Returns
    -------
    np.ndarray
        One-dimensional array of finite floating-point scores.
    """
    prepared = np.asarray(scores, dtype=np.float64)

    if prepared.ndim == 2 and prepared.shape[1] == 1:
        prepared = prepared.reshape(-1)
    elif prepared.ndim != 1:
        raise ValueError(
            "scores must have shape (n_samples,) or (n_samples, 1), "
            f"received {prepared.shape}."
        )

    if prepared.size == 0:
        raise ValueError("scores cannot be empty.")

    if not np.all(np.isfinite(prepared)):
        raise ValueError("scores must contain only finite values.")

    return prepared


def prepare_targets(targets: ArrayLike) -> NDArray[np.int64]:
    """Validate binary targets and convert them to the {0, 1} convention.

    Both {0, 1} and {-1, 1} target encodings are accepted.
    """
    prepared = np.asarray(targets)

    if prepared.ndim == 2 and prepared.shape[1] == 1:
        prepared = prepared.reshape(-1)
    elif prepared.ndim != 1:
        raise ValueError(
            "targets must have shape (n_samples,) or (n_samples, 1), "
            f"received {prepared.shape}."
        )

    if prepared.size == 0:
        raise ValueError("targets cannot be empty.")

    if not np.all(np.isfinite(prepared)):
        raise ValueError("targets must contain only finite values.")

    unique_values = set(np.unique(prepared).tolist())

    if unique_values.issubset({0, 1}):
        return prepared.astype(np.int64)

    if unique_values.issubset({-1, 1}):
        return np.where(prepared < 0, 0, 1).astype(np.int64)

    raise ValueError(
        "targets must use either the {0, 1} or {-1, 1} encoding; "
        f"received values {sorted(unique_values)}."
    )


def scores_to_labels(
    scores: ArrayLike,
    threshold: float = 0.0,
) -> NDArray[np.int64]:
    """Convert continuous scores into binary class labels."""
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite.")

    prepared_scores = prepare_scores(scores)
    return (prepared_scores >= threshold).astype(np.int64)


def classification_accuracy(
    scores: ArrayLike,
    targets: ArrayLike,
    threshold: float = 0.0,
) -> float:
    """Calculate binary classification accuracy."""
    prepared_targets = prepare_targets(targets)
    predicted_labels = scores_to_labels(scores, threshold)

    _validate_matching_lengths(predicted_labels, prepared_targets)

    return float(np.mean(predicted_labels == prepared_targets))


def classification_mse(
    scores: ArrayLike,
    targets: ArrayLike,
) -> float:
    """Calculate MSE between scores and targets encoded as {-1, 1}.

    This preserves the continuous information in the model outputs and matches
    the regression-style objective used during training.
    """
    prepared_scores = prepare_scores(scores)
    binary_targets = prepare_targets(targets)
    signed_targets = np.where(binary_targets == 1, 1.0, -1.0)

    _validate_matching_lengths(prepared_scores, signed_targets)

    return float(np.mean((prepared_scores - signed_targets) ** 2))


def confusion_counts(
    scores: ArrayLike,
    targets: ArrayLike,
    threshold: float = 0.0,
) -> dict[str, int]:
    """Return true-positive, true-negative, false-positive and false-negative counts."""
    prepared_targets = prepare_targets(targets)
    predicted_labels = scores_to_labels(scores, threshold)

    _validate_matching_lengths(predicted_labels, prepared_targets)

    true_positive = np.sum(
        (predicted_labels == 1) & (prepared_targets == 1)
    )
    true_negative = np.sum(
        (predicted_labels == 0) & (prepared_targets == 0)
    )
    false_positive = np.sum(
        (predicted_labels == 1) & (prepared_targets == 0)
    )
    false_negative = np.sum(
        (predicted_labels == 0) & (prepared_targets == 1)
    )

    return {
        "true_positive": int(true_positive),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
    }


def roc_auc_score(
    scores: ArrayLike,
    targets: ArrayLike,
) -> float:
    """Calculate binary ROC-AUC using pairwise score comparisons.

    Tied positive-negative pairs contribute 0.5. A ValueError is raised if the
    targets contain only one class because ROC-AUC is then undefined.
    """
    prepared_scores = prepare_scores(scores)
    prepared_targets = prepare_targets(targets)

    _validate_matching_lengths(prepared_scores, prepared_targets)

    positive_scores = prepared_scores[prepared_targets == 1]
    negative_scores = prepared_scores[prepared_targets == 0]

    if positive_scores.size == 0 or negative_scores.size == 0:
        raise ValueError(
            "ROC-AUC requires at least one positive and one negative target."
        )

    comparisons = positive_scores[:, None] - negative_scores[None, :]

    wins = np.sum(comparisons > 0)
    ties = np.sum(comparisons == 0)
    total_pairs = positive_scores.size * negative_scores.size

    return float((wins + 0.5 * ties) / total_pairs)


def evaluate_binary_classifier(
    scores: ArrayLike,
    targets: ArrayLike,
    threshold: float = 0.0,
) -> dict[str, float | int]:
    """Evaluate binary predictions using the main classification metrics.

    The positive class is class 1.

    Returned metrics
    ----------------
    accuracy:
        Proportion of all predictions that are correct.
    precision:
        Proportion of predicted positives that are correct.
    recall:
        Proportion of actual positives identified correctly. Also sensitivity.
    specificity:
        Proportion of actual negatives identified correctly.
    f1_score:
        Harmonic mean of precision and recall.
    balanced_accuracy:
        Mean of recall and specificity.
    roc_auc:
        Threshold-independent ranking performance.
    matthews_correlation_coefficient:
        Balanced correlation between predicted and actual classes.
    mse:
        MSE between continuous scores and {-1, 1} targets.
    """
    prepared_scores = prepare_scores(scores)
    prepared_targets = prepare_targets(targets)

    _validate_matching_lengths(prepared_scores, prepared_targets)

    counts = confusion_counts(
        prepared_scores,
        prepared_targets,
        threshold,
    )

    tp = counts["true_positive"]
    tn = counts["true_negative"]
    fp = counts["false_positive"]
    fn = counts["false_negative"]

    total = tp + tn + fp + fn

    accuracy = _safe_divide(tp + tn, total)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)
    f1_score = _safe_divide(2 * precision * recall, precision + recall)
    balanced_accuracy = (recall + specificity) / 2.0

    mcc_denominator = np.sqrt(
        float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    )
    mcc = _safe_divide((tp * tn) - (fp * fn), mcc_denominator)

    # ROC-AUC is undefined when only one class is present.
    if np.unique(prepared_targets).size == 2:
        auc = roc_auc_score(prepared_scores, prepared_targets)
    else:
        auc = float("nan")

    average_precision = float(average_precision_score(prepared_targets, prepared_scores))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "f1_score": f1_score,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": auc,
        "matthews_correlation_coefficient": mcc,
        "mse": classification_mse(prepared_scores, prepared_targets),
        "average_precision": average_precision,
        **counts,
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return zero when a classification metric has a zero denominator."""
    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def _validate_matching_lengths(
    first: NDArray[np.generic],
    second: NDArray[np.generic],
) -> None:
    """Check that predictions and targets contain the same number of samples."""
    if first.shape[0] != second.shape[0]:
        raise ValueError(
            "Scores and targets must contain the same number of samples; "
            f"received {first.shape[0]} and {second.shape[0]}."
        )