import numpy as np
from dataclasses import dataclass

@dataclass
class GradientMetrics:
    norm: float
    rms: float
    mean_absolute: float
    minimum: float
    maximum: float
    maximum_absolute: float
    variance: float

@dataclass
class WeightUpdateMetrics:
    norm: float
    rms: float
    mean_absolute: float
    maximum_absolute: float

@dataclass
class LossProgressMetrics:
    initial_loss: float
    final_loss: float
    best_loss: float
    best_epoch: int
    total_reduction: float
    relative_reduction: float
    mean_epoch_improvement: float
    median_epoch_improvement: float
    improving_epoch_fraction: float
    worsening_epoch_fraction: float

@dataclass
class ConvergenceMetrics:
    converged: bool
    convergence_epoch: int | None
    plateau_start_epoch: int | None
    loss_at_convergence: float | None
    epochs_without_improvement: int

def flatten_gradient(gradient) -> np.ndarray:
    """
    Flatten the gradient into a 1D numpy array.
    The gradient likely has the structure of (depth, number of qubits, rotations per qubit), since this is the structure of the weights in a quantum circuit. This function reshapes the gradient into a 1D array for easier analysis and metric calculation.
    """
    gradient_vector = np.asarray(
        gradient,
        dtype=float,
    ).reshape(-1)

    return gradient_vector

def calculate_epoch_improvements(loss_history) -> tuple[float, int, np.ndarray]:
    """
    Calculate the improvements in loss over epochs.

    Example use case:
        loss_history = [0.5, 0.4, 0.35, 0.3]  # Loss values over epochs
        epoch_improvements = calculate_epoch_improvements(loss_history)
    """
    loss_array = np.asarray(loss_history, dtype=float)
    improvements = np.diff(loss_array)

    best_epoch = int(np.argmin(loss_history))
    best_loss = float(loss_history[best_epoch])

    return best_loss, best_epoch, improvements

def calculate_gradient_metrics(gradient) -> GradientMetrics:
    """
    Calculate various metrics for the gradient.

    Example use case, where the gradient is computed using PennyLane's `qml.grad` function: 
        gradient = qml.grad(loss_function)(weights)
        gradient_vector = flatten_gradient(gradient)
        gradient_metrics = calculate_gradient_metrics(gradient)
    """
    gradient_vector = flatten_gradient(gradient)

    norm = np.linalg.norm(gradient_vector)
    rms = np.sqrt(np.mean(gradient_vector ** 2))
    mean_absolute = np.mean(np.abs(gradient_vector))
    minimum = np.min(gradient_vector)
    maximum = np.max(gradient_vector)
    maximum_absolute = np.max(np.abs(gradient_vector))
    variance = np.var(gradient_vector)

    return GradientMetrics(
        norm=float(norm),
        rms=float(rms),
        mean_absolute=float(mean_absolute),
        minimum=float(minimum),
        maximum=float(maximum),
        maximum_absolute=float(maximum_absolute),
        variance=float(variance)
    )

def calc_weight_update_metrics(previous_weights, current_weights) -> WeightUpdateMetrics:
    """
    Calculate various metrics for the weight updates.

    Example use case:
        previous_weights = np.array([...])  # Previous weights
        current_weights = np.array([...])   # Current weights after an update
        weight_update_metrics = calc_weight_update_metrics(previous_weights, current_weights)
    """
    weight_update_vector = flatten_gradient(current_weights - previous_weights)

    norm = np.linalg.norm(weight_update_vector)
    rms = np.sqrt(np.mean(weight_update_vector ** 2))
    mean_absolute = np.mean(np.abs(weight_update_vector))
    maximum_absolute = np.max(np.abs(weight_update_vector))

    return WeightUpdateMetrics(
        norm=float(norm),
        rms=float(rms),
        mean_absolute=float(mean_absolute),
        maximum_absolute=float(maximum_absolute),
    )

def calculate_loss_progress_metrics(loss_history) -> LossProgressMetrics:
    """
    Calculate various metrics for the loss progress over epochs.

    Example use case:
        loss_history = [0.5, 0.4, 0.35, 0.3]  # Loss values over epochs
        loss_progress_metrics = calculate_loss_progress_metrics(loss_history)
    """
    initial_loss = float(loss_history[0])
    final_loss = float(loss_history[-1])
    best_loss, best_epoch, improvements = calculate_epoch_improvements(loss_history)

    total_reduction = initial_loss - final_loss
    relative_reduction = total_reduction / initial_loss if initial_loss != 0 else 0.0
    mean_epoch_improvement = float(np.mean(improvements))
    median_epoch_improvement = float(np.median(improvements))
    improving_epoch_fraction = float(np.sum(improvements < 0) / len(improvements))
    worsening_epoch_fraction = float(np.sum(improvements > 0) / len(improvements))

    return LossProgressMetrics(
        initial_loss=initial_loss,
        final_loss=final_loss,
        best_loss=best_loss,
        best_epoch=best_epoch,
        total_reduction=total_reduction,
        relative_reduction=relative_reduction,
        mean_epoch_improvement=mean_epoch_improvement,
        median_epoch_improvement=median_epoch_improvement,
        improving_epoch_fraction=improving_epoch_fraction,
        worsening_epoch_fraction=worsening_epoch_fraction,
    )

def detect_convergence(loss_history, tolerance: float = 1e-4, patience: int = 10) -> ConvergenceMetrics:
    """
    Detect convergence in the loss history based on a specified tolerance and patience.

    Example use case:
        loss_history = [0.5, 0.4, 0.35, 0.3]  # Loss values over epochs
        convergence_metrics = detect_convergence(loss_history, tolerance=1e-4, patience=10)
    """
    loss_array = np.asarray(loss_history, dtype=float)
    epochs_without_improvement = 0
    plateau_start_epoch = None

    for epoch in range(1, len(loss_array)):
        if abs(loss_array[epoch] - loss_array[epoch - 1]) < tolerance:
            epochs_without_improvement += 1
            if plateau_start_epoch is None:
                plateau_start_epoch = epoch - 1
        else:
            epochs_without_improvement = 0
            plateau_start_epoch = None

        if epochs_without_improvement >= patience:
            return ConvergenceMetrics(
                converged=True,
                convergence_epoch=epoch,
                plateau_start_epoch=plateau_start_epoch,
                loss_at_convergence=float(loss_array[epoch]),
                epochs_without_improvement=epochs_without_improvement,
            )

    return ConvergenceMetrics(
        converged=False,
        convergence_epoch=None,
        plateau_start_epoch=None,
        loss_at_convergence=None,
        epochs_without_improvement=epochs_without_improvement,
    )
