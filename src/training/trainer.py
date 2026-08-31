import pennylane as qml
from pennylane import numpy as pnp
import numpy as np
from dataclasses import dataclass
from time import perf_counter


def format_duration(seconds: float) -> str:
    """Format a duration as HH:MM:SS."""
    total_seconds = max(0, round(seconds))

    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

@dataclass
class TrainingResult:
    weights: np.ndarray
    history: dict[str, list[float]]
    runtime_seconds: float

def convert_binary_labels(labels):
    if labels.size == 0:
        raise ValueError("The labels array is empty.")

    for label in labels:
        if label not in [0, 1]:
                raise ValueError("The label must be either 0 or 1.")
    
    updated_label = 2 * labels - 1
    return updated_label


def predict_batch(model, weights, x):
    if not isinstance(x, np.ndarray):
        raise TypeError("The input x must be a numpy array.")

    if x.ndim != 2:
        raise ValueError("The input x must be a 2D array.")

    return qml.math.stack(
        [model(weights, sample) for sample in x]
    )

def mean_squared_error(predictions, targets):
    if qml.math.shape(predictions) != qml.math.shape(targets):
        raise ValueError(
            "Predictions and targets must have the same shape."
        )

    return qml.math.mean(
        (predictions - targets) ** 2
    )

def train(model, weights, x_train, y_train, optimiser, epochs, verbose=False, log_every=10,):

    if isinstance(epochs, bool) or not isinstance(epochs, int):
        raise TypeError("The number of epochs must be an integer.")

    if epochs <= 0:
        raise ValueError("The number of epochs must be a positive integer.")

    parameters = pnp.array(
        weights,
        requires_grad=True,
    )

    def objective(current_parameters):
        predictions = predict_batch(
            model,
            current_parameters,
            x_train,
        )

        return mean_squared_error(
            predictions,
            y_train,
        )

    total_start = perf_counter()

    initial_loss = float(
        objective(parameters)
    )

    history = {
        "loss": [initial_loss],
        "epoch_time_seconds": [],
    }

    accumulated_epoch_time = 0.0

    for epoch in range(1, epochs + 1):
        epoch_start = perf_counter()

        parameters = optimiser.step(
            objective,
            parameters,
        )

        current_loss = float(
            objective(parameters)
        )

        epoch_duration = (
            perf_counter() - epoch_start
        )

        accumulated_epoch_time += epoch_duration
        average_epoch_time = (
            accumulated_epoch_time / epoch
        )

        remaining_epochs = epochs - epoch
        estimated_remaining_time = (
            average_epoch_time * remaining_epochs
        )

        history["loss"].append(current_loss)
        history["epoch_time_seconds"].append(
            epoch_duration
        )

        if (
            verbose
            and (
                epoch % log_every == 0
                or epoch == epochs
            )
        ):
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"loss: {current_loss:.6f} | "
                f"epoch: {epoch_duration:.2f}s | "
                f"ETA: "
                f"{format_duration(estimated_remaining_time)}",
                flush=True,
            )

    total_runtime = (
        perf_counter() - total_start
    )

    if verbose:
        print(
            f"Training completed in "
            f"{format_duration(total_runtime)} "
            f"({total_runtime:.2f} seconds).",
            flush=True,
        )

    return TrainingResult(
        weights=parameters,
        history=history,
        runtime_seconds=total_runtime,
    )