import pennylane as qml
from pennylane import numpy as pnp
import numpy as np
from dataclasses import dataclass, field
from time import perf_counter
import tensorflow as tf


from src.evaluation.trainability import (
    calculate_gradient_metrics,
    calc_weight_update_metrics,
)
from src.training.persistence import load_checkpoint, save_snapshot, save_history, save_checkpoint

# ******************************* dataclasses for training and evaluation *******************************

@dataclass
class TrainingSnapshot:
    epoch: int
    loss: float
    weights: np.ndarray | list[np.ndarray]
    gradients: np.ndarray | list[np.ndarray] | None = None

@dataclass
class TrainingResult:
    weights: np.ndarray | list[np.ndarray]
    history: dict[str, list[float]]
    runtime_seconds: float
    snapshots: dict[int, TrainingSnapshot]  = field(default_factory=dict)
    metadata: dict[str, object]  = field(default_factory=dict)

# ******************************* private helper functions *******************************

def _resolve_snapshot_epochs(epochs: int, snapshot_every: int | None, snapshot_epochs: set[int] | None) -> set[int]:
    """Return the epochs at which full states should be recorded."""

    selected_epochs = {0, 1, epochs}

    if snapshot_every is not None:
        if (
            isinstance(snapshot_every, bool)
            or not isinstance(snapshot_every, int)
        ):
            raise TypeError(
                "snapshot_every must be an integer or None."
            )

        if snapshot_every <= 0:
            raise ValueError(
                "snapshot_every must be positive."
            )

        selected_epochs.update(
            range(snapshot_every, epochs + 1, snapshot_every)
        )

    if snapshot_epochs is not None:
        for epoch in snapshot_epochs:
            if (
                isinstance(epoch, bool)
                or not isinstance(epoch, int)
            ):
                raise TypeError(
                    "Snapshot epochs must be integers."
                )

            if epoch < 0 or epoch > epochs:
                raise ValueError(
                    "Snapshot epochs must lie between "
                    "0 and the total number of epochs."
                )

        selected_epochs.update(snapshot_epochs)

    return selected_epochs

# ******************************* functions for training and evaluation *******************************
    
def format_duration(seconds: float) -> str:
    """Format a duration as HH:MM:SS."""
    total_seconds = max(0, round(seconds))

    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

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

def predict_classical_batch(model, x):
    if not isinstance(x, np.ndarray):
        raise TypeError("The input x must be a numpy array.")

    if x.ndim != 2:
        raise ValueError("The input x must be a 2D array.")

    predictions = model(x, training=False)

    return tf.reshape(predictions, (-1,))

def mean_squared_error(predictions, targets):
    if qml.math.shape(predictions) != qml.math.shape(targets):
        raise ValueError(
            "Predictions and targets must have the same shape."
        )

    return qml.math.mean(
        (predictions - targets) ** 2
    )

def train(model, weights, x_train, y_train, optimiser, epochs, verbose=False, log_every=10, snapshot_every=10, snapshot_epochs=None, capture_final_gradient=True, run_directory=None, checkpoint_every=1, resume_from=None):

    if isinstance(epochs, bool) or not isinstance(epochs, int):
        raise TypeError("The number of epochs must be an integer.")

    if resume_from is not None:
        checkpoint = load_checkpoint(resume_from)

        parameters = pnp.array(
            checkpoint["parameters"],
            requires_grad=True,
        )

        optimiser = checkpoint["optimiser"]
        history = checkpoint["history"]

        start_epoch = (
            checkpoint["completed_epoch"] + 1
        )

    else:
        parameters = pnp.array(
            weights,
            requires_grad=True,
        )
        start_epoch = 1

    if epochs <= 0:
        raise ValueError("The number of epochs must be a positive integer.")

    selected_snapshot_epochs = _resolve_snapshot_epochs(
        epochs=epochs,
        snapshot_every=snapshot_every,
        snapshot_epochs=snapshot_epochs,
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
        "gradient_norm": [],
        "gradient_rms": [],
        "gradient_mean_absolute": [],
        "gradient_minimum": [],
        "gradient_maximum": [],
        "gradient_maximum_absolute": [],
        "gradient_variance": [],
        "update_norm": [],
        "update_rms": [],
        "update_mean_absolute": [],
        "update_maximum_absolute": [],
        "relative_update_norm": [],
    }

    snapshots: dict[int, TrainingSnapshot] = {}

    accumulated_epoch_time = 0.0

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = perf_counter()

        state_epoch = epoch - 1
        gradient = qml.grad(objective)(parameters)
        gradient_metrics = calculate_gradient_metrics(gradient)

        history["gradient_norm"].append(gradient_metrics.norm)
        history["gradient_rms"].append(gradient_metrics.rms)
        history["gradient_mean_absolute"].append(gradient_metrics.mean_absolute)
        history["gradient_minimum"].append(gradient_metrics.minimum)
        history["gradient_maximum"].append(gradient_metrics.maximum)
        history["gradient_maximum_absolute"].append(gradient_metrics.maximum_absolute)
        history["gradient_variance"].append(gradient_metrics.variance)

        if state_epoch in selected_snapshot_epochs:
            snapshots[state_epoch] = TrainingSnapshot(
                epoch=state_epoch,
                loss=float(history["loss"][-1]),
                weights=np.array(
                    parameters,
                    dtype=float,
                    copy=True,
                ),
                gradients=np.array(
                    gradient,
                    dtype=float,
                    copy=True,
                ),
            )

            if run_directory is not None:
                save_snapshot(
                    run_directory=run_directory,
                    snapshot=snapshots[state_epoch],
                )

        previous_parameters = pnp.array(parameters, requires_grad=True)
        parameters = optimiser.step(
            objective,
            parameters,
            grad_fn=lambda current_parameters: gradient,
        )
        weight_update_metrics = calc_weight_update_metrics(previous_parameters, parameters)

        history["update_norm"].append(weight_update_metrics.norm)
        history["update_rms"].append(weight_update_metrics.rms)
        history["update_mean_absolute"].append(weight_update_metrics.mean_absolute)
        history["update_maximum_absolute"].append(weight_update_metrics.maximum_absolute)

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

        if run_directory is not None and epoch % checkpoint_every == 0:
            save_history(
                run_directory=run_directory,
                history=history,
            )

            save_checkpoint(
                run_directory=run_directory,
                parameters=parameters,
                optimiser=optimiser,
                completed_epoch=epoch,
                history=history,
            )

    final_gradient = None

    if capture_final_gradient:
        final_gradient = qml.grad(objective)(parameters)

    snapshots[epochs] = TrainingSnapshot(
        epoch=epochs,
        loss=float(history["loss"][-1]),
        weights=np.array(
            parameters,
            dtype=float,
            copy=True,
        ),
        gradients=(
            np.array(
                final_gradient,
                dtype=float,
                copy=True,
            )
            if final_gradient is not None
            else None
        ),
    )

    if run_directory is not None:
        save_snapshot(
            run_directory,
            snapshots[epochs],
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
        snapshots=snapshots,
        metadata={
            "epochs_requested": epochs,
            "epochs_completed": len(history["loss"]) - 1,
            "snapshot_epochs": sorted(selected_snapshot_epochs),
            "final_gradient_captured": capture_final_gradient,
            "completed": True,
        },
    )

def train_classical(model, x_train, y_train, optimiser, epochs, verbose=False):
    """Train a Keras classical model using full-batch optimisation."""

    if isinstance(epochs, bool) or not isinstance(epochs, int):
        raise TypeError("The number of epochs must be an integer.")

    if epochs <= 0:
        raise ValueError(
            "The number of epochs must be a positive integer."
        )

    if not isinstance(x_train, np.ndarray):
        raise TypeError("x_train must be a NumPy array.")

    if not isinstance(y_train, np.ndarray):
        raise TypeError("y_train must be a NumPy array.")

    if x_train.ndim != 2:
        raise ValueError("x_train must be a 2D array.")

    if y_train.ndim != 1:
        raise ValueError("y_train must be a 1D array.")

    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            "x_train and y_train must contain the same "
            "number of observations."
        )

    # Keras returns predictions with shape (N, 1), so the
    # targets must have the same shape to prevent broadcasting.
    y_train_keras = y_train.reshape(-1, 1)

    # Attach the experiment-specific optimiser and loss.
    model.compile(
        optimizer=optimiser,
        loss=tf.keras.losses.MeanSquaredError(),
    )

    total_start = perf_counter()

    # Record loss before any optimisation.
    initial_loss = float(
        model.evaluate(
            x_train,
            y_train_keras,
            batch_size=x_train.shape[0],
            verbose=0,
        )
    )

    # Perform full-batch training.
    keras_history = model.fit(
        x=x_train,
        y=y_train_keras,
        epochs=epochs,
        batch_size=x_train.shape[0],
        shuffle=False,
        verbose=1 if verbose else 0,
    )

    total_runtime = perf_counter() - total_start

    history = {
        "loss": [
            initial_loss,
            *[
                float(loss)
                for loss in keras_history.history["loss"]
            ],
        ],
        "epoch_time_seconds": [],
    }

    final_weights = [
        np.array(weight, copy=True)
        for weight in model.get_weights()
    ]

    return TrainingResult(
        weights=final_weights,
        history=history,
        runtime_seconds=total_runtime,
    )