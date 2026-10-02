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
from src.evaluation.classification import evaluate_binary_classifier

# ******************************* dataclasses for training and evaluation *******************************

@dataclass
class TrainingSnapshot:
    epoch: int
    loss: float
    weights: np.ndarray | list[np.ndarray]
    gradients: np.ndarray | list[np.ndarray] | None = None
    train_scores: np.ndarray | None = None
    validation_scores: np.ndarray | None = None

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
        print(f"Predictions shape: {qml.math.shape(predictions)}")
        print(f"Targets shape: {qml.math.shape(targets)}")
        raise ValueError(
            "Predictions and targets must have the same shape."
        )

    return qml.math.mean(
        (predictions - targets) ** 2
    )

def train(
    model,
    weights,
    x_train,
    y_train,
    optimiser,
    epochs,
    verbose=False,
    log_every=10,
    evaluation_every=5,
    capture_final_gradient=False,
    run_directory=None,
    checkpoint_every=10,
    resume_from=None,
    x_val=None,
    y_val=None,
):
    for name, value in (
        ("epochs", epochs),
        ("evaluation_every", evaluation_every),
        ("checkpoint_every", checkpoint_every),
        ("log_every", log_every),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    if (x_val is None) != (y_val is None):
        raise ValueError("Provide both x_val and y_val, or neither.")

    total_start = perf_counter()
    snapshots = {}

    def objective(current_parameters):
        scores = predict_batch(model, current_parameters, x_train)
        return mean_squared_error(scores, y_train)

    def append_metrics(prefix, scores, targets):
        metrics = evaluate_binary_classifier(
            scores=np.asarray(scores, dtype=float),
            targets=targets,
            threshold=0.0,
        )

        for name, value in metrics.items():
            history.setdefault(f"{prefix}_{name}", []).append(float(value))

        return metrics

    def record_monitoring(epoch, train_scores, train_loss):
        validation_scores = None

        if x_val is not None:
            validation_scores = np.asarray(
                predict_batch(model, parameters, x_val),
                dtype=float,
            )

            append_metrics("validation", validation_scores, y_val)
            history["validation_epoch"].append(epoch)

        snapshot = TrainingSnapshot(
            epoch=epoch,
            loss=float(train_loss),
            weights=np.array(parameters, dtype=float, copy=True),
            train_scores=np.array(train_scores, dtype=float, copy=True),
            validation_scores=(
                None
                if validation_scores is None
                else validation_scores.copy()
            ),
        )

        snapshots[epoch] = snapshot

        if run_directory is not None:
            save_snapshot(run_directory, snapshot)

    if resume_from is not None:
        checkpoint = load_checkpoint(resume_from)
        parameters = pnp.array(
            checkpoint["parameters"],
            requires_grad=True,
        )
        optimiser = checkpoint["optimiser"]
        history = checkpoint["history"]
        completed_epoch = int(checkpoint["completed_epoch"])

        # This implementation uses a new history format.
        required = {
            "train_epoch",
            "validation_epoch",
            "train_loss",
            "gradient_seconds",
            "training_evaluation_seconds",
            "monitoring_seconds",
            "epoch_time_seconds",
        }
        if not required.issubset(history):
            raise ValueError(
                "This checkpoint uses the old history format. "
                "Use a new run directory for the new experiment."
            )

        if completed_epoch >= epochs:
            raise ValueError(
                "The checkpoint has already reached the requested epoch budget."
            )

        start_epoch = completed_epoch + 1

    else:
        parameters = pnp.array(weights, requires_grad=True)
        start_epoch = 1

        history = {
            "train_epoch": [],
            "validation_epoch": [],
            "train_loss": [],
            "gradient_seconds": [],
            "training_evaluation_seconds": [],
            "monitoring_seconds": [],
            "epoch_time_seconds": [],
        }

        # Epoch 0 means the initial, untrained model.
        train_scores = np.asarray(
            predict_batch(model, parameters, x_train),
            dtype=float,
        )
        metrics = append_metrics("train", train_scores, y_train)

        history["train_epoch"].append(0)
        history["train_loss"].append(metrics["mse"])

        record_monitoring(0, train_scores, metrics["mse"])

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = perf_counter()

        # Gradient at the state before this update.
        gradient_start = perf_counter()
        gradient = qml.grad(objective)(parameters)
        gradient_seconds = perf_counter() - gradient_start

        gradient_metrics = calculate_gradient_metrics(gradient)
        history.setdefault("gradient_norm", []).append(
            float(gradient_metrics.norm)
        )
        history.setdefault("gradient_rms", []).append(
            float(gradient_metrics.rms)
        )

        previous_parameters = np.array(parameters, dtype=float, copy=True)

        # Reuse the gradient already calculated above.
        parameters = optimiser.step(
            objective,
            parameters,
            grad_fn=lambda current_parameters: gradient,
        )

        update_metrics = calc_weight_update_metrics(
            previous_parameters,
            parameters,
        )
        history.setdefault("update_norm", []).append(
            float(update_metrics.norm)
        )
        history.setdefault("update_rms", []).append(
            float(update_metrics.rms)
        )

        # One post-update training prediction pass.
        training_evaluation_start = perf_counter()
        train_scores = np.asarray(
            predict_batch(model, parameters, x_train),
            dtype=float,
        )
        train_metrics = append_metrics("train", train_scores, y_train)
        current_loss = train_metrics["mse"]

        history["train_epoch"].append(epoch)
        history["train_loss"].append(current_loss)

        training_evaluation_seconds = (
            perf_counter() - training_evaluation_start
        )

        # Validation and score snapshots only at selected epochs.
        monitoring_start = perf_counter()

        if epoch % evaluation_every == 0 or epoch == epochs:
            record_monitoring(epoch, train_scores, current_loss)

        monitoring_seconds = perf_counter() - monitoring_start

        history["gradient_seconds"].append(gradient_seconds)
        history["training_evaluation_seconds"].append(
            training_evaluation_seconds
        )
        history["monitoring_seconds"].append(monitoring_seconds)

        # Excludes checkpoint/history writing; total runtime includes it.
        history["epoch_time_seconds"].append(
            perf_counter() - epoch_start
        )

        if run_directory is not None:
            if epoch % checkpoint_every == 0 or epoch == epochs:
                save_history(run_directory, history)
                save_checkpoint(
                    run_directory=run_directory,
                    parameters=parameters,
                    optimiser=optimiser,
                    completed_epoch=epoch,
                    history=history,
                )

        if verbose and (epoch % log_every == 0 or epoch == epochs):
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"train loss: {current_loss:.6f} | "
                f"elapsed: {format_duration(perf_counter() - total_start)}",
                flush=True,
            )

    # Optional additional diagnostic; normally leave disabled.
    if capture_final_gradient:
        snapshots[epochs].gradients = np.asarray(
            qml.grad(objective)(parameters),
            dtype=float,
        )
        if run_directory is not None:
            save_snapshot(run_directory, snapshots[epochs])

    total_runtime = perf_counter() - total_start

    return TrainingResult(
        weights=parameters,
        history=history,
        runtime_seconds=total_runtime,
        snapshots=snapshots,
        metadata={
            "epochs_requested": epochs,
            "epochs_completed": epoch,
            "evaluation_every": evaluation_every,
            "final_gradient_captured": capture_final_gradient,
            "completed": True,
        },
    )


#******************************* deprecated training function *******************************

def train_old(model, weights, x_train, y_train, optimiser, epochs, verbose=False, log_every=10, snapshot_every=10, snapshot_epochs=None, capture_final_gradient=True, run_directory=None, checkpoint_every=1, resume_from=None, x_test=None, y_test=None, track_metrics=False):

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

    def objective(current_parameters, test=False):
        if test:
            predictions = predict_batch(
                model,
                current_parameters,
                x_test,
            )

            return mean_squared_error(predictions, y_test)
        else:
            predictions = predict_batch(
                model,
                current_parameters,
                x_train,
            )
            return mean_squared_error(predictions, y_train)



    total_start = perf_counter()

    initial_loss = float(
        objective(parameters)
    )

    history = {
        "train_loss": [initial_loss],
        "test_loss": [],
        "train_accuracy": [],
        "test_accuracy": [],
        "train_precision": [],
        "test_precision": [],
        "train_recall": [],
        "test_recall": [],
        "train_specificity": [],
        "test_specificity": [],
        "train_sensitivity": [],
        "test_sensitivity": [],
        "train_f1": [],
        "test_f1": [],
        "train_roc_auc": [],
        "test_roc_auc": [],
        "train_mcc": [],
        "test_mcc": [],
        "train_balanced_accuracy": [],
        "test_balanced_accuracy": [],
        "train_mse": [],
        "test_mse": [],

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
                loss=float(history["train_loss"][-1]),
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

        if track_metrics:
            train_scores = predict_batch(model, parameters, x_train)
            train_metrics = evaluate_binary_classifier(scores=train_scores, targets=y_train, threshold=0.0)

            history["train_accuracy"].append(train_metrics["accuracy"])
            history["train_specificity"].append(train_metrics["specificity"])
            history["train_sensitivity"].append(train_metrics["sensitivity"])
            history["train_precision"].append(train_metrics["precision"])
            history["train_recall"].append(train_metrics["recall"])
            history["train_f1"].append(train_metrics["f1_score"])
            history["train_roc_auc"].append(train_metrics["roc_auc"])
            history["train_mcc"].append(train_metrics["matthews_correlation_coefficient"])
            history["train_balanced_accuracy"].append(train_metrics["balanced_accuracy"])
            history["train_mse"].append(train_metrics["mse"])


            if x_test is not None and y_test is not None:
                test_scores = predict_batch(model, parameters, x_test)
                test_predictions = (np.asarray(test_scores) >= 0).astype(int)
                test_targets = (np.asarray(y_test) > 0).astype(int)

                test_metrics = evaluate_binary_classifier(scores=test_scores, targets=y_test, threshold=0.0)
            else:
                print("Warning: Test data not provided. Skipping test metrics evaluation.")

            history["test_accuracy"].append(test_metrics["accuracy"])
            history["test_specificity"].append(test_metrics["specificity"])
            history["test_sensitivity"].append(test_metrics["sensitivity"])
            history["test_precision"].append(test_metrics["precision"])
            history["test_recall"].append(test_metrics["recall"])
            history["test_f1"].append(test_metrics["f1_score"])
            history["test_balanced_accuracy"].append(test_metrics["balanced_accuracy"])
            history["test_roc_auc"].append(test_metrics["roc_auc"])
            history["test_mcc"].append(test_metrics["matthews_correlation_coefficient"])
            history["test_mse"].append(test_metrics["mse"])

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

        current_test_loss = float(
            objective(parameters, test=True)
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

        history["train_loss"].append(current_loss)
        history["test_loss"].append(current_test_loss)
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
        loss=float(history["train_loss"][-1]),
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
            "epochs_completed": len(history["train_loss"]) - 1,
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