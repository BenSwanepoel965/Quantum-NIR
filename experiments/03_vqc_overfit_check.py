"""Diagnostic experiment: deliberately overfit a tiny Two Moons subset.

This experiment verifies that the complete VQC training pipeline can
fit a very small balanced dataset to near-zero training loss.

It is an implementation diagnostic, not a generalisation experiment.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


# Allow imports from src/ when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.models.quantum.ansatze import initialise_parameters
from src.models.quantum.vqc import create_vqc
from src.training.optimisation import create_optimiser
from src.training.trainer import (
    convert_binary_labels,
    mean_squared_error,
    predict_batch,
    train,
)


# Diagnostic settings
SAMPLES_PER_CLASS = 2
DEPTH = 3
SEED = 42
INITIALISATION_VARIANCE = 0.01
LEARNING_RATE = 0.05
EPOCHS = 400
LOG_EVERY = 20
LOSS_THRESHOLD = 0.05


def load_two_moons_training_data(
) -> tuple[np.ndarray, np.ndarray]:
    """Load the processed Two Moons training split."""
    processed_directory = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "two_moons"
    )

    x_train_path = (
        processed_directory
        / "X_train.npy"
    )
    y_train_path = (
        processed_directory
        / "y_train.npy"
    )

    if not x_train_path.exists():
        raise FileNotFoundError(
            f"Training features were not found at "
            f"{x_train_path}. Run the data-validation "
            f"experiment first."
        )

    if not y_train_path.exists():
        raise FileNotFoundError(
            f"Training labels were not found at "
            f"{y_train_path}. Run the data-validation "
            f"experiment first."
        )

    x_train = np.load(x_train_path)
    y_train = np.load(y_train_path)

    if x_train.ndim != 2:
        raise ValueError(
            "x_train must be a two-dimensional matrix."
        )

    if y_train.ndim != 1:
        raise ValueError(
            "y_train must be a one-dimensional vector."
        )

    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            "x_train and y_train must contain the same "
            "number of observations."
        )

    if not np.all(np.isfinite(x_train)):
        raise ValueError(
            "x_train contains non-finite values."
        )

    if not np.all(np.isfinite(y_train)):
        raise ValueError(
            "y_train contains non-finite values."
        )

    if np.any(x_train < -np.pi) or np.any(x_train > np.pi):
        raise ValueError(
            "The processed features must lie inside "
            "[-pi, pi]."
        )

    return x_train, y_train


def select_balanced_subset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    samples_per_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select an equally sized deterministic subset from each class."""
    class_zero_indices = np.flatnonzero(
        y_train == 0
    )
    class_one_indices = np.flatnonzero(
        y_train == 1
    )

    if class_zero_indices.size < samples_per_class:
        raise ValueError(
            "There are not enough class-zero observations "
            "for the requested subset."
        )

    if class_one_indices.size < samples_per_class:
        raise ValueError(
            "There are not enough class-one observations "
            "for the requested subset."
        )

    selected_indices = np.concatenate(
        [
            class_zero_indices[:samples_per_class],
            class_one_indices[:samples_per_class],
        ]
    )

    return (
        x_train[selected_indices],
        y_train[selected_indices],
    )


def plot_loss_history(
    loss_history: list[float],
) -> None:
    """Display the tiny-dataset training-loss curve."""
    epochs = np.arange(len(loss_history))

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        loss_history,
        color="maroon",
        linewidth=2,
    )

    plt.axhline(
        LOSS_THRESHOLD,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"Loss threshold = {LOSS_THRESHOLD}",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Training MSE")
    plt.title("VQC Tiny-Dataset Overfit Check")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def evaluate_model(
    model,
    weights,
    x,
    y,
) -> tuple[float, float, float]:
    """Calculate basic loss, accuracy and classification error."""
    y_quantum = convert_binary_labels(y)

    predictions = predict_batch(
        model,
        weights,
        x,
    )

    predicted_labels = np.where(
        np.asarray(predictions) >= 0.0,
        1.0,
        -1.0,
    )

    loss = float(
        mean_squared_error(
            y_quantum,
            predictions,
        )
    )

    accuracy = float(
        np.mean(
            predicted_labels
            == np.asarray(y_quantum)
        )
    )

    classification_error = 1.0 - accuracy

    return loss, accuracy, classification_error


def main() -> None:
    """Run the deliberate tiny-dataset overfit diagnostic."""
    x_train, y_train = (
        load_two_moons_training_data()
    )

    processed_directory = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "two_moons"
    )

    x_test = np.load(
        processed_directory / "X_test.npy"
    )

    y_test = np.load(
        processed_directory / "y_test.npy"
    )

    x_tiny, y_tiny = select_balanced_subset(
        x_train=x_train,
        y_train=y_train,
        samples_per_class=SAMPLES_PER_CLASS,
    )

    y_tiny_quantum = convert_binary_labels(
        y_tiny
    )

    n_qubits = x_tiny.shape[1]

    initial_weights = initialise_parameters(
        depth=DEPTH,
        n_qubits=n_qubits,
        seed=SEED,
        variance=INITIALISATION_VARIANCE,
    )

    model = create_vqc(
        n_qubits=n_qubits,
        output_wire=0,
    )

    optimiser = create_optimiser(
        name="adam",
        learning_rate=LEARNING_RATE,
    )

    print()
    print("VQC tiny-dataset overfit diagnostic")
    print("-----------------------------------")
    print(f"Training observations: {x_tiny.shape[0]}")
    print(f"Samples per class:     {SAMPLES_PER_CLASS}")
    print(f"Number of qubits:      {n_qubits}")
    print(f"Circuit depth:         {DEPTH}")
    print(f"Trainable weights:     {initial_weights.size}")
    print(f"Initialisation seed:   {SEED}")
    print(f"Learning rate:         {LEARNING_RATE}")
    print(f"Epochs:                {EPOCHS}")
    print()

    result = train(
        model=model,
        weights=initial_weights,
        x_train=x_tiny,
        y_train=y_tiny_quantum,
        optimiser=optimiser,
        epochs=EPOCHS,
        verbose=True,
        log_every=LOG_EVERY,
    )

   # Evaluate the trained model.
    train_loss, train_accuracy, train_error = evaluate_model(
        model,
        result.weights,
        x_tiny,
        y_tiny,
    )

    test_loss, test_accuracy, test_error = evaluate_model(
        model,
        result.weights,
        x_test,
        y_test,
    )

    initial_loss = result.history["loss"][0]
    final_loss = result.history["loss"][-1]

    weights_changed = not np.allclose(
        np.asarray(initial_weights),
        np.asarray(result.weights),
    )

    accuracy_gap = train_accuracy - test_accuracy
    loss_gap = test_loss - train_loss

    MIN_ACCURACY_GAP = 0.10

    diagnostic_passed = (
        train_accuracy == 1.0
        and accuracy_gap >= MIN_ACCURACY_GAP
        and train_loss < initial_loss
        and test_loss > train_loss
        and weights_changed
    )

    print()
    print("Diagnostic results")
    print("------------------")
    print(f"Tiny-set labels:        {y_tiny}")
    print(f"Initial training loss:  {initial_loss:.6f}")
    print(f"Final training loss:    {train_loss:.6f}")
    print(f"Training accuracy:      {train_accuracy:.4f}")
    print(f"Training error:         {train_error:.4f}")
    print()
    print(f"Test loss:              {test_loss:.6f}")
    print(f"Test accuracy:          {test_accuracy:.4f}")
    print(f"Test error:             {test_error:.4f}")
    print()
    print(f"Accuracy gap:           {accuracy_gap:.4f}")
    print(f"Loss gap:               {loss_gap:.6f}")
    print(f"Weights changed:        {weights_changed}")
    print(f"Total runtime:          {result.runtime_seconds:.2f}s")
    print(
        "Overfit diagnostic:    "
        f"{'PASSED' if diagnostic_passed else 'NOT YET PASSED'}"
    )
    print()

    plot_loss_history(
        result.history["loss"]
    )


if __name__ == "__main__":
    main()