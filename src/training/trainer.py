import pennylane as qml
import numpy as np
from dataclasses import dataclass

@dataclass
class TrainingResult:
    weights: np.ndarray
    history: dict[str, list[float]]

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

def train(model, weights, x_train, y_train, optimiser, epochs=100):

    if not isinstance(weights, np.ndarray):
        raise TypeError("Weights must be a numpy array.")

    if epochs <= 0:
        raise ValueError("The number of epochs must be a positive integer.")

    if not isinstance(epochs, int) or isinstance(epochs, bool):
        raise TypeError("epochs must be an integer.")

    if x_train.ndim != 2:
        raise ValueError("x_train must be a 2D array.")

    if y_train.ndim != 1:
        raise ValueError("y_train must be a 1D array.")

    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError("The number of samples in x_train and y_train must match.")

    history = {"loss": []}
    updated_weights = weights.copy()

    def cost(weights):
                predictions = predict_batch(model, weights, x_train)
                return mean_squared_error(y_train, predictions)

    loss = cost(updated_weights)
    history["loss"].append(loss)

    for epoch in range(epochs):
        updated_weights = optimiser.step(cost, updated_weights)
        loss = cost(updated_weights)
        history["loss"].append(loss)

    return TrainingResult(weights=updated_weights, history=history)