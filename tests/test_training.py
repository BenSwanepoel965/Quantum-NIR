"""Tests for training and optimisation utilities."""

import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp

from src.models.quantum.ansatze import initialise_parameters
from src.models.quantum.vqc import create_vqc

from src.training.optimisation import create_optimiser

from src.training.trainer import (
    TrainingResult,
    convert_binary_labels,
    mean_squared_error,
    predict_batch,
    train,
)


def test_default_optimizer_is_adam():
    """Adam should be constructed when no arguments are supplied."""
    optimizer = create_optimiser()

    assert isinstance(
        optimizer,
        qml.AdamOptimizer,
    )


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("adam", qml.AdamOptimizer),
        ("gradient_descent", qml.GradientDescentOptimizer),
        ("sgd", qml.GradientDescentOptimizer),
        ("momentum", qml.MomentumOptimizer),
        ("rmsprop", qml.RMSPropOptimizer),
    ],
)
def test_create_optimizer_returns_requested_type(
    name,
    expected_type,
):
    """Every supported name should construct the correct optimiser."""
    optimizer = create_optimiser(
        name=name,
        learning_rate=0.01,
    )

    assert isinstance(
        optimizer,
        expected_type,
    )


@pytest.mark.parametrize(
    "name",
    [
        "ADAM",
        "Adam",
        "  adam  ",
        "RMSPROP",
        "  Momentum ",
        "SGD",
    ],
)
def test_optimizer_name_is_normalized(name):
    """Optimiser names should be case-insensitive and trimmed."""
    optimizer = create_optimiser(
        name=name,
        learning_rate=0.01,
    )

    assert optimizer is not None


def test_optimizer_uses_requested_learning_rate():
    """The optimiser should receive the configured step size."""
    optimizer = create_optimiser(
        name="adam",
        learning_rate=0.025,
    )

    assert optimizer.stepsize == pytest.approx(0.025)


@pytest.mark.parametrize(
    "name",
    [
        "adam",
        "gradient_descent",
        "sgd",
        "momentum",
        "rmsprop",
    ],
)
def test_optimizer_can_update_parameter(name):
    """Every supported optimiser should perform a valid update."""
    optimizer = create_optimiser(
        name=name,
        learning_rate=0.05,
    )

    parameter = pnp.array(
        2.0,
        requires_grad=True,
    )

    def objective(value):
        return (value - 1.0) ** 2

    initial_loss = float(objective(parameter))

    updated_parameter = optimizer.step(
        objective,
        parameter,
    )

    updated_loss = float(
        objective(updated_parameter)
    )

    assert np.isfinite(
        float(updated_parameter)
    )
    assert updated_loss < initial_loss


def test_unsupported_optimizer_is_rejected():
    """Unknown optimiser names should raise a clear error."""
    with pytest.raises(ValueError):
        create_optimiser(
            name="cobyla",
            learning_rate=0.01,
        )


@pytest.mark.parametrize(
    "invalid_name",
    [
        None,
        42,
        True,
        ["adam"],
    ],
)
def test_non_string_optimizer_name_is_rejected(
    invalid_name,
):
    """The optimiser name must be a string."""
    with pytest.raises(TypeError):
        create_optimiser(
            name=invalid_name,
            learning_rate=0.01,
        )


@pytest.mark.parametrize(
    "invalid_learning_rate",
    [
        0.0,
        -0.01,
        np.inf,
        -np.inf,
        np.nan,
    ],
)
def test_invalid_learning_rate_value_is_rejected(
    invalid_learning_rate,
):
    """Learning rates must be positive and finite."""
    with pytest.raises(ValueError):
        create_optimiser(
            name="adam",
            learning_rate=invalid_learning_rate,
        )


@pytest.mark.parametrize(
    "invalid_learning_rate",
    [
        None,
        "0.01",
        True,
        [0.01],
    ],
)
def test_invalid_learning_rate_type_is_rejected(
    invalid_learning_rate,
):
    """Learning rates must be real numerical values."""
    with pytest.raises(TypeError):
        create_optimiser(
            name="adam",
            learning_rate=invalid_learning_rate,
        )


def simple_linear_model(parameters, features):
    """Small differentiable model used to test the generic trainer."""
    return parameters[0] * features[0]


def test_convert_binary_labels():
    """Binary labels should map from {0, 1} to {-1, 1}."""
    labels = np.array([0, 1, 1, 0])

    converted = convert_binary_labels(labels)

    np.testing.assert_array_equal(
        converted,
        np.array([-1.0, 1.0, 1.0, -1.0]),
    )


def test_convert_binary_labels_does_not_modify_input():
    """Label conversion should not modify the original labels."""
    labels = np.array([0, 1, 0])
    original = labels.copy()

    convert_binary_labels(labels)

    np.testing.assert_array_equal(labels, original)


@pytest.mark.parametrize(
    "invalid_labels",
    [
        np.array([0, 2, 1]),
        np.array([-1, 1]),
        np.array([0.0, 0.5, 1.0]),
    ],
)
def test_convert_binary_labels_rejects_non_binary_values(
    invalid_labels,
):
    """Only labels in {0, 1} should be accepted."""
    with pytest.raises(ValueError):
        convert_binary_labels(invalid_labels)


def test_convert_binary_labels_rejects_non_vector():
    """Labels must be supplied as a one-dimensional array."""
    labels = np.array(
        [
            [0, 1],
            [1, 0],
        ]
    )

    with pytest.raises(ValueError):
        convert_binary_labels(labels)


def test_convert_binary_labels_rejects_empty_array():
    """An empty label array should be rejected."""
    with pytest.raises(ValueError):
        convert_binary_labels(np.array([]))


def test_predict_batch_returns_one_prediction_per_sample():
    """Batch prediction should preserve the number of observations."""
    parameters = pnp.array(
        [2.0],
        requires_grad=True,
    )
    X = pnp.array(
        [
            [1.0],
            [2.0],
            [3.0],
        ],
        requires_grad=False,
    )

    predictions = predict_batch(
        simple_linear_model,
        parameters,
        X,
    )

    np.testing.assert_allclose(
        predictions,
        np.array([2.0, 4.0, 6.0]),
    )

    assert predictions.shape == (3,)


def test_predict_batch_remains_differentiable():
    """Stacking predictions must preserve the Autograd graph."""
    parameters = pnp.array(
        [2.0],
        requires_grad=True,
    )
    X = pnp.array(
        [
            [1.0],
            [2.0],
        ],
        requires_grad=False,
    )

    def summed_predictions(current_parameters):
        predictions = predict_batch(
            simple_linear_model,
            current_parameters,
            X,
        )
        return qml.math.sum(predictions)

    gradient = qml.grad(summed_predictions)(parameters)

    np.testing.assert_allclose(
        gradient,
        np.array([3.0]),
    )


def test_mean_squared_error_is_correct():
    """MSE should equal the mean squared prediction error."""
    predictions = pnp.array(
        [1.0, -1.0, 0.0],
        requires_grad=True,
    )
    targets = pnp.array(
        [1.0, 1.0, 0.0],
        requires_grad=False,
    )

    loss = mean_squared_error(
        predictions,
        targets,
    )

    assert float(loss) == pytest.approx(4.0 / 3.0)


def test_mean_squared_error_is_zero_for_perfect_predictions():
    """Perfect predictions should produce zero loss."""
    targets = pnp.array(
        [-1.0, 1.0, -1.0],
        requires_grad=False,
    )

    loss = mean_squared_error(
        targets,
        targets,
    )

    assert float(loss) == pytest.approx(0.0)


def test_mean_squared_error_rejects_shape_mismatch():
    """Predictions and targets must have matching shapes."""
    predictions = pnp.array(
        [1.0, -1.0],
        requires_grad=True,
    )
    targets = pnp.array(
        [1.0, -1.0, 1.0],
        requires_grad=False,
    )

    with pytest.raises(ValueError):
        mean_squared_error(
            predictions,
            targets,
        )


def test_train_returns_training_result():
    """Training should return the documented result object."""
    X_train = pnp.array(
        [
            [-1.0],
            [1.0],
        ],
        requires_grad=False,
    )
    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )
    initial_parameters = pnp.array(
        [0.0],
        requires_grad=True,
    )
    optimizer = create_optimiser(
        name="adam",
        learning_rate=0.1,
    )

    result = train(
        model=simple_linear_model,
        weights=initial_parameters,
        x_train=X_train,
        y_train=y_train,
        optimiser=optimizer,
        epochs=10,
    )

    assert isinstance(result, TrainingResult)
    assert hasattr(result, "weights")
    assert hasattr(result, "history")


def test_train_updates_parameters():
    """Training should change the model parameters."""
    X_train = pnp.array(
        [
            [-1.0],
            [1.0],
        ],
        requires_grad=False,
    )
    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )
    initial_parameters = pnp.array(
        [0.0],
        requires_grad=True,
    )
    optimizer = create_optimiser(
        name="adam",
        learning_rate=0.1,
    )

    result = train(
        model=simple_linear_model,
        weights=initial_parameters,
        x_train=X_train,
        y_train=y_train,
        optimiser=optimizer,
        epochs=20,
    )

    assert not np.allclose(
        result.weights,
        initial_parameters,
    )


def test_train_decreases_loss():
    """The final loss should be lower than the initial loss."""
    X_train = pnp.array(
        [
            [-1.0],
            [1.0],
        ],
        requires_grad=False,
    )
    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )
    initial_parameters = pnp.array(
        [0.0],
        requires_grad=True,
    )
    optimizer = create_optimiser(
        name="adam",
        learning_rate=0.1,
    )

    result = train(
        model=simple_linear_model,
        weights=initial_parameters,
        x_train=X_train,
        y_train=y_train,
        optimiser=optimizer,
        epochs=20,
    )

    assert (
        result.history["loss"][-1]
        < result.history["loss"][0]
    )


def test_training_history_includes_initial_loss():
    """Loss history should contain epoch zero and every update."""
    epochs = 10

    X_train = pnp.array(
        [
            [-1.0],
            [1.0],
        ],
        requires_grad=False,
    )
    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )
    initial_parameters = pnp.array(
        [0.0],
        requires_grad=True,
    )
    optimizer = create_optimiser(
        name="adam",
        learning_rate=0.1,
    )

    result = train(
        model=simple_linear_model,
        weights=initial_parameters,
        x_train=X_train,
        y_train=y_train,
        optimiser=optimizer,
        epochs=epochs,
    )

    assert "loss" in result.history
    assert len(result.history["loss"]) == epochs + 1
    assert np.all(
        np.isfinite(result.history["loss"])
    )


def test_train_does_not_modify_initial_parameters():
    """The supplied initial parameter array should remain unchanged."""
    X_train = pnp.array(
        [
            [-1.0],
            [1.0],
        ],
        requires_grad=False,
    )
    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )
    initial_parameters = pnp.array(
        [0.0],
        requires_grad=True,
    )
    original_parameters = initial_parameters.copy()

    optimizer = create_optimiser(
        name="adam",
        learning_rate=0.1,
    )

    train(
        model=simple_linear_model,
        weights=initial_parameters,
        x_train=X_train,
        y_train=y_train,
        optimiser=optimizer,
        epochs=10,
    )

    np.testing.assert_array_equal(
        initial_parameters,
        original_parameters,
    )


def test_training_is_reproducible_from_same_initial_conditions():
    """Identical inputs and fresh optimisers should reproduce training."""
    X_train = pnp.array(
        [
            [-1.0],
            [1.0],
        ],
        requires_grad=False,
    )
    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )
    initial_parameters = pnp.array(
        [0.0],
        requires_grad=True,
    )

    first_result = train(
        model=simple_linear_model,
        weights=initial_parameters,
        x_train=X_train,
        y_train=y_train,
        optimiser=create_optimiser(
            name="adam",
            learning_rate=0.1,
        ),
        epochs=20,
    )

    second_result = train(
        model=simple_linear_model,
        weights=initial_parameters,
        x_train=X_train,
        y_train=y_train,
        optimiser=create_optimiser(
            name="adam",
            learning_rate=0.1,
        ),
        epochs=20,
    )

    np.testing.assert_allclose(
        first_result.weights,
        second_result.weights,
    )
    np.testing.assert_allclose(
        first_result.history["loss"],
        second_result.history["loss"],
    )


@pytest.mark.parametrize(
    "invalid_epochs",
    [
        0,
        -1,
        1.5,
        True,
    ],
)
def test_train_rejects_invalid_epochs(invalid_epochs):
    """Epoch count must be a positive integer."""
    X_train = pnp.array(
        [[-1.0], [1.0]],
        requires_grad=False,
    )
    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )
    initial_parameters = pnp.array(
        [0.0],
        requires_grad=True,
    )

    expected_error = (
        TypeError
        if isinstance(invalid_epochs, (float, bool))
        else ValueError
    )

    with pytest.raises(expected_error):
        train(
            model=simple_linear_model,
            weights=initial_parameters,
            x_train=X_train,
            y_train=y_train,
            optimiser=create_optimiser(),
            epochs=invalid_epochs,
        )


def test_train_rejects_sample_count_mismatch():
    """Features and targets must contain the same number of samples."""
    X_train = pnp.array(
        [
            [-1.0],
            [0.0],
            [1.0],
        ],
        requires_grad=False,
    )
    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )
    initial_parameters = pnp.array(
        [0.0],
        requires_grad=True,
    )

    with pytest.raises(ValueError):
        train(
            model=simple_linear_model,
            weights=initial_parameters,
            x_train=X_train,
            y_train=y_train,
            optimiser=create_optimiser(),
            epochs=5,
        )

def test_vqc_can_overfit_tiny_dataset():
    """The complete VQC pipeline should fit a tiny controlled dataset."""
    X_train = pnp.array(
        [
            [-np.pi / 2, 0.0],
            [np.pi / 2, 0.0],
        ],
        requires_grad=False,
    )

    y_train = pnp.array(
        [-1.0, 1.0],
        requires_grad=False,
    )

    initial_parameters = initialise_parameters(
        depth=1,
        n_qubits=2,
        seed=42,
        variance=0.01,
    )

    model = create_vqc(
        n_qubits=2,
        output_wire=0,
    )

    optimizer = create_optimiser(
        name="adam",
        learning_rate=0.1,
    )

    result = train(
        model=model,
        weights=initial_parameters,
        x_train=X_train,
        y_train=y_train,
        optimiser=optimizer,
        epochs=150,
        verbose=False,
    )

    final_predictions = predict_batch(
        model,
        result.weights,
        X_train,
    )

    predicted_labels = np.where(
        np.asarray(final_predictions) >= 0.0,
        1.0,
        -1.0,
    )

    training_accuracy = np.mean(
        predicted_labels
        == np.asarray(y_train)
    )

    assert result.history["loss"][-1] < result.history["loss"][0]
    assert result.history["loss"][-1] < 0.05
    assert training_accuracy == pytest.approx(1.0)