"""Tests for the quantum models."""

import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp

from src.models.quantum.vqc import create_vqc


def make_parameters(
    depth: int,
    n_qubits: int,
    seed: int = 42,
) -> pnp.ndarray:
    """Create reproducible differentiable parameters for testing."""
    rng = np.random.default_rng(seed)

    values = rng.normal(
        loc=0.0,
        scale=0.1,
        size=(depth, n_qubits, 2),
    )

    return pnp.array(
        values,
        requires_grad=True,
    )


def test_create_vqc_returns_qnode():
    """The model factory should return a PennyLane QNode."""
    vqc = create_vqc(n_qubits=2)

    assert isinstance(vqc, qml.QNode)


def test_vqc_forward_pass_returns_scalar():
    """One feature vector should produce one scalar prediction."""
    vqc = create_vqc(n_qubits=2)

    parameters = make_parameters(
        depth=1,
        n_qubits=2,
    )
    features = pnp.array(
        [0.25, -0.50],
        requires_grad=False,
    )

    prediction = vqc(parameters, features)

    assert np.ndim(prediction) == 0


def test_vqc_output_is_valid_expectation_value():
    """The Pauli-Z expectation value must lie inside [-1, 1]."""
    vqc = create_vqc(n_qubits=2)

    parameters = make_parameters(
        depth=2,
        n_qubits=2,
    )
    features = pnp.array(
        [np.pi / 4, -np.pi / 3],
        requires_grad=False,
    )

    prediction = vqc(parameters, features)

    assert np.isfinite(float(prediction))
    assert -1.0 <= float(prediction) <= 1.0


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_vqc_supports_configured_depths(depth):
    """The VQC should support each depth selected for the project."""
    n_qubits = 2

    vqc = create_vqc(n_qubits=n_qubits)

    parameters = make_parameters(
        depth=depth,
        n_qubits=n_qubits,
    )
    features = pnp.array(
        [0.30, -0.70],
        requires_grad=False,
    )

    prediction = vqc(parameters, features)

    assert np.ndim(prediction) == 0
    assert np.isfinite(float(prediction))
    assert -1.0 <= float(prediction) <= 1.0


def test_vqc_forward_pass_is_deterministic():
    """Identical parameters and features should give identical outputs."""
    vqc = create_vqc(n_qubits=2)

    parameters = make_parameters(
        depth=2,
        n_qubits=2,
    )
    features = pnp.array(
        [0.40, -0.20],
        requires_grad=False,
    )

    first_prediction = vqc(parameters, features)
    second_prediction = vqc(parameters, features)

    np.testing.assert_allclose(
        first_prediction,
        second_prediction,
        atol=1e-12,
    )


def test_vqc_accepts_supplied_device():
    """The model should use a compatible externally supplied device."""
    device = qml.device(
        "default.qubit",
        wires=2,
        shots=None,
    )

    vqc = create_vqc(
        n_qubits=2,
        device=device,
    )

    parameters = make_parameters(
        depth=1,
        n_qubits=2,
    )
    features = pnp.array(
        [0.10, -0.10],
        requires_grad=False,
    )

    prediction = vqc(parameters, features)

    assert isinstance(vqc, qml.QNode)
    assert vqc.device is device
    assert np.isfinite(float(prediction))


def test_vqc_rejects_device_wire_count_mismatch():
    """The supplied device must have the requested number of wires."""
    device = qml.device(
        "default.qubit",
        wires=3,
        shots=None,
    )

    with pytest.raises(ValueError):
        create_vqc(
            n_qubits=2,
            device=device,
        )


def test_vqc_supports_mixed_state_device():
    """The VQC should run on the device required for future noise channels."""
    device = qml.device(
        "default.mixed",
        wires=2,
        shots=None,
    )

    vqc = create_vqc(
        n_qubits=2,
        device=device,
        diff_method="parameter-shift"
    )

    parameters = make_parameters(
        depth=1,
        n_qubits=2,
    )
    features = pnp.array(
        [0.20, -0.40],
        requires_grad=False,
    )

    prediction = vqc(parameters, features)

    assert np.ndim(prediction) == 0
    assert np.isfinite(float(prediction))
    assert -1.0 <= float(prediction) <= 1.0


def test_noiseless_devices_produce_equivalent_predictions():
    """Pure- and mixed-state simulators should agree without channels."""
    pure_device = qml.device(
        "default.qubit",
        wires=2,
        shots=None,
    )
    mixed_device = qml.device(
        "default.mixed",
        wires=2,
        shots=None,
    )

    pure_vqc = create_vqc(
        n_qubits=2,
        device=pure_device,
    )
    mixed_vqc = create_vqc(
        n_qubits=2,
        device=mixed_device,
        diff_method="parameter-shift"
    )

    parameters = make_parameters(
        depth=2,
        n_qubits=2,
    )
    features = pnp.array(
        [0.35, -0.65],
        requires_grad=False,
    )

    pure_prediction = pure_vqc(
        parameters,
        features,
    )
    mixed_prediction = mixed_vqc(
        parameters,
        features,
    )

    np.testing.assert_allclose(
        pure_prediction,
        mixed_prediction,
        atol=1e-10,
    )


def test_vqc_gradient_has_parameter_shape():
    """The gradient should have the same shape as the parameters."""
    n_qubits = 2
    depth = 2

    vqc = create_vqc(n_qubits=n_qubits)

    parameters = make_parameters(
        depth=depth,
        n_qubits=n_qubits,
    )
    features = pnp.array(
        [0.45, -0.30],
        requires_grad=False,
    )

    gradient_function = qml.grad(
        lambda current_parameters: vqc(
            current_parameters,
            features,
        )
    )

    gradients = gradient_function(parameters)

    assert gradients.shape == parameters.shape


def test_vqc_gradients_are_finite():
    """Every model gradient should be numerically finite."""
    vqc = create_vqc(n_qubits=2)

    parameters = make_parameters(
        depth=3,
        n_qubits=2,
    )
    features = pnp.array(
        [0.60, -0.25],
        requires_grad=False,
    )

    gradient_function = qml.grad(
        lambda current_parameters: vqc(
            current_parameters,
            features,
        )
    )

    gradients = gradient_function(parameters)

    assert np.all(np.isfinite(np.asarray(gradients)))


def test_vqc_rejects_feature_count_mismatch():
    """The number of features must equal the number of qubits."""
    vqc = create_vqc(n_qubits=2)

    parameters = make_parameters(
        depth=1,
        n_qubits=2,
    )
    invalid_features = pnp.array(
        [0.1, 0.2, 0.3],
        requires_grad=False,
    )

    with pytest.raises(ValueError):
        vqc(
            parameters,
            invalid_features,
        )


def test_vqc_rejects_invalid_parameter_shape():
    """Parameters must follow (depth, n_qubits, 2)."""
    vqc = create_vqc(n_qubits=2)

    invalid_parameters = pnp.array(
        np.zeros((2, 2)),
        requires_grad=True,
    )
    features = pnp.array(
        [0.1, -0.1],
        requires_grad=False,
    )

    with pytest.raises(ValueError):
        vqc(
            invalid_parameters,
            features,
        )


@pytest.mark.parametrize(
    "invalid_n_qubits",
    [
        0,
        1,
        -2,
    ],
)
def test_create_vqc_rejects_invalid_qubit_counts(
    invalid_n_qubits,
):
    """The current entangling VQC requires at least two qubits."""
    with pytest.raises(ValueError):
        create_vqc(
            n_qubits=invalid_n_qubits,
        )


def test_create_vqc_rejects_invalid_output_wire():
    """The measurement wire must belong to the model wire set."""
    with pytest.raises(ValueError):
        create_vqc(
            n_qubits=2,
            output_wire=2,
        )