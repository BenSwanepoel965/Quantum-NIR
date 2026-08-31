"""Tests for the reusable quantum-circuit building blocks."""

import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp

from src.models.quantum.ansatze import (
    count_parameters,
    initialise_parameters,
    output_measurement,
    parameter_shape,
    ring_entanglement,
    rotation_layer,
    variational_ansatz,
)
from src.models.quantum.encodings import angle_encoding


# ---------------------------------------------------------------------------
# Encoding tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_qubits", [2, 8])
def test_angle_encoding_accepts_one_feature_per_qubit(n_qubits):
    """Angle encoding should work when features and wires have equal length."""
    features = np.linspace(-np.pi, np.pi, n_qubits)
    wires = range(n_qubits)

    with qml.tape.QuantumTape() as tape:
        angle_encoding(features, wires)

    assert len(tape.operations) == 1
    assert tape.operations[0].name == "AngleEmbedding"


def test_angle_encoding_rejects_non_vector_input():
    """Angle encoding should reject multidimensional feature arrays."""
    features = np.zeros((2, 2))

    with pytest.raises(ValueError, match="one-dimensional"):
        angle_encoding(features, wires=range(2))


def test_angle_encoding_rejects_feature_wire_mismatch():
    """The MVP requires exactly one feature per qubit."""
    features = np.zeros(3)

    with pytest.raises(ValueError, match="one feature per qubit"):
        angle_encoding(features, wires=range(2))


def test_angle_encoding_rejects_empty_wires():
    """At least one wire must be supplied."""
    with pytest.raises(ValueError, match="At least one wire"):
        angle_encoding(np.array([]), wires=[])


# ---------------------------------------------------------------------------
# Parameter utility tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("depth", "n_qubits", "expected_shape"),
    [
        (1, 2, (1, 2, 2)),
        (2, 2, (2, 2, 2)),
        (3, 2, (3, 2, 2)),
        (1, 8, (1, 8, 2)),
        (3, 8, (3, 8, 2)),
    ],
)
def test_parameter_shape(depth, n_qubits, expected_shape):
    """Parameter tensors should follow the (depth, qubit, rotation) convention."""
    assert parameter_shape(depth, n_qubits) == expected_shape


@pytest.mark.parametrize(
    ("depth", "n_qubits", "expected_count"),
    [
        (1, 2, 4),
        (2, 2, 8),
        (3, 2, 12),
        (1, 8, 16),
        (2, 8, 32),
        (3, 8, 48),
    ],
)
def test_parameter_count(depth, n_qubits, expected_count):
    """The ansatz should contain two parameters per qubit per layer."""
    assert count_parameters(depth, n_qubits) == expected_count


@pytest.mark.parametrize(
    ("depth", "n_qubits"),
    [
        (0, 2),
        (-1, 2),
        (1, 0),
        (1, -1),
    ],
)
def test_parameter_shape_rejects_invalid_dimensions(depth, n_qubits):
    """Depth and qubit count must be positive."""
    with pytest.raises(ValueError):
        parameter_shape(depth, n_qubits)


def test_parameter_initialisation_has_correct_shape():
    """Initial parameters should have the requested tensor shape."""
    parameters = initialise_parameters(
        depth=3,
        n_qubits=8,
        seed=42,
        variance=0.01,
    )

    assert parameters.shape == (3, 8, 2)


def test_parameter_initialisation_is_reproducible():
    """The same seed should produce identical initial parameters."""
    first = initialise_parameters(
        depth=2,
        n_qubits=2,
        seed=42,
        variance=0.01,
    )
    second = initialise_parameters(
        depth=2,
        n_qubits=2,
        seed=42,
        variance=0.01,
    )

    np.testing.assert_array_equal(first, second)


def test_different_seeds_produce_different_parameters():
    """Different seeds should normally produce different initial parameters."""
    first = initialise_parameters(
        depth=2,
        n_qubits=2,
        seed=1,
        variance=0.01,
    )
    second = initialise_parameters(
        depth=2,
        n_qubits=2,
        seed=2,
        variance=0.01,
    )

    assert not np.array_equal(first, second)


def test_parameter_initialisation_rejects_invalid_variance():
    """The normal-distribution variance must be positive."""
    with pytest.raises(ValueError, match="variance"):
        initialise_parameters(
            depth=1,
            n_qubits=2,
            seed=42,
            variance=0.0,
        )


# ---------------------------------------------------------------------------
# Rotation and entanglement tests
# ---------------------------------------------------------------------------


def test_rotation_layer_applies_rz_then_ry():
    """Each qubit should receive RZ followed by RY."""
    parameters = np.array(
        [
            [0.1, 0.2],
            [0.3, 0.4],
        ]
    )

    with qml.tape.QuantumTape() as tape:
        rotation_layer(parameters, wires=[0, 1])

    operation_names = [operation.name for operation in tape.operations]
    operation_wires = [tuple(operation.wires) for operation in tape.operations]

    assert operation_names == ["RZ", "RY", "RZ", "RY"]
    assert operation_wires == [(0,), (0,), (1,), (1,)]


def test_rotation_layer_rejects_invalid_shape():
    """One layer requires two parameters per qubit."""
    invalid_parameters = np.zeros((2, 1))

    with pytest.raises(ValueError, match="Expected layer parameters"):
        rotation_layer(invalid_parameters, wires=[0, 1])


def test_two_qubit_entanglement_uses_one_cnot():
    """The two-qubit special case should only use 0 -> 1."""
    with qml.tape.QuantumTape() as tape:
        ring_entanglement(wires=[0, 1])

    assert len(tape.operations) == 1
    assert tape.operations[0].name == "CNOT"
    assert tuple(tape.operations[0].wires) == (0, 1)


def test_eight_qubit_entanglement_forms_ring():
    """Eight qubits should use nearest neighbours and the periodic connection."""
    expected_connections = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 0),
    ]

    with qml.tape.QuantumTape() as tape:
        ring_entanglement(wires=range(8))

    actual_connections = [
        tuple(operation.wires) for operation in tape.operations
    ]

    assert actual_connections == expected_connections
    assert all(operation.name == "CNOT" for operation in tape.operations)


# ---------------------------------------------------------------------------
# Complete ansatz tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_ansatz_constructs_requested_depth(depth):
    """Each two-qubit layer should contain four rotations and one CNOT."""
    parameters = np.zeros(parameter_shape(depth, n_qubits=2))

    with qml.tape.QuantumTape() as tape:
        variational_ansatz(parameters, wires=[0, 1])

    operations_per_layer = 5

    assert len(tape.operations) == depth * operations_per_layer


def test_ansatz_rejects_invalid_parameter_shape():
    """The ansatz should reject tensors that do not match its wires."""
    parameters = np.zeros((2, 3, 2))

    with pytest.raises(ValueError, match="trailing shape"):
        variational_ansatz(parameters, wires=[0, 1])


@pytest.mark.parametrize("n_qubits", [2, 8])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_integrated_circuit_returns_valid_expectation(n_qubits, depth):
    """Encoding, ansatz and measurement should form a valid QNode."""
    device = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(device)
    def circuit(features, parameters):
        angle_encoding(features, wires=range(n_qubits))
        variational_ansatz(parameters, wires=range(n_qubits))
        return output_measurement(output_wire=0)

    features = np.linspace(-np.pi, np.pi, n_qubits)
    parameters = initialise_parameters(
        depth=depth,
        n_qubits=n_qubits,
        seed=42,
        variance=0.01,
    )

    result = circuit(features, parameters)

    assert np.ndim(result) == 0
    assert -1.0 <= float(result) <= 1.0


def test_integrated_circuit_is_differentiable():
    """The output gradient should match the complete parameter tensor."""
    n_qubits = 2
    device = qml.device("default.qubit", wires=n_qubits)

    features = pnp.array([0.25, -0.50], requires_grad=False)
    parameters = pnp.array(
        initialise_parameters(
            depth=2,
            n_qubits=n_qubits,
            seed=42,
            variance=0.01,
        ),
        requires_grad=True,
    )

    @qml.qnode(device, interface="autograd")
    def circuit(trainable_parameters):
        angle_encoding(features, wires=range(n_qubits))
        variational_ansatz(
            trainable_parameters,
            wires=range(n_qubits),
        )
        return output_measurement(output_wire=0)

    gradient = qml.grad(circuit)(parameters)

    assert gradient.shape == parameters.shape
    assert np.all(np.isfinite(gradient))