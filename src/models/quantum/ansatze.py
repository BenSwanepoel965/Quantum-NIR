"""Reusable variational quantum-circuit components."""

from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any

import numpy as np
import pennylane as qml

from src.noise.factory import create_noise_channel


ROTATIONS_PER_QUBIT = 2


def _validate_positive_integer(value: int, name: str) -> None:
    """Validate that a value is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer; received {value!r}.")


def _normalise_wires(wires: Sequence[Any]) -> tuple[Any, ...]:
    """Convert wires to a non-empty tuple."""
    wire_sequence = tuple(wires)

    if not wire_sequence:
        raise ValueError("At least one wire is required.")

    if len(set(wire_sequence)) != len(wire_sequence):
        raise ValueError("Wire labels must be unique.")

    return wire_sequence


def parameter_shape(depth: int, n_qubits: int) -> tuple[int, int, int]:
    """Return the required ansatz parameter shape.

    The final dimension stores the RZ and RY parameters respectively:

        parameters[layer, qubit, 0] -> RZ angle
        parameters[layer, qubit, 1] -> RY angle

    Args:
        depth: Number of repeated variational layers.
        n_qubits: Number of qubits in the circuit.

    Returns:
        Parameter shape ``(depth, n_qubits, 2)``.
    """
    _validate_positive_integer(depth, "depth")
    _validate_positive_integer(n_qubits, "n_qubits")

    return depth, n_qubits, ROTATIONS_PER_QUBIT


def count_parameters(depth: int, n_qubits: int) -> int:
    """Return the total number of trainable ansatz parameters."""
    return int(np.prod(parameter_shape(depth, n_qubits)))


def initialise_parameters(
    depth: int,
    n_qubits: int,
    seed: int,
    variance: float,
) -> np.ndarray:
    """Initialise ansatz parameters from a zero-mean normal distribution.

    Parameters are sampled according to

        theta ~ Normal(0, variance).

    Args:
        depth: Number of repeated variational layers.
        n_qubits: Number of qubits in the circuit.
        seed: Random seed used for reproducible initialisation.
        variance: Variance of the normal distribution.

    Returns:
        Parameter array with shape ``(depth, n_qubits, 2)``.

    Raises:
        ValueError: If the variance is not positive and finite.
    """
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError(
            f"variance must be positive and finite; received {variance!r}."
        )

    rng = np.random.default_rng(seed)

    return rng.normal(
        loc=0.0,
        scale=np.sqrt(variance),
        size=parameter_shape(depth, n_qubits),
    )


def rotation_layer(
    layer_parameters: Any,
    wires: Sequence[Any],
    *,
    apply_noise: Callable[..., None] | None = None,
) -> None:
    """Apply trainable RZ-RY rotations to every qubit.

    Args:
        layer_parameters: Parameter array with shape ``(n_qubits, 2)``.
            Index 0 contains the RZ angle and index 1 the RY angle.
        wires: Ordered sequence of qubit labels.

    Raises:
        ValueError: If the parameter shape is invalid.
    """
    wire_sequence = _normalise_wires(wires)
    expected_shape = (len(wire_sequence), ROTATIONS_PER_QUBIT)
    received_shape = qml.math.shape(layer_parameters)

    if received_shape != expected_shape:
        raise ValueError(
            f"Expected layer parameters with shape {expected_shape}; "
            f"received {received_shape}."
        )

    for qubit_index, wire in enumerate(wire_sequence):
        qml.RZ(layer_parameters[qubit_index, 0], wires=wire)
        if apply_noise is not None:
            apply_noise(wires=[wire])

        qml.RY(layer_parameters[qubit_index, 1], wires=wire)
        if apply_noise is not None:
            apply_noise(wires=[wire])




def ring_entanglement(wires: Sequence[Any], *, apply_noise: Callable[..., None] | None = None,) -> None:
    """Apply directed CNOT entanglement between neighbouring qubits.

    For two qubits, only the connection ``wire[0] -> wire[1]`` is used.
    For three or more qubits, the final qubit is connected back to the
    first to form a directed ring. 

    Args:
        wires: Ordered sequence containing at least two qubit labels.
        apply_noise: The noise channel to apply to each qubit.

    Raises:
        ValueError: If fewer than two wires are supplied.
    """
    wire_sequence = _normalise_wires(wires)

    if len(wire_sequence) < 2:
        raise ValueError("Ring entanglement requires at least two wires.")

    for control, target in zip(wire_sequence[:-1], wire_sequence[1:]):
        qml.CNOT(wires=[control, target])
        if apply_noise is not None:
            apply_noise(wires=[control, target])

    if len(wire_sequence) > 2:
        qml.CNOT(wires=[wire_sequence[-1], wire_sequence[0]])
        if apply_noise is not None:
            apply_noise(wires=[wire_sequence[-1], wire_sequence[0]])


def variational_layer(
    layer_parameters: Any,
    wires: Sequence[Any],
    *,
    apply_noise: Callable[..., None] | None = None,
    noise_location: str = "after_gate",
) -> None:
    """
    Apply one RZ-RY rotation layer followed by ring entanglement. The noise channel is applied according to the specified location.
    """

    if noise_location not in {"after_gate", "after_layer"}:
        raise ValueError(
            "noise_location must be 'after_gate' or 'after_layer'."
        )

    if apply_noise is not None and not callable(apply_noise):
        raise TypeError("apply_noise must be callable or None.")

    wire_sequence = _normalise_wires(wires)

    gate_noise = apply_noise if noise_location == "after_gate" else None

    rotation_layer(
        layer_parameters,
        wire_sequence,
        apply_noise=gate_noise,
    )
    ring_entanglement(
        wire_sequence,
        apply_noise=gate_noise,
    )

    if apply_noise is not None and noise_location == "after_layer":
        apply_noise(wires=wire_sequence)


def variational_ansatz(
    parameters: Any,
    wires: Sequence[Any],
    *,
    apply_noise: Callable[..., None] | None = None,
    noise_location: str = "after_gate",
) -> None:
    """Apply the repeated variational ansatz.

    Circuit depth is inferred from the first dimension of ``parameters``. The noise channel is applied according to the specified location.

    Args:
        parameters: Parameter tensor with shape ``(depth, n_qubits, 2)``.
        wires: Ordered sequence of qubit labels.
        apply_noise: The noise channel to apply to each qubit.
        noise_location: Location to apply the noise channel, either ``after_gate`` or ``after_layer``.

    Raises:
        ValueError: If the parameter tensor has an invalid shape.
    """
    wire_sequence = _normalise_wires(wires)
    received_shape = qml.math.shape(parameters)

    if qml.math.ndim(parameters) != 3:
        raise ValueError(
            "Ansatz parameters must be a three-dimensional tensor with "
            f"shape (depth, n_qubits, 2); received {received_shape}."
        )

    if received_shape[0] < 1:
        raise ValueError("Ansatz parameters must contain at least one layer.")

    expected_trailing_shape = (
        len(wire_sequence),
        ROTATIONS_PER_QUBIT,
    )

    if received_shape[1:] != expected_trailing_shape:
        raise ValueError(
            "Expected ansatz parameters with trailing shape "
            f"{expected_trailing_shape}; received {received_shape}."
        )

    for layer_parameters in parameters:
        variational_layer(
            layer_parameters,
            wire_sequence,
            apply_noise=apply_noise,
            noise_location=noise_location,
        )


def output_measurement(output_wire: Any = 0) -> Any:
    """Return the local Pauli-Z expectation value used as model output."""
    return qml.expval(qml.PauliZ(output_wire))