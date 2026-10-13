"""Amplitude damping operations for quantum circuits."""

import pennylane as qml


def apply_amplitude_damping(strength, wires):
    """Queue amplitude damping independently on each supplied wire.

    Parameters
    ----------
    strength : float
        Validated damping parameter in [0, 1].
    wires : iterable
        Wire labels on which to apply the channel.

    Returns
    -------
    None
        Operations are queued in the active quantum circuit.
    """
    if strength == 0.0:
        return

    for wire in wires:
        qml.AmplitudeDamping(strength, wires=wire)