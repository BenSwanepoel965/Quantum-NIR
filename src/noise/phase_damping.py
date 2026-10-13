"""Phase damping operations for quantum circuits."""

import pennylane as qml


def apply_phase_damping(strength, wires):
    """Queue phase damping independently on each supplied wire.

    Parameters
    ----------
    strength : float
        Validated PennyLane phase-damping parameter in [0, 1].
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
        qml.PhaseDamping(strength, wires=wire)