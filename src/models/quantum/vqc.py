import pennylane as qml

from src.models.quantum.encodings import angle_encoding
from src.models.quantum.ansatze import (
    output_measurement,
    variational_ansatz,
)

def create_vqc(n_qubits, device=None, output_wire=0, diff_method=None):
    """Creates a variational quantum circuit (VQC) with angle encoding and a variational ansatz.

    Args:
        n_qubits (int): The number of qubits in the circuit.
        device (qml.Device, optional): The PennyLane device to use for the circuit. If None, a default device is created.
        output_wire (int, optional): The wire on which to perform the output measurement. Defaults to 0.

    Returns:
        qml.QNode: A PennyLane QNode representing the VQC.
    """

    if n_qubits < 2:
        raise ValueError("The number of qubits must be at least 2.")

    if output_wire < 0 or output_wire >= n_qubits:
        raise ValueError(f"Output wire must be between 0 and {n_qubits - 1}; received {output_wire}.")

    if device is None:
        device = qml.device("lightning.qubit", wires=n_qubits)
    elif len(device.wires) != n_qubits:
        raise ValueError(
            "The device wire count must match n_qubits."
        )

    if diff_method is None:
        diff_method = "adjoint"
    elif diff_method not in ["adjoint", "backprop", "parameter-shift", "finite-diff"]:
        raise ValueError(
            f"Invalid diff_method '{diff_method}'. Supported methods are 'adjoint', 'backprop', 'parameter-shift', and 'finite-diff'."
        )
    wires=tuple(range(n_qubits))

    def vqc_circuit(weights, inputs):
        # Apply angle encoding to the inputs
        angle_encoding(inputs, wires=wires)
        
        # Apply the variational ansatz with the given weights
        variational_ansatz(weights, wires=wires)
        
        # Perform the output measurement on the specified wire
        return output_measurement(output_wire=output_wire)

    return qml.QNode(vqc_circuit, device, interface="autograd", diff_method=diff_method)