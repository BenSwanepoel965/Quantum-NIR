import pennylane as qml

from src.models.quantum.encodings import angle_encoding
from src.models.quantum.ansatze import (
    output_measurement,
    variational_ansatz,
)
from src.noise.factory import create_noise_channel
from src.noise.config import validate_noise_config

def create_vqc(n_qubits, device=None, output_wire=0, diff_method=None, *, noise_config=None):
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

    if noise_config is None:
        noise_config = {
            "type": "none",
            "strength": 0.0,
            "location": "after_gate",
        }

    noise_config = validate_noise_config(noise_config)

    noise_active = (
        noise_config["type"] != "none"
        and noise_config["strength"] > 0.0
    )

    apply_noise = create_noise_channel(noise_config)

    if device is None:
        device_name = "default.mixed" if noise_active else "lightning.qubit"
        device = qml.device(device_name, wires=n_qubits)

    if tuple(device.wires) != tuple(range(n_qubits)):
        raise ValueError(
            "Device wires must match the circuit wires "
            f"{tuple(range(n_qubits))}."
        )

    if noise_active and device.name != "default.mixed":
        raise ValueError(
            "Active damping currently requires the 'default.mixed' device."
        )

    if diff_method is None:
        if device.name == "default.mixed":
            diff_method = (
                "parameter-shift" if device.shots.total_shots else "backprop"
            )
        else:
            diff_method = "adjoint"

    supported_methods = {
        "adjoint",
        "backprop",
        "parameter-shift",
        "finite-diff",
    }

    if diff_method not in supported_methods:
        raise ValueError(
            f"Invalid diff_method '{diff_method}'. "
            f"Supported methods: {sorted(supported_methods)}."
        )

    if device.name == "default.mixed":
        if diff_method == "adjoint":
            raise ValueError(
                "'default.mixed' does not support adjoint differentiation."
            )

        if diff_method == "backprop" and device.shots.total_shots:
            raise ValueError(
                "Backpropagation requires analytic execution: shots=None."
            )
    
    wires=tuple(range(n_qubits))

    def vqc_circuit(weights, inputs):
        # Apply angle encoding to the inputs
        angle_encoding(inputs, wires=wires)
        
        # Apply the variational ansatz with the given weights
        variational_ansatz(
            weights,
            wires=wires,
            apply_noise=apply_noise,
            noise_location=noise_config["location"],
        )
        
        # Perform the output measurement on the specified wire
        return output_measurement(output_wire=output_wire)

    return qml.QNode(vqc_circuit, device, interface="autograd", diff_method=diff_method)