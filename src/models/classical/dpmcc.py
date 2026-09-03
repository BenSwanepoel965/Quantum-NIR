import numpy as np
import tensorflow as tf
import keras
from keras import layers
from dataclasses import dataclass

@dataclass
class DPMCC:
    n_inputs: int
    n_dense_layers: int
    hidden_width: int
    output_width: int
    bias_included: bool
    target_parameters: int
    actual_parameters:int

def count_dpmcc_parameters(dpmcc: DPMCC) -> int:
    """Count the trainable parameters in a DPMCC model."""

    # A depth-one model has no hidden layers.
    if dpmcc.n_dense_layers == 0:
        total_params = (
            dpmcc.n_inputs * dpmcc.output_width
        )

        if dpmcc.bias_included:
            total_params += dpmcc.output_width

        return total_params

    # Input to first hidden layer
    input_layer_params = (
        dpmcc.n_inputs * dpmcc.hidden_width
    )

    if dpmcc.bias_included:
        input_layer_params += dpmcc.hidden_width

    # Transformations between hidden layers
    hidden_layer_params = 0
    for _ in range(dpmcc.n_dense_layers - 1):
        hidden_layer_params += (
            dpmcc.hidden_width * dpmcc.hidden_width
        )

        if dpmcc.bias_included:
            hidden_layer_params += dpmcc.hidden_width

    # Final hidden layer to output
    output_layer_params = (
        dpmcc.hidden_width * dpmcc.output_width
    )

    if dpmcc.bias_included:
        output_layer_params += dpmcc.output_width

    return (
        input_layer_params
        + hidden_layer_params
        + output_layer_params
    )

def determine_hidden_width(n_inputs: int, n_dense_layers: int, output_width: int, target_parameters: int, bias_included: bool) -> tuple[int, int]:
    """
    Determine the hidden width for a DPMCC model given the target number of parameters.

    Args:
        n_inputs (int): Number of input features.
        n_dense_layers (int): Number of dense layers.
        output_width (int): Width of the output layer.
        target_parameters (int): Target number of parameters for the model.
        bias_included (bool): Whether to include bias parameters in the count.

    Returns:
        tuple[int, int]: A tuple containing the calculated hidden width and the actual number of parameters.
    """
    lower_actual_parameters = 0
    larger_actual_parameters = 0
    hidden_width = 1

    while True:
        # Create a DPMCC instance with the current hidden width
        dpmcc = DPMCC(
            n_inputs=n_inputs,
            n_dense_layers=n_dense_layers,
            hidden_width=hidden_width,
            output_width=output_width,
            bias_included=bias_included,
            target_parameters=target_parameters,
            actual_parameters=0  # Placeholder, will be calculated
        )

        # Count the actual parameters with the current hidden width
        larger_actual_parameters = count_dpmcc_parameters(dpmcc)
        dpmcc.actual_parameters = larger_actual_parameters
        print(target_parameters, larger_actual_parameters, hidden_width)

        # Check if we have reached or exceeded the target parameters
        if larger_actual_parameters >= target_parameters or n_dense_layers < 1:
            break

        lower_actual_parameters = larger_actual_parameters  # Store the last actual parameters count
        # Increment hidden width for the next iteration
        hidden_width += 1

    lower_diff = target_parameters - lower_actual_parameters
    larger_diff = larger_actual_parameters - target_parameters

    # Determine which hidden width is closer to the target parameters
    if lower_diff <= larger_diff:
        hidden_width -= 1  # Use the previous hidden width if it's closer
        actual_parameters = lower_actual_parameters
    else:
        actual_parameters = larger_actual_parameters

    return hidden_width, actual_parameters

def create_dpmcc_spec(n_input: int, n_output: int, reference_depth: int, target_parameters: int, bias_included: bool) -> DPMCC:
    """
    Create a DPMCC specification based on the given parameters.

    Args:
        n_input (int): Number of input features.
        n_output (int): Number of output features.
        reference_depth (int): Reference depth for the model.
        target_parameters (int): Target number of parameters for the model.
        bias_included (bool): Whether to include bias parameters in the count.

    Returns:
        DPMCC: An instance of the DPMCC dataclass with calculated hidden width and actual parameters.
    """

    # the actual depth of the NN is one less than that of the VQC
    actual_depth = reference_depth - 1

    # Determine the hidden width based on the target parameters
    hidden_width, actual_parameters = determine_hidden_width(n_input, actual_depth, n_output, target_parameters, bias_included)

    # Create a DPMCC instance with the calculated hidden width
    dpmcc = DPMCC(
        n_inputs=n_input,
        n_dense_layers=actual_depth,
        hidden_width=hidden_width,
        output_width=n_output,
        bias_included=bias_included,
        target_parameters=target_parameters,
        actual_parameters=actual_parameters
    )

    return dpmcc

def build_dpmcc_model(dpmcc: DPMCC, hidden_activation: str = 'tanh', output_activation: str = "tanh", seed: int = 42) -> keras.Model:
    """
    Build a DPMCC model based on the given specification.

    Args:
        dpmcc (DPMCC): An instance of the DPMCC dataclass.

    Returns:
        keras.Model: A Keras model constructed according to the DPMCC specification.
    """
    if not isinstance(dpmcc, DPMCC):
        raise TypeError("dpmcc must be a DPMCC instance.")

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer or None.")
        keras.utils.set_random_seed(seed)

    # Validate activation names before constructing the model.
    keras.activations.get(hidden_activation)
    keras.activations.get(output_activation)
    
    # Input layer
    inputs = keras.Input(shape=(dpmcc.n_inputs,), name="features")

    # Hidden layers
    x = inputs
    for layer in range(dpmcc.n_dense_layers - 1):
        initializer_seed = (
            None if seed is None else seed + layer
        )

        x = layers.Dense(units=dpmcc.hidden_width, 
                         use_bias=dpmcc.bias_included, 
                         activation=hidden_activation, 
                         kernel_initializer="glorot_uniform",
                         bias_initializer="zeros",
                         name=f"hidden_layer_{layer + 1}")(x)

    # Output layer
    output_seed = None if seed is None else seed + dpmcc.n_dense_layers - 1
    outputs = layers.Dense(units=dpmcc.output_width, 
                           use_bias=dpmcc.bias_included, 
                           activation=output_activation,
                           kernel_initializer="glorot_uniform",
                            bias_initializer="zeros",
                           name="prediction")(x)

    # Create the model
    model = keras.Model(inputs=inputs, outputs=outputs, name="DPMCC_Model")

    keras_parameter_count = model.count_params()
    if keras_parameter_count != dpmcc.actual_parameters:
        raise RuntimeError(
            "Constructed model parameter count does not match the "
            f"DPMCC specification: expected {dpmcc.actual_parameters}, "
            f"received {keras_parameter_count}."
        )

    return model