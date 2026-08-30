import pennylane as qml
import numpy as np


def create_optimiser(name="adam", learning_rate=0.01):
    """Creates an optimiser based on the specified name and learning rate.

    Args:
        name (str): The name of the optimiser to create. Supported values are 'adam', 'sgd', and 'rmsprop'.
        learning_rate (float, optional): The learning rate for the optimiser. Defaults to 0.01.

    Returns:
        qml.Optimizer: A PennyLane optimiser.
    """

    if isinstance(name, str):
        name = name.strip().lower()
    else:
        raise TypeError("The optimiser name must be a string.")

    if not isinstance(learning_rate, float):
        raise TypeError("The learning rate must be a float.")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The learning rate must be a positive finite number.")

    
    if name =="adam":
        return qml.AdamOptimizer(stepsize=learning_rate)
    elif name in {"sgd", "gradient_descent"}:
        return qml.GradientDescentOptimizer(stepsize=learning_rate)
    elif name == "rmsprop":
        return qml.RMSPropOptimizer(stepsize=learning_rate)
    elif name == "momentum":
        return qml.MomentumOptimizer(stepsize=learning_rate)

    supported = (
        "adam, gradient_descent, sgd, momentum, rmsprop"
    )

    raise ValueError(
        f"Unsupported optimizer '{name}'. "
        f"Supported optimizers are: {supported}."
    )

