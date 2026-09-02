import pennylane as qml
import numpy as np
import tensorflow as tf

def create_optimiser(name: str = "adam", learning_rate: float = 0.01):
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

def create_classical_optimiser(name: str = "adam", learning_rate: float = 0.01):
    if not isinstance(name, str):
        raise TypeError("The optimiser name must be a string.")

    if isinstance(learning_rate, bool) or not isinstance(
        learning_rate, (int, float)
    ):
        raise TypeError("The learning rate must be a real number.")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            "The learning rate must be positive and finite."
        )

    optimiser_name = name.strip().lower()

    if optimiser_name == "adam":
        return tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.99,
            epsilon=1e-8,
        )

    if optimiser_name in {"gradient_descent", "sgd"}:
        return tf.keras.optimizers.SGD(
            learning_rate=learning_rate,
        )

    if optimiser_name == "momentum":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)

    if optimiser_name == "rmsprop":
        return tf.keras.optimizers.RMSprop(learning_rate=learning_rate, rho=0.9, epsilon=1e-8)

    raise ValueError(
        f"Unsupported classical optimiser: {name!r}. "
        "Supported optimisers are Adam, gradient descent, "
        "SGD, momentum and RMSProp."
    )