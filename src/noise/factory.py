"""Construct quantum noise callables from validated configuration."""

from .config import validate_noise_config


def create_noise_channel(noise_config=None):
    """Return a callable that applies the selected noise channel.

    Parameters
    ----------
    noise_config : Mapping or None
        The inner 'noise' section of the experiment configuration.
        None means no noise, preserving existing noiseless experiments.

    Returns
    -------
    callable
        A function with signature apply_noise(wires).
        It queues noise operations and returns None.
    """
    if noise_config is None:
        noise_config = {
            "type": "none",
            "strength": 0.0,
            "location": "after_gate",
        }

    config = validate_noise_config(noise_config)

    noise_type = config["type"]
    strength = config["strength"]

    # Validation happens first, so invalid settings cannot silently
    # become noiseless.
    if noise_type == "none" or strength == 0.0:
        return _apply_no_noise

    if noise_type == "amplitude_damping":
        from .amplitude_damping import apply_amplitude_damping

        def apply_noise(wires):
            apply_amplitude_damping(strength=strength, wires=wires)

        return apply_noise

    if noise_type == "phase_damping":
        from .phase_damping import apply_phase_damping

        def apply_noise(wires):
            apply_phase_damping(strength=strength, wires=wires)

        return apply_noise

    # Defensive check if validation later supports additional channels.
    raise ValueError(f"No implementation available for '{noise_type}'.")


def _apply_no_noise(wires):
    """Leave the circuit unchanged."""
    return None