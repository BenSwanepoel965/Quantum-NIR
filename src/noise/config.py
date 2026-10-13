"""Validation and construction of quantum noise configurations."""

import math
from collections.abc import Mapping
from numbers import Real


SUPPORTED_NOISE_TYPES = {
    "none",
    "amplitude_damping",
    "phase_damping",
}

SUPPORTED_NOISE_LOCATIONS = {
    "after_gate",
    "after_layer",
}


def validate_noise_config(noise_config):
    """Validate and return a normalised inner noise configuration.

    Parameters
    ----------
    noise_config : Mapping
        The contents of the YAML 'noise' section.

    Returns
    -------
    dict
        A validated copy containing type, strength and location.
    """
    if not isinstance(noise_config, Mapping):
        raise ValueError("Noise configuration must be a mapping.")

    required = {"type", "strength", "location"}
    provided = set(noise_config)

    missing = required - provided
    unknown = provided - required

    if missing:
        raise ValueError(
            f"Missing noise configuration fields: {sorted(missing)}"
        )

    if unknown:
        raise ValueError(
            f"Unknown noise configuration fields: "
            f"{sorted(unknown, key=str)}"
        )

    noise_type = noise_config["type"]
    strength = noise_config["strength"]
    location = noise_config["location"]

    if (
        not isinstance(noise_type, str)
        or noise_type not in SUPPORTED_NOISE_TYPES
    ):
        raise ValueError(
            f"Noise type must be one of {sorted(SUPPORTED_NOISE_TYPES)}."
        )

    if isinstance(strength, bool) or not isinstance(strength, Real):
        raise ValueError("Noise strength must be a number.")

    strength = float(strength)

    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("Noise strength must be finite and within [0, 1].")

    if (
        not isinstance(location, str)
        or location not in SUPPORTED_NOISE_LOCATIONS
    ):
        raise ValueError(
            "Noise location must be one of "
            f"{sorted(SUPPORTED_NOISE_LOCATIONS)}."
        )

    if noise_type == "none" and strength != 0.0:
        raise ValueError("Noise type 'none' requires strength 0.0.")

    return {
        "type": noise_type,
        "strength": strength,
        "location": location,
    }