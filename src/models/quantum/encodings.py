"""Quantum data-encoding operations."""

from collections.abc import Sequence
from typing import Any

import pennylane as qml


def angle_encoding(features: Any, wires: Sequence[Any]) -> None:
    """Encode one classical feature per qubit using RY rotations.

    Each feature is interpreted as a rotation angle:

        features[q] -> RY(features[q]) on wires[q]

    Features must be preprocessed into the interval [-pi, pi] before this
    function is called. No scaling is performed here.

    Args:
        features: One-dimensional array-like object containing one feature
            per qubit.
        wires: Ordered sequence of qubit labels on which to encode the
            features.

    Raises:
        ValueError: If ``features`` is not one-dimensional, ``wires`` is
            empty, or the number of features does not equal the number of
            wires.
    """
    wire_sequence = tuple(wires)

    if not wire_sequence:
        raise ValueError("At least one wire is required for angle encoding.")

    if qml.math.ndim(features) != 1:
        raise ValueError(
            "Angle encoding requires a one-dimensional feature vector; "
            f"received shape {qml.math.shape(features)}."
        )

    n_features = qml.math.shape(features)[0]
    n_wires = len(wire_sequence)

    if n_features != n_wires:
        raise ValueError(
            "Angle encoding requires one feature per qubit; "
            f"received {n_features} features and {n_wires} wires."
        )

    qml.AngleEmbedding(
        features=features,
        wires=wire_sequence,
        rotation="Y",
    )