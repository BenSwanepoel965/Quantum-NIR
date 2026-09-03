"""Tests for the depth-and-parameter-matched classical comparator."""

import keras
import numpy as np
import pytest
from keras import layers

from src.models.classical.dpmcc import (
    DPMCC,
    build_dpmcc_model,
    count_dpmcc_parameters,
    create_dpmcc_spec,
    determine_hidden_width,
)


def make_dpmcc(
    *,
    n_inputs: int = 2,
    n_dense_layers: int = 2,
    hidden_width: int = 2,
    output_width: int = 1,
    bias_included: bool = True,
    target_parameters: int = 9,
    actual_parameters: int = 9,
) -> DPMCC:
    """Construct a DPMCC specification for testing."""
    return DPMCC(
        n_inputs=n_inputs,
        n_dense_layers=n_dense_layers,
        hidden_width=hidden_width,
        output_width=output_width,
        bias_included=bias_included,
        target_parameters=target_parameters,
        actual_parameters=actual_parameters,
    )


# ---------------------------------------------------------------------------
# Parameter-counting tests
# ---------------------------------------------------------------------------


def test_count_parameters_depth_one_with_bias() -> None:
    """A depth-one model is a direct input-to-output transformation."""
    specification = make_dpmcc(
        n_inputs=8,
        n_dense_layers=0,
        hidden_width=0,
        output_width=1,
        bias_included=True,
        target_parameters=16,
        actual_parameters=9,
    )

    # Eight input weights and one output bias
    assert count_dpmcc_parameters(specification) == 9


def test_count_parameters_depth_one_without_bias() -> None:
    specification = make_dpmcc(
        n_inputs=8,
        n_dense_layers=0,
        hidden_width=0,
        output_width=1,
        bias_included=False,
        target_parameters=16,
        actual_parameters=8,
    )

    assert count_dpmcc_parameters(specification) == 8


def test_count_parameters_depth_two_with_bias() -> None:
    specification = make_dpmcc(
        n_inputs=2,
        n_dense_layers=1,
        hidden_width=2,
        output_width=1,
        bias_included=True,
        target_parameters=8,
        actual_parameters=9,
    )

    # Input -> hidden: (2 * 2) + 2 = 6
    # Hidden -> output: (2 * 1) + 1 = 3
    assert count_dpmcc_parameters(specification) == 9


def test_count_parameters_depth_two_without_bias() -> None:
    specification = make_dpmcc(
        n_inputs=2,
        n_dense_layers=1,
        hidden_width=2,
        output_width=1,
        bias_included=False,
        target_parameters=6,
        actual_parameters=6,
    )

    # Input -> hidden: 2 * 2 = 4
    # Hidden -> output: 2 * 1 = 2
    assert count_dpmcc_parameters(specification) == 6


def test_count_parameters_depth_three_with_bias() -> None:
    specification = make_dpmcc(
        n_inputs=3,
        n_dense_layers=2,
        hidden_width=2,
        output_width=1,
        bias_included=True,
        target_parameters=17,
        actual_parameters=17,
    )

    # Input -> hidden 1: (3 * 2) + 2 = 8
    # Hidden 1 -> hidden 2: (2 * 2) + 2 = 6
    # Hidden 2 -> output: (2 * 1) + 1 = 3
    assert count_dpmcc_parameters(specification) == 17


def test_count_parameters_depth_three_without_bias() -> None:
    specification = make_dpmcc(
        n_inputs=3,
        n_dense_layers=2,
        hidden_width=2,
        output_width=1,
        bias_included=False,
        target_parameters=12,
        actual_parameters=12,
    )

    # Input -> hidden 1: 3 * 2 = 6
    # Hidden 1 -> hidden 2: 2 * 2 = 4
    # Hidden 2 -> output: 2 * 1 = 2
    assert count_dpmcc_parameters(specification) == 12


# ---------------------------------------------------------------------------
# Hidden-width selection tests
# ---------------------------------------------------------------------------


def test_determine_hidden_width_exact_match() -> None:
    hidden_width, actual_parameters = determine_hidden_width(
        n_inputs=2,
        n_dense_layers=1,
        output_width=1,
        target_parameters=9,
        bias_included=True,
    )

    assert hidden_width == 2
    assert actual_parameters == 9


def test_determine_hidden_width_selects_closest_larger_model() -> None:
    hidden_width, actual_parameters = determine_hidden_width(
        n_inputs=2,
        n_dense_layers=1,
        output_width=1,
        target_parameters=8,
        bias_included=True,
    )

    # Width 1 gives 5 parameters.
    # Width 2 gives 9 parameters and is closer to 8.
    assert hidden_width == 2
    assert actual_parameters == 9


def test_determine_hidden_width_selects_closest_smaller_model() -> None:
    hidden_width, actual_parameters = determine_hidden_width(
        n_inputs=2,
        n_dense_layers=1,
        output_width=1,
        target_parameters=6,
        bias_included=True,
    )

    # Width 1 gives 5 parameters.
    # Width 2 gives 9 parameters.
    assert hidden_width == 1
    assert actual_parameters == 5


def test_determine_hidden_width_prefers_smaller_width_on_tie() -> None:
    hidden_width, actual_parameters = determine_hidden_width(
        n_inputs=2,
        n_dense_layers=1,
        output_width=1,
        target_parameters=7,
        bias_included=True,
    )

    # Width 1 gives 5 parameters.
    # Width 2 gives 9 parameters.
    # Both differ from the target by 2.
    assert hidden_width == 1
    assert actual_parameters == 5


def test_determine_hidden_width_handles_depth_one() -> None:
    hidden_width, actual_parameters = determine_hidden_width(
        n_inputs=8,
        n_dense_layers=0,
        output_width=1,
        target_parameters=16,
        bias_included=True,
    )

    # There is no hidden layer whose width can be adjusted.
    assert hidden_width == 0
    assert actual_parameters == 9


# ---------------------------------------------------------------------------
# Specification-construction tests
# ---------------------------------------------------------------------------


def test_create_dpmcc_specification_exact_match() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=2,
        target_parameters=9,
        bias_included=True,
    )

    assert isinstance(specification, DPMCC)
    assert specification.n_inputs == 2
    assert specification.n_dense_layers == 1
    assert specification.hidden_width == 2
    assert specification.output_width == 1
    assert specification.bias_included is True
    assert specification.target_parameters == 9
    assert specification.actual_parameters == 9


def test_create_dpmcc_specification_closest_match() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=2,
        target_parameters=8,
        bias_included=True,
    )

    assert specification.target_parameters == 8
    assert specification.actual_parameters == 9
    assert specification.hidden_width == 2


def test_create_depth_one_dpmcc_specification() -> None:
    specification = create_dpmcc_spec(
        n_input=8,
        n_output=1,
        reference_depth=1,
        target_parameters=16,
        bias_included=True,
    )

    assert specification.n_dense_layers == 0
    assert specification.hidden_width == 0
    assert specification.target_parameters == 16
    assert specification.actual_parameters == 9


@pytest.mark.parametrize(
    "n_inputs, depth, target_parameters",
    [
        (2, 1, 4),
        (2, 2, 8),
        (2, 3, 12),
        (8, 1, 16),
        (8, 2, 32),
        (8, 3, 48),
    ],
)
def test_specification_actual_count_matches_counting_function(
    n_inputs: int,
    depth: int,
    target_parameters: int,
) -> None:
    specification = create_dpmcc_spec(
        n_input=n_inputs,
        n_output=1,
        reference_depth=depth,
        target_parameters=target_parameters,
        bias_included=True,
    )

    assert (
        count_dpmcc_parameters(specification)
        == specification.actual_parameters
    )


# ---------------------------------------------------------------------------
# Keras model-construction tests
# ---------------------------------------------------------------------------


def test_build_dpmcc_returns_keras_model() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=2,
        target_parameters=8,
        bias_included=True,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        seed=42,
    )

    assert isinstance(model, keras.Model)


def test_built_model_parameter_count_matches_specification() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=3,
        target_parameters=12,
        bias_included=True,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        seed=42,
    )

    assert model.count_params() == specification.actual_parameters


def test_built_model_has_correct_number_of_dense_layers() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=3,
        target_parameters=12,
        bias_included=True,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        seed=42,
    )

    dense_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, layers.Dense)
    ]

    assert len(dense_layers) == 3


def test_depth_one_model_has_only_output_dense_layer() -> None:
    specification = create_dpmcc_spec(
        n_input=8,
        n_output=1,
        reference_depth=1,
        target_parameters=16,
        bias_included=True,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        seed=42,
    )

    dense_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, layers.Dense)
    ]

    assert len(dense_layers) == 1
    assert dense_layers[0].name == "prediction"
    assert model.count_params() == 9


def test_built_model_has_correct_input_and_output_shapes() -> None:
    specification = create_dpmcc_spec(
        n_input=8,
        n_output=1,
        reference_depth=2,
        target_parameters=32,
        bias_included=True,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        seed=42,
    )

    assert model.input_shape == (None, 8)
    assert model.output_shape == (None, 1)


def test_model_prediction_shape_and_values() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=2,
        target_parameters=8,
        bias_included=True,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        hidden_activation="tanh",
        output_activation="tanh",
        seed=42,
    )

    features = np.array(
        [
            [0.0, 0.0],
            [0.5, -0.5],
            [-1.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )

    predictions = model(
        features,
        training=False,
    ).numpy()

    assert predictions.shape == (4, 1)
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions >= -1.0)
    assert np.all(predictions <= 1.0)


def test_depth_one_model_generates_valid_predictions() -> None:
    specification = create_dpmcc_spec(
        n_input=8,
        n_output=1,
        reference_depth=1,
        target_parameters=16,
        bias_included=True,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        output_activation="tanh",
        seed=42,
    )

    features = np.zeros(
        shape=(5, 8),
        dtype=np.float32,
    )

    predictions = model(
        features,
        training=False,
    ).numpy()

    assert predictions.shape == (5, 1)
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions >= -1.0)
    assert np.all(predictions <= 1.0)


def test_model_initialisation_is_reproducible() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=3,
        target_parameters=12,
        bias_included=True,
    )

    first_model = build_dpmcc_model(
        dpmcc=specification,
        seed=42,
    )

    second_model = build_dpmcc_model(
        dpmcc=specification,
        seed=42,
    )

    first_weights = first_model.get_weights()
    second_weights = second_model.get_weights()

    assert len(first_weights) == len(second_weights)

    for first, second in zip(
        first_weights,
        second_weights,
        strict=True,
    ):
        np.testing.assert_allclose(first, second)


def test_build_model_respects_bias_setting() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=2,
        target_parameters=6,
        bias_included=False,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        seed=42,
    )

    dense_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, layers.Dense)
    ]

    assert all(layer.use_bias is False for layer in dense_layers)
    assert model.count_params() == specification.actual_parameters


# ---------------------------------------------------------------------------
# Invalid-construction tests
# ---------------------------------------------------------------------------


def test_build_model_rejects_non_dpmcc_object() -> None:
    with pytest.raises(TypeError):
        build_dpmcc_model(
            dpmcc="not a DPMCC",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "activation",
    [
        "not_an_activation",
        "invalid_function",
    ],
)
def test_build_model_rejects_invalid_hidden_activation(
    activation: str,
) -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=2,
        target_parameters=8,
        bias_included=True,
    )

    with pytest.raises(ValueError):
        build_dpmcc_model(
            dpmcc=specification,
            hidden_activation=activation,
            seed=42,
        )


def test_build_model_rejects_invalid_output_activation() -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=2,
        target_parameters=8,
        bias_included=True,
    )

    with pytest.raises(ValueError):
        build_dpmcc_model(
            dpmcc=specification,
            output_activation="not_an_activation",
            seed=42,
        )


@pytest.mark.parametrize(
    "invalid_seed",
    [
        True,
        False,
        1.5,
        "42",
    ],
)
def test_build_model_rejects_invalid_seed(
    invalid_seed,
) -> None:
    specification = create_dpmcc_spec(
        n_input=2,
        n_output=1,
        reference_depth=2,
        target_parameters=8,
        bias_included=True,
    )

    with pytest.raises(TypeError):
        build_dpmcc_model(
            dpmcc=specification,
            seed=invalid_seed,
        )


def test_build_model_detects_parameter_count_mismatch() -> None:
    specification = make_dpmcc(
        n_inputs=2,
        n_dense_layers=2,
        hidden_width=2,
        output_width=1,
        bias_included=True,
        target_parameters=9,
        actual_parameters=999,
    )

    with pytest.raises(
        RuntimeError,
        match="parameter count does not match",
    ):
        build_dpmcc_model(
            dpmcc=specification,
            seed=42,
        )