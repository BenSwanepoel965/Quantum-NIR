from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.classification import evaluate_binary_classifier
from src.models.classical.dpmcc import (
    build_dpmcc_model,
    create_dpmcc_spec,
)
from src.training.optimisation import create_classical_optimiser
from src.training.trainer import (
    convert_binary_labels,
    train_classical,
)
from src.utils.io import load_yaml_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EXPERIMENT_CONFIG = (
    PROJECT_ROOT / "configs" / "experiments" / "initial_vqc.yaml"
)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the DPMCC classical comparator."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_EXPERIMENT_CONFIG,
        help=(
            "Path to the experiment YAML file. "
            "Defaults to configs/experiments/initial_vqc.yaml."
        ),
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display Keras training progress.",
    )

    return parser.parse_args()


def validate_experiment_config(
    config: dict[str, Any],
) -> str:
    """Validate the configuration required by this runner.

    Returns
    -------
    str
        The selected classical comparator name.
    """
    required_sections = {
        "experiment",
        "model_parameters",
        "optimisation",
        "training",
        "initialisation",
    }

    missing_sections = required_sections.difference(config)

    if missing_sections:
        raise KeyError(
            "Experiment configuration is missing the following sections: "
            f"{sorted(missing_sections)}."
        )

    experiment = config["experiment"]

    required_experiment_fields = {
        "name",
        "dataset",
        "model",
    }

    missing_fields = required_experiment_fields.difference(experiment)

    if missing_fields:
        raise KeyError(
            "The experiment section is missing the following fields: "
            f"{sorted(missing_fields)}."
        )

    comparator = experiment.get("classical_comparator")

    if comparator is None:
        raise ValueError(
            "This experiment does not specify a classical comparator. "
            "Add 'classical_comparator: dpmcc' to the experiment section."
        )

    if not isinstance(comparator, str):
        raise TypeError(
            "experiment.classical_comparator must be a string or null."
        )

    comparator = comparator.strip().lower()

    if comparator != "dpmcc":
        raise ValueError(
            f"Unsupported classical comparator: {comparator!r}. "
            "The currently supported comparator is 'dpmcc'."
        )

    depth = config["model_parameters"].get("depth")

    if isinstance(depth, bool) or not isinstance(depth, int):
        raise TypeError("model_parameters.depth must be an integer.")

    if depth <= 0:
        raise ValueError("model_parameters.depth must be positive.")

    epochs = config["training"].get("epochs")

    if isinstance(epochs, bool) or not isinstance(epochs, int):
        raise TypeError("training.epochs must be an integer.")

    if epochs <= 0:
        raise ValueError("training.epochs must be positive.")

    return comparator


def load_processed_array(
    dataset: str,
    filename: str,
) -> np.ndarray:
    """Load one processed NumPy array."""
    path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / dataset
        / filename
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Could not find processed data file: {path}\n"
            "Run the data-validation pipeline before this experiment."
        )

    array = np.load(path)

    if array.size == 0:
        raise ValueError(f"The processed array is empty: {path}")

    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"The processed array contains non-finite values: {path}"
        )

    return array


def load_processed_splits(
    dataset: str,
) -> dict[str, np.ndarray]:
    """Load the train, validation and test arrays for a dataset."""
    arrays = {
        "x_train": load_processed_array(dataset, "X_train.npy"),
        "y_train": load_processed_array(dataset, "y_train.npy"),
        "x_validation": load_processed_array(
            dataset,
            "X_val.npy",
        ),
        "y_validation": load_processed_array(
            dataset,
            "y_val.npy",
        ),
        "x_test": load_processed_array(dataset, "X_test.npy"),
        "y_test": load_processed_array(dataset, "y_test.npy"),
    }

    validate_processed_splits(arrays)

    return arrays


def validate_processed_splits(
    arrays: dict[str, np.ndarray],
) -> None:
    """Validate the shapes and labels of the processed splits."""
    split_names = ("train", "validation", "test")

    expected_feature_count: int | None = None

    for split in split_names:
        x = arrays[f"x_{split}"]
        y = arrays[f"y_{split}"]

        if x.ndim != 2:
            raise ValueError(
                f"x_{split} must be two-dimensional; "
                f"received shape {x.shape}."
            )

        if y.ndim == 2 and y.shape[1] == 1:
            arrays[f"y_{split}"] = y.reshape(-1)
            y = arrays[f"y_{split}"]

        if y.ndim != 1:
            raise ValueError(
                f"y_{split} must be one-dimensional; "
                f"received shape {y.shape}."
            )

        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"x_{split} and y_{split} contain different numbers "
                f"of samples: {x.shape[0]} and {y.shape[0]}."
            )

        unique_labels = set(np.unique(y).tolist())

        if not unique_labels.issubset({0, 1}):
            raise ValueError(
                f"y_{split} must use the {{0, 1}} encoding; "
                f"received {sorted(unique_labels)}."
            )

        if expected_feature_count is None:
            expected_feature_count = x.shape[1]
        elif x.shape[1] != expected_feature_count:
            raise ValueError(
                "All dataset splits must have the same number of features."
            )


def count_reference_vqc_parameters(
    n_qubits: int,
    depth: int,
) -> int:
    """Calculate the trainable-parameter count of the reference VQC.

    The current RZ-RY ansatz has two trainable rotation parameters for
    every qubit in every variational layer.
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int):
        raise TypeError("n_qubits must be an integer.")

    if isinstance(depth, bool) or not isinstance(depth, int):
        raise TypeError("depth must be an integer.")

    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")

    if depth <= 0:
        raise ValueError("depth must be positive.")

    rotations_per_qubit = 2

    return rotations_per_qubit * n_qubits * depth


def predict_classical(
    model,
    features: np.ndarray,
) -> np.ndarray:
    """Generate flattened classical-model prediction scores."""
    predictions = model(
        features,
        training=False,
    )

    if hasattr(predictions, "numpy"):
        predictions = predictions.numpy()

    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    ).reshape(-1)

    if predictions.shape[0] != features.shape[0]:
        raise ValueError(
            "The number of predictions does not match the number "
            f"of observations: {predictions.shape[0]} and "
            f"{features.shape[0]}."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError("The model produced non-finite predictions.")

    return predictions


def calculate_generalisation_metrics(
    train_metrics: dict[str, float | int],
    evaluation_metrics: dict[str, float | int],
) -> dict[str, float]:
    """Calculate accuracy and MSE generalisation gaps."""
    return {
        "accuracy_gap": (
            float(train_metrics["accuracy"])
            - float(evaluation_metrics["accuracy"])
        ),
        "mse_gap": (
            float(evaluation_metrics["mse"])
            - float(train_metrics["mse"])
        ),
    }


def print_metric_block(
    title: str,
    metrics: dict[str, float | int],
) -> None:
    """Print one collection of evaluation metrics."""
    print(f"\n{title}")
    print("-" * len(title))

    for name, value in metrics.items():
        formatted_name = name.replace("_", " ").title()

        if isinstance(value, (int, np.integer)):
            print(f"{formatted_name:<36} {int(value)}")
        else:
            print(f"{formatted_name:<36} {float(value):.6f}")


def print_experiment_summary(
    config: dict[str, Any],
    comparator_name: str,
    specification,
    model,
    arrays: dict[str, np.ndarray],
    training_result,
    train_metrics: dict[str, float | int],
    validation_metrics: dict[str, float | int],
    test_metrics: dict[str, float | int],
    validation_gaps: dict[str, float],
    test_gaps: dict[str, float],
) -> None:
    """Print the complete comparator experiment summary."""
    experiment = config["experiment"]

    initial_loss = training_result.history["loss"][0]
    final_loss = training_result.history["loss"][-1]

    print("\n" + "=" * 64)
    print("CLASSICAL COMPARATOR EXPERIMENT")
    print("=" * 64)

    print(f"Experiment:                 {experiment['name']}")
    print(f"Dataset:                    {experiment['dataset']}")
    print(f"Reference model:            {experiment['model']}")
    print(f"Classical comparator:       {comparator_name}")
    print(f"Noise condition:            {experiment.get('noise', 'none')}")

    print("\nDataset")
    print("-" * 64)
    print(f"Training samples:           {arrays['x_train'].shape[0]}")
    print(
        f"Validation samples:         "
        f"{arrays['x_validation'].shape[0]}"
    )
    print(f"Test samples:               {arrays['x_test'].shape[0]}")
    print(f"Input features/qubits:      {specification.n_inputs}")

    print("\nDPMCC architecture")
    print("-" * 64)
    print(f"Reference VQC depth:        {specification.n_dense_layers + 1}")
    print(
        f"Hidden layers:              "
        f"{specification.n_dense_layers}"
    )
    print(f"Hidden width:               {specification.hidden_width}")
    print(f"Output width:               {specification.output_width}")
    print(f"Bias included:              {specification.bias_included}")
    print(f"Target parameters:          {specification.target_parameters}")
    print(f"Actual parameters:          {specification.actual_parameters}")
    print(f"Keras parameter count:      {model.count_params()}")

    print("\nTraining")
    print("-" * 64)
    print(
        f"Optimiser:                  "
        f"{config['optimisation']['name']}"
    )
    print(
        f"Learning rate:              "
        f"{config['optimisation']['learning_rate']}"
    )
    print(f"Epochs:                     {config['training']['epochs']}")
    print(
        f"Initialisation seed:        "
        f"{config['initialisation']['seed']}"
    )
    print(f"Initial loss:               {initial_loss:.6f}")
    print(f"Final loss:                 {final_loss:.6f}")
    print(
        f"Loss decreased:             "
        f"{final_loss < initial_loss}"
    )
    print(
        f"Runtime:                    "
        f"{training_result.runtime_seconds:.3f} seconds"
    )

    print_metric_block("Training metrics", train_metrics)
    print_metric_block("Validation metrics", validation_metrics)
    print_metric_block("Test metrics", test_metrics)
    print_metric_block(
        "Training-to-validation generalisation gaps",
        validation_gaps,
    )
    print_metric_block(
        "Training-to-test generalisation gaps",
        test_gaps,
    )


def main() -> None:
    """Run the DPMCC experiment."""
    arguments = parse_arguments()

    config_path = arguments.config.resolve()

    if not config_path.exists():
        raise FileNotFoundError(
            f"Experiment configuration does not exist: {config_path}"
        )

    config = load_yaml_config(config_path)
    comparator_name = validate_experiment_config(config)

    dataset = config["experiment"]["dataset"]
    arrays = load_processed_splits(dataset)

    n_inputs = arrays["x_train"].shape[1]
    reference_depth = config["model_parameters"]["depth"]

    target_parameters = count_reference_vqc_parameters(
        n_qubits=n_inputs,
        depth=reference_depth,
    )

    specification = create_dpmcc_spec(
        n_input=n_inputs,
        n_output=1,
        reference_depth=reference_depth,
        target_parameters=target_parameters,
        bias_included=True,
    )

    model = build_dpmcc_model(
        dpmcc=specification,
        hidden_activation="tanh",
        output_activation="tanh",
        seed=config["initialisation"]["seed"],
    )

    optimiser = create_classical_optimiser(
        name=config["optimisation"]["name"],
        learning_rate=config["optimisation"]["learning_rate"],
    )

    signed_training_targets = convert_binary_labels(
        arrays["y_train"],
    )

    training_result = train_classical(
        model=model,
        x_train=arrays["x_train"],
        y_train=signed_training_targets,
        optimiser=optimiser,
        epochs=config["training"]["epochs"],
        verbose=arguments.verbose,
    )

    train_predictions = predict_classical(
        model,
        arrays["x_train"],
    )

    validation_predictions = predict_classical(
        model,
        arrays["x_validation"],
    )

    test_predictions = predict_classical(
        model,
        arrays["x_test"],
    )

    train_metrics = evaluate_binary_classifier(
        scores=train_predictions,
        targets=arrays["y_train"],
    )

    validation_metrics = evaluate_binary_classifier(
        scores=validation_predictions,
        targets=arrays["y_validation"],
    )

    test_metrics = evaluate_binary_classifier(
        scores=test_predictions,
        targets=arrays["y_test"],
    )

    validation_gaps = calculate_generalisation_metrics(
        train_metrics=train_metrics,
        evaluation_metrics=validation_metrics,
    )

    test_gaps = calculate_generalisation_metrics(
        train_metrics=train_metrics,
        evaluation_metrics=test_metrics,
    )

    model.summary()

    print_experiment_summary(
        config=config,
        comparator_name=comparator_name,
        specification=specification,
        model=model,
        arrays=arrays,
        training_result=training_result,
        train_metrics=train_metrics,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        validation_gaps=validation_gaps,
        test_gaps=test_gaps,
    )


if __name__ == "__main__":
    main()