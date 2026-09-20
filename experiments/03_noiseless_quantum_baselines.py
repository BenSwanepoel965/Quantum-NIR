"""Run the first end-to-end noiseless VQC experiment.

Initial restriction:
    HTRU2 + VQC + no noise + one seed
"""

from pathlib import Path
import sys
from datetime import datetime, timezone
from isoduration import format_duration
import numpy as np

from src.data.preprocessing import map_features_to_angles
from src.training.persistence import create_run_directory, save_metadata
from src.utils.metadata import (
    collect_environment_metadata,
)


# Allow the script to import src/ when executed from experiments/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.models.quantum.ansatze import initialise_parameters
from src.models.quantum.vqc import create_vqc
from src.training.optimisation import create_optimiser
from src.training.trainer import (
    convert_binary_labels,
    predict_batch,
    train,
)
from src.utils.io import load_yaml_config


MODEL_CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "models"
    / "vqc.yaml"
)

EXPERIMENT_CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "experiments"
    / "initial_vqc.yaml"
)

def build_run_metadata(run_id: str,dataset_name: str,x_train: np.ndarray,depth: int,number_of_qubits: int,seed: int,split_seed: int,optimiser,learning_rate: float,epochs: int,device_name: str,diff_method: str,shots: int | None,snapshot_every: int,) -> dict:
    """Build the metadata known before training begins."""

    return {
        "run": {
            "run_id": run_id,
            "status": "running",
            "seed": seed,
            "start_time_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        },
        "dataset": {
            "name": dataset_name,
            "training_samples": int(
                x_train.shape[0]
            ),
            "number_of_features": int(
                x_train.shape[1]
            ),
            "split_seed": split_seed,
        },
        "model": {
            "type": "vqc",
            "qubits": number_of_qubits,
            "depth": depth,
            "encoding": "angle",
            "ansatz": "rz_ry_ring",
            "measurement": "PauliZ(0)",
        },
        "quantum_backend": {
            "device": device_name,
            "differentiation_method": diff_method,
            "shots": shots,
            "noise_type": None,
            "noise_strength": 0.0,
        },
        "training": {
            "optimiser": type(optimiser).__name__,
            "learning_rate": learning_rate,
            "epochs_requested": epochs,
            "snapshot_every": snapshot_every,
            "capture_final_gradient": True,
        },
        "environment": collect_environment_metadata(),
    }


def load_all_data(
    dataset_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the processed data for an experiment."""
    processed_directory = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / dataset_name
    )

    X_train_path = (
        processed_directory
        / "X_train.npy"
    )
    X_val_path = (
        processed_directory
        / "X_val.npy"
    )
    X_test_path = (
        processed_directory
        / "X_test.npy"
    )

    y_train_path = (
        processed_directory
        / "y_train.npy"
    )
    y_val_path = (
        processed_directory
        / "y_val.npy"
    )
    y_test_path = (
        processed_directory
        / "y_test.npy"
    )


    if not X_train_path.exists():
        raise FileNotFoundError(
            f"Processed training features were not found at "
            f"{X_train_path}. Run the data-validation experiment first."
        )

    if not y_train_path.exists():
        raise FileNotFoundError(
            f"Processed training labels were not found at "
            f"{y_train_path}. Run the data-validation experiment first."
        )

    X_train = np.load(X_train_path)
    X_val = np.load(X_val_path)
    X_test = np.load(X_test_path)
    y_train = np.load(y_train_path)
    y_val = np.load(y_val_path)
    y_test = np.load(y_test_path)

    if X_train.ndim != 2:
        raise ValueError(
            "X_train must be a two-dimensional feature matrix."
        )

    if y_train.ndim != 1:
        raise ValueError(
            "y_train must be a one-dimensional label vector."
        )

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            "X_train and y_train must contain the same "
            "number of observations."
        )

    if not np.all(np.isfinite(X_train)):
        raise ValueError(
            "X_train contains non-finite values."
        )

    if not np.all(np.isfinite(y_train)):
        raise ValueError(
            "y_train contains non-finite values."
        )

    X_train, X_val, X_test = map_features_to_angles(X_train, X_val, X_test)

    if np.any(X_train < -np.pi) or np.any(X_train > np.pi):
        raise ValueError(
            "The VQC training features must lie inside "
            "[-pi, pi]. Ensure angle encoding is enabled "
            "during preprocessing."
        )

    return X_train, X_val, X_test, y_train, y_val, y_test


def main() -> None:
    """Execute the initial noiseless VQC training run."""
    print("Running the initial noiseless VQC experiment...")
    model_config = load_yaml_config(
        MODEL_CONFIG_PATH
    )
    experiment_config = load_yaml_config(
        EXPERIMENT_CONFIG_PATH
    )

    print("Loaded model configuration.")

    model_settings = model_config["model"]
    experiment_settings = experiment_config["experiment"]
    model_parameters = experiment_config["model_parameters"]
    initialisation = experiment_config["initialisation"]
    optimisation = experiment_config["optimisation"]
    training = experiment_config["training"]

    dataset_name = experiment_settings["dataset"]
    model_name = experiment_settings["model"]
    noise_name = experiment_settings["noise"]

    if model_name != model_settings["name"]:
        raise ValueError(
            "The experiment model does not match the loaded "
            "model configuration."
        )

    if noise_name not in {"none", "noiseless"}:
        raise ValueError(
            "This experiment script currently supports only "
            "noiseless execution."
        )

    X_train, X_val, X_test, y_train, y_val, y_test = load_all_data(
        dataset_name
    )

    y_train_quantum = convert_binary_labels(
        y_train
    )

    y_test_quantum = convert_binary_labels(
        y_test
    )

    print("Dataset loaded and preprocessed.")

    n_qubits = X_test.shape[1]
    depth = model_parameters["depth"]
    print(f"Number of qubits: {n_qubits}")
    print(f"Depth: {depth}")
    output_wire = model_settings["output_wire"]

    seed = initialisation["seed"]
    variance = initialisation["variance"]

    optimizer_name = optimisation["name"]
    learning_rate = optimisation["learning_rate"]
    epochs = training["epochs"]

    initial_parameters = initialise_parameters(
        depth=depth,
        n_qubits=n_qubits,
        seed=seed,
        variance=variance,
    )

    vqc = create_vqc(
        n_qubits=n_qubits,
        output_wire=output_wire,
    )

    print("Variational quantum circuit created.")

    optimiser = create_optimiser(
        name=optimizer_name,
        learning_rate=learning_rate,
    )

    print("Optimiser created.")

    run_id = (
        f"{dataset_name}_vqc_"
        f"depth{depth}_seed{seed}"
    )

    run_directory = create_run_directory(
        base_directory="results",
        run_id=run_id,
    )

    metadata = build_run_metadata(
        run_id=run_id,
        dataset_name=dataset_name,
        x_train=X_test,
        depth=depth,
        number_of_qubits=n_qubits,
        seed=seed,
        split_seed=initialisation["split_seed"],
        optimiser=optimiser,
        learning_rate=learning_rate,
        epochs=epochs,
        device_name=model_settings["device"],
        diff_method=model_settings["diff_method"],
        shots=model_settings["shots"],
        snapshot_every=training["snapshot_every"],
    )

    save_metadata(
        run_directory=run_directory,
        metadata=metadata,
    )

    result = train(
        model=vqc,
        weights=initial_parameters,
        x_train=X_test,
        y_train=y_test_quantum,
        optimiser=optimiser,
        epochs=epochs,
        verbose=True,
        log_every=10,
    )

    metadata["run"]["status"] = "completed"
    save_metadata(run_directory, metadata)

    print("Training completed.")

    initial_loss = result.history["loss"][0]
    final_loss = result.history["loss"][-1]

    parameters_changed = not np.allclose(
        np.asarray(result.weights),
        np.asarray(initial_parameters),
    )

    final_predictions = predict_batch(
        vqc,
        result.weights,
        X_test,
    )

    predicted_labels = np.where(
        np.asarray(final_predictions) >= 0.0,
        1.0,
        -1.0,
    )

    training_accuracy = np.mean(
        predicted_labels
        == np.asarray(y_test_quantum)
    )

    print()
    print("Initial noiseless VQC experiment")
    print("this time using a lightning.qubit device with the adjoint differentiation method")
    print("using the test dataset to train on in this scenario to investigate the speed up of using a smaller dataset: 60% -> 20%")
    print("--------------------------------")
    print(f"Dataset:                                {dataset_name}")
    print(f"Model:                                  {model_name}")
    print(f"Noise:                                  {noise_name}")
    print(f"Training (from test set) samples:       {X_test.shape[0]}")
    print(f"Number of features:                     {X_test.shape[1]}")
    print(f"Number of qubits:                       {n_qubits}")
    print(f"Circuit depth:                          {depth}")
    print(f"Parameter count:                        {result.weights.size}")
    print(f"Initialisation seed:                    {seed}")
    print(f"Initial variance:                       {variance}")
    print(f"Optimizer:                              {optimizer_name}")
    print(f"Learning rate:                          {learning_rate}")
    print(f"Epochs:                                 {epochs}")
    print(f"Initial loss:                           {initial_loss:.6f}")
    print(f"Final loss:                             {final_loss:.6f}")
    print(f"Training accuracy:                      {training_accuracy:.4f}")
    print(f"Parameters changed:                     {parameters_changed}")
    print(f"Loss decreased:                         {final_loss < initial_loss}")
    print()


if __name__ == "__main__":
    main()