# Noise-Induced Regularisation in Quantum Models

This project investigates whether noise can act as a useful form of regularisation in quantum machine learning. The eventual comparison will focus on variational quantum classifiers (VQCs) and quantum convolutional neural networks (QCNNs) under two broad noise settings:

- **Shifted data noise:** controlled perturbations or distribution shifts applied to the input data.
- **Quantum environment noise:** noise introduced through the simulated quantum execution environment.

The repository is being developed in stages so that the data, quantum circuits, baseline models, noise experiments, and final comparisons remain reproducible. The data pipeline, reusable quantum circuit components, and the first noiseless VQC training workflow are now in place.

## Current progress

### Data pipeline

The project currently supports two binary-classification datasets:

- **Two moons:** a configurable synthetic dataset used for simple visual and modelling experiments.
- **HTRU2:** a real-world pulsar-candidate dataset with eight numerical features and an imbalanced target distribution.

Dataset behaviour is controlled through YAML files in `configs/datasets/`. The implemented pipeline can:

- Generate the two-moons dataset or load HTRU2 from disk.
- Validate dataset shapes, labels, classes, and finite values.
- Create reproducible, stratified training, validation, and test splits.
- Fit preprocessing only on the training set and apply it to the other splits.
- Use standard scaling, min-max scaling, or no scaling.
- Optionally map features into `[-pi, pi]` for quantum angle encoding, using limits fitted only on the training data.
- Save and reload processed NumPy arrays and their original split indices.
- Check split integrity, class proportions, standardisation, reproducibility, and saved outputs.

Both current configurations use a reproducible 60/20/20 train-validation-test split and standard scaling.

### Quantum circuit components

The first PennyLane-based building blocks for the quantum models are implemented in `src/models/quantum/`. They include:

- Angle encoding with one classical feature per qubit using Y-axis rotations.
- Trainable RZ-RY rotations on every qubit.
- Nearest-neighbour CNOT entanglement with a periodic ring connection for circuits of three or more qubits.
- A repeatable variational ansatz whose depth is controlled by its parameter tensor.
- Parameter-shape and parameter-count utilities.
- Seeded parameter initialisation from a zero-mean normal distribution.
- A local Pauli-Z expectation value for model output.

The components form a differentiable end-to-end PennyLane circuit and have been tested with the two-qubit and eight-qubit settings needed by the current datasets.

Angle encoding expects its input features to have already been mapped to `[-pi, pi]`. This mapping is now available as an optional preprocessing step. It uses the training split's feature limits for every split, clips out-of-range validation and test values by default, handles constant features, and avoids leaking information from later splits.

### Noiseless VQC and training

A configurable VQC is now implemented in `src/models/quantum/vqc.py`. It assembles the angle encoder, repeated variational ansatz, and Pauli-Z output measurement into a differentiable PennyLane QNode. The implementation supports a supplied PennyLane device, validates qubit and wire settings, and works with both pure-state and mixed-state simulators.

The initial training software adds:

- Conversion of binary labels from `{0, 1}` to the quantum output convention `{-1, 1}`.
- Batched model prediction and mean-squared-error loss.
- Adam, gradient-descent, momentum, and RMSProp optimisers.
- Reproducible training from seeded initial parameters.
- Loss history, per-epoch timing, total runtime, progress logging, and estimated time remaining.
- A structured training result containing the final weights, history, and runtime.

The first end-to-end baseline runner is configured for the two-moons dataset, a depth-two VQC, Adam optimisation, 100 epochs, one seed, and noiseless simulation. It currently reports training loss, training accuracy, and basic optimisation checks.

A separate overfit diagnostic deliberately trains the standard VQC on a deterministic, balanced subset containing two samples from each two-moons class. Its purpose is to confirm that the complete model and training pipeline has enough capacity to fit a very small dataset, rather than to measure generalisation. It compares tiny-set and test performance, reports the accuracy and loss gaps, and plots the training-loss curve. Broader validation/test evaluation, repeated seeds, saved experiment results, QCNN training, and noise interventions remain later work.

## Project trajectory

The work is organised around the following progression:

1. **Repository and environment setup** - establish dependencies, version-control rules, and the project structure. Complete.
2. **Data pipeline** - configure, load or generate, inspect, preprocess, validate, and save datasets. Complete.
3. **Reusable quantum components** - establish encoding, variational layers, entanglement, measurement, and parameter utilities. Complete.
4. **Baseline quantum models** - assemble and train VQCs and QCNNs without the experimental noise interventions. The initial noiseless VQC workflow is implemented; broader VQC evaluation and the QCNN remain in progress.
5. **Noise experiments** - introduce controlled shifted data noise and quantum environment noise.
6. **Regularisation analysis** - compare generalisation, robustness, and model behaviour across architectures and noise conditions.

The later stages are planned work and will be documented as they are implemented.

## Setup

Create and activate a virtual environment from the repository root. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The main dependencies currently include NumPy, pandas, SciPy, scikit-learn, Matplotlib, PennyLane, PyYAML, Jupyter, and pytest.

## Running the data pipeline

From the repository root, run:

```bash
python experiments/01_data_validation.py
```

This validates both supported datasets, preprocesses them, and writes generated arrays to:

```text
data/processed/<dataset>/
data/splits/<dataset>/
```

These directories are excluded from version control because they can be recreated by running the validation script. The raw HTRU2 data is expected at `data/raw/htru2/HTRU_2.csv`, as specified in its configuration.

Exploratory data analysis for both datasets is available in `analysis/eda.ipynb`. Start Jupyter with:

```bash
jupyter notebook
```

## Running the initial noiseless VQC

First generate the processed data with the data-validation script. The runner verifies that the resulting features lie in the `[-pi, pi]` interval required by angle encoding, then run:

```bash
python experiments/03_noiseless_quantum_baselines.py
```

The initial experiment reads `configs/models/vqc.yaml` and `configs/experiments/initial_vqc.yaml`. These files control the circuit output, ansatz depth, optimiser, learning rate, epoch count, parameter variance, and random seed.

### Running the VQC overfit diagnostic

After generating the processed two-moons data, run:

```bash
python experiments/03_vqc_overfit_check.py
```

This diagnostic trains a depth-three VQC for 400 epochs on four balanced observations. It evaluates the trained model on both the tiny training subset and the full test split, checks for the expected generalisation gap, and displays the loss history. A successful overfit check is an implementation diagnostic only and is not evidence of good model generalisation.

## Running the tests

Run the complete data and quantum-component test suite from the repository root:

```bash
python -m pytest
```

The tests cover dataset generation and loading, preprocessing and persistence, feature-to-angle mapping, circuit construction, VQC behaviour, parameter utilities, optimisation, training, valid quantum outputs, and differentiability. The current suite contains 136 passing tests.

## Configuration

Configuration is divided by responsibility:

```text
configs/datasets/two_moons.yaml
configs/datasets/htru2.yaml
configs/models/vqc.yaml
configs/experiments/initial_vqc.yaml
```

The dataset files define metadata, generation or source settings, preprocessing choices, split proportions, random seeds, and output behaviour. The model file defines the VQC architecture, while the experiment file connects the dataset and model to training, optimisation, and initialisation settings. Keeping these choices in configuration files makes experiments easier to reproduce and extend.

## Repository structure

```text
Quantum-NIR/
|-- analysis/
|   `-- eda.ipynb                 # Exploratory analysis of both datasets
|-- configs/
|   |-- datasets/                 # Dataset and preprocessing configurations
|   |-- experiments/              # End-to-end experiment settings
|   `-- models/                   # Quantum model configurations
|-- data/
|   |-- raw/                      # Source datasets
|   |-- processed/                # Generated model-ready arrays (ignored)
|   `-- splits/                   # Generated split indices (ignored)
|-- experiments/
|   |-- 01_data_validation.py     # End-to-end data validation pipeline
|   |-- 03_noiseless_quantum_baselines.py # Initial VQC training run
|   `-- 03_vqc_overfit_check.py   # Tiny-dataset overfit diagnostic
|-- src/
|   |-- data/
|   |   |-- loaders.py            # Real-dataset loading and validation
|   |   |-- preprocessing.py      # Splitting, scaling, and validation
|   |   `-- synthetic.py          # Synthetic dataset generation
|   |-- models/
|   |   `-- quantum/
|   |       |-- ansatze.py        # Variational layers and parameter utilities
|   |       |-- encodings.py      # Classical-to-quantum angle encoding
|   |       `-- vqc.py            # Configurable PennyLane VQC
|   |-- training/
|   |   |-- optimisation.py       # PennyLane optimiser construction
|   |   `-- trainer.py            # Prediction, loss, and training loop
|   `-- utils/
|       `-- io.py                 # YAML and NumPy persistence utilities
|-- tests/
|   |-- test_data.py              # Data-pipeline tests
|   |-- test_models.py            # VQC model tests
|   |-- test_quantum_components.py # Circuit-component tests
|   `-- test_training.py          # Optimisation and training tests
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Reproducibility

Dataset generation and splitting use fixed seeds from the YAML configurations. Scaling and angle mapping are fitted exclusively on the training data to prevent information leakage. The validation script also reruns preprocessing and reloads saved outputs to confirm that results are reproducible and persist correctly. Quantum parameters can likewise be initialised reproducibly from an explicit seed and variance, and identical initial conditions produce repeatable training behaviour.

This README will continue to evolve with the model implementations and experimental results.
