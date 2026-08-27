# Noise-Induced Regularisation in Quantum Models

This project investigates whether noise can act as a useful form of regularisation in quantum machine learning. The eventual comparison will focus on variational quantum classifiers (VQCs) and quantum convolutional neural networks (QCNNs) under two broad noise settings:

- **Shifted data noise:** controlled perturbations or distribution shifts applied to the input data.
- **Quantum environment noise:** noise introduced through the simulated quantum execution environment.

The repository is being developed in stages so that the data, quantum circuits, baseline models, noise experiments, and final comparisons remain reproducible. The data pipeline and the first reusable quantum circuit components are now in place.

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

The components form a differentiable end-to-end PennyLane circuit and have been tested with the two-qubit and eight-qubit settings needed by the current datasets. They are reusable circuit primitives; complete trainable VQC and QCNN model classes have not yet been added.

Angle encoding expects its input features to have already been mapped to `[-pi, pi]`. The current general data pipeline uses standard scaling, so the model-building stage will add the final encoding-specific feature mapping before data enters a quantum circuit.

## Project trajectory

The work is organised around the following progression:

1. **Repository and environment setup** - establish dependencies, version-control rules, and the project structure. Complete.
2. **Data pipeline** - configure, load or generate, inspect, preprocess, validate, and save datasets. Complete.
3. **Reusable quantum components** - establish encoding, variational layers, entanglement, measurement, and parameter utilities. Complete.
4. **Baseline quantum models** - assemble and train VQCs and QCNNs without the experimental noise interventions.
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

## Running the tests

Run the complete data and quantum-component test suite from the repository root:

```bash
python -m pytest
```

The tests cover dataset generation and loading, preprocessing and persistence, circuit construction, parameter utilities, valid quantum outputs, and circuit differentiability.

## Configuration

The dataset configurations are located at:

```text
configs/datasets/two_moons.yaml
configs/datasets/htru2.yaml
```

They define dataset metadata, generation or source settings, preprocessing choices, split proportions, random seeds, and output behaviour. Keeping these choices in configuration files makes experiments easier to reproduce and extend.

## Repository structure

```text
Quantum-NIR/
|-- analysis/
|   `-- eda.ipynb                 # Exploratory analysis of both datasets
|-- configs/
|   `-- datasets/                 # Dataset and preprocessing configurations
|-- data/
|   |-- raw/                      # Source datasets
|   |-- processed/                # Generated model-ready arrays (ignored)
|   `-- splits/                   # Generated split indices (ignored)
|-- experiments/
|   `-- 01_data_validation.py     # End-to-end data validation pipeline
|-- src/
|   |-- data/
|   |   |-- loaders.py            # Real-dataset loading and validation
|   |   |-- preprocessing.py      # Splitting, scaling, and validation
|   |   `-- synthetic.py          # Synthetic dataset generation
|   |-- models/
|   |   `-- quantum/
|   |       |-- ansatze.py        # Variational layers and parameter utilities
|   |       `-- encodings.py      # Classical-to-quantum angle encoding
|   `-- utils/
|       `-- io.py                 # YAML and NumPy persistence utilities
|-- tests/
|   |-- test_data.py              # Data-pipeline tests
|   `-- test_quantum_components.py # Quantum circuit-component tests
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Reproducibility

Dataset generation and splitting use fixed seeds from the YAML configurations. Preprocessing is fitted exclusively on the training data to prevent information leakage. The validation script also reruns the preprocessing step and reloads saved outputs to confirm that results are reproducible and persist correctly. Quantum parameters can likewise be initialised reproducibly from an explicit seed and variance.

This README will continue to evolve with the model implementations and experimental results.
