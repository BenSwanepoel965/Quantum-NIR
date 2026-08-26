# Noise-Induced Regularisation in Quantum Models

This project investigates whether noise can act as a useful form of regularisation in quantum machine learning. The eventual comparison will focus on variational quantum classifiers (VQCs) and quantum convolutional neural networks (QCNNs) under two broad noise settings:

- **Shifted data noise:** controlled perturbations or distribution shifts applied to the input data.
- **Quantum environment noise:** noise introduced through the simulated quantum execution environment.

The repository is being developed in stages so that the data, baseline models, noise experiments, and final comparisons remain reproducible. The current branch establishes the data pipeline that later VQC and QCNN experiments will use.

## Current progress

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

## Project trajectory

The work is organised around the following progression:

1. **Repository and environment setup** - establish dependencies, version-control rules, and the project structure.
2. **Data pipeline** - configure, load or generate, inspect, preprocess, validate, and save datasets. This is the current stage.
3. **Baseline quantum models** - implement and evaluate VQCs and QCNNs without the experimental noise interventions.
4. **Noise experiments** - introduce controlled shifted data noise and quantum environment noise.
5. **Regularisation analysis** - compare generalisation, robustness, and model behaviour across architectures and noise conditions.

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

The main dependencies currently include NumPy, pandas, SciPy, scikit-learn, Matplotlib, PennyLane, PyYAML, and Jupyter.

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
|   `-- utils/
|       `-- io.py                 # YAML and NumPy persistence utilities
|-- tests/                        # Automated tests as the project expands
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Reproducibility

Dataset generation and splitting use fixed seeds from the YAML configurations. Preprocessing is fitted exclusively on the training data to prevent information leakage. The validation script also reruns the preprocessing step and reloads saved outputs to confirm that results are reproducible and persist correctly.

This README will continue to evolve with the model implementations and experimental results.
