# Noise-Induced Regularisation in Quantum Models

This project investigates whether noise can act as a useful form of regularisation in quantum machine learning. The eventual comparison will focus on variational quantum classifiers (VQCs) and quantum convolutional neural networks (QCNNs) under two broad noise settings:

- **Shifted data noise:** controlled perturbations or distribution shifts applied to the input data.
- **Quantum environment noise:** noise introduced through the simulated quantum execution environment.

The repository is being developed in stages so that the data, classical and quantum baselines, noise experiments, and final comparisons remain reproducible. The data pipeline, reusable quantum circuits, parameter-matched classical comparator, evaluation infrastructure and two HTRU2 noiseless studies are in place. The overfitting exploration has identified 20-observation training sets at VQC depths 4 and 5 as the starting regime for a noise pilot. Noise interventions and QCNNs remain planned work.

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

Both dataset-pipeline configurations use a reproducible 60/20/20 train-validation-test split and standard scaling. The later HTRU2 studies use their own explicitly sized splits from raw data, described below.

### Classical comparator

The classical contextualisation phase introduces a dense parameter-matched classical comparator (DPMCC) built with TensorFlow/Keras. It provides a conventional neural-network reference against which the noiseless and noisy quantum models can later be interpreted.

The DPMCC is derived from the selected VQC experiment rather than assigned an unrelated architecture. It:

- Uses the processed dataset's feature count as its input width.
- Derives its number of hidden layers from the reference VQC depth.
- Dynamically selects the hidden width closest to the VQC's trainable-parameter count.
- Verifies the calculated parameter count against the constructed Keras model.
- Uses seeded Glorot initialisation and tanh activations, including a single tanh output compatible with the VQC's `[-1, 1]` prediction range.
- Reuses the experiment's optimiser, learning rate, epoch count, and initialisation seed.

The comparator is trained on the same processed training split and evaluated on the training, validation, and test splits. Shared evaluation utilities report confusion counts, accuracy, precision, recall/sensitivity, specificity, F1 score, balanced accuracy, ROC-AUC, average precision, Matthews correlation coefficient, and mean-squared error. Training-to-validation and training-to-test accuracy and loss gaps are also reported to contextualise generalisation.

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

A configurable VQC is now implemented in `src/models/quantum/vqc.py`. It assembles the angle encoder, repeated variational ansatz, and Pauli-Z output measurement into a differentiable PennyLane QNode. The current noiseless default uses PennyLane's `lightning.qubit` simulator with adjoint differentiation for faster execution, while still allowing a compatible device with the correct wire count to be supplied.

The initial training software adds:

- Conversion of binary labels from `{0, 1}` to the quantum output convention `{-1, 1}`.
- Dataset prediction through per-observation circuit calls and mean-squared-error loss.
- Adam, gradient-descent, momentum, and RMSProp optimisers.
- Reproducible training from seeded initial parameters.
- Loss history, per-epoch timing, total runtime, progress logging, and estimated time remaining.
- A structured training result containing the final weights, history, and runtime.

The earlier `03_noiseless_quantum_baselines.py` diagnostic configuration targets HTRU2 with a depth-seven VQC, Adam optimisation, 100 epochs, one seed, and noiseless simulation. As a temporary runtime investigation, the runner trains on the smaller test partition rather than the full training partition and reports loss, accuracy, parameter changes, and basic optimisation checks. This speed-focused run is not treated as a final generalisation experiment.

A separate overfit diagnostic deliberately trains the standard VQC on a deterministic, balanced subset containing two samples from each two-moons class. Its purpose is to confirm that the complete model and training pipeline has enough capacity to fit a very small dataset, rather than to measure generalisation. It compares tiny-set and test performance, reports the accuracy and loss gaps, and plots the training-loss curve. Multi-seed HTRU2 studies and integration of monitoring/persistence are now implemented in the newer experiment runners. QCNN training and noise interventions remain later work.

### Evaluation and experiment tracking

This phase adds the first dedicated infrastructure for analysing generalisation, trainability, and repeatability across future experimental runs.

Generalisation utilities now support:

- Training-to-test accuracy and loss gaps.
- Signed prediction margins and their distribution summaries.
- Aggregation of metrics across runs using means, medians, standard deviations, ranges, and approximate 95% confidence intervals.
- Prediction-score and class-assignment stability across seeds.
- Paired comparisons between matched seeds, including improvement, worsening, and tie fractions.

Trainability utilities now measure gradient norms, RMS values, magnitudes, extrema, and variance; parameter-update magnitudes; loss reduction and per-epoch progress; and convergence or plateau behaviour. The quantum training loop records gradient and update histories, can retain selected full training snapshots, and can capture the final gradient.

The persistence layer provides atomic saving for histories, snapshots, checkpoints, and JSON metadata. Checkpoints contain model parameters, optimiser state, completed epoch, training history, and Python and NumPy random states so a trusted run can be resumed. Environment metadata records Python, platform, package versions, the Git commit and branch, and the working-tree status. Older run artefacts use `results/<run_id>/`; the HTRU2 studies use `experiments/results/<experiment>/`. Generated results remain excluded from version control.

### Completed HTRU2 studies and interpretation

The preserved initial study uses `experiments/05_initial_noiseless_data.py`, `configs/experiments/initial_noiseless_data.yaml`, and `analysis/05_initial_noiseless_analysis.ipynb`. Its saved 25-run study compares depths 1?5 and five initialisation seeds for 400 epochs, with one fixed 50/200/200 train/validation/test split. It uses the legacy `train_old()` workflow. The training set contains five pulsars; each held-out set contains 18.

The dedicated exploration uses `experiments/05_overfitting_exploration.py`, `configs/experiments/overfitting_exploration.yaml`, and `analysis/05_overfitting_exploration.ipynb`. Its completed 54-run screening study combines:

- Training sizes 20, 50 and 100.
- Depths 3, 4 and 5.
- Three training-sample seeds and two model-initialisation seeds.
- 200 epochs, Adam at learning rate 0.02, eight qubits, analytic `lightning.qubit` execution and adjoint differentiation.
- Fixed validation and test sets of 200 observations each.

Both studies load raw HTRU2 directly. Each training subset fits its own standard scaler; scaled values are clipped to `[-3, 3]` and multiplied by `pi/3`. This differs from the general data pipeline's optional feature-limit angle mapping. No held-out observations fit preprocessing.

In the exploration, `split_seed` reserves disjoint holdouts once, `training_sample_seeds` select stratified subsets from the remaining pool, and model `seeds` initialise circuit parameters. Every training subset is reused across depths and initialisations. The holdout indices stay fixed, although their transformed values depend on the training-fitted scaler.

Measured results, recorded 2 October 2026:

| Study / setting | Mean train balanced accuracy | Mean validation balanced accuracy | Mean train MSE | Mean validation MSE |
|---|---:|---:|---:|---:|
| Initial, n=50, depth 4 | 95.3% | 64.1% | 0.117 | 0.253 |
| Initial, n=50, depth 5 | 98.0% | 75.9% | 0.044 | 0.171 |
| Exploration, n=20, depth 4 | 100.0% | 79.7% | 0.079 | 0.274 |
| Exploration, n=20, depth 5 | 100.0% | 84.6% | 0.076 | 0.243 |

Exploration means use six runs per setting. Both n=20 architectures perfectly classify training observations in every run. Depth 5 has the more consistent validation outcomes; depth 4 has clearer examples of validation deterioration during continued training. The 50/100-observation exploration settings have not demonstrated similarly strong training fit within 200 epochs. Study results are not direct controlled comparisons: budgets and selected training samples differ.

The notebooks contain detailed dated Markdown interpretation beside tables/plots, including class imbalance, seed variability, loss-gap signs, epoch alignment, runtime limits and next-step decisions. Accuracy alone is insufficient: n=20 contains only two training pulsars, while each holdout contains 18. Repeated initialisations on shared holdouts do not provide independent population-level replication. Test results are descriptive and should not select future noise settings.

**Current decision:** proceed to a noise pilot with **n=20, depths 4 and 5, and 200 epochs**. A separate blanket 400-epoch baseline sweep is not required. Extend selected matched noisy/noiseless pairs only if trajectories warrant it. Define the first noise mechanism and its training/evaluation placement, include zero noise, and compare paired validation MSE and balanced accuracy. Early stopping is a useful reference. Improvement from noise has not yet been demonstrated.

### Efficient monitoring and saved scores

The new `train()` workflow computes a gradient once per update and reuses it in the optimiser. It predicts on training observations once after each update and derives loss and classification metrics from those scores. It records:

- Training loss and metrics each epoch, with explicit `train_epoch` values including epoch 0.
- Validation metrics every five epochs and at completion, with separate `validation_epoch` values.
- Weight snapshots with continuous training/validation scores at epoch 0, scheduled evaluations and completion.
- Resumable checkpoints and scalar history every ten epochs and at completion.
- Gradient/update norms and timing components; final gradient capture is disabled by default.

The runner reuses final training/validation scores and evaluates the test set only at completion. Stored scores support later metric calculation without circuit replay. The new exploration notebook reads these artefacts without training or reconstructing circuits. The preserved initial notebook includes an older weight-reconstruction cell that can be expensive to rerun.

The exploration's recorded session runtimes sum to approximately **4.49 hours**, versus **12.45 hours** for the initial study's recorded run timings. Different workloads and timing boundaries prevent interpreting this as a controlled speedup. In the exploration, roughly 46% of recorded epoch time is gradient computation, 31% training evaluation and 22% monitoring. Monitoring includes snapshot writes; epoch timings exclude checkpoint/history writes. Session timing is for the latest invocation if a run resumes.

## Project trajectory

The work is organised around the following progression:

1. **Repository and environment setup** - establish dependencies, version-control rules, and the project structure. Complete.
2. **Data pipeline** - configure, load or generate, inspect, preprocess, validate, and save datasets. Complete.
3. **Reusable quantum components** - establish encoding, variational layers, entanglement, measurement, and parameter utilities. Complete.
4. **Initial noiseless VQC** - assemble, train, and diagnose the first VQC without experimental noise. Initial diagnostics and two multi-seed HTRU2 studies are complete; an overfitting regime has been selected for the noise pilot.
5. **Classical contextualisation** - implement a parameter-matched dense neural network and shared classification metrics for comparison with the quantum models. Complete.
6. **Evaluation infrastructure** - establish generalisation, trainability, multi-run comparison, metadata, snapshots, and resumable checkpointing. Integrated into the exploration runner, including saved scores and sparse validation monitoring.
7. **QCNN baseline** - implement and evaluate the noiseless QCNN architecture.
8. **Noise experiments** - next immediate research step: define and implement a controlled noise pilot on the selected VQCs. QCNN work remains a separate planned extension.
9. **Regularisation analysis** - compare generalisation, robustness, and model behaviour across classical and quantum architectures and noise conditions.

The later stages are planned work; this list is a roadmap rather than a requirement to implement QCNNs before the VQC noise pilot.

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

The main dependencies currently include NumPy, pandas, SciPy, scikit-learn, Matplotlib, TensorFlow, PennyLane, PyYAML, Jupyter, and pytest. `requirements-lock.txt` records the exact package versions from the current development environment for more tightly controlled reproduction.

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

## Running the classical comparator

Generate the processed datasets first, then run the DPMCC using the default experiment configuration:

```bash
python experiments/02_classical_comparator.py
```

An alternative experiment configuration can be supplied explicitly, and Keras progress can be displayed when required:

```bash
python experiments/02_classical_comparator.py --config path/to/experiment.yaml --verbose
```

The selected experiment must set `classical_comparator: dpmcc`. The runner infers the DPMCC structure from that experiment's dataset and reference VQC depth, trains it on the processed data, and prints the architecture, parameter comparison, runtime, split-level metrics, and generalisation gaps.

## Running the initial noiseless VQC

First generate the processed data with the data-validation script. The runner verifies that the resulting features lie in the `[-pi, pi]` interval required by angle encoding, then run:

```bash
python experiments/03_noiseless_quantum_baselines.py
```

The initial experiment reads `configs/models/vqc.yaml` and `configs/experiments/initial_vqc.yaml`. These files control the circuit output, ansatz depth, optimiser, learning rate, epoch count, parameter variance, and random seed. A run-specific directory is created below `results/`, with metadata written before training and marked as completed afterward.

### Running the VQC overfit diagnostic

After generating the processed two-moons data, run:

```bash
python experiments/03_vqc_overfit_check.py
```

This diagnostic trains a depth-three VQC for 400 epochs on four balanced observations. It evaluates the trained model on both the tiny training subset and the full test split, checks for the expected generalisation gap, and displays the loss history. A successful overfit check is an implementation diagnostic only and is not evidence of good model generalisation.

## Running the HTRU2 overfitting exploration

From the repository root, prepare and validate splits without training:

```powershell
python experiments/05_overfitting_exploration.py --prepare-only
```

Run the configured sweep:

```powershell
python experiments/05_overfitting_exploration.py
```

An alternative YAML may be supplied with `--config path/to/experiment.yaml`. The default is `configs/experiments/overfitting_exploration.yaml`. Paths inside this configuration are repository-relative, and the runner can be invoked by absolute script path from another working directory. The raw CSV must be available at `data/raw/htru2/HTRU_2.csv`; this runner does not require the processed-data pipeline first.

Completed compatible runs are skipped. Partial runs resume from `checkpoint.pkl`; interrupted finalisation can recover from the final checkpoint/snapshot. Configuration or data mismatches are rejected rather than silently overwriting results. Changing the epoch budget also changes run compatibility: use a new output directory or implement an explicit continuation workflow. Old baseline checkpoints must not be resumed with the new history format.

Outputs are organised as:

```text
experiments/results/overfitting_exploration/
|-- holdout_indices.npz
|-- splits/train_<n>/sample_seed_<s>.npz
|-- summary.csv
`-- train_<n>/sample_seed_<s>/depth_<d>/seed_<i>/
    |-- metadata.json
    |-- checkpoint.pkl
    |-- history.npz
    |-- snapshots/epoch_<epoch>.npz
    |-- predictions.npz
    |-- final_state.npz
    `-- run_summary.json
```

The runner verifies saved split fingerprints and includes both seed types and training size in each run identity. `summary.csv` is rebuilt from completed run summaries, avoiding duplicate rows after restart. Classification gaps use training minus held-out performance; stored MSE gaps also use training minus held-out MSE. The exploration notebook explicitly reverses the MSE sign to show positive **excess validation loss**.

Open `analysis/05_overfitting_exploration.ipynb` in Jupyter for coverage checks, final performance tables, generalisation gaps, learning curves, seed comparisons, trainability, timing and candidate screening. Seaborn is used by both analysis notebooks; if absent from your environment, install it with `python -m pip install seaborn` (it is not currently listed in `requirements.txt`).

Keep `experiments/results/initial_noiseless_htru2/` unchanged as the preserved baseline. The initial runner uses its explicit configuration at `configs/experiments/initial_noiseless_data.yaml`; its historical default path differs from this location. Legacy scripts may require API alignment with `train_old()` before rerunning; preservation and analysis of existing artefacts do not require retraining.

## Running the tests

Run the complete automated test suite from the repository root:

```bash
python -m pytest
```

The tests cover dataset generation and loading, preprocessing and persistence, feature-to-angle mapping, classical model specification and construction, classification and generalisation metrics, trainability diagnostics, run metadata and persistence, circuit construction, VQC behaviour, parameter utilities, classical and quantum optimisation and training, valid quantum outputs, and differentiability. The historical suite predates the new trainer API in places; its coverage should not be treated as proof that every legacy caller supports the refactored signature. Runner smoke checks verified split isolation, score snapshots, completed-run skipping, interrupted resumption, finalisation recovery and configuration mismatch rejection. The exploration notebook executed successfully against all 54 saved runs. No new full-suite pass is claimed here.

## Configuration

Configuration is divided by responsibility:

```text
configs/datasets/two_moons.yaml
configs/datasets/htru2.yaml
configs/models/vqc.yaml
configs/experiments/initial_vqc.yaml
configs/experiments/initial_noiseless_data.yaml
configs/experiments/overfitting_exploration.yaml
```

The dataset files define metadata, generation or source settings, preprocessing choices, split proportions, random seeds, and output behaviour. The model file defines the VQC architecture, while the experiment file connects the dataset and model to training, optimisation, initialisation, and the optional DPMCC comparator. Keeping these choices in configuration files makes experiments easier to reproduce and extend.

## Repository structure

```text
Quantum-NIR/
|-- analysis/
|   |-- eda.ipynb                 # Exploratory analysis of both datasets
|   |-- 05_initial_noiseless_analysis.ipynb # Preserved baseline and interpretation
|   `-- 05_overfitting_exploration.ipynb # Overfitting tables, plots and interpretation
|-- configs/
|   |-- datasets/                 # Dataset and preprocessing configurations
|   |-- experiments/              # Classical and quantum experiment settings
|   `-- models/                   # Quantum model configurations
|-- data/
|   |-- raw/                      # Source datasets
|   |-- processed/                # Generated model-ready arrays (ignored)
|   `-- splits/                   # Generated split indices (ignored)
|-- experiments/
|   |-- 01_data_validation.py     # End-to-end data validation pipeline
|   |-- 02_classical_comparator.py # Parameter-matched classical baseline
|   |-- 03_noiseless_quantum_baselines.py # Initial VQC training run
|   |-- 03_vqc_overfit_check.py   # Tiny-dataset overfit diagnostic
|   |-- 04_noiseless_baseline_sweep.py # Earlier fixed-data sweep runner
|   |-- 05_initial_noiseless_data.py # Preserved 25-run HTRU2 study
|   `-- 05_overfitting_exploration.py # 54-run overfitting exploration
|-- src/
|   |-- data/
|   |   |-- loaders.py            # Real-dataset loading and validation
|   |   |-- preprocessing.py      # Splitting, scaling, and validation
|   |   `-- synthetic.py          # Synthetic dataset generation
|   |-- evaluation/
|   |   |-- classification.py     # Shared binary-classification metrics
|   |   |-- generalisation.py     # Gaps, margins, stability, and comparisons
|   |   `-- trainability.py       # Gradient, update, loss, and convergence metrics
|   |-- models/
|   |   |-- classical/
|   |   |   `-- dpmcc.py          # Parameter-matched dense comparator
|   |   `-- quantum/
|   |       |-- ansatze.py        # Variational layers and parameter utilities
|   |       |-- encodings.py      # Classical-to-quantum angle encoding
|   |       `-- vqc.py            # Configurable PennyLane VQC
|   |-- training/
|   |   |-- optimisation.py       # Classical and quantum optimisers
|   |   |-- persistence.py        # Histories, snapshots, and checkpoints
|   |   `-- trainer.py            # Classical and quantum training loops
|   `-- utils/
|       |-- io.py                 # YAML and NumPy persistence utilities
|       `-- metadata.py           # Environment and Git metadata collection
|-- tests/
|   |-- test_classical_models.py  # DPMCC and evaluation tests
|   |-- test_data.py              # Data-pipeline tests
|   |-- test_generalisation.py    # Generalisation metric tests
|   |-- test_metadata.py          # Run metadata tests
|   |-- test_persistence.py       # Artefact and checkpoint tests
|   |-- test_quantum_models.py    # VQC model tests
|   |-- test_quantum_components.py # Circuit-component tests
|   |-- test_trainability.py      # Trainability metric tests
|   `-- test_training.py          # Optimisation and training tests
|-- .gitignore
|-- README.md
|-- requirements-lock.txt         # Development environment snapshot
`-- requirements.txt
```

## Reproducibility

Dataset generation and splitting use fixed seeds from the YAML configurations. Scaling and angle mapping are fitted exclusively on the training data to prevent information leakage. The validation script also reruns preprocessing and reloads saved outputs to confirm that results are reproducible and persist correctly. Quantum parameters can likewise be initialised reproducibly from an explicit seed and variance, while the Keras comparator uses the same experiment seed for model initialisation.

Run metadata links results to their software versions, repository state, configuration, dataset, simulator, and training settings. Atomic artefact writes reduce the risk of replacing a valid file with an incomplete one, while checkpoints preserve optimiser and random-generator state for deterministic continuation. Cross-run summaries and paired comparisons are designed to use matched seeds when evaluating future noise conditions.

This README will continue to evolve with the model implementations and experimental results.


## Continuing the damping study to 100 epochs

The shared pilot runner supports a separate continuation experiment configured by
`configs/experiments/06_extended_epoch_investigation.yaml`. It copies validated
50-epoch checkpoints, Adam state, fixed data and snapshots into
`experiments/results/06_extended_epoch_investigation`, leaving the source study unchanged.

Prepare and verify the saved state without training:

```powershell
python experiments/06_pilot_noise_investigation.py --config configs/experiments/06_extended_epoch_investigation.yaml --prepare-only
```

Run epochs 51?100 for depths 4/5, seeds 0/1/2 and all three conditions:

```powershell
python experiments/06_pilot_noise_investigation.py --config configs/experiments/06_extended_epoch_investigation.yaml
```

Rerunning the command resumes destination checkpoints or skips completed runs.
If training reached epoch 100 but final evaluation failed, finalisation recovers without
further optimiser steps. Monitoring and checkpoint selection cover the whole saved
trajectory, including epochs 0?50. Increasing the target again requires a new
continuation destination. Scientific settings must match the source.

After training, run `analysis/06_extended_epoch_investigation.ipynb` to compare
50/100-epoch endpoints, best checkpoints within each budget, paired seed effects,
and continuation timing. Test inspection remains disabled by default. Cumulative
training time includes the source and continuation; recovered interrupted-session
epoch timings exclude checkpoint-write overhead. End-to-end and evaluation timings
cover the latest invocation.
