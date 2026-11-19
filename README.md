# Noise-Induced Regularisation in Quantum Models

This project investigates whether quantum noise can improve generalisation in quantum machine learning. The implemented research centres on PennyLane variational quantum classifiers (VQCs), comparing noiseless training with amplitude damping (AD) and phase damping (PD). A parameter-matched classical neural network provides contextualisation.

The current main experiment uses four-component PCA HTRU2 data, four qubits, two circuit depths, ten paired parameter initialisations, five data partitions, and sixteen damping strengths. Earlier work includes two-moons diagnostics, eight-qubit HTRU2 baselines and damping pilots, binary Iris experiments, and longer-epoch studies. QCNNs and systematic input-data perturbation/distribution-shift experiments remain future work.

**Documentation updated: 27 October 2026.** [methodology.md](methodology.md) is the comprehensive thesis-writing reference: it documents the implemented methods, historical protocols, analysis procedures, provenance, and limitations. This README is the project overview and operating guide.

## Current status

Implemented infrastructure includes:

- Validated, reproducible data loading/generation, stratified partitions, training-only preprocessing, and saved original indices.
- Differentiable VQCs with angle encoding, RZ-RY layers, ring CNOT entanglement, and local Pauli-Z readout.
- A TensorFlow/Keras dense parameter-matched classical comparator (DPMCC).
- AD/PD channels with after-gate or after-layer insertion; collected main experiments use after-gate insertion.
- Full-batch training, saved continuous scores, gradient/update monitoring, atomic persistence, interruption recovery, and compatible cross-experiment continuation.
- Dynamic strength/subset discovery, validated clean-reference reuse, queue validation, numeric strength filtering, and remaining-time estimates.
- Per-strength and matched cross-strength analysis, fixed-budget and validation-selected comparisons, and a separate fresh 400-epoch noiseless study.

Local saved-study inventory on 27 October 2026:

| Study | Available completion records | Setting |
|---|---:|---|
| Initial noiseless HTRU2 | 25 | Eight qubits, depths 1-5, five seeds, 400 epochs |
| Noiseless overfitting exploration | 54 | Three training sizes, three sample seeds, three depths, two initialisations, 200 epochs |
| Short HTRU2 feasibility | 6 | Eight qubits, one seed, five epochs |
| HTRU2 damping pilot / continuation | 18 / 18 | Eight qubits, 50 / 100 total epochs |
| Binary Iris source / continuation | 18 / 18 | Four qubits, saved 50 / 200 total epochs |
| PCA HTRU2 feasibility screen | 6 | Four qubits, one seed, 100 epochs |
| Main PCA damping sweep | 4,740 / 4,800 configured slots | Sixteen strengths, five partitions, 200 epochs; includes copied clean references |
| Fresh noiseless PCA HTRU2 | 100 | Five partitions, two depths, ten seeds, 400 epochs from initialisation |

Fifteen strengths have 300/300 completion records each. Strength **0.1 has 240/300**: subsets 1-4 (split seeds 43-46) are present; subset 0 (split 42) is absent locally. This describes collected files, not whether another device has computed the missing partition. The default all-strength comparison consequently uses the four common partitions, subject to its further identity/pairing checks.

These counts use `completed.json` for modern studies and `run_summary.json` for legacy studies. They are a dated inventory, not a new full audit of every checkpoint or a new test-suite pass. Generated results are ignored by Git and do not accompany a clean checkout. Saved manifests describe historical runs; current YAML defaults can differ.

## Research design

The main question is whether training with damping improves held-out performance relative to a matched noiseless model. The analysis distinguishes three cases:

| Case | Training | Evaluation | Purpose |
|---|---|---|---|
| A | Clean | Clean | Noiseless reference |
| B | AD or PD | Clean | Effect of damping on learned parameters |
| C | AD or PD | Same damping | Additional effect of retaining noise at inference |

Cases B/C use the same noisy-trained weights and checkpoint. Clean validation is the primary development comparison. Tests do not select checkpoints. A reduced generalisation gap caused by worse training fit is insufficient evidence of useful regularisation; improved training and validation together may instead reflect improved optimisation. Small gradients or balanced accuracy 0.5 alone do not demonstrate a barren plateau.

The original noiseless screening identified 20-observation HTRU2 training sets at depths 4/5 as a useful small-data regime: both depths perfectly classified training observations across the screen, while held-out deficits remained. That motivated the damping pilots. Earlier studies and the main strength sweep differ in samples, representation, budgets, and monitoring, so their results should not be treated as controlled single-factor comparisons.

The current notebooks assess paired effect magnitudes, minority-class performance, trajectories, checkpoint sensitivity, partition/initialisation variability, and trainability. They do not establish a universal beneficial strength or a final quantum-versus-classical advantage.

## Data and preprocessing

The general pipeline supports:

- **Two moons:** 200 synthetic observations, two features, generation noise 0.15, generation seed 42.
- **HTRU2:** 17,898 pulsar candidates, eight features, 1,639 pulsars and 16,259 non-pulsars. The bundled CSV has no header and uses the last column as the 0/1 label.

Original dataset YAMLs use stratified 60/20/20 splits with seed 42 and training-fitted standard scaling. The preprocessing utility also supports min-max/no scaling and optional training-feature-limit mapping to `[-pi, pi]`. That optional angle mapping is **not enabled by the current base dataset YAMLs**. Early quantum diagnostics require suitably bounded inputs; standard scaling alone does not guarantee their angle-range precondition.

The raw-data HTRU2 studies and binary Iris adapter instead fit StandardScaler on training data, clip z-scores to `[-3, 3]`, and multiply by `pi/3`. The two angle conventions are distinct.

Binary Iris excludes setosa, maps versicolor to 0 and virginica to 1, and uses balanced 20/40/40 splits. It is loaded through scikit-learn without a download.

The main PCA HTRU2 transformation is:

```text
Raw eight-feature HTRU2
  -> training-fitted feature StandardScaler
  -> training-fitted PCA(4, full SVD, whiten=False)
  -> training-fitted component StandardScaler
  -> clip component z-scores to [-3, 3]
  -> multiply by pi/3
  -> four angle-encoded qubits
```

Each main partition contains 20 training, 100 validation, and 200 test observations, including respectively two, nine, and 18 pulsars. Split seeds 42-46 define subsets 0-4. All channels/strengths reuse the same data and transformations within a partition. Splits are disjoint within a partition; different partitions can overlap. This is repeated stratified holdout sampling, not disjoint k-fold cross-validation. PCA variance retention does not establish retained class information.

## Models, noise, and training

The VQC encodes one feature per qubit with RY rotations, then repeats an RZ-RY rotation layer and directed ring CNOT block. For two qubits only one CNOT is used. The output is the Pauli-Z expectation on wire 0. Depth `L` means repeated blocks, and the parameter tensor has shape `(L, n_qubits, 2)`, giving `2*n_qubits*L` trainable parameters. The main depths 4/5 have 32/40 parameters.

Parameters use seeded independent normal initialisation with mean zero and **variance 0.01** (standard deviation 0.1). Labels are converted from 0/1 to -1/+1 for MSE training; saved labels remain 0/1. Scores at or above zero predict the positive class. Main training uses full-batch Adam at learning rate 0.02, analytic execution, and 200 epochs.

Clean circuits use `lightning.qubit` with adjoint differentiation. Active damping uses `default.mixed` with backpropagation. There is no finite-shot or quantum-hardware experiment in the main collection.

Noise configuration specifies `type`, finite `strength` in `[0,1]`, and `location`. `none` requires zero strength. `after_gate` applies single-wire channels after each trainable RZ/RY and to both participating wires after each CNOT. `after_layer` applies them once per wire after a complete variational block. Encoding and measurement have no additional separate channel insertion. The main sweep uses after-gate placement: strength is per application, not a fixed total noise budget across depths.

The DPMCC derives its hidden-layer count from VQC depth, selects an integer hidden width nearest the quantum parameter count, verifies the constructed count, and uses seeded Glorot initialisation, tanh activations, signed-target MSE, and full-batch training. It is implemented as a contextual comparator; a complete repeated-partition classical counterpart to the current strength sweep has not been collected by this workflow.

## Main damping-strength sweep

All sixteen configured strengths are:

```text
0.001, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035,
0.04, 0.045, 0.05, 0.08, 0.1, 0.15, 0.25, 0.5
```

Each strength has five subset configurations, depths 4/5, seeds 0-9, and clean/AD/PD conditions. Every partition/strength has 60 record slots. Equivalent clean references are validated and copied across strengths instead of retrained. Thus the full 4,800-slot catalogue corresponds to 100 canonical clean references and 3,200 noisy-trained parameter sets, not 4,800 independent trainings.

Configurations are discovered from:

```text
configs/experiments/06_pca_htru_noise_<tag>/06_pca_htru_subset_N.yaml
```

For example `0p015` means 0.015 and subset 0 uses split seed 42. Strengths are sorted numerically. Discovery rejects malformed folders, strength/path mismatches, missing configured subsets, and scientific incompatibilities. The single-file `06_pilot_pca_htru.yaml` is a legacy alias for split 42 at strength 0.01. Original split-42 results reside in that strength's subset folder.

From the repository root, inspect without writing or training:

```powershell
python experiments/06_pilot_pca_htru.py --dry-run
python experiments/06_pilot_pca_htru.py --subset 1 --strengths 0.015 0.04 0.08 --dry-run
```

Execute a selected assignment:

```powershell
python experiments/06_pilot_pca_htru.py --subset 1 --strengths 0.015 0.04 0.08
python experiments/06_pilot_pca_htru.py --subset 1 --strength 0.04
python experiments/06_pilot_pca_htru.py --config configs/experiments/06_pca_htru_noise_0p005/06_pca_htru_subset_1.yaml
```

`--strength` aliases `--strengths`. Omitting a strength filter runs all configured strengths for the selected subset. Omitting all selectors schedules the entire discovered catalogue. Explicit config/positional config/subset are alternative selectors; strength filtering cannot be combined with explicit config or noiseless continuation. Unknown or missing selected combinations fail. Rerunning a compatible assignment resumes checkpoints or skips completed work.

`--prepare-only` saves/validates preprocessing without training or copying references; unlike `--dry-run`, it can write preparation files. Queue ETA uses persisted timings, checkpoint progress, channel/depth costs, and reference reuse; unknown costs remain explicit and suspension spikes are excluded from the estimate.

Assign different subsets to different devices. Copy each **entire** result partition folder for collection, including manifests, arrays, all run folders, and reference provenance. See [the sweep guide](docs/06_pca_htru_noise_sweep_runner.md).

## Longer training and historical protocols

The collected longer clean study is **fresh training from seeded initial parameters to epoch 400**, under `experiments/results/06_pca_htru_noiseless_fresh_400/`. It contains 100 completion records. Its notebook compares endpoints 200/300/400, validation selection within each budget, and matched noisy 200-epoch models at strengths 0.005/0.01/0.02. Epoch 200 is an uninterrupted-training landmark. Later clean versus noisy comparisons have unequal budgets.

Separate checked-in configurations implement a clean **200-to-400 continuation** capability:

```powershell
python experiments/06_pilot_pca_htru.py --noiseless-continuation --dry-run
python experiments/06_pilot_pca_htru.py --noiseless-continuation --subset 0
```

These restore existing epoch-200 Adam state into separate destinations; they do not describe or reproduce the collected fresh-400 provenance. The fresh study's actual settings are recorded in its local manifests. To regenerate it, use those settings in a new explicit configuration/output without `resume_source_directory`. See [the continuation guide](docs/06_pca_htru_noiseless_continuation.md) for the distinct continuation workflow.

Other preserved protocols:

| Configuration / study | Data / qubits | Train / validation / test | Seeds | Epoch target |
|---|---|---|---|---:|
| `initial_noiseless_data.yaml` | HTRU2 / 8 | 50 / 200 / 200 | 1-5; depths 1-5 | 400 |
| `overfitting_exploration.yaml` | HTRU2 / 8 | 20, 50, or 100 / 200 / 200 | Three sample seeds, two initialisations; depths 3-5 | 200 |
| `06_pilot_noise_investigation.yaml` | HTRU2 / 8 | 20 / 100 / 200 | 0-2; depths 4/5 | 50 |
| `06_extended_epoch_investigation.yaml` | HTRU2 / 8 | 20 / 100 / 200 | 0-2; depths 4/5 | 100 total, continuing 50 |
| Saved Iris source | Binary Iris / 4 | 20 / 40 / 40 | 0-2; depths 4/5 | 50 |
| `06_iris_extended_epoch_investigation.yaml` | Binary Iris / 4 | 20 / 40 / 40 | 0-2; depths 4/5 | 200 total, continuing 50 |

**Iris compatibility:** the current base `06_iris_exploration.yaml` requests 200 epochs, while the saved source manifest records 50. Use the continuation config for that source, or a new destination for fresh 200-epoch training. Do not edit existing manifests to bypass identity checks.

**Legacy diagnostics:** `03_noiseless_quantum_baselines.py` deliberately trained on a processed test partition during a runtime investigation; it is not a final generalisation experiment. `03_vqc_overfit_check.py` targets four balanced two-moons examples. Earlier scripts/configurations can predate the current trainer API and should be treated as historical diagnostics, not assumed current turnkey entry points. The initial raw HTRU2 study uses `train_old()` and has different epoch/monitoring conventions.

## Evaluation and analysis

The shared evaluator reports confusion counts, accuracy, precision, recall/sensitivity, specificity, F1, balanced accuracy, ROC-AUC, average precision (AP), Matthews correlation, and signed-target MSE. Additional analysis includes margins, predicted-positive fraction, generalisation gaps, seed stability utilities, paired differences, gradient/update RMS, loss progress, and descriptive convergence flags.

Modern training saves training metrics at every epoch, validation/score snapshots at epoch 0 and every five epochs, and resumable checkpoints every five epochs in the main sweep. Clean monitoring is reconstructed/cached after training; training-channel scores reuse live snapshots. Main state selection minimises **clean validation MSE** over saved epochs, including epoch 0, with earliest exact ties. Training still completes its budget; this is retrospective selection rather than online early stopping. Final-budget comparisons are shown separately.

Main analysis entry points:

- [Per-strength notebook guide](analysis/strengths/README.md), with sixteen `06_pca_htru_noise_<tag>.ipynb` notebooks.
- [Matched strength comparison](analysis/strengths/06_pca_htru_noise_strength_comparison.ipynb).
- [Fresh 400-epoch clean analysis](analysis/06_pca_htru_noiseless_epochs_400.ipynb).
- [Historical PCA pilot](analysis/06_pilot_pca_htru.ipynb), [Iris](analysis/06_iris_exploration.ipynb), [HTRU2 continuation](analysis/06_extended_epoch_investigation.ipynb), and [overfitting screen](analysis/05_overfitting_exploration.ipynb).

Notebooks read saved results without training. Optional test-trajectory reconstruction performs predictions and writes caches; CSV exports are opt-in. Current strength notebooks default to test trajectories disabled, while the matched comparison and fresh-400 notebook show saved selected-state test metrics by default. The original PCA notebook enables clean test trajectories. These results are descriptive and never select checkpoints.

The matched comparison validates scientific settings/data, keeps only fully matched model keys across active strengths, checks paired initialisation, verifies equivalent clean references, and counts each reference once. It averages initialisations within partitions before averaging partition means equally. Plot bands are descriptive sample standard deviations across partition means, not confidence intervals. Missing collections can reduce the matched set; inspect availability/key tables before interpreting changes in means.

Use validation MSE, AP, balanced accuracy, recall, precision, and confusion counts together. Test results have been inspected during this exploratory research; they are not untouched confirmation for subsequent tuning. Five overlapping partitions remain one source dataset. Strong AD can also impose readout bias: at strength 0.5 its final channel constrains the noisy Z score to `[0,1]`, forcing positive predictions at the historical zero threshold. That failure alone does not establish vanishing-gradient optimisation failure.

## Persistence and reproducibility

Experiment folders hold manifests, fixed splits/preprocessing, and summary/paired/timing tables. Each run saves initial/final/selected weights, scalar histories, score-bearing snapshots, a checkpoint containing optimiser/random state, monitoring scores/metrics, selected-state predictions, metadata, and a final completion marker. Continuations and reused references retain separate provenance.

Atomic writes reduce partial-file risk. Fingerprints and artefact validation reject incompatible destinations, raw-data/preprocessing changes, invalid completion identities, and incompatible source states. Adding seeds is supported under compatible settings. Interrupted training resumes from checkpoints; failed finalisation can recover from a final checkpoint without another optimiser update.

Validated reference reuse makes self-contained copies and reports zero new simulation time. Inherited timing/gradient histories are historical source measurements, not additional compute or replication. Noisy/clean runtime comparisons also include different simulation/differentiation paths. Analyses show reported and approximate suspension-adjusted timings separately without editing source measurements.

Generated arrays/results, caches, `outputs/`, and local `next-work/` are excluded from version control. Git/environment metadata support provenance, but final reproduction also needs the local collected artefacts or compatible reruns. See [methodology.md](methodology.md) for artefact definitions, timing boundaries, and recovery details.

## Setup and supporting commands

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`. The lock file is the resolved development snapshot; `requirements.txt` is the unpinned direct-dependency alternative. Use a matching Python/platform and the saved environment for historical reproduction.

Supporting workflows, from the repository root:

```powershell
python experiments/01_data_validation.py
python experiments/02_classical_comparator.py --config configs/experiments/initial_vqc.yaml
python experiments/05_overfitting_exploration.py --prepare-only
python experiments/06_pilot_noise_investigation.py --prepare-only
python experiments/06_pilot_noise_investigation.py --config configs/experiments/06_extended_epoch_investigation.yaml
python experiments/06_iris_exploration.py --config configs/experiments/06_iris_extended_epoch_investigation.yaml
jupyter notebook
```

The data pipeline creates `data/processed/` and `data/splits/`; dedicated raw-data damping runners prepare their own experiment-specific splits. Optional preparation writes files; training commands can be expensive. Existing compatible runs skip/resume, while changed protocols require separate destinations.

Run verification explicitly when needed:

```powershell
python -m pytest
```

Tests cover data, metrics, circuits, models, training, persistence, continuation/recovery, PCA leakage controls, discovery/filtering, reference reuse, ETA behaviour, and notebook fixtures. Some historical tests/callers predate the trainer refactor; no new full-suite pass is claimed by this documentation update. `tests/test_noise.py` is empty; noise-related coverage lives elsewhere.

## Repository map and further documentation

```text
Quantum-NIR/
|-- methodology.md              # Comprehensive thesis methodology reference
|-- README.md                   # Overview, status, and operating guide
|-- analysis/                   # EDA, historical studies, fresh-400 analysis
|   `-- strengths/              # Sixteen strength notebooks and matched comparison
|-- configs/
|   |-- datasets/               # Original dataset pipeline settings
|   |-- models/                 # VQC architecture settings
|   `-- experiments/            # Historical, per-strength/subset, continuation settings
|-- data/raw/htru2/             # Bundled source CSV/ARFF and description
|-- docs/                       # Protocol decisions and analysis/runner guides
|-- experiments/                # Data, classical, noiseless, and damping runners
|   `-- results/                # Local generated studies (ignored)
|-- src/
|   |-- data/                   # Loading, generation, preprocessing
|   |-- evaluation/             # Classification, generalisation, trainability
|   |-- models/                 # Classical DPMCC and quantum VQC components
|   |-- noise/                  # Channel validation/factory and AD/PD
|   |-- training/               # Optimisers, training, persistence
|   `-- utils/                  # YAML/array I/O and environment metadata
|-- tests/                      # Component and workflow regression checks
|-- requirements.txt
`-- requirements-lock.txt
```

Detailed records: [PCA pilot decisions](docs/06_pilot_pca_htru_decisions.md), [strength-0.01 interpretation](docs/06_pca_htru_noise_0p01_interpretation.md), [sweep runner](docs/06_pca_htru_noise_sweep_runner.md), [strength analysis](docs/06_pca_htru_strength_analysis.md), and [noiseless continuation capability](docs/06_pca_htru_noiseless_continuation.md). These include historical decisions; the dated status and fresh-versus-continuation distinction above supersede older pending-work/provenance descriptions.

Remaining work includes collecting the missing local strength-0.1 partition, finalising matched interpretation, and independent confirmation of any chosen protocol. A local 20 October proposal outlines layer-wise gradient/depth diagnostics to distinguish strong-noise degradation, readout bias, and possible gradient suppression; it is proposed work, not an established barren-plateau study. QCNNs, systematic input shifts, broader placement comparisons, and final architecture comparisons remain possible extensions.
