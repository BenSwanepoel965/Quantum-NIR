# PCA HTRU pilot decisions ? 2026-10-13

## Motivation and interpretation
The eight-qubit HTRU experiment was costly. Four-qubit Iris was useful for feasibility but at 200 epochs all six noiseless runs had their best monitored validation MSE at the final epoch, so prevention of overfitting was not established. Iris showed modest, condition-specific MSE benefits (PD depth 4 and AD depth 5), not universal accuracy/AP gains. Preserve those findings and the eight-qubit HTRU results as complementary evidence. QCNNs remain out of scope.

## Protocol
- Repeat HTRU2 using the original deterministic stratified selection: 20 train / 100 validation / 200 test, split_seed 42. Training has 18 non-pulsars and two pulsars; minority-class conclusions need replication over training samples later.
- Four principal components and four qubits; depths 4 and 5, output wire 0, parameter variance 0.01.
- Ten paired initialisation seeds 0?9; identical initial weights across conditions within depth/seed. These measure optimisation variability, not data-split variability. Sixty runs total.
- None, amplitude damping 0.01 and phase damping 0.01 after gates. Keep Adam learning rate 0.02, 200 epochs and five-epoch monitoring/checkpoint cadence. Do not add noise strengths/placements before assessing this representation.
- Clean evaluation is the primary comparison. Select checkpoints only by clean validation MSE, never test performance. Loss is squared error on signed -1/+1 targets; saved labels remain 0/1.

## Preprocessing and persistence
Reuse the existing HTRU split/CSV validation, shared VQC trainer, noise validation, metrics, initialisation, optimiser, atomic persistence, pairing tables, and continuation functions. Fit StandardScaler on original training features; fit PCA(4, full SVD, no whitening) there; fit a second StandardScaler on training component scores; clip component z-scores to ?3 and multiply by pi/3. Apply those fixed transforms to validation/test. Component standardisation avoids unequal PCA-score scales changing the established angle convention. The initial training-only feasibility check retained about 96.8% variance; this does not guarantee preservation of class information.

Save fitted transform arrays, variance ratios, raw selected features, component z-scores, indices and labels in fixed_split.npz for reconstruction and clipping audits. Fingerprint the raw CSV/config, and refuse incompatible destinations. Seeds can be added to the same directory; epoch extension uses a new directory plus resume_source_directory, restoring Adam state and history. Eight-qubit checkpoints cannot be transferred to this four-qubit experiment.

## Analysis and test exposure
The notebook reports validation trajectories, clean train?validation gaps, paired effects and seed variability, checkpoint sensitivity, confusion/margins, timings, and gradient/update/loss/convergence diagnostics. It computes clean test trajectories at saved snapshots via existing prediction/metric functions and caches them separately; no training occurs in analysis. Test plots are explicitly requested and enabled, but are descriptive for the prespecified protocol. Once inspected for development, this test set cannot be called an untouched confirmatory holdout for follow-up tuning; use a fresh reserved holdout for final confirmation. Small gradients alone do not prove a barren plateau. A smaller gap from worse learning is not beneficial regularisation.

## Runtime and next phase
Overnight completion is not guaranteed; four qubits reduce simulator size but HTRU evaluation sets are larger than Iris. Use prepare-only for a preprocessing audit and notebook timing projections after runs exist. Runs are sequential and recover interrupted checkpoints. First assess useful noiseless learning and reproducible noise effects; then repeat training samples/splits before larger strength/placement sweeps.

## Explicit evaluation cases
The analysis now separates clean-trained/clean-circuit reference, noisy-trained/clean-circuit, and noisy-trained/noisy-circuit. Saved noise_type identifies training; evaluation_condition identifies the prediction circuit. Train/validation three-case trajectories and paired contrasts use identical epochs and seeds. Fixed-checkpoint tables evaluate both noisy circuits using the identical validation-selected noisy checkpoint and use reference weights at that same epoch. Existing independent validation-selection comparisons remain separate. SHOW_NOISY_TEST optionally adds noisy-circuit test trajectories, with separate cached scores; it is disabled by default to avoid additional prediction cost. No extra training is required.
