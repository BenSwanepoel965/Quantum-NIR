# PCA HTRU 0.01: partition replication and interpretation

## Protocol and collection
The original split is 42; four new complete splits use 43?46. Each uses 20/100/200 train/validation/test rows, training-only feature scaling/PCA(4)/component scaling, depths 4/5, initialisation seeds 0?9 and none/AD/PD at 0.01 after gates, for 200 epochs. New partition configs live in configs/experiments/06_pca_htru_noise_0p01/06_pca_htru_subset_1.yaml through _4.yaml. No selector now discovers all subsets and strengths; --subset N selects one across strengths; --config or a positional path runs one. --prepare-only performs no training. This replaces the earlier fixed-holdout training-subset plan; no special subset fields remain. All model conditions within a partition share data and initial parameters per depth/seed.

New results: experiments/results/06_pca_htru_noise_0p01/subset_N_split_SEED. The original split-42 folder stays experiments/results/06_pilot_pca_htru. Transfer the entire partition folder, including manifest, fixed_split.npz, every depth directory, checkpoints, predictions and CSV tables. Restore the same relative directory on the laptop. Do not combine two devices' files in a single partition folder or overwrite an existing version without checking identity. Absolute run paths in metadata are informational; analysis resolves transferred runs locally. Other devices need compatible project code, dependencies and the same raw CSV.

Remaining time is estimated from saved epoch_time_seconds and recorded post-training evaluation times. It updates after each model, includes unfinished checkpoint epochs and applies channel/depth-specific rates where available. Until a channel is timed, its cost remains unknown; no arbitrary multiplier is used. Epochs exceeding max(60 seconds, ten times median) are excluded as extreme pauses. Estimates are approximate and may exclude startup/checkpoint overhead, future suspensions and differing device speeds. The original timing records remain unchanged.

## Pairing and uncertainty
Match split_seed, depth and initialisation seed, plus epoch for trajectory comparisons. noise_type identifies training, evaluation_condition identifies clean or training-noise prediction. Three cases: clean-trained/clean reference; noisy-trained/clean; same noisy weights/noisy circuit. Their direct contrast isolates the evaluation-channel effect. Main selected summaries use each run's minimum clean-validation-MSE checkpoint; final-epoch summaries provide equal budgets, and fixed-noisy-selected-epoch tables use identical epochs for all cases.

Within each partition, report paired effect mean/std, improved/tied/worsened model counts, and individual seeds. Then average paired effects within each partition and give partitions equal weight in cross-partition summaries. Report how many partition means improve, not only how many initialisations improve. Fifty initialisations on five overlapping partitions are not fifty independent datasets. Incomplete partitions have fewer matched pairs; defer full claims until comparable completion. Heldouts may overlap across partitions, so cross-partition estimates remain descriptive.

## Trainability metrics
Gradient RMS is sqrt(mean squared derivatives), normalising for parameter count. Gradient norm increases with both derivative magnitude and parameter count; depths should not be compared through norm alone. Gradient at state epoch k produces update k+1. Update RMS measures actual parameter displacement and reflects Adam momentum/adaptive scaling; it need not fall in proportion to gradients.

- Low loss, declining gradients and small updates: compatible with convergence.
- Poor loss, suppressed gradients and small updates: compatible with stalled learning; inspect validation and early/late trajectories.
- Nonzero updates with oscillating loss: possible optimiser instability; inspect the trajectory before changing learning rate/noise.
- Smaller train-validation gap with worse train and validation: underfitting, not beneficial regularisation.
- Better training and validation together: noise may improve optimisation; this alone does not show prevention of overfitting.
- Training improves while baseline validation deteriorates, and noise sustains better validation across partitions: stronger regularisation evidence.

Early/late metrics use first/last ten updates. Ratios are paired to the same split/depth/initialisation baseline; zero denominators are undefined. Gradient magnitude summaries are not across-initialisation gradient variance and cannot establish a barren plateau without scaling studies. The convergence flag detects consecutive small training loss changes under a tolerance; it does not guarantee a good optimum, stop the trainer, or establish validation convergence. The reported mean_epoch_improvement is final minus previous loss: negative means improvement.

## Generalisation metrics and tests
MSE uses signed -1/+1 targets. Training-channel loss and clean loss are different objectives; compare learned weights using clean evaluation. Noise can worsen MSE by compressing scores while preserving accuracy/ranking. AP's reference is positive prevalence; use balanced accuracy, AP, recall, precision, confusion and margins together. Small positive counts make recall discrete and unstable. Retained PCA variance is not retained class information.

Tests are disabled by default in the combined notebook. SHOW_TEST enables each partition's own test trajectories; SHOW_NOISY_TEST optionally adds retained-noise predictions, with separate cached score keys. These are descriptive, never checkpoint selectors. Once test outputs inform development they are not untouched confirmation; reserve fresh data for final confirmation. Changing strength requires new folders and a notebook copy named for that strength. The loader refuses mixed scientific settings/strengths/raw datasets.

Current dynamic discovery and baseline-reuse commands are documented in [the sweep runner guide](06_pca_htru_noise_sweep_runner.md). The original split-42 results now reside in 06_pca_htru_noise_0p01/subset_0_split_42.
