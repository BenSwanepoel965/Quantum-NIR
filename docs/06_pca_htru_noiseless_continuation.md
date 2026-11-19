# Noiseless continuation: epochs 200 to 400

This experiment continues only the noiseless depth-4 and depth-5 models for
initialisation seeds 0–9 on each of the five existing partitions (split seeds
42–46). It tests whether longer clean training catches up with the noisy models
or exposes a period of overfitting. It does not assume that overfitting will occur.

Configs live in `configs/experiments/06_pca_htru_noiseless_continuation/`.
Each takes its source from the corresponding partition in
`experiments/results/06_pca_htru_noise_0p01/`. The source must be available on the
machine preparing a new continuation. Checkpoints restore weights, Adam state,
training history and monitoring snapshots. The target budget is 400 total epochs,
so an intact source performs only epochs 201–400. Source results remain unchanged.

From the repository root with the virtual environment active:

```powershell
python experiments/06_pilot_pca_htru.py --noiseless-continuation --dry-run
python experiments/06_pilot_pca_htru.py --noiseless-continuation --subset 0
```

Use subsets 1–4 on the other machines. Omit `--subset` to run all five sequentially.
Alternatively select a single YAML using `--config`. `--prepare-only` validates
and copies continuation state without training. Repeating the training command
resumes interrupted destination checkpoints and skips completed runs. Ordinary
`--subset N` without the continuation flag still schedules the noise sweep.

Results are self-contained under
`experiments/results/06_pca_htru_noiseless_epochs_400/subset_N_split_SEED/`.
Collect the entire partition folder, including its manifest, checkpoints,
snapshots, metrics and completion markers. ETA uses remaining optimisation steps;
source timings provide an initial estimate and extreme sleep-related spikes are
excluded by the existing estimator.

Run `analysis/06_pca_htru_noiseless_epochs_400.ipynb` after collection. It reports
missing partitions and checks inherited state when sources are available. Compare
training and validation trajectories, fixed epoch budgets, validation-selected
checkpoints, paired improvements and trainability before looking at test results.
The notebook includes selected-checkpoint test metrics; test trajectories are
optional and must not guide checkpoint selection. It reads existing noisy results
at strengths 0.005, 0.01 and 0.02 for matched comparisons where available.

A 400-epoch clean versus 200-epoch noisy comparison is a catch-up diagnostic with
unequal training budgets. Partition variability, overlapping splits and only five
partitions limit certainty. A declining training loss alongside worsening
validation loss is stronger evidence of overfitting than a generalisation gap
alone. If both keep improving, this continuation has not established an overfitting
region. Gradient norms and update norms describe optimisation behaviour, not
generalisation on their own.
