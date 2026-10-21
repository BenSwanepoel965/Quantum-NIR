# Dynamic PCA HTRU noise sweeps

## Commands
From the repository root with the project environment:

```powershell
python experiments/06_pilot_pca_htru.py --subset 1 --dry-run
python experiments/06_pilot_pca_htru.py --subset 1 --strengths 0.015 0.04 0.08 0.5 --dry-run
python experiments/06_pilot_pca_htru.py --subset 1 --strengths 0.015 0.04 0.08 0.5
python experiments/06_pilot_pca_htru.py --subset 1 --strength 0.04
python experiments/06_pilot_pca_htru.py --subset 1
python experiments/06_pilot_pca_htru.py --config configs/experiments/06_pca_htru_noise_0p005/06_pca_htru_subset_1.yaml
python experiments/06_pilot_pca_htru.py --dry-run
```

No selection argument schedules every configured subset and strength. --subset selects one partition across all strengths. --config (or a positional config path) selects one experiment. These selectors cannot be combined. --dry-run validates the entire selected queue without creating result folders, copying references or training. --prepare-only saves/validates preprocessing but does not copy references or train. Errors stop the command; rerun the same assignment after resolving the issue to resume saved checkpoints or skip completed runs.

`--strengths` (alias `--strength`) takes one or more decimal values separated by
spaces. Combine it with `--subset N` for one machine, or use it alone for all
subsets at only those strengths. Values must be configured, finite and in (0, 1].
Duplicates are removed and execution uses numeric order. An unknown strength or
missing selected subset/strength pair is an error. Omit the option to retain the
all-strength behaviour. It cannot be combined with an explicit config or the
noiseless-continuation flag. Unselected configurations may supply validated clean
references, but their noisy models are not scheduled.

The expanded 200-epoch catalog contains 0.001, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03,
0.035, 0.04, 0.045, 0.05, 0.08, 0.1, 0.15, 0.25 and 0.5, each with five partitions, both depths and ten initialisations. The new
strengths preserve all other scientific settings. Strength 0.5 is an extreme
per-channel stress test with repeated after-gate application, not an assumed
performance-collapse threshold.

Use the matching `analysis/strengths/06_pca_htru_noise_<tag>.ipynb` for each strength.
`analysis/strengths/06_pca_htru_noise_strength_comparison.ipynb` includes all sixteen and
explicitly excludes strengths with no completed records. Partial collections
reduce the fully matched sample; check the availability and matched-key tables.
These are equal 200-epoch comparisons; the clean 400-epoch study is separate.

## Discovery and validation
The catalog is configs/experiments/06_pca_htru_noise_<decimal-with-p>/06_pca_htru_subset_N.yaml. Folder 0p005 means 0.005; 0p01 means 0.01; 0p02 means 0.02. YAML strengths are the source of truth and must match the folder. Each discovered config contains none, AD and PD, with one common nonzero strength and unique output directory. Empty folders are ignored. Nonempty malformed folders, duplicate numeric strengths for a subset, missing subset YAMLs in configured strength folders and scientific incompatibilities fail before training.

To add 0.001, add the corresponding 0p001 folder and YAMLs for the intended subsets, with updated strengths/names/output paths. --subset N picks it up automatically. Execution sorts by subset and numeric strength; the configured split_seed is authoritative and must agree across strengths for that subset. Initialisation lists, preprocessing, epoch budget and monitoring settings must agree. Other valid channels/strength mixtures can still be run explicitly if they satisfy the single-strength config convention.

Completion requires matching manifests/data fingerprints, scientific settings, run identities, epoch targets and required saved artifacts. A folder or summary CSV alone is insufficient. Existing incomplete runs need compatible metadata and checkpoints. Full strengths skip entirely when all expected runs are complete. Adding initialisation seeds remains supported; changing scientific settings in an existing destination fails.

## Noiseless reference reuse
A clean baseline does not depend on AD/PD strength. The runner looks across configured experiments for the same scientific noiseless problem and data partition. It checks raw-data identity, every saved split/preprocessing array, optimiser type/learning rate/state, epoch history, final checkpoint weights and seeded initial weights. No source baseline means train normally; once trained, subsequent strengths can use it. An advertised compatible source with invalid identity or artifacts causes an error rather than silent reuse. Existing destinations keep their current references.

Reuse makes an atomic, self-contained copy of the source baseline artifacts (checkpoint, complete history, snapshots, predictions and weights). It creates a destination completion identity only after compatibility validation and records baseline_reuse.json and baseline_reuse metadata: source experiment, relative run path, fingerprint, checkpoint SHA256 and historical training time. Source data are unchanged. Copying baseline metadata manually is not supported.

The reused run records zero NEW training/evaluation time. Its inherited epoch timings, gradient/update histories and model metrics are historical source measurements, not fresh runs. timings.csv flags baseline_reused and baseline_source_training_seconds. Do not count repeated references across strength folders as independent observations or sum their historical epochs as new computation. Read baseline_reuse when assessing provenance.

The split-42 experiment was relocated to experiments/results/06_pca_htru_noise_0p01/subset_0_split_42 with matching identity metadata on 2026-10-15. Its original metadata are archived in relocation_backup_2026-10-15.zip. No trained arrays or measurements were changed.

## Timing and collection
Queue ETA updates after each model using persisted trainer epoch durations, checkpoint progress and post-training evaluation costs. Reused/planned equivalent baselines are excluded from unfinished training work. Extreme epoch spikes over max(60 seconds, 10 times the run median) are excluded, without editing source timing data. Until a channel has timing data its cost is explicitly unknown. Reference timings can originate on other hardware; estimates may omit startup/copy/checkpoint overhead and cannot predict suspension. They are rough, not finish-time guarantees.

The final banner lists all selected source folders and repository-relative laptop destinations, including skipped completed strengths. Copy each complete folder by USB, keeping manifests, splits, all depth directories and CSV tables together. Reused references are copied locally, so their original source directory is not needed for analysis. Give each device a different --subset assignment. Keep the same Git commit/dependencies/raw CSV and prevent sleep. No automatic commit/push or long sweep is performed by this implementation task.
