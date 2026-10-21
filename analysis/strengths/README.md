# PCA HTRU noise-strength analysis

All sixteen strength notebooks and their matched comparison live here. Results
remain under `experiments/results/06_pca_htru_noise_<tag>/`; no data folders move.

For the newly collected data, run these notebooks from the top:

1. `06_pca_htru_noise_0p015.ipynb`
2. `06_pca_htru_noise_0p5.ipynb`
3. `06_pca_htru_noise_strength_comparison.ipynb`

The comparison includes every configured strength that has completed results and
reports missing collections. The dense sweep adds 0.025, 0.03, 0.035, 0.045 and
0.05. These strengths, plus 0.04 and 0.08, can be collected later without
editing code. Inspect availability and matched-key counts when collecting partial
results: all active strengths must have the same compared model keys.

Repository discovery walks upward from the kernel's working directory, so kernels
started here, in `analysis/`, or at the repository root resolve the same local
results. Set `ROOT_OVERRIDE` in the setup cell only if using a kernel outside the
repository. Paths saved on other machines are not needed for analysis.

Each notebook distinguishes clean-trained/clean-circuit, noisy-trained/clean-circuit
and noisy-trained/noisy-circuit predictions. Interpret validation MSE, AP and
balanced accuracy together; strong damping can damage scores while preserving
ranking. Read gradient and update RMS alongside losses to distinguish continuing
learning from a flat, poor solution. Test trajectories and CSV exports are optional.

The fresh 400-epoch noiseless notebook stays at
`analysis/06_pca_htru_noiseless_epochs_400.ipynb`. Its longer-budget comparisons are
separate from the equal-200-epoch strength sweep.

Additional strengths 0.001, 0.1, 0.15 and 0.25 use tags `0p001`, `0p1`,
`0p15` and `0p25`, with the same five-partition, 200-epoch protocol.
