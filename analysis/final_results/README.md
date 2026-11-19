# Final thesis results

Run these notebooks from the first cell with the project Python environment:

- **[noise_baselines.ipynb](noise_baselines.ipynb)**: deduplicated noiseless references at both depths; the main training/validation MSE figure and compact predictive-performance/late-overfitting table; supporting selected-versus-endpoint metrics, gradient/Adam-update dynamics, parameter motion, partition screening and fresh-400 sensitivity.
- **[generalisation.ipynb](generalisation.ipynb)**: complete collection audit, clean reference, absolute and paired strength responses (including a labelled weak/moderate zoom), partition consistency, fixed-budget sensitivity, minority-class metrics, loss gaps, validation trajectories, checkpoint/late-overfitting audit, retained-noise inference, fresh 400-epoch clean comparisons, descriptive test outcomes, signed margins, initialisation sensitivity, and consistency summaries.
- **[trainability.ipynb](trainability.ipynb)**: initial and late loss-gradient sensitivity, actual Adam steps, temporal attenuation maps, absolute trajectories, achieved training fit, parameter displacement/path, small-loss-change flags, and descriptive gradient–fit associations.

Every result cell is preceded by interpretation guidance and the formulas needed
for its metrics. These are saved-result analyses: none of the notebooks trains models,
replays circuits, recalculates quantum gradients, or changes experiment artefacts.

All three require the complete sixteen-strength, five-partition, two-depth,
ten-initialisation collection. The separate fresh-400 clean study is validated for
the generalisation catch-up analysis. Missing/mismatched records stop execution;
data are not silently dropped. `_shared.py` supplies the common validation,
pairing, aggregation, and plotting implementation.

## Reporting choices

- Primary generalisation: clean-circuit evaluation at each model's earliest
  minimum-clean-validation-MSE saved checkpoint (including epoch zero).
- Sensitivity: all models fixed at epoch 200; fresh clean 300/400-epoch results
  remain separate unequal-budget diagnostics.
- All strengths appear in the main response plots and heatmaps. Compact tables
  use the fixed values 0.001, 0.01, 0.02, 0.05, 0.1 and 0.5. Illustrative
  trajectories use 0.005, 0.02, 0.1 and 0.5. These are not selected winners.
- Average initialisations within partition, then partitions equally. Shading and
  table parentheses are sample SD across five partition means, not confidence
  intervals. The overlapping partitions are not independent datasets.
- Gradient/update ratios pair the same partition, depth and initialisation.
  Log ratios are formed before averaging, with exact zeros reported and no epsilon.
- Initial and late gradients describe each condition's full-batch MSE objective.
  They are not signed-component variance, per-layer gradients, or a barren-plateau
  scaling experiment. Small gradients alone do not establish poor trainability.
- Test results are optional, descriptive, previously inspected holdouts. They
  never select models, strengths or figures.

## Exports and execution

`EXPORT=True` writes only under `outputs/final_results/<notebook>/`:

```text
figures/       PDF, editable-text SVG, 400-dpi PNG, companion caption text
tables/        CSV, LaTeX, HTML; compact thesis tables
numerical/     Full-strength/per-model results used to generate the displays
analysis_provenance.json
```

Figures use a consistent serif/math font, colourblind-friendly AD/PD colours and
different marker/line styles, labelled units, panel letters, restrained grids,
external legends and consistent comparison axes/colour scales. Plot captions
record data, checkpoint policy, denominators and uncertainty conventions.

The first load validates the collection and builds a trusted local pickle cache
under `outputs/final_results/_cache/`. The cache key checks the consumed sources'
sizes/modification timestamps and `_shared.py`; it is not a content hash of every
source. Delete that cache or set `USE_CACHE=False` to force revalidation. Source
results remain unchanged. `ROOT_OVERRIDE` supports kernels started outside the
repository; otherwise the root is discovered by walking upward.

The complete numerical exports retain intermediate strengths omitted from the
compact tables. PNG is for previews; prefer PDF/SVG for final thesis inclusion.
The LaTeX table exports use booktabs-style rules and can be adapted to the thesis
template. Captions accompanying an exported figure should be included in the
thesis text rather than hidden in file names.

The generalisation notebook's presentation revision uses `_presentation.py` for
plot layouts only. Revised figure/table exports end in `_presentation_v2`; earlier
exports are retained. Full-range and declared weak/moderate views preserve the same
measurements and policies. Compact versions support main-text use, while the full
partition and initialisation grids are suited to full-page or appendix inclusion.
