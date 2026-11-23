# DGR-003 figure design audit

Skill applied: figure-designer, experimental-results and universal design rules. This audit specifies the design before rendering; actual exported PNGs require visual inspection by the executing agent.

## Figure type and paradigm

Both figures are experimental-results figures derived exclusively from DGR-003 frozen evaluation CSV files. The first uses two budget curves with pointwise confidence bands: candidate MSE on the left, selected realized gain on the right. The second uses paired differences with vertical confidence intervals, exposing paired uncertainty rather than interpreting overlapping marginal intervals. Grouped bars would obscure the ordered budget relationship; no training curve or development result is included.

## Layout and scientific encoding

- Two panels per figure, fixed 7 × 2.9 inch canvas, serif text, minimum font 8.5 pt at the declared full width. Insert at full two-column width to retain readability.
- Every legend is above the panels. In the paired figure, direction-of-benefit labels sit below panel titles, outside the data area.
- Budgets are t = 0, 1, 2, 4, 8, 12, the available evaluated states within the t < 16 decision scope. The separately tabulated t = 16 diagnostic is excluded from both figures.
- Direct regression: blue circles and solid line; CCG: vermillion squares and dashed line; Global OOF: green triangles and dash-dot line. Okabe–Ito colors are combined with shapes/styles for monochrome and color-vision accessibility.
- All methods receive the same linewidth, marker size and interval opacity. No result direction is assumed or highlighted before reading the saved statistics.
- Candidate MSE uses nats squared and includes zero. Selected realized gain uses signed nats. Paired differences show an explicit zero line; neither interval tails nor axis ranges are clipped.
- Paired points represent regression minus CCG or Global OOF. Small horizontal offsets distinguish the two contrasts without changing their labeled budgets.
- Vector PDF/SVG outputs and 300-dpi PNG previews are generated directly by Matplotlib. No rasterized data elements, 3D effects, shadows or decorative backgrounds.

## Interpretation and integrity

- Data comprise 560 EXP-013 TEP source runs (Run101–120, 28 classes), shared across all methods. The cohort previously supported other method evaluations; this is a frozen baseline addition, not a newly unopened blind test.
- The two outcomes are numerical candidate estimation and single-step realized selected gain. Neither is labeled oracle regret or an adaptive acquisition trajectory.
- Confidence intervals are pointwise percentile intervals from 2000 paired, source-run-cluster bootstrap draws stratified by fault class. They condition on fixed trained models and observation masks. Per-budget contrasts are auxiliary and are not adjusted for multiplicity.
- Captions begin with numerical primary-scope contrasts generated from the actual saved CSV values; no result direction is hardcoded. Abbreviations and units are defined.
- Values, captions and input/output SHA256 hashes are independently saved. Input hashes must match before and after plotting, and pre-existing figures are never overwritten.

## Universal rule audit

Vector format, ≥8 pt typography at full width, dual color/shape encoding, self-contained captions, honest axes, and absence of chartjunk: satisfied by design. No critical, major or minor design violation identified. Exported PNG clipping, overlap and actual legibility remain subject to visual inspection; the script deliberately does not certify appearance from source code alone.

## Reproduction

Run the following on the 4090 server after the frozen DGR-003 evaluation has completed:

```bash
/home/ubuntu/anaconda3/bin/python -B experiments/direct_gain_regression_confirmation/scripts/build_figures.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_confirmation
```

Outputs: `figures/confirmation_budget_curves.{pdf,svg,png}`, `figures/paired_budget_differences.{pdf,svg,png}`, `figure_values.json`, `captions.json`, and `render_manifest.json`.
