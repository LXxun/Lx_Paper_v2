# DGR-002 figure design audit

Type: experimental-results figures. Reproducible Matplotlib plots use saved, frozen results.

## Design

- The shared-state budget comparison uses two panels: candidate MSE and selected realized gain.
- A separate paired-difference figure exposes the paired uncertainty rather than comparing overlapping marginal intervals.
- The training curve marks the checkpoint chosen solely by the training objective.
- The decision plots include t = 0, 1, 2, 4, 8, 12; t = 16 remains a separate estimator diagnostic in result tables.
- Every legend is above the panels. No legend is placed below the horizontal axis.
- Canvas width is 7 inches; minimum text size is 8 pt at that size. Serif text, Okabe-Ito colors, and distinct markers/styles support print and color-vision accessibility.
- Method line widths, marker sizes and interval opacity are identical. There are no three-dimensional effects, pictograms or decorative backgrounds.
- PDF and SVG are vector outputs; PNG is a 300-dpi inspection preview. Values and captions are also saved independently.

## Integrity and interpretation

- Candidate MSE is lower-is-better; realized selected gain is higher-is-better. Paired differences are regression minus the named reference.
- Raw units are retained. MSE and training-loss plots include zero; signed-difference plots show an explicit zero reference. Confidence intervals are not truncated.
- Numerical captions are generated from actual saved contrasts. Exploratory development status, fixed shared states and pointwise intervals are explicit.
- Source hashes are checked before and after plotting; no model, prediction or result file is modified.
- Human visual inspection of exported PNGs is required to confirm no clipping or overlap; this script cannot certify appearance from source alone.

## Captions

### development_budget_curves

For t < 16, the class-balanced difference between direct gain regression and CCG is +0.017918 (95% CI [+0.010885, +0.025315]) nats squared in candidate MSE and -0.034695 (95% CI [-0.059133, -0.01002]) nats in selected realized gain. Panels compare three methods on shared, label-independent observation masks from the original 278 TEP development runs. Points use equal class weights and mean legal-candidate error within each state. Shading gives pointwise 95% percentile intervals from 2000 class-stratified source-run bootstrap samples. These are fixed shared-state comparisons, not acquisition trajectories; the development cohort has previously informed hyperparameter choices. The t = 16 estimator diagnostic remains separately tabulated and is not plotted as an admissible next-reading state.

### paired_budget_differences

Paired differences localize changes in estimation and candidate selection by observation budget. Each point is direct gain regression minus the named baseline on identical development states; vertical bars show paired 95% source-run-cluster bootstrap intervals stratified by fault class. Negative MSE differences and positive realized-gain differences favor regression. Small horizontal offsets separate the two contrasts; all represent the labeled integer budgets. Intervals are pointwise, with no adjustment for the exploratory budget-wise comparisons.

### training_objective

The training-only selection rule chose epoch 197 from 200 completed epochs, with weighted training MSE 0.262252 nats squared. The curve evaluates the full original 8099-state training set with dropout disabled, using the original state weights and legal-candidate means; optimization used dropout 0.3. The checkpoint is the minimum observed full training objective. Development data did not participate in training or checkpoint selection.

