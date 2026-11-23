# DGR-004 evaluation interface

This directory is local source staging. Execute numerical work only on the authorized Linux CUDA server.

```bash
PROJECT=/home/ubuntu/lx_project/industrial_fault_evidence
EXPERIMENT=$PROJECT/experiments/direct_gain_stability_trajectory
python "$EXPERIMENT/scripts/evaluate_trajectories.py" --root "$EXPERIMENT" --project-root "$PROJECT" --smoke
python "$EXPERIMENT/scripts/evaluate_trajectories.py" --root "$EXPERIMENT" --project-root "$PROJECT" --cohort development
python "$EXPERIMENT/scripts/evaluate_trajectories.py" --root "$EXPERIMENT" --project-root "$PROJECT" --cohort evaluation
python "$EXPERIMENT/scripts/evaluate_trajectories.py" --root "$EXPERIMENT" --project-root "$PROJECT" --cohort fresh
```

The commands document supported stages, not authorization to open a new cohort. Root controls the execution order and cohort decision.

Inputs:

- `data/cohort_<cohort>.npz`: `X` already in full-training reference-bank standardized coordinates; `y`, `seed`, `run_id`, `fault_id` preserve source order. Do not rescale twice.
- `training/selection_lock.json`: five `models` with `seed`, root-relative `checkpoint`, and `sha256`; `selected_config` with `dropout` and `width=128`.
- Selected checkpoints: `model_state_dict`, `s2`, `network_configuration`, `seed`, `epoch`.
- Original DGR checkpoint, frozen bank and EXP-012 frozen core are read directly from their original project paths.
- Development/evaluation shared states are reused from DGR-002/DGR-003, respectively. Fresh masks use seed `2026112302`, source-major/budget-major order and budgets `[0,1,2,4,8,12,16]`.

Every model makes its own sequential decisions for `t=0..15`; all policies use the same frozen diagnosis model, reference bank, source cohort and cost. Method names are `CCG`, `Global_OOF`, `DGR_original`, and five `DGR_seed_<seed>` entries. Stable log posteriors are retained, including extreme confidence. Full-acquisition posteriors are calculated solely as an endpoint identity check.

Outputs under `evaluation/<cohort>/`:

- `inputs.json`: input hashes, inference precision, model identities and environment.
- `trajectories/<method>.npz`: `logq[N,17,C]`, `actions[N,16]`, `predicted_gains[N,16]`, `realized_gains[N,16]`, `scores[N,16,D]`, `full_logq[N,C]`, source identities and budgets.
- `trajectories/<method>.json`: timing, GPU memory and numerical/legality checks.
- `shared_states.npz`: common state identities, observed values/masks, `logq`, `Delta`, `candidate_mask`, `scores[S,D,M]`, `method_names`, `chosen[S,M]`, `candidate_mse[S,M]`, `selected_realized_gain[S,M]`.
- `shared_states.json`: source counts, exact reuse checks and timings.
- `complete.json`: completion record after input hashes are rechecked.

Shared-state primary comparison uses `budget<16`; `budget==16` is supplementary candidate estimation beyond the actual 16-reading decision range. For inference, cluster source runs within class and keep all budgets and model seeds for a sampled source together. Five network fits must not multiply the evaluation sample size.

`--smoke` uses the first eight training-bank rows only, writing `smoke/`. Before a selection lock exists it runs only CCG, Global OOF and original DGR. Afterwards it includes all selected fits. Its input fingerprint therefore changes; retain an old smoke directory under a new archival name before a different smoke run. Completed artifacts are never overwritten. Valid completed methods may resume under the same fingerprint; partial files require inspection and archival before rerunning.
