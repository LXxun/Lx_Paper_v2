#!/usr/bin/env bash
# Reproduction order. Do not overwrite a completed root; results are immutable.
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "$0")/../../.." && pwd)"
EXP="$PROJECT/experiments/direct_gain_stability_trajectory"
PY="${PYTHON:-python3}"
BASE="${PYTHON:-python3}"
cd "$PROJECT"
"$PY" -B "$EXP/scripts/prepare_inputs.py" --root "$EXP" --project-root "$PROJECT"
"$PY" -B -u "$EXP/scripts/train_stable.py" --root "$EXP" --project-root "$PROJECT"
"$BASE" -B -u "$EXP/scripts/tep_window_subset.py" --out "$EXP/data/fresh_source" --cache "$EXP/data/http_cache" --runs 141:160 --workers 8 --run-chunk-size 5 --max-mb-per-fault 256
"$PY" -B "$EXP/scripts/prepare_inputs.py" --root "$EXP" --project-root "$PROJECT" --fresh
for cohort in development evaluation fresh; do
  "$PY" -B -u "$EXP/scripts/evaluate_trajectories.py" --root "$EXP" --project-root "$PROJECT" --cohort "$cohort"
  "$PY" -B "$EXP/scripts/analyze_results.py" --root "$EXP" --cohort "$cohort"
  "$BASE" -B "$EXP/scripts/build_figures.py" --root "$EXP" --cohort "$cohort" --selected-config lr1e3_drop3
done
