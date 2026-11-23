#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/lx_project/industrial_fault_evidence
EXP=$PWD/experiments/ccg_condition_confirmation
PY=$PWD/.venv_torch/bin/python
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
test -f "$EXP/configs/protocol.json"
for logfile in extraction_aligned preparation evaluate_mode1_mag50 analyze_mode1_mag50 verify_mode1_mag50 evaluate_mode2_mag100 analyze_mode2_mag100 verify_mode2_mag100 figures; do
  test ! -e "$EXP/logs/${logfile}.log"
done
date --iso-8601=seconds
echo 'EXTRACT_FROZEN_SELECTION'
/home/ubuntu/anaconda3/bin/python -B -u "$EXP/scripts/extract_aligned_windows.py" --root "$EXP" --project-root "$PWD" --extract --protocol "$EXP/configs/protocol.json" --workers 16 --run-chunk-size 5 > "$EXP/logs/extraction_aligned.log" 2>&1
echo 'INDEPENDENT_INPUT_PREPARATION'
"$PY" -B -u "$EXP/scripts/prepare_conditions.py" --root "$EXP" --project-root "$PWD" > "$EXP/logs/preparation.log" 2>&1
for cohort in mode1_mag50 mode2_mag100; do
  echo "EVALUATE_${cohort}"
  "$PY" -B -u "$EXP/scripts/evaluate_conditions.py" --root "$EXP" --project-root "$PWD" --cohort "$cohort" > "$EXP/logs/evaluate_${cohort}.log" 2>&1
  echo "ANALYZE_${cohort}"
  "$PY" -B -u "$EXP/scripts/analyze_conditions.py" --root "$EXP" --cohort "$cohort" > "$EXP/logs/analyze_${cohort}.log" 2>&1
  echo "VERIFY_${cohort}"
  "$PY" -B -u "$EXP/scripts/verify_conditions.py" --root "$EXP" --project-root "$PWD" --cohort "$cohort" > "$EXP/logs/verify_${cohort}.log" 2>&1
done
echo 'FIGURES'
"$PY" -B -u "$EXP/scripts/build_figures.py" --root "$EXP" > "$EXP/logs/figures.log" 2>&1
date --iso-8601=seconds
echo 'FORMAL_PIPELINE_COMPLETE'
