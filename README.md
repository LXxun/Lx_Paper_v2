# CCG-G: Cross-Fitted Contextual Gain and Gated Weighting for Active Sensor Selection in Industrial Equipment Fault Diagnosis

This anonymous review package contains the sensor selection code, experiment configurations, and saved numerical results. Cross-fitted contextual gain (CCG) estimates how each unread sensor would change the log probability of the true fault. CCG-G learns how to weight fault classes for sensor selection while keeping the diagnostic update fixed.

[Supplementary Material (PDF)](https://anonymous.4open.science/api/repo/CCG-G-Sensor-Selection/file/Supplementary_Material.pdf) includes method details, proofs, extended results, and case studies.

> If the embedded PDF preview displays only the first six pages, please click [**Raw**](https://anonymous.4open.science/api/repo/CCG-G-Sensor-Selection/file/Supplementary_Material.pdf) or [**Download**](https://anonymous.4open.science/api/repo/CCG-G-Sensor-Selection/file/Supplementary_Material.pdf?download=true) to access the complete 32-page Supplementary Material.

## Verify the package and run offline checks

Start at the repository root. Use a fresh Python 3.11 or 3.12 environment. The first command checks the SHA-256 digest of each distributed file except the checksum index itself. Install the scientific packages once before running the offline examples.

```sh
python tools/verify_review.py
python -m pip install numpy scipy scikit-learn
cd server_project
python -m unittest discover -s scripts -p "test_*core.py" -v
python scripts/scm_generate.py --output-dir data/scm/demo --seed 11
```

The tests use synthetic inputs to check gain estimation, class weighting, gate training, and stopping. Some checks skip when optional libraries such as PyTorch are unavailable. The structural causal model (SCM) example generates a single pilot replicate with NumPy. It checks the generated arrays and reads them back from `data/scm/demo/seed_11.npz`. Look for `"passed": true` in the console and under `validation` in `seed_11_metadata.json`. Use a fresh output directory for another run. The independent confirmation uses separate sources and seeds.

All paths below are relative to `server_project/`. TEP extraction also requires `h5py`. Some experiment scripts import `matplotlib` and `threadpoolctl`. Neural regressors require PyTorch. For drivers that default to `cuda:0`, install a compatible CUDA build or choose CPU where the driver supports it.

## Inspect the reported results

The CSV and JSON summaries can be read without downloading sensor records or training models.

| Comparison | Saved result |
| --- | --- |
| TEP acquisition, runs 61–80 | `outputs/reliability_confirmation_v1/tep/confirmation/metrics.csv` |
| TEP direct regression, runs 141–160 | `experiments/direct_gain_stability_trajectory/analysis/fresh/paired_comparisons.csv` |
| Hydraulic test, four tasks and 423 cycles | `experiments/hydraulic_final_test/report_tables/primary_metrics.csv` |
| Selection regret across three perturbed SCMs | `outputs/reliability_decision_exp013/experiment/scm/macro_perturbed.json` |
| Matched-cost stopping, runs 121–140 | `outputs/reliability_stopping_exp014/experiment/evaluation/clean/matched_comparisons.csv` |
| Transfer to a different operating mode | `experiments/ccg_condition_confirmation/analysis/mode2_mag100/paired_comparisons.csv` |

In the direct regression comparison, `DGR_seed_mean` averages metrics from five separately deployed models. Read the `metric`, `scope`, and `unit` columns together. Shared-state gain measures a single decision. Autonomous trajectories allow each policy to choose its own sequence of channels.

## Rebuild inputs and follow the experiment sequence

Use a separate working copy for reruns. Some drivers expect Linux, fixed input paths, frozen protocol files, or evaluation locks. Check the paths and required arguments before running each stage. Preserve the archived splits and use new output directories.

1. **Tennessee Eastman Process (TEP).** [DTU Tennessee Eastman Reference Data, version 1](https://doi.org/10.11583/DTU.13385936.v1) supplies the HDF5 data. `scripts/tep_window_subset.py` uses `scripts/tep_range_subset.py` and requires HTTP range responses (206). For a small network extraction, run `python scripts/tep_window_subset.py --out data/tep/demo --cache data/tep/cache --faults 1 --runs 1 --workers 1`. The baseline uses faults 1–28 and runs 1–60 in Mode 1 at 100% magnitude. Check `run_manifest.jsonl` and `extraction_summary.json` against the actual simulator seeds. Each input averages 100 observations per channel over hours [30, 35).
2. **Acquisition and gating.** Start with `scripts/run_reliability_v1.py` and `scripts/run_reliability_confirmation.py`. The gate and stopping stages use `scripts/run_decision_exp012.py`, `scripts/generate_decision_exp013_scm.py`, `scripts/run_decision_exp013.py`, and `scripts/run_stopping_exp014.py` in that order. The confirmation drivers require the corresponding frozen fits, independent sources, and pre-evaluation locks.
3. **Hydraulic test rig.** Obtain [UCI dataset 447](https://doi.org/10.24432/C5CW21) (CC BY 4.0) using `download_uci.py` under `experiments/hydraulic_external_validation/scripts/`. Run `prepare_data.py` there in a clean workspace with the expected directories. Preserve the grouped split of 1,360 training, 422 development, and 423 test cycles. Continue under `experiments/` through `hydraulic_diagnostic_adaptation`, `hydraulic_partial_observation`, `hydraulic_development_validation`, and `hydraulic_final_test`. The final model uses 16 statistics per physical sensor.
4. **Regression and transfer.** The stable regression study depends on the stored gate-training targets and diagnostic fits. Under `experiments/direct_gain_stability_trajectory/scripts/`, follow `prepare_inputs.py`, `train_stable.py`, `evaluate_trajectories.py`, and `analyze_results.py`. For shifted TEP conditions, use `experiments/ccg_condition_confirmation/scripts/extract_aligned_windows.py` and evaluate each condition separately with the frozen models.

## Scope and attribution

Raw and prepared sensor observations, binary checkpoints, and large binary arrays are not in Git. The local archive index is optional. Full reruns require rebuilding the missing inputs and dependent fits. Historical hashes describe the original experiment files and can differ after anonymization or filtering. Paths in archived results use `<REPO_ROOT>` for the checkout directory. Paths in experiment configurations are relative to the project directory unless a script resolves them against an individual experiment. Recreate dependent locks in the clean rerun workspace if paths or input digests change. Keep the original archived results unchanged. See [artifact notes](artifacts/README.md) for details.

The direct regression baseline adapts DIME. Its third-party source and Apache 2.0 license are under `experiments/direct_gain_regression_minimal/third_party/DIME/`.
