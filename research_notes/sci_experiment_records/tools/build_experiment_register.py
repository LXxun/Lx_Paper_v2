#!/usr/bin/env python3
"""Archive completed SCI evidence without training, tuning, or modifying sources.

Standard library only. --snapshot-root can be the downloaded server snapshot or
the Linux project root containing the same relative outputs/data/docs paths.
Existing, unrelated output files are never replaced. An unchanged generated
register may be regenerated; source hashes must still match original manifests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
from datetime import datetime, timezone


SERVER_ROOT = "/home/ubuntu/lx_project/industrial_fault_evidence"
GENERATOR = "build_experiment_register.py"
SCHEMA = "sci_evidence_register_v1"
BAC = "balanced_accuracy_observed_classes"
NLL = "nll_all_28_classes"
METRIC_KEYS = [BAC, "macro_f1_observed_classes", NLL, "accuracy"]
MANIFESTS = ["bundle_hashes_sha256.json", "outputs/next_experiments_bundle_manifest.json"]
GROUPS = {
    "EXP-001": "outputs/pilot_v1/scm",
    "EXP-002": "outputs/pilot_v1/tep",
    "EXP-003": "outputs/diagnostic_v2",
    "EXP-004": "outputs/tep_mlp_v1",
    "ENV-001": "outputs/environment",
}
EXTRA_SOURCES = [
    "configs/pilot_v1.json", "configs/diagnostic_v2.json",
    "docs/minimal_protocol_v1.md", "docs/tep_baseline_protocol_v1.md",
    "docs/diagnostic_protocol_v2.md", "docs/tep_torch_protocol_v1.md",
    "scripts/acquisition_core.py", "scripts/scm_generate.py",
    "scripts/run_scm_pilot.py", "scripts/audit_scm_quadrature.py",
    "scripts/summarize_scm_pilot.py", "scripts/tep_baselines.py",
    "scripts/tep_range_subset.py", "scripts/tep_window_subset.py",
    "scripts/diagnose_scm_v2.py", "scripts/tep_torch_baseline.py",
    "scripts/verify_torch_gpu.py", "scripts/setup_torch_env.py",
    "scripts/summarize_next_experiments.py",
    "outputs/pilot_v1/core_selfcheck.json",
    "outputs/pilot_v1/scm_quadrature_audit_high_order.json",
    "data/tep/mode1_minimal_v1/baseline_arrays.npz",
    "data/tep/mode1_minimal_v1/run_manifest.jsonl",
    "data/tep/mode1_minimal_v1/extraction_summary.json",
    "data/tep/mode1_minimal_v1/protocol_frozen_before_extraction.json",
    "data/scm/pilot_v1/seed_11_metadata.json",
    "data/scm/pilot_v1/seed_23_metadata.json",
    "data/scm/pilot_v1/seed_47_metadata.json",
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def csv_bytes(rows):
    if not rows:
        raise ValueError("Refusing an empty evidence table")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8-sig")


def read_json(root, relative):
    return json.loads((root / relative).read_text(encoding="utf-8-sig"))


def read_csv(root, relative):
    with (root / relative).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def one(rows, **selector):
    matches = [r for r in rows if all(str(r[k]) == str(v) for k, v in selector.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one result for {selector}: {len(matches)}")
    return matches[0]


def ref(path, *, json_pointer=None, csv_selector=None, fields=None):
    result = {"source_path": path}
    if json_pointer is not None:
        result["json_pointer"] = json_pointer
    if csv_selector is not None:
        result["csv_selector"] = csv_selector
    if fields is not None:
        result["fields"] = fields
    return result


def metric_row(row):
    return {"split": row["split"], "method": row["method"], "budget": int(row["budget"]),
            "n": int(row["n"]), **{k: float(row[k]) for k in METRIC_KEYS}}


def same(a, b, *, label):
    if not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"Cross-source disagreement for {label}: {a} vs {b}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, outdir = args.snapshot_root.resolve(), args.output_dir.resolve()
    if root == outdir:
        raise ValueError("Output directory must differ from the source root")
    for folder in list(GROUPS.values()) + ["outputs/next_experiments_report", "data", "docs", "configs", "scripts"]:
        protected = (root / folder).resolve()
        if outdir == protected or protected in outdir.parents:
            raise ValueError(f"Output directory overlaps protected sources: {folder}")

    paths = set(EXTRA_SOURCES)
    for folder in list(GROUPS.values()) + ["outputs/next_experiments_report"]:
        paths.update(p.relative_to(root).as_posix() for p in (root / folder).rglob("*") if p.is_file())
    if not paths:
        raise ValueError("No source files found")
    original_manifests = {}
    for rel in MANIFESTS:
        path = root / rel
        if path.is_file():
            obj = read_json(root, rel)
            original_manifests[rel] = obj.get("files", obj)
    if not original_manifests:
        raise ValueError("At least one original bundle manifest must be present")
    before = {rel: digest(root / rel) for rel in sorted(paths | set(original_manifests))}
    source_entries = []
    for rel in sorted(paths):
        covers = []
        for manifest_name, manifest in original_manifests.items():
            expected = manifest.get(rel)
            if expected is None:
                continue
            expected_hash = expected if isinstance(expected, str) else expected["sha256"]
            expected_size = None if isinstance(expected, str) else expected.get("bytes")
            covers.append({"manifest_path": manifest_name, "expected_sha256": expected_hash,
                           "expected_bytes": expected_size,
                           "sha256_matches": expected_hash == before[rel]["sha256"],
                           "bytes_match": expected_size is None or expected_size == before[rel]["bytes"]})
        if not covers or not any(c["sha256_matches"] and c["bytes_match"] for c in covers):
            raise ValueError(f"Source not covered by a matching original manifest: {rel}")
        source_entries.append({"source_path": rel, "server_path": f"{SERVER_ROOT}/{rel}",
                               **before[rel], "original_manifest_coverage": covers})

    tep_path = "outputs/pilot_v1/tep/metrics.csv"
    tep = read_csv(root, tep_path)
    scm_path = "outputs/pilot_v1/scm/test_metrics.csv"
    scm = read_csv(root, scm_path)
    scm_summary_path = "outputs/pilot_v1/scm/test_summary.csv"
    scm_summary = read_csv(root, scm_summary_path)
    scm_primary_path = "outputs/pilot_v1/scm/primary_comparison.json"
    scm_primary = read_json(root, scm_primary_path)
    lambdas_path = "outputs/pilot_v1/scm/selected_lambdas.csv"
    lambdas = read_csv(root, lambdas_path)
    diagnostic_path = "outputs/diagnostic_v2/metrics.json"
    diagnostic = read_json(root, diagnostic_path)
    conditions = diagnostic["all_conditions"]
    mlp_path = "outputs/tep_mlp_v1/metrics.csv"
    mlp = read_csv(root, mlp_path)
    mlp_agg_path = "outputs/tep_mlp_v1/aggregate_three_seeds.json"
    mlp_agg = read_json(root, mlp_agg_path)
    input_audit = read_json(root, "outputs/pilot_v1/tep/input_audit.json")
    extraction = read_json(root, "data/tep/mode1_minimal_v1/extraction_summary.json")
    mlp_summary = read_json(root, "outputs/tep_mlp_v1/summary.json")
    env = read_json(root, "outputs/environment/torch_gpu_check.json")
    diagnostic_checks = read_json(root, "outputs/diagnostic_v2/checks.json")
    diagnostic_completion = read_json(root, "outputs/diagnostic_v2/completion.json")
    scm_completion = read_json(root, "outputs/pilot_v1/scm/completion.json")
    if not (len(scm) == 216 and len(scm_summary) == 36 and len(lambdas) == 6
            and len(tep) == 84 and len(mlp) == 6 and len(conditions) == 6):
        raise ValueError("Frozen experiment row counts do not match")
    if not (scm_completion["complete"] and diagnostic_completion["complete"]
            and input_audit["passed"] and diagnostic_checks["passed"] and env["passed"]
            and mlp_summary["status"] == "completed"):
        raise ValueError("A completed experiment or integrity check is missing")

    # F01: same diagnostic model and query budget, different acquisition rules.
    f01_records, f01_refs = [], []
    for split in ["validation", "test"]:
        posterior = one(tep, split=split, method="posterior_mean_separation", budget=4)
        fisher = one(tep, split=split, method="fisher_fixed", budget=4)
        random_rows = [one(tep, split=split, method=f"random_{seed}", budget=4) for seed in [11, 23, 47]]
        p, f = float(posterior[BAC]), float(fisher[BAC])
        r = statistics.mean(float(row[BAC]) for row in random_rows)
        f01_records.append({"split": split, "budget": 4, "posterior_bac": p, "fisher_bac": f,
                            "random_three_path_mean_bac": r,
                            "posterior_minus_fisher_pp": 100 * (p - f),
                            "posterior_minus_random_pp": 100 * (p - r),
                            "random_path_values": {row["method"]: float(row[BAC]) for row in random_rows}})
        f01_refs.extend(ref(tep_path, csv_selector={"split": split, "method": row["method"], "budget": 4}, fields=[BAC])
                        for row in [posterior, fisher] + random_rows)
    f01 = {"id": "F01", "title_zh": "相同预算下，后验引导选择改善故障分类表现",
           "experiment_ids": ["EXP-002"], "values": f01_records, "source_refs": f01_refs,
           "calculation": "random mean = arithmetic mean of seeds 11/23/47; percentage-point difference = 100 * (posterior BAC - comparator BAC)",
           "paper_use": "motivation and baseline comparison", "scope": "same fixed TEP split, Gaussian diagnostic model, and 4 equal-cost measured channels; posterior mean separation is a baseline, not the proposed contribution"}

    # F02 and F03: retain both partitions and every frozen budget.
    posterior_rows = [metric_row(one(tep, split=s, method="posterior_mean_separation", budget=b))
                      for s in ["validation", "test"] for b in [0, 1, 2, 4, 8, 16, 32, 41]]
    f02_records = []
    for split in ["validation", "test"]:
        b8 = one(posterior_rows, split=split, budget=8)
        full = one(posterior_rows, split=split, budget=41)
        f02_records.append({"split": split, "selected_channels": 8, "full_channels": 41,
                            "channel_reduction_fraction": 1 - 8 / 41,
                            "selected_bac": b8[BAC], "full_bac": full[BAC],
                            "bac_loss_pp": 100 * (full[BAC] - b8[BAC]),
                            "bac_retention_ratio": b8[BAC] / full[BAC]})
    f02 = {"id": "F02", "title_zh": "少量经过选择的通道接近全通道分类表现",
           "experiment_ids": ["EXP-002"], "values": f02_records,
           "source_refs": [ref(tep_path, csv_selector={"split": s, "method": "posterior_mean_separation", "budget": b}, fields=[BAC]) for s in ["validation", "test"] for b in [8, 41]],
           "calculation": "channel reduction = (41 - 8) / 41; BAC loss in percentage points = 100 * (BAC41 - BAC8)",
           "paper_use": "budget-performance trade-off", "scope": "equal unit cost per acquired channel; this percentage describes channel counts, not measured industrial labor/time/currency savings"}
    f03_changes = []
    for split in ["validation", "test"]:
        for low, high in [(8, 16), (16, 41), (8, 41)]:
            a, b = one(posterior_rows, split=split, budget=low), one(posterior_rows, split=split, budget=high)
            f03_changes.append({"split": split, "budget_from": low, "budget_to": high,
                                "bac_change_pp": 100 * (b[BAC] - a[BAC]), "nll_change": b[NLL] - a[NLL]})
    f03 = {"id": "F03", "title_zh": "新增证据不保证当前模型的概率评分持续改善",
           "experiment_ids": ["EXP-002"], "values": posterior_rows, "changes": f03_changes,
           "source_refs": [ref(tep_path, csv_selector={"split": s, "method": "posterior_mean_separation"}, fields=["budget", BAC, NLL]) for s in ["validation", "test"]],
           "calculation": "differences between pre-specified budgets; NLL lower is better",
           "paper_use": "motivation for acquisition reliability and stopping", "scope": "observed budget curves; no cause attributed to redundancy, model error, or miscalibration, and no optimal stopping threshold selected from test results"}

    # F04: all six conditions, both correlation measures and all scale conventions.
    f04_records = []
    association_rows = []
    for i, condition in enumerate(conditions):
        a = condition["initial_primary_associations"]
        if a["channel_count"] != 12:
            raise ValueError("Expected 12 channels per diagnostic initial association")
        kept = {k: v for k, v in a.items() if k != "channel_count"}
        f04_records.append({"seed": condition["seed"], "scenario": condition["scenario"],
                            "channel_count": a["channel_count"], "associations": kept,
                            "source_ref": ref(diagnostic_path, json_pointer=f"/all_conditions/{i}/initial_primary_associations")})
        for association, correlations in kept.items():
            for kind, result in correlations.items():
                association_rows.append({"seed": condition["seed"], "scenario": condition["scenario"],
                                         "association": association, "correlation": kind,
                                         "n_channels": result["n"], "value": result["value"],
                                         "undefined_reason": result["undefined_reason"],
                                         "source_path": diagnostic_path,
                                         "json_pointer": f"/all_conditions/{i}/initial_primary_associations/{association}/{kind}/value"})
    f04 = {"id": "F04", "title_zh": "扰动机制先验下，模型分歧与模型平均预测偏差相关",
           "experiment_ids": ["EXP-003"], "values": f04_records,
           "definitions": {"U": "I(M; X_j | Y, O)", "B_mix": "mean_c (mean_m mu_mcj - oracle_mu_cj)^2",
                           "B_member": "mean_mc (mu_mcj - oracle_mu_cj)^2", "V_member": "mean_c Var_m(mu_mcj)",
                           "decomposition": "B_member = B_mix + V_member", "fixed_scale_s2": "mean_mc fitted variance_mcj",
                           "scaled_bias": "raw bias / fixed_scale_s2", "standardized_nll": "raw conditional density NLL - 0.5 * log(fixed_scale_s2)"},
           "source_refs": [ref(diagnostic_path, json_pointer="/all_conditions"), ref("outputs/diagnostic_v2/channel_metrics.csv", csv_selector={"context": "initial"})],
           "paper_use": "mechanism signal analysis; rationale for reliability-aware acquisition",
           "scope": "six separately reported seed/prior conditions, 12 channel pairs each, 960 new independent runs reused across the two prior scenarios; no p-values or pooled independent-mechanism claim"}

    # F05: recompute three-seed means and sample SD directly from seed rows.
    f05_records, full_rows = [], []
    for split in ["validation", "test"]:
        agg = one(mlp_agg, split=split)
        three = [one(mlp, split=split, seed=seed) for seed in [11, 23, 47]]
        for metric in METRIC_KEYS:
            vals = [float(r[metric]) for r in three]
            same(statistics.mean(vals), agg["metrics"][metric]["mean"], label=f"MLP {split} {metric} mean")
            same(statistics.stdev(vals), agg["metrics"][metric]["sample_sd"], label=f"MLP {split} {metric} SD")
        gaussian = metric_row(one(tep, split=split, method="gaussian_full_reference", budget=41))
        logistic = metric_row(one(tep, split=split, method="logistic_full_reference", budget=41))
        means = {k: agg["metrics"][k]["mean"] for k in METRIC_KEYS}
        f05_records.append({"split": split, "budget": 41, "gaussian": gaussian, "logistic": logistic,
                            "mlp_three_seed": agg["metrics"], "mlp_per_seed": [{"seed": int(r["seed"]), **metric_row(r)} for r in three],
                            "mlp_minus_gaussian_bac_pp": 100 * (means[BAC] - gaussian[BAC]),
                            "mlp_minus_gaussian_nll": means[NLL] - gaussian[NLL]})
        for r in [gaussian, logistic]:
            full_rows.append({**r, "seed": "single_fit", "aggregation": "single_fit"})
        for r in three:
            full_rows.append({**metric_row(r), "seed": r["seed"], "aggregation": "individual_training_seed"})
        full_rows.append({"split": split, "method": "mlp_full_capacity_reference", "budget": 41,
                          "n": int(three[0]["n"]), "seed": "11;23;47", "aggregation": "mean_across_training_seeds",
                          **means, **{k + "_sample_sd": agg["metrics"][k]["sample_sd"] for k in METRIC_KEYS}})
    f05 = {"id": "F05", "title_zh": "分类表现与对数概率评分反映不同评价侧面",
           "experiment_ids": ["EXP-002", "EXP-004"], "values": f05_records,
           "source_refs": [ref(tep_path, csv_selector={"budget": 41}), ref(mlp_path), ref(mlp_agg_path)],
           "calculation": "MLP mean and sample SD recomputed from seeds 11/23/47 on the same data split",
           "paper_use": "full-feature model reference and dual-metric evaluation rationale",
           "scope": "MLP has lower BAC and lower NLL than Gaussian; NLL is a log-probability score, not a standalone calibration measure; Gaussian uniform prior differs from unweighted MLP/logistic fitting"}

    # Retain the original method hypothesis outcome, including each selected lambda.
    for scenario in ["clean", "perturbed"]:
        differences = []
        for seed in [11, 23, 47]:
            penalized = one(scm_summary, seed=seed, scenario=scenario, policy="penalized_cmi")
            ensemble = one(scm_summary, seed=seed, scenario=scenario, policy="ensemble_cmi")
            delta = float(penalized["balanced_accuracy_auc_0_6"]) - float(ensemble["balanced_accuracy_auc_0_6"])
            differences.append(delta)
            same(delta, scm_primary[scenario]["seed_differences"][str(seed)], label=f"SCM {seed}/{scenario} delta")
            same(delta, float(one(lambdas, seed=seed, scenario=scenario)["test_auc_difference"]), label=f"lambda table {seed}/{scenario}")
        same(statistics.mean(differences), scm_primary[scenario]["mean_difference"], label=f"SCM {scenario} mean delta")
    method_control = {"id": "C01", "title_zh": "固定线性分歧惩罚的首轮受控对照",
                      "experiment_ids": ["EXP-001"], "primary_comparison": scm_primary,
                      "selected_lambdas_all_six_conditions": lambdas,
                      "source_refs": [ref(scm_primary_path), ref(scm_summary_path), ref(lambdas_path)],
                      "paper_use": "method-development record and complete controlled comparison",
                      "interpretation": "The tested fixed penalty did not improve the prespecified mean BAC AUC. Signal association in F04 and policy benefit are distinct questions; preserve this result when designing the next method."}

    # Copy every existing CSV in the four experiment groups, byte for byte.
    payloads, table_catalog = {}, []
    for experiment_id, folder in GROUPS.items():
        for rel in sorted(p for p in paths if p.startswith(folder + "/") and p.endswith(".csv")):
            suffix = rel[len(folder) + 1:].replace("/", "__")
            target = f"tables/{experiment_id.lower()}_{suffix}"
            payloads[target] = (root / rel).read_bytes()
            table_catalog.append({"path": target, "experiment_id": experiment_id, "kind": "byte_identical_source_csv",
                                  "source_path": rel, "sha256": before[rel]["sha256"], "bytes": before[rel]["bytes"]})
    derived_tables = {
        "tables/f01_strategy_comparison.csv": [{k: v for k, v in r.items() if k != "random_path_values"} for r in f01_records],
        "tables/f02_budget_tradeoff.csv": f02_records,
        "tables/f03_posterior_budget_curve.csv": posterior_rows,
        "tables/f03_budget_changes.csv": f03_changes,
        "tables/f04_all_associations.csv": association_rows,
        "tables/f05_full_feature_models.csv": full_rows,
    }
    for target, rows in derived_tables.items():
        payloads[target] = csv_bytes(rows)
        table_catalog.append({"path": target, "kind": "derived_from_existing_results", "rows": len(rows),
                              "sha256": hashlib.sha256(payloads[target]).hexdigest(), "bytes": len(payloads[target])})

    split_counts = {split: sum(counts) for split, counts in input_audit["class_counts"].items()}
    if split_counts != {"train": 1157, "validation": 278, "test": 245} or extraction["included"] != 1680:
        raise ValueError("Unexpected TEP data coverage")
    experiments = [
        {"id": "EXP-001", "title_zh": "受控 SCM 首轮策略与固定分歧惩罚对照", "status": "completed",
         "protocol_path": "docs/minimal_protocol_v1.md", "config_path": "configs/pilot_v1.json",
         "entry_script": "scripts/run_scm_pilot.py", "result_dir": GROUPS["EXP-001"],
         "design": {"seeds": [11, 23, 47], "scenarios": ["clean", "perturbed"], "channels": 12, "classes": 4,
                    "budgets": [0, 1, 2, 4, 6, 12], "policies": ["random", "fixed", "single_cmi", "ensemble_cmi", "mean_separation", "penalized_cmi"],
                    "lambda_candidates": [0, 0.1, 0.3, 1], "selection": "maximum validation BAC AUC over budget 0–6; ties choose smaller lambda",
                    "test_runs_total": scm_completion["test_runs_total"], "same_test_runs_reused_across_scenarios_and_methods": True,
                    "primary_metric": "normalized trapezoidal BAC AUC over budget 0–6", "quadrature_nodes": 641},
         "result_rows": len(scm), "summary_rows": len(scm_summary), "completed_utc": scm_completion["completed_utc"],
         "finding_ids": ["C01"], "integrity_source": "outputs/pilot_v1/scm/checks.json"},
        {"id": "EXP-002", "title_zh": "公开 TEP 预算曲线与全特征传统基线", "status": "completed",
         "protocol_path": "docs/tep_baseline_protocol_v1.md", "frozen_run_protocol": "outputs/pilot_v1/tep/protocol_frozen_before_evaluation.json",
         "entry_script": "scripts/tep_baselines.py", "result_dir": GROUPS["EXP-002"],
         "design": {"dataset": "DTU extended TEP v1", "dataset_doi": "10.11583/DTU.13385936.v1", "mode": 1, "fault_magnitude_percent": 100,
                    "classes": 28, "requested_runs": 1680, "included_runs": 1680, "excluded_runs": 0,
                    "split_counts": split_counts, "true_seed_cross_split_violations": input_audit["seed_cross_split_violations"],
                    "features": "41 measured channel means of complete [30,35) hour window",
                    "budgets": [0, 1, 2, 4, 8, 16, 32, 41], "random_path_seeds": [11, 23, 47],
                    "diagnosis_condition": "fault already known to have occurred; 28 fault classes, no normal class",
                    "source_full_file_md5_verified": extraction["source_full_file_md5_verified"]},
         "result_rows": len(tep), "finding_ids": ["F01", "F02", "F03", "F05"],
         "integrity_source": "outputs/pilot_v1/tep/input_audit.json"},
        {"id": "EXP-003", "title_zh": "独立 SCM 样本上的分歧、预测偏差与信息收益诊断", "status": "completed",
         "protocol_path": "docs/diagnostic_protocol_v2.md", "config_path": "configs/diagnostic_v2.json",
         "entry_script": "scripts/diagnose_scm_v2.py", "result_dir": GROUPS["EXP-003"],
         "design": {"independent_new_runs": diagnostic_checks["independent_run_count"], "seeds": [11, 23, 47],
                    "runs_per_class_per_seed": 80, "classes": 4, "channels": 12, "cohort_namespace": 205,
                    "prior_scenarios": ["clean", "perturbed"], "fixed_contexts": [[], [0], [0, 1]],
                    "same_cohort_reused_across_scenarios": True, "parameter_selection": False,
                    "old_run_or_performance_arrays_read": diagnostic_checks["old_run_or_performance_arrays_read"]},
         "completion": diagnostic_completion, "finding_ids": ["F04"], "integrity_source": "outputs/diagnostic_v2/checks.json"},
        {"id": "EXP-004", "title_zh": "GPU MLP 全特征容量参照", "status": "completed",
         "protocol_path": "docs/tep_torch_protocol_v1.md", "frozen_run_protocol": "outputs/tep_mlp_v1/protocol_frozen_before_training.json",
         "entry_script": "scripts/tep_torch_baseline.py", "result_dir": GROUPS["EXP-004"],
         "design": {"data_and_split": "same as EXP-002", "input_channels": 41, "architecture": [41, 128, 64, 28],
                    "training_seeds": [11, 23, 47], "checkpoint_selection": "validation NLL only",
                    "test_passes_per_seed": {str(r["seed"]): r["test_passes"] for r in mlp_summary["test_evaluation_receipts"]},
                    "parameter_count": mlp_summary["selected_models"][0]["parameter_count"],
                    "device": mlp_summary["cuda"]["name"], "training_selection_test_seconds": mlp_summary["elapsed_training_selection_and_evaluation_seconds"]},
         "result_rows": len(mlp), "completed_utc": mlp_summary["finished_at_utc"], "finding_ids": ["F05"],
         "integrity_source": "outputs/tep_mlp_v1/input_audit.json",
         "role": "flexible model capacity reference, not a representation ceiling or mechanism-policy test"},
        {"id": "ENV-001", "title_zh": "项目独立 PyTorch CUDA 工程验证", "status": "passed",
         "entry_script": "scripts/verify_torch_gpu.py", "result_dir": GROUPS["ENV-001"],
         "source_ref": ref("outputs/environment/torch_gpu_check.json"),
         "values": {k: env[k] for k in ["timestamp_utc", "torch", "torch_bundled_cuda", "cuda_available", "visible_device_count", "device_name", "host_driver_changes", "matmul_max_abs_error", "optimizer_backward_passed", "passed"]},
         "role": "engineering reproducibility only; not scientific performance evidence"},
    ]
    created = datetime.now(timezone.utc).isoformat()
    index = {"schema_version": SCHEMA, "generated_by": GENERATOR, "created_utc": created,
             "scope": "retrospective record of completed experiments; no new training, no parameter selection, no rewritten raw results",
             "path_convention": "source_path/result_dir/protocol_path/entry_script are relative to --snapshot-root; table paths are relative to this register; server paths appear only in source_manifest.json",
             "experiments": experiments, "findings": [f01, f02, f03, f04, f05], "method_controls": [method_control],
             "tables": table_catalog, "source_manifest": "source_manifest.json", "validation": "register_validation.json"}
    after = {rel: digest(root / rel) for rel in before}
    changed = [rel for rel in before if before[rel] != after[rel]]
    if changed:
        raise ValueError(f"Source files changed during registration: {changed}")
    source_manifest = {"schema_version": SCHEMA, "generated_by": GENERATOR, "created_utc": created,
                       "server_project_root": SERVER_ROOT, "source_file_count": len(source_entries),
                       "original_manifests": [{"path": rel, **before[rel]} for rel in original_manifests],
                       "files": [{**entry, "before_sha256": before[entry["source_path"]]["sha256"],
                                  "after_sha256": after[entry["source_path"]]["sha256"], "unchanged_during_registration": True}
                                 for entry in source_entries]}
    payloads["evidence_index.json"] = json_bytes(index)
    payloads["source_manifest.json"] = json_bytes(source_manifest)

    # Refuse to overwrite user-created files or previously edited generated files.
    validation_path = outdir / "register_validation.json"
    previous = read_json(outdir, "register_validation.json") if validation_path.is_file() else None
    if previous and previous.get("generated_by") != GENERATOR:
        raise ValueError("Existing validation file belongs to another author")
    previous_outputs = {r["path"]: r for r in previous.get("generated_files", [])} if previous else {}
    for target in payloads:
        dest = outdir / target
        if dest.exists():
            if target not in previous_outputs or digest(dest)["sha256"] != previous_outputs[target]["sha256"]:
                raise ValueError(f"Refusing to overwrite an untracked/edited output: {target}")
    outdir.mkdir(parents=True, exist_ok=True)
    for target, data in payloads.items():
        dest = outdir / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    generated_files = [{"path": rel, **digest(outdir / rel)} for rel in sorted(payloads)]
    copied = [t for t in table_catalog if t["kind"] == "byte_identical_source_csv"]
    copied_identical = all(digest(outdir / t["path"])["sha256"] == before[t["source_path"]]["sha256"] for t in copied)
    final = {rel: digest(root / rel) for rel in before}
    source_unchanged = before == final
    validation = {"schema_version": SCHEMA, "generated_by": GENERATOR, "created_utc": created,
                  "passed": copied_identical and source_unchanged,
                  "no_training_or_tuning_performed": True, "source_files_unchanged_before_after": source_unchanged,
                  "referenced_source_count": len(source_entries), "all_referenced_sources_covered_by_matching_original_manifest": True,
                  "byte_identical_copied_table_count": len(copied), "all_copied_tables_identical": copied_identical,
                  "experiment_count": 4, "engineering_check_count": 1, "finding_count": 5,
                  "scm_test_metric_rows": len(scm), "scm_policy_condition_summary_rows": len(scm_summary),
                  "tep_metric_rows": len(tep), "mlp_metric_rows": len(mlp), "diagnostic_conditions": len(conditions),
                  "mlp_means_and_sample_sd_recomputed": True, "scm_primary_delta_recomputed": True,
                  "tep_split_counts": split_counts, "generated_files": generated_files,
                  "note": "Validation file excludes its own hash to avoid recursive hashing. No new significance tests or performance claims are generated."}
    validation_path.write_bytes(json_bytes(validation))
    if not validation["passed"]:
        raise ValueError("Post-write source/copy verification failed")
    print(json.dumps({"passed": True, "sources": len(source_entries), "copied_tables": len(copied),
                      "generated_files": len(generated_files) + 1, "experiments": 4, "findings": 5}, ensure_ascii=False))


if __name__ == "__main__":
    main()
