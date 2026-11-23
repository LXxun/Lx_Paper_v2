"""Read frozen summary artifacts; do not train, rerun evaluation, or edit papers."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
seen = {}

def read_csv(relative):
    path = ROOT / relative
    seen[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

tep = read_csv("research_notes/reliability_confirmation_v1/results/tep/paired_differences.csv")
scm = read_csv("research_notes/reliability_confirmation_v1/results/scm/paired_regret_comparisons.csv")
macro = read_csv("research_notes/reliability_confirmation_exp013/results/scm_perturbed_macro.csv")
ess_metrics = read_csv("research_notes/exploratory_gate_ess_diagnostic/ess/method_metrics.csv")
ess_paired = read_csv("research_notes/exploratory_gate_ess_diagnostic/ess/paired_differences.csv")
stop = read_csv("research_notes/reliability_stopping_exp014/results/matched_comparisons.csv")
snapshot_pairs = {
    "research_notes/reliability_confirmation_v1/results/tep/paired_differences.csv":
    "outputs/sci_minimal/results/reliability_confirmation_v1_snapshot/outputs/reliability_confirmation_v1/report/paired_differences.csv",
    "research_notes/reliability_confirmation_v1/results/scm/paired_regret_comparisons.csv":
    "outputs/sci_minimal/results/reliability_confirmation_v1_snapshot/outputs/reliability_confirmation_v1/scm_report/paired_regret_comparisons.csv",
    "research_notes/reliability_confirmation_exp013/results/scm_perturbed_macro.csv":
    "outputs/sci_minimal/results/reliability_decision_exp013_snapshot/outputs/reliability_decision_exp013/report/scm_perturbed_macro.csv",
    "research_notes/reliability_stopping_exp014/results/matched_comparisons.csv":
    "outputs/sci_minimal/results/reliability_stopping_exp014_snapshot/outputs/reliability_stopping_exp014/report/matched_comparisons.csv",
}
snapshot_checks = []
for local, frozen in snapshot_pairs.items():
    frozen_digest = hashlib.sha256((ROOT / frozen).read_bytes()).hexdigest()
    assert frozen_digest == seen[local], (local, frozen)
    snapshot_checks.append({"reader_path": local, "frozen_snapshot_path": frozen,
                            "sha256": frozen_digest, "identical": True})

def macro_value(method, metric):
    return float(next(r["mean"] for r in macro if r["kind"] == "absolute"
                      and r["method"] == method and r["metric"] == metric))

headline = []
for baseline, metric, expected in [("q", "selection_regret", 40.40),
                                    ("nll_gate", "candidate_rmse", 55.98),
                                    ("joint_global", "selection_regret", 41.91)]:
    original = macro_value(baseline, metric)
    revised = macro_value("joint_gate", metric)
    relative_reduction = 100 * (original - revised) / original
    assert round(relative_reduction, 2) == expected
    ci = next(r for r in macro if r["kind"] == "joint_minus_comparator"
              and r["method"] == baseline and r["metric"] == metric)
    headline.append({"cohort": "EXP-013 new SCM runs; equal-weight prespecified three perturbed mechanisms",
                     "baseline": baseline, "method": "joint_gate", "metric": metric,
                     "baseline_value": original, "method_value": revised,
                     "relative_reduction_percent": relative_reduction,
                     "difference": float(ci["mean"]),
                     "difference_ci95": [float(ci["ci95_low"]), float(ci["ci95_high"])]})

context = []
for condition in sorted({r["condition"] for r in ess_metrics}):
    rows = {r["method"]: r for r in ess_metrics if r["condition"] == condition and r["stratum"] == "all"}
    context.append({"condition": condition,
                    "rmse_k0_minus_global": float(rows["context_k0"]["rmse"]) - float(rows["global_oof"]["rmse"]),
                    "regret_k0_minus_global": float(rows["context_k0"]["regret"]) - float(rows["global_oof"]["regret"]),
                    "ci": "not calculated for this contrast in existing records; do not transfer k8 intervals"})

result = {
    "scope": "Read-only provenance and claim audit; existing-result arithmetic only; no training, search, new data or manuscript modifications",
    "input_hashes": seen,
    "frozen_snapshot_identity_checks": snapshot_checks,
    "sources_by_section": {
        "headline_percentage_checks": "research_notes/reliability_confirmation_exp013/results/scm_perturbed_macro.csv",
        "tep_same_cohort_differences": "research_notes/reliability_confirmation_v1/results/tep/paired_differences.csv",
        "crossfit_scm_direct_ablation": "research_notes/reliability_confirmation_v1/results/scm/paired_regret_comparisons.csv",
        "context_only_point_differences": "research_notes/exploratory_gate_ess_diagnostic/ess/method_metrics.csv",
        "ess_all_state_metrics": "research_notes/exploratory_gate_ess_diagnostic/ess/method_metrics.csv",
        "ess_all_state_pairs": "research_notes/exploratory_gate_ess_diagnostic/ess/paired_differences.csv",
        "macro_objective_and_state_dependence": "research_notes/reliability_confirmation_exp013/results/scm_perturbed_macro.csv",
        "stopping_clean_B8": "research_notes/reliability_stopping_exp014/results/matched_comparisons.csv",
    },
    "headline_percentage_checks": headline,
    "tep_same_cohort_differences": [r for r in tep if r["dataset"] == "confirmation" and r["comparator"] in
                                    ("posterior_mean_separation", "plugin_eig", "knn_empirical_gain", "oof_global", "insample_contextual")],
    "crossfit_scm_direct_ablation": [r for r in scm if r["comparator"] == "insample_contextual"],
    "context_only_point_differences": context,
    "ess_all_state_metrics": [r for r in ess_metrics if r["stratum"] == "all"],
    "ess_all_state_pairs": [r for r in ess_paired if r["stratum"] == "all"],
    "macro_objective_and_state_dependence": [r for r in macro if r["metric"] in ("candidate_rmse", "selection_regret")],
    "stopping_clean_B8": [r for r in stop if r["condition"] == "clean" and r["budget"] == "8"],
    "unchanged_input_hashes": all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in seen.items()),
}
assert result["unchanged_input_hashes"]
(OUT / "evidence_extract.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"output": str(OUT / "evidence_extract.json"), "inputs_unchanged": True,
                  "headline_checks": headline, "context_only": context}, ensure_ascii=False, indent=2))
