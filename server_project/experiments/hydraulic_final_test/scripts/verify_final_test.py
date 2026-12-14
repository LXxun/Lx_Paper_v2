"""HYD-005 independent frozen-artifact verification on the 4090 server.

No fitting, new policy evaluation or parameter search. The user-authorized final test is read.
Bootstrap statistics are independently reconstructed from group-level sufficient
statistics, unlike the evaluation runner's row-weight calculation.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

TASKS = ("cooler", "valve", "pump", "accumulator")
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig",
           "posterior_mean_separation")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


class Checks:
    def __init__(self):
        self.count = 0
        self.max_absolute_error_by_kind = {}

    def check(self, condition, description):
        if not bool(condition):
            raise AssertionError(description)
        self.count += 1

    def close(self, actual, expected, description, atol=1e-9, rtol=0,
              kind="metric_and_interval"):
        a, b = np.asarray(actual), np.asarray(expected)
        error = float(np.max(np.abs(a - b))) if a.size else 0.0
        self.max_absolute_error_by_kind[kind] = max(error, self.max_absolute_error_by_kind.get(kind, 0.0))
        np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, equal_nan=False,
                                   err_msg=description)
        self.count += 1


def auc(curves):
    # Explicit fixed trapezoidal weights, independent of the runner's slicing.
    return np.asarray(curves)[..., :5] @ np.asarray([.125, .25, .25, .25, .125])


def ci(values):
    return np.quantile(values, [.025, .975], axis=0)


def verify_draws(checks, saved, groups, targets):
    unique, inverse = np.unique(groups, return_inverse=True)
    checks.check(np.array_equal(saved["group_values"], unique), "Bootstrap group order")
    checks.check(np.array_equal(saved["row_group_index"], inverse), "Bootstrap row-group mapping")
    counts = saved["group_draw_counts"]
    checks.check(counts.shape == (2000, 63), "Bootstrap dimensions")
    checks.check(np.issubdtype(counts.dtype, np.integer) and np.all(counts >= 0), "Bootstrap nonnegative integer multiplicities")
    checks.check(np.all(counts.sum(axis=1) == 63), "Each bootstrap draw contains63 groups")
    checks.check(int(saved["seed"]) == 2026111904, "Frozen bootstrap seed")
    support_matrices = []
    for ti in range(4):
        classes = int(targets[:, ti].max()) + 1
        support = np.zeros((63, classes), dtype=np.int64)
        np.add.at(support, (inverse, targets[:, ti]), 1)
        checks.check(np.all(counts @ support > 0), f"Bootstrap class coverage task{ti}")
        support_matrices.append(support)
    # Reproduce the label-only acceptance rule without importing runner helpers.
    rng = np.random.default_rng(2026111904)
    accepted, rejected = [], 0
    while len(accepted) < 2000:
        draw = np.bincount(rng.integers(63, size=63), minlength=63)
        if all(np.all(draw @ support > 0) for support in support_matrices):
            accepted.append(draw)
        else:
            rejected += 1
    checks.check(np.array_equal(np.stack(accepted), counts), "All2000 frozen bootstrap draws independently reproduced")
    checks.check(int(saved["missing_class_redraws"]) == rejected, "Missing-class redraw count")
    return unique, inverse, counts, support_matrices, rejected


def recompute_bootstrap(checks, outputs, targets, groups, saved):
    unique, inverse, draws, supports, rejected = verify_draws(checks, saved, groups, targets)
    checks.check(saved["methods"].tolist() == list(METHODS), "Bootstrap method order")
    checks.check(saved["tasks"].tolist() == list(TASKS), "Bootstrap task order")
    group_size = np.bincount(inverse, minlength=len(unique))
    sampled_size = draws @ group_size
    boot_bac = np.empty((2000, 5, 4, 15))
    boot_nll = np.empty_like(boot_bac)
    boot_gain = np.empty((2000, 5, 4))
    point_bac = np.empty((5, 4, 15))
    point_nll = np.empty_like(point_bac)
    point_gain = np.empty((5, 4))
    for mi, method in enumerate(METHODS):
        for ti, task in enumerate(TASKS):
            y = targets[:, ti]
            lp = outputs[(method, task)]["logp"]
            prediction = lp.argmax(axis=2)
            correct = prediction == y[:, None]
            losses = -lp[np.arange(len(y)), :, y]
            c = lp.shape[2]
            group_correct = np.zeros((63, c, 15), dtype=np.int64)
            np.add.at(group_correct, (inverse, y), correct.astype(np.int64))
            sampled_correct = np.einsum("bg,gct->bct", draws, group_correct)
            sampled_support = draws @ supports[ti]
            boot_bac[:, mi, ti] = (sampled_correct / sampled_support[:, :, None]).mean(axis=1)
            group_losses = np.zeros((63, 15))
            np.add.at(group_losses, inverse, losses)
            boot_nll[:, mi, ti] = (draws @ group_losses) / sampled_size[:, None]
            # Gains telescope, so use group loss totals at budgets0 and4.
            group_gain = (group_losses[:, 0] - group_losses[:, 4]) / 4
            boot_gain[:, mi, ti] = (draws @ group_gain) / sampled_size
            point_bac[mi, ti] = (group_correct.sum(axis=0) / supports[ti].sum(axis=0)[:, None]).mean(axis=0)
            point_nll[mi, ti] = group_losses.sum(axis=0) / len(y)
            point_gain[mi, ti] = group_gain.sum() / len(y)
    boot_auc = auc(boot_bac)
    checks.close(saved["bac_curves"], boot_bac, "All bootstrap BAC curves", kind="bootstrap_recomputation")
    checks.close(saved["nll_curves"], boot_nll, "All bootstrap NLL curves", kind="bootstrap_recomputation")
    checks.close(saved["bac_auc_0_4"], boot_auc, "All bootstrap low-budget AUC", kind="bootstrap_recomputation")
    checks.close(saved["mean_realized_gain_per_read_0_4"], boot_gain, "All bootstrap realized gains", kind="bootstrap_recomputation")
    return {"bac": boot_bac, "nll": boot_nll, "auc": boot_auc, "gain": boot_gain,
            "point_bac": point_bac, "point_nll": point_nll, "point_auc": auc(point_bac),
            "point_gain": point_gain, "missing_class_redraws": rejected}


def verify_intervals(checks, estimates, saved, summary):
    checks.check(saved["n_draws"] == 2000 and saved["n_groups"] == 63, "CI bootstrap scope")
    checks.check(saved["missing_class_redraws"] == estimates["missing_class_redraws"], "CI redraw count")
    checks.check(saved["seed"] == 2026111904, "CI bootstrap seed")
    checks.check(len(saved["contrasts"]) == 20, "Exactly four baselines times five task summaries")
    indexed = {(r["comparison"], r["task"]): r for r in saved["contrasts"]}
    checks.check(len(indexed) == 20, "Contrast identities unique")
    primary_count = 0
    for bi, baseline in enumerate(METHODS[1:], start=1):
        for ti, task in enumerate((*TASKS, "four_task_equal_mean")):
            row = indexed[(f"ccg_minus_{baseline}", task)]
            is_primary = baseline == "oof_global" and ti == 4
            checks.check(row["primary"] is is_primary, "Primary endpoint flag")
            primary_count += int(row["primary"])
            values = {}
            for metric in ("bac", "nll", "auc", "gain"):
                boot_difference = estimates[metric][:, 0] - estimates[metric][:, bi]
                point_difference = estimates["point_" + metric][0] - estimates["point_" + metric][bi]
                if ti == 4:
                    values[metric] = (boot_difference.mean(axis=1), point_difference.mean(axis=0))
                else:
                    values[metric] = (boot_difference[:, ti], point_difference[ti])
            checks.close(row["bac_auc_0_4_difference"], values["auc"][1], "Contrast AUC point")
            checks.close(row["bac_auc_0_4_95ci"], ci(values["auc"][0]), "Contrast AUC CI")
            checks.close(row["bac_auc_0_4_difference_percentage_points"], 100 * values["auc"][1], "Contrast AUC percentage points")
            checks.close(row["bac_auc_0_4_95ci_percentage_points"], 100 * ci(values["auc"][0]), "Contrast AUC percentage-point CI")
            checks.close(row["mean_realized_gain_per_read_0_4_difference_nats"], values["gain"][1], "Contrast realized gain point")
            checks.close(row["mean_realized_gain_per_read_0_4_95ci_nats"], ci(values["gain"][0]), "Contrast realized gain CI")
            checks.check(len(row["budget_differences"]) == 15, "All budget contrasts present")
            for t, budget in enumerate(row["budget_differences"]):
                checks.check(budget["budget"] == t, "Budget contrast order")
                checks.close(budget["bac_difference"], values["bac"][1][t], "Budget BAC difference")
                checks.close(budget["bac_95ci"], ci(values["bac"][0][:, t]), "Budget BAC interval")
                checks.close(budget["nll_difference_nats"], values["nll"][1][t], "Budget NLL difference")
                checks.close(budget["nll_95ci_nats"], ci(values["nll"][0][:, t]), "Budget NLL interval")
            if is_primary:
                checks.check(summary["primary_comparison"] == row, "Summary primary comparison exactly matches complete comparison")
    checks.check(primary_count == 1, "Exactly one prespecified primary comparison")
    for mi, method in enumerate(METHODS):
        record = saved["method_points"][method]
        for ti, task in enumerate(TASKS):
            checks.close(record["per_task_bac_auc_0_4"][task], estimates["point_auc"][mi, ti], "Method task AUC point")
        checks.close(record["four_task_equal_weight_bac_auc_0_4"], estimates["point_auc"][mi].mean(), "Method macro AUC point")
        checks.close(record["four_task_equal_weight_bac_auc_0_4_95ci"], ci(estimates["auc"][:, mi].mean(axis=1)), "Method macro AUC CI")
        checks.check(summary["method_points"][method] == record, "Summary method points agree")


def verify(root, source, adaptation, backend, development, checks):
    folder = root / "results/final_test_v1"
    summary = read(folder / "summary.json")
    protocol = read(root / "configs/protocol.json")
    checks.check(protocol["experiment_id"] == "HYD-005", "Final-test experiment identifier")
    checks.check(protocol["final_test_evaluation_authorized"] is True and
                 protocol["test_set_numeric_read"] is True, "Explicit frozen final-test authorization")
    checks.check(protocol["training_or_parameter_search"] is False, "No training or parameter search authorized")
    checks.check(protocol["methods"] == list(METHODS), "Frozen five-method list")
    checks.check(protocol["budgets"] == list(range(15)), "Frozen physical-channel budgets")
    checks.check(protocol["ccg_bandwidth"] == .5 and protocol["ccg_kappa"] == 8.0 and
                 protocol["knn_k"] == 40, "Inherited method parameters")
    checks.check(protocol["plugin_integration"]["n_per_class"] == 8192 and
                 protocol["plugin_integration"]["seed"] == 2026112101,
                 "Inherited Plug-in integration without new precision selection")
    checks.check(summary["status"] == "PASS", "Completed runner status")
    checks.check(summary["models_fitted_this_round"] == 0, "No new fit")
    checks.check(summary["final_test_arrays_opened"] is True, "Authorized final test evaluated by runner")
    checks.check(summary["n_cycles"] == 423 and summary["n_proxy_groups"] == 63, "Frozen final-test cohort")
    preservation_path = root / "provenance/source_preservation_before.json"
    preservation = read(preservation_path)
    counts = {}
    for name, directory, expected_count in (("hydraulic_external_validation", source, 124),
                                            ("hydraulic_diagnostic_adaptation", adaptation, 77),
                                            ("hydraulic_partial_observation", backend, 70),
                                            ("hydraulic_development_validation", development, 89)):
        snapshot = preservation[name]
        checks.check(sha(directory / "record_manifest.json") == snapshot["manifest_sha256"], "Frozen source manifest " + name)
        checks.check(len(snapshot["files"]) == expected_count, "Source preservation inventory " + name)
        for item in snapshot["files"]:
            path = directory / item["path"]
            checks.check(path.stat().st_size == item["bytes"], "Frozen source size " + str(path))
            checks.check(sha(path) == item["sha256"], "Frozen source hash " + str(path))
        counts[name] = len(snapshot["files"])
    frozen = read(root / "provenance/code_frozen_before_evaluation.json")
    for relative, expected in frozen.items():
        checks.check(sha(root / relative) == expected, "Frozen evaluation code " + relative)
    artifact_hashes = read(folder / "artifact_hashes.json")
    for relative, expected in artifact_hashes.items():
        checks.check(sha(folder / relative) == expected, "Saved artifact hash " + relative)
    for path, expected in summary["source_hashes"].items():
        checks.check(sha(Path(path)) == expected, "Runner input source hash " + path)
    data = load(root / "data/test_temporal.npz")
    original = load(source / "data/processed/test.npz")
    feature_audit = read(root / "provenance/test_feature_audit.json")
    checks.check(feature_audit["status"] == "PASS", "Feature preparation completed")
    checks.check(feature_audit["n_cycles"] == 423 and feature_audit["n_groups"] == 63 and
                 feature_audit["shape"] == [423, 14, 16], "Feature preparation frozen dimensions")
    checks.check(feature_audit["source_sha256"] == sha(source / "data/processed/test.npz"),
                 "Feature preparation source identity")
    checks.check(feature_audit["output_sha256"] == sha(root / "data/test_temporal.npz"),
                 "Feature preparation output identity")
    checks.check(data["X"].shape == (423, 14, 16), "Temporal feature shape")
    checks.check(np.isfinite(data["X"]).all(), "Finite temporal features")
    for key in ("cycle_ids", "group_ids", "y", "profile"):
        checks.check(np.array_equal(data[key], original[key]), "Original final-test alignment " + key)
    checks.close(data["X"][:, :, :4], original["X"], "Original feature prefix", atol=1e-12, rtol=1e-12, kind="feature_alignment")
    checks.check(len(np.unique(data["cycle_ids"])) == 423 and len(np.unique(data["group_ids"])) == 63, "Unique original final-test rows/groups")
    checks.check(data["task_names"].tolist() == list(TASKS), "Original four-task order")
    for ti, task in enumerate(TASKS):
        checks.check(feature_audit["class_counts"][task] == np.bincount(data["y"][:, ti]).tolist(),
                     "Feature-audit class support " + task)
    for split in ("train", "validation"):
        with np.load(source / f"data/processed/{split}.npz", allow_pickle=False) as previous:
            checks.check(not set(data["cycle_ids"]) & set(previous["cycle_ids"]),
                         "Final-test cycles disjoint from original " + split)
            checks.check(not set(data["group_ids"]) & set(previous["group_ids"]),
                         "Final-test proxy groups disjoint from original " + split)
    spec = importlib.util.spec_from_file_location("hyd003_frozen_verification_backend", backend / "scripts/lda_acquisition.py")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    manifest = read(backend / "models/bank_manifest.json")
    for name, record in manifest.items():
        checks.check(sha(backend / "models" / f"{name}.npz") == record["sha256"], "All prepared banks unchanged " + name)
    with (folder / "budget_metrics.csv").open(encoding="utf-8", newline="") as f:
        csv_rows = {(r["task"], r["method"], int(r["budget"])): r for r in csv.DictReader(f)}
    checks.check(len(csv_rows) == 300, "Five by four by fifteen budget CSV entries")
    descriptions = {(r["task"], r["method"]): r for r in summary["method_results"]}
    checks.check(len(descriptions) == 20, "Twenty unique rollout metadata entries")
    outputs = {}
    for ti, task in enumerate(TASKS):
        target = data["y"][:, ti]
        c = int(target.max()) + 1
        bank_path = backend / f"models/full_train_{task}.npz"
        bank = core.load_bank(bank_path)
        checks.check(not set(data["cycle_ids"]) & set(bank["source_cycle_ids"]), task + " no train cycle overlap")
        checks.check(not set(data["group_ids"]) & set(bank["source_group_ids"]), task + " no train group overlap")
        endpoint = load(folder / f"full_endpoint_{task}.npz")
        for key, expected in (("cycle_ids", data["cycle_ids"]), ("group_ids", data["group_ids"]), ("y", target)):
            checks.check(np.array_equal(endpoint[key], expected), "Full endpoint metadata " + key)
        recomputed_endpoint = core.posterior(data["X"], np.ones((423, 14), dtype=bool), bank)
        checks.close(endpoint["logp"], recomputed_endpoint, "Full endpoint from unchanged fitted bank", atol=2e-7, rtol=2e-9, kind="posterior_arithmetic")
        for method in METHODS:
            arrays = load(folder / f"rollout_{task}_{method}.npz")
            metadata = read(folder / f"rollout_{task}_{method}.json")
            checks.check(metadata == descriptions[(task, method)], "Per-rollout metadata agrees with summary")
            checks.check(metadata["model_sha256"] == sha(bank_path), "Rollout model hash")
            for key, expected in (("cycle_ids", data["cycle_ids"]), ("group_ids", data["group_ids"]), ("y", target)):
                checks.check(np.array_equal(arrays[key], expected), "Rollout common cohort " + key)
            lp = arrays["logp"]
            checks.check(lp.shape == (423, 15, c) and np.isfinite(lp).all(), "Finite complete posterior curve")
            checks.close(logsumexp(lp, axis=2), 0., "All posterior normalization", atol=1e-10, kind="posterior_arithmetic")
            checks.close(lp[:, 0], -np.log(c), "Zero-read uniform prior", atol=1e-12, kind="posterior_arithmetic")
            checks.close(lp[:, 14], endpoint["logp"], "Shared final endpoint all methods", atol=2e-7, rtol=2e-9, kind="posterior_arithmetic")
            choices = arrays["selected_channels"]
            checks.check(choices.shape == (423, 14) and np.issubdtype(choices.dtype, np.integer), "Action shape/type")
            checks.check(np.all((choices >= 0) & (choices < 14)), "Action legal channel range")
            checks.check(arrays["candidate_scores"].shape == (423, 14, 14), "Candidate score table shape")
            mask = np.zeros((423, 14), dtype=bool)
            for t in range(14):
                action = choices[:, t]
                values = arrays["candidate_scores"][:, t]
                checks.check(np.isfinite(values[~mask]).all(), "All unread candidates finite")
                checks.check(np.isneginf(values[mask]).all(), "All previously read candidates excluded")
                checks.check(np.array_equal(action, values.argmax(axis=1)), "Selected action equals stable argmax")
                checks.check(not mask[np.arange(423), action].any(), "No repeated read")
                checks.close(arrays["selected_scores"][:, t], values[np.arange(423), action], "Saved selected score", kind="score_identity")
                gains = lp[np.arange(423), t + 1, target] - lp[np.arange(423), t, target]
                checks.close(arrays["selected_realized_log_score_gain"][:, t], gains, "Selected actual gain", kind="gain_identity")
                mask[np.arange(423), action] = True
                checks.check(np.all(mask.sum(axis=1) == t + 1), "One physical group per cost unit")
            checks.check(mask.all(), "Full14 covers every group exactly once")
            checks.close(arrays["selected_realized_log_score_gain"].sum(axis=1),
                         lp[np.arange(423), 14, target] - lp[np.arange(423), 0, target], "Gain telescope", kind="gain_identity")
            bacs = []
            for t in range(15):
                prediction = lp[:, t].argmax(axis=1)
                confusion = np.zeros((c, c), dtype=np.int64)
                np.add.at(confusion, (target, prediction), 1)
                support = confusion.sum(axis=1)
                bac = np.mean(np.diag(confusion) / support)
                nll = -lp[np.arange(423), t, target].mean()
                record = metadata["budget_metrics"][t]
                checks.check(record["budget"] == t and record["n_cycles"] == 423, "Budget metadata identity")
                checks.check(record["class_counts"] == support.tolist(), "Per-budget class support")
                checks.check(record["confusion_matrix"] == confusion.tolist(), "Per-budget confusion")
                checks.close(record["bac"], bac, "Per-budget BAC")
                checks.close(record["nll_nats"], nll, "Per-budget NLL")
                csvrow = csv_rows[(task, method, t)]
                checks.close(float(csvrow["bac"]), bac, "CSV BAC")
                checks.close(float(csvrow["nll_nats"]), nll, "CSV NLL")
                bacs.append(bac)
            checks.close(metadata["bac_auc_0_4"], auc(np.asarray(bacs)), "Fixed low-budget area")
            checks.close(metadata["bac_auc_0_4_percent"], 100 * auc(np.asarray(bacs)), "Low-budget percent area")
            checks.close(metadata["mean_realized_gain_per_read_0_4"], arrays["selected_realized_log_score_gain"][:, :4].mean(), "Low-budget gain summary")
            checks.close(metadata["mean_realized_gain_per_read_0_14"], arrays["selected_realized_log_score_gain"].mean(), "Full-budget gain summary")
            endpoint_metrics = summary["full14_endpoints"][task]
            checks.close(endpoint_metrics["bac"], bacs[-1], "Summary full BAC")
            checks.close(endpoint_metrics["nll_nats"], -lp[np.arange(423), 14, target].mean(), "Summary full NLL")
            outputs[(method, task)] = arrays
        del bank
    boot = load(folder / "bootstrap_draws_and_statistics.npz")
    estimates = recompute_bootstrap(checks, outputs, data["y"], data["group_ids"], boot)
    paired = read(folder / "paired_bootstrap.json")
    verify_intervals(checks, estimates, paired, summary)
    # Check again after all calculations; verification never writes source files.
    for path, expected in summary["source_hashes"].items():
        checks.check(sha(Path(path)) == expected, "Inputs preserved during verification " + path)
    return {"original_source_files_preserved": counts,
            "frozen_evaluation_code_files_verified": len(frozen),
            "artifact_hashes_verified": len(artifact_hashes),
            "n_rollouts": 20, "n_budget_metric_rows": 300,
            "n_bootstrap_draws": 2000, "n_contrasts": 20,
            "final_test": True,
            "final_test_disjoint_from_original_training_and_development": True,
            "missing_class_redraws": estimates["missing_class_redraws"],
            "primary_comparison": summary["primary_comparison"],
            "equal_task_bac_auc_0_4": {method: float(estimates["point_auc"][mi].mean())
                                      for mi, method in enumerate(METHODS)},
            "preservation_snapshot_sha256": sha(preservation_path),
            "summary_sha256": sha(folder / "summary.json")}


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "source-root", "adaptation-root", "backend-root", "development-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root, source, adaptation, backend, development = [getattr(args, key).resolve() for key in
        ("root", "source_root", "adaptation_root", "backend_root", "development_root")]
    assert platform.system() == "Linux", "Numerical verification is server-only."
    assert all(path.is_relative_to(Path(__file__).resolve().parents[3]) for path in
               (root, source, adaptation, backend, development))
    target = root / "results/final_test_verification.json"
    assert not target.exists(), "Never overwrite existing verification output."
    checks = Checks()
    start = time.perf_counter()
    result = {"experiment": "HYD-005", "status": "RUNNING",
              "scope": "Independent saved-final-test-output verification; no new fit or acquisition evaluation",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "command": [sys.executable, *sys.argv], "script_sha256": sha(Path(__file__).resolve()),
              "test_set_access": True, "test_set_numeric_arrays_loaded": True,
              "final_test": True,
              "models_fitted": 0}
    try:
        with threadpool_limits(limits=2):
            result.update(verify(root, source, adaptation, backend, development, checks))
        result["status"] = "PASS"
    except Exception:
        result.update({"status": "FAIL", "traceback": traceback.format_exc()})
        raise
    finally:
        result.update({"checks_passed": checks.count,
                       "maximum_absolute_error_by_kind": checks.max_absolute_error_by_kind,
                       "total_seconds": time.perf_counter() - start,
                       "completed_utc": datetime.now(timezone.utc).isoformat()})
        with target.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        print(json.dumps({"status": result["status"], "checks_passed": checks.count,
                          "seconds": result["total_seconds"],
                          "maximum_absolute_error_by_kind": checks.max_absolute_error_by_kind}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
