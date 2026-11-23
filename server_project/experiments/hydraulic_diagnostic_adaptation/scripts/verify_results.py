"""HYD-002 independent numerical/artifact verification; server execution only.

Recalculate metrics and paired intervals from saved predictions and saved
bootstrap draws. No classifier is fitted and no validation/test feature array
is opened. Existing outputs are preserved. This script is intentionally
independent of the runner's metrics/bootstrap functions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.special import logsumexp

TASKS = ["cooler", "valve", "pump", "accumulator"]
REPS = ["R0", "R1"]
MODELS = ["gaussian", "lda", "rf"]
TOL = 1e-9


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def recompute_metrics(target, lp):
    c = lp.shape[1]
    guess = lp.argmax(axis=1)
    support = np.bincount(target, minlength=c)
    present = support > 0
    recalls = [float(np.mean(guess[target == k] == k)) for k in range(c) if present[k]]
    confusion = np.bincount(target * c + guess, minlength=c*c).reshape(c, c)
    return {"n": len(target), "bac": float(np.mean(recalls)) if present.all() else None,
            "bac_present_classes": float(np.mean(recalls)), "complete_class_coverage": bool(present.all()),
            "class_support": support.tolist(), "confusion_matrix": confusion.tolist(),
            "nll_nats": float(np.average(-lp[np.arange(len(target)), target])),
            "accuracy": float(np.mean(guess == target))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True)
    args = ap.parse_args()
    root, source = args.root.resolve(), args.source_root.resolve()
    allowed = Path("/home/ubuntu/lx_project").resolve()
    if platform.system() != "Linux" or not root.is_relative_to(allowed) or not source.is_relative_to(allowed):
        raise RuntimeError("Numerical verification must run on the authorized Linux server under lx_project.")
    destination = root / "results/verification.json"
    if destination.exists():
        raise FileExistsError(destination)
    start = time.perf_counter()
    timings, checks, numerical_errors = {}, [], []

    def check(name, passed, **details):
        checks.append({"check": name, "passed": bool(passed), **details})

    def number(name, actual, recorded, tolerance=TOL):
        difference = abs(float(actual) - float(recorded))
        numerical_errors.append(difference)
        check(name, np.isfinite(difference) and difference <= tolerance,
              absolute_difference=float(difference), tolerance=tolerance)

    def compare_metrics(name, actual, recorded):
        for k in ["n", "complete_class_coverage", "class_support", "confusion_matrix"]:
            check(f"{name}_{k}", actual[k] == recorded[k])
        for k in ["bac", "bac_present_classes", "nll_nats", "accuracy"]:
            if actual[k] is None or recorded[k] is None:
                check(f"{name}_{k}", actual[k] is None and recorded[k] is None)
            else:
                number(f"{name}_{k}", actual[k], recorded[k])

    mark = time.perf_counter()
    source_manifest = read_json(source / "record_manifest.json")
    before = read_json(root / "provenance/source_preservation_before.json")
    check("HYD001_record_manifest_unchanged", sha(source / "record_manifest.json") == before["source_manifest_sha256"])
    check("HYD001_124_manifest_files", len(source_manifest["files"]) == 124, number_of_files=len(source_manifest["files"]))
    before_map = {r["path"]: r for r in before["files"]}
    for entry in source_manifest["files"]:
        path = (source / entry["path"]).resolve()
        if not path.is_relative_to(source):
            raise ValueError(f"Manifest path escaped source root: {path}")
        passed = path.is_file() and path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"]
        check(f"HYD001_unchanged:{entry['path']}", passed)
        if entry["path"] in before_map:
            check(f"HYD001_before_snapshot:{entry['path']}", before_map[entry["path"]]["sha256"] == entry["sha256"])
    frozen = read_json(root / "provenance/code_frozen_before_run.json")
    for path, expected in frozen.items():
        check(f"pre_run_code_config_unchanged:{path}", sha(root / path) == expected)
    check("pre_run_freeze_has_expected_four_files", set(frozen) == {
        "scripts/prepare_train_features.py", "scripts/run_diagnostic.py", "scripts/audit_inputs.py", "configs/protocol.json"})
    timings["source_and_freeze_hashes_seconds"] = time.perf_counter() - mark

    result = root / "results/diagnostic_v1"
    summary = read_json(result / "summary.json")
    protocol = read_json(root / "configs/protocol.json")
    artifact_hashes = read_json(result / "artifact_hashes.json")
    for rel, expected in artifact_hashes.items():
        check(f"diagnostic_artifact_hash:{rel}", sha(result / rel) == expected)
    for path, expected in summary["source_hashes"].items():
        check(f"runner_source_hash:{path}", sha(Path(path)) == expected)
    check("fixed_protocol_four_tasks_six_combinations", protocol["tasks"] == TASKS and set(protocol["models"]) == set(MODELS)
          and set(protocol["representations"]) == set(REPS))
    check("training_only_status", summary["validation_test_predictions"] is False
          and summary["acquisition_policies_retrained_or_evaluated"] is False
          and summary["formal_external_protocol_changed"] is False)
    check("complete_120_fits", summary["n_fits"] == 120)
    training = read_npz(source / "data/processed/train.npz")
    ids, groups, folds, y = [training[k] for k in ["cycle_ids", "group_ids", "fold_ids", "y"]]
    check("shared_training_arrays", len(ids) == 1360 and len(np.unique(groups)) == 78 and y.shape == (1360, 4))
    check("original_training_groups_nested_in_folds", all(len(np.unique(folds[groups == g])) == 1 for g in np.unique(groups)))
    rows = {(r["representation"], r["model"], r["task"]): r for r in summary["rows"]}
    check("exact_24_prediction_combinations", set(rows) == {(r, m, t) for r in REPS for m in MODELS for t in TASKS})

    mark = time.perf_counter()
    predictions, pooled_metrics, train_means, oof_reproduction = {}, {}, {}, {}
    max_log_normalization_error = 0.0
    for rep in REPS:
        for model in MODELS:
            for ti, task in enumerate(TASKS):
                key = rep, model, task
                stem = f"{rep}_{model}_{task}"
                saved = read_npz(result / f"{stem}.npz")
                row = rows[key]
                check(f"{stem}_JSON_same_as_summary", read_json(result / f"{stem}.json") == row)
                for name in ["cycle_ids", "group_ids", "fold_ids"]:
                    check(f"{stem}_{name}_identity", np.array_equal(saved[name], training[name]))
                target = y[:, ti]
                check(f"{stem}_labels", np.array_equal(saved["y"], target))
                check(f"{stem}_stable_flag", np.array_equal(saved["stable_flag"], training["profile"][:, 4]))
                lp = saved["oof_logp"]
                c = len(np.unique(target))
                check(f"{stem}_prediction_shape_finite", lp.shape == (len(ids), c) and np.isfinite(lp).all())
                norm_error = float(np.max(np.abs(logsumexp(lp, axis=1))))
                max_log_normalization_error = max(max_log_normalization_error, norm_error)
                number(f"{stem}_log_probability_normalization", norm_error, 0.0, 1e-8)
                metric = recompute_metrics(target, lp)
                compare_metrics(f"{stem}_pooled_OOF", metric, row["oof"])
                predictions[key], pooled_metrics[key] = lp, metric
                fold_train = []
                train_lp = saved["train_resubstitution_logp"]
                check(f"{stem}_train_logp_shape", train_lp.shape == (5, len(ids), c))
                for fold in range(5):
                    fit, held = folds != fold, folds == fold
                    fr = row["folds"][fold]
                    check(f"{stem}_fold{fold}_train_mask", np.isfinite(train_lp[fold, fit]).all() and np.isnan(train_lp[fold, held]).all())
                    check(f"{stem}_fold{fold}_fit_counts", fr["n_fit"] == int(fit.sum()) and fr["n_held"] == int(held.sum())
                          and fr["fit_group_count"] == len(np.unique(groups[fit])) and fr["held_group_count"] == len(np.unique(groups[held])))
                    tm, hm = recompute_metrics(target[fit], train_lp[fold, fit]), recompute_metrics(target[held], lp[held])
                    compare_metrics(f"{stem}_fold{fold}_train", tm, fr["train_resubstitution"])
                    compare_metrics(f"{stem}_fold{fold}_OOF", hm, fr["oof_held"])
                    fold_train.append(tm)
                train_means[key] = {"bac": float(np.mean([m["bac"] for m in fold_train])),
                                    "nll_nats": float(np.mean([m["nll_nats"] for m in fold_train]))}
                number(f"{stem}_mean_train_BAC", train_means[key]["bac"], row["mean_fold_train_bac"])
                number(f"{stem}_mean_train_NLL", train_means[key]["nll_nats"], row["mean_fold_train_nll_nats"])
                for stable in [0, 1]:
                    take = training["profile"][:, 4] == stable
                    compare_metrics(f"{stem}_stable{stable}", recompute_metrics(target[take], lp[take]), row["stable_flag_strata"][str(stable)])
                if rep == "R0" and model == "gaussian":
                    bank_path = source / "models" / f"full_train_{task}.npz"
                    bank = read_npz(bank_path)
                    logits = bank["oof_terms"].sum(axis=2)
                    source_lp = logits - logsumexp(logits, axis=1, keepdims=True)
                    err = float(np.max(np.abs(source_lp - lp)))
                    number(f"{task}_saved_HYD001_OOF_reproduction", err, 0.0)
                    check(f"{task}_saved_bank_training_ids", np.array_equal(bank["source_cycle_ids"], ids))
                    oof_reproduction[task] = {"max_abs_logp_error": err, "saved_bank_sha256": sha(bank_path)}
    for agg in summary["equal_task_aggregates"]:
        keys = [(agg["representation"], agg["model"], t) for t in TASKS]
        stem = f"{agg['representation']}_{agg['model']}"
        for metric, outkey in [("bac", "mean_oof_bac"), ("nll_nats", "mean_oof_nll_nats")]:
            number(f"{stem}_{outkey}", np.mean([pooled_metrics[k][metric] for k in keys]), agg[outkey])
        for metric, outkey in [("bac", "mean_fold_train_bac"), ("nll_nats", "mean_fold_train_nll_nats")]:
            number(f"{stem}_{outkey}", np.mean([train_means[k][metric] for k in keys]), agg[outkey])
    timings["saved_prediction_metrics_seconds"] = time.perf_counter() - mark

    mark = time.perf_counter()
    draws = read_npz(result / "bootstrap_draws.npz")
    ug, inv = np.unique(groups, return_inverse=True)
    multiplicity = draws["group_multiplicities"]
    check("bootstrap_original_group_order", np.array_equal(draws["group_values"], ug))
    check("bootstrap_fixed_shape_and_counts", multiplicity.shape == (2000, len(ug)) and np.issubdtype(multiplicity.dtype, np.integer)
          and np.all(multiplicity >= 0) and np.all(multiplicity.sum(axis=1) == len(ug)))
    check("bootstrap_saved_seed", int(draws["seed"]) == 2026112002 == summary["bootstrap"]["seed"])
    weights = multiplicity[:, inv].astype(np.float64)
    total_weight = weights.sum(axis=1)
    task_supports = []
    for ti, task in enumerate(TASKS):
        target = y[:, ti]
        support = np.column_stack([weights[:, target == c].sum(axis=1) for c in np.unique(target)])
        task_supports.append(support)
        check(f"bootstrap_{task}_complete_class_coverage", np.all(support > 0))
    bootstrap = {}
    for key, lp in predictions.items():
        ti = TASKS.index(key[2])
        target = y[:, ti]
        correct = lp.argmax(axis=1) == target
        recall = np.column_stack([weights[:, (target == c) & correct].sum(axis=1) / task_supports[ti][:, c]
                                  for c in range(lp.shape[1])])
        losses = -lp[np.arange(len(target)), target]
        bootstrap[key] = {"bac": recall.mean(axis=1), "nll_nats": weights @ losses / total_weight}
    expected_pairs = [(('R1', m), ('R0', m)) for m in MODELS]
    expected_pairs += [((r, m), (r, 'gaussian')) for r in REPS for m in ['lda', 'rf']]
    by_comparison = {v["comparison"]: v for v in summary["paired_comparisons"]}
    check("all_seven_fixed_contrasts", set(by_comparison) == {f"{a[0]}_{a[1]} minus {b[0]}_{b[1]}" for a, b in expected_pairs})
    intervals = []
    for a, b in expected_pairs:
        name = f"{a[0]}_{a[1]} minus {b[0]}_{b[1]}"
        existing = by_comparison[name]
        entry = {"comparison": name, "tasks": {}, "equal_task_mean": {}}
        diff_arrays = {metric: [] for metric in ["bac", "nll_nats"]}
        points = {metric: [] for metric in ["bac", "nll_nats"]}
        for task in TASKS:
            ka, kb = (*a, task), (*b, task)
            entry["tasks"][task] = {}
            for metric in ["bac", "nll_nats"]:
                delta = bootstrap[ka][metric] - bootstrap[kb][metric]
                point = pooled_metrics[ka][metric] - pooled_metrics[kb][metric]
                ci = np.percentile(delta, [2.5, 97.5], method="linear")
                recorded = existing["tasks"][task][metric]
                number(f"{name}_{task}_{metric}_point", point, recorded["difference"])
                number(f"{name}_{task}_{metric}_CI_lower", ci[0], recorded["ci95"]["lower"])
                number(f"{name}_{task}_{metric}_CI_upper", ci[1], recorded["ci95"]["upper"])
                entry["tasks"][task][metric] = {"difference": float(point), "ci95": ci.tolist()}
                diff_arrays[metric].append(delta)
                points[metric].append(point)
        for metric in ["bac", "nll_nats"]:
            aggregate = np.mean(diff_arrays[metric], axis=0)
            point = float(np.mean(points[metric]))
            ci = np.percentile(aggregate, [2.5, 97.5], method="linear")
            recorded = existing["equal_task_mean"][metric]
            number(f"{name}_equal_task_mean_{metric}_point", point, recorded["difference"])
            number(f"{name}_equal_task_mean_{metric}_CI_lower", ci[0], recorded["ci95"]["lower"])
            number(f"{name}_equal_task_mean_{metric}_CI_upper", ci[1], recorded["ci95"]["upper"])
            entry["equal_task_mean"][metric] = {"difference": point, "ci95": ci.tolist()}
        intervals.append(entry)
    timings["independent_saved_bootstrap_recalculation_seconds"] = time.perf_counter() - mark
    for rel, expected in frozen.items():
        check(f"post_verification_frozen_unchanged:{rel}", sha(root / rel) == expected)
    report = {"experiment_id": "HYD-002", "all_passed": all(c["passed"] for c in checks),
              "checks": checks, "n_checks": len(checks), "n_prediction_npz_verified": len(predictions),
              "n_paired_comparisons_verified": len(intervals), "source_manifest_files_verified": len(source_manifest["files"]),
              "tolerances": {"absolute_metric_CI_and_OOF_reproduction": TOL, "log_probability_normalization": 1e-8,
                             "file_hashes_ids_and_confusion_counts": "exact equality"},
              "maximum_absolute_numeric_comparison_error": float(max(numerical_errors, default=0.0)),
              "maximum_log_probability_normalization_error": max_log_normalization_error,
              "saved_gaussian_OOF_reproduction": oof_reproduction,
              "independently_recalculated_comparisons": intervals, "timings": timings,
              "elapsed_seconds": time.perf_counter() - start, "finished_utc": datetime.now(timezone.utc).isoformat(),
              "validation_test_arrays_opened": False, "validation_test_files_hashed_only": True,
              "models_refitted": False, "source_or_prior_results_modified": False,
              "script_sha256": sha(Path(__file__)), "python_executable": sys.executable,
              "host": platform.node(), "argv": sys.argv,
              "statistical_interpretation": "Intervals condition on saved OOF predictions and sample proxy groups; no model refitting or new independent-confirmation claim."}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"event": "verification_complete", "all_passed": report["all_passed"], "checks": len(checks),
                      "max_abs_error": report["maximum_absolute_numeric_comparison_error"],
                      "seconds": report["elapsed_seconds"], "path": str(destination)}), flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
