#!/usr/bin/env python3
"""Independently audit saved DGR-002 outputs; never fit or alter any model.

This program does not import the training/evaluation programs or their metric
functions. Gaussian likelihoods, masked errors, aggregation, and resampling
statistics are recomputed directly from saved arrays on the authorized server.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from direct_gain_model import DirectGainRegressor

BUDGETS = np.array([0, 1, 2, 4, 8, 12, 16])
METHODS = ["direct_gain_regression", "CCG", "Global_OOF"]
MASK_SHA = "0acb68eef5c7da9f23f9f7553773281b30887414d6e11961e4d9b0a5ffd9e5da"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def log_normalize(value, axis):
    top = value.max(axis=axis, keepdims=True)
    normalizer = top + np.log(np.exp(value - top).sum(axis=axis, keepdims=True))
    return value - normalizer, normalizer


def run(root, project):
    if platform.system() != "Linux" or not Path(project).resolve().is_relative_to(Path(__file__).resolve().parents[3]) or not root.is_relative_to(project):
        raise RuntimeError("Verification numerical work must run in the authorized server project")
    output = root / "provenance/independent_verification.json"
    if output.exists():
        raise FileExistsError("Do not overwrite a completed verification")
    started = time.perf_counter()
    checks, residuals = [], {}

    def check(name, condition, **detail):
        checks.append({"name": name, "passed": bool(condition), **detail})
        if not condition:
            raise AssertionError(name)

    def close(name, actual, expected, atol=1e-10, rtol=1e-10):
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        finite = np.isfinite(a) & np.isfinite(b)
        error = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.
        residuals[name] = error
        check(name, np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True), max_absolute_error=error)

    def scalar(name, actual, expected):
        close(name, np.nan if actual is None else actual, np.nan if expected is None else expected)

    train = root / "training"
    evaluation = root / "evaluation"
    train_completion = load(train / "completion.json")
    eval_completion = load(evaluation / "completion.json")
    fit = load(train / "fit_lock.json")
    eval_start = load(evaluation / "evaluation_start_lock.json")
    train_summary = load(train / "summary.json")
    summary = load(evaluation / "summary.json")
    check("both_stages_report_pass", train_completion["status"] == eval_completion["status"] == fit["status"] == "PASS")
    check("fitlock_hash_complete", sha(train / "fit_lock.json") == train_completion["fit_lock_sha256"] == eval_start["training_fit_lock_sha256"])
    checkpoint_path = root / fit["checkpoint"]["path"]
    check("checkpoint_hash_complete", sha(checkpoint_path) == fit["checkpoint"]["sha256"]
          == train_completion["best_checkpoint_sha256"] == eval_start["checkpoint_sha256"] == summary["model_checkpoint_sha256"])
    check("training_summary_and_predictions_bound", sha(train / "summary.json") == fit["summary_sha256"]
          and sha(train / "predictions.npz") == fit["prediction_sha256"]
          and sha(train / "checks.json") == fit["checks_sha256"])
    check("evaluation_summary_bound", sha(evaluation / "summary.json") == eval_completion["summary_sha256"])
    times = [load(train / "started.json")["created_utc"], fit["frozen_utc"], train_completion["completed_utc"],
             eval_start["utc"], load(evaluation / "predictions_before_targets.json")["utc"],
             summary["completed_utc"], eval_completion["completed_utc"]]
    parsed = [datetime.fromisoformat(value) for value in times]
    check("fit_lock_precedes_all_development_numerical_evaluation", all(a <= b for a, b in zip(parsed, parsed[1:])), ordered_utc=times)
    check("training_did_not_read_development", fit["development_numeric_reads"] is False
          and train_completion["development_numeric_reads"] is False and train_summary["development_numeric_reads"] is False)
    before = load(train / "provenance_before.json")
    for role, entry in before["sources"].items():
        check("original_source_hash_" + role, sha(entry["path"]) == entry["sha256"] == fit["source_sha256"][role])
    for category, key in (("scripts", "script_sha256"), ("configs", "config_sha256")):
        for relative, value in before[category].items():
            check(category + "_unchanged_" + relative, sha(root / relative) == value == fit[key][relative])
    for entry in load(evaluation / "input_hashes_verified.json")["files"]:
        check("evaluation_input_hash_" + entry["role"] + "_" + Path(entry["path"]).name,
              sha(entry["path"]) == entry["sha256"])
    original_train = arrays(before["sources"]["states"]["path"])
    train_arrays = arrays(train / "predictions.npz")
    train_mask = original_train["candidate_mask"]
    check("saved_training_all_sources_targets_masks_weights", np.array_equal(train_arrays["source_row"], original_train["source_row"])
          and np.array_equal(train_arrays["target"], original_train["Delta"], equal_nan=True)
          and np.array_equal(train_arrays["candidate_mask"], train_mask)
          and np.array_equal(train_arrays["weight"], original_train["training_weight"]))
    s2 = float(load(before["sources"]["original_model"]["path"])["s2"])
    curve = load(train / "training_curve.json")
    values = np.array([row["weighted_normalized_mse"] for row in curve])
    best = int(np.argmin(values))
    check("exact_training_minimum_checkpoint", best == fit["checkpoint"]["epoch"] == train_summary["best_epoch"]
          and [row["epoch"] for row in curve] == list(range(len(curve))))
    significant, stale, first_stop = values[0], 0, None
    for epoch, value in enumerate(values[1:], start=1):
        improved = value < significant * (1 - 1e-5)
        if improved:
            significant, stale = value, 0
        else:
            stale += 1
        check(f"training_earlystop_epoch_{epoch}", curve[epoch]["patience_counter"] == stale
              and curve[epoch]["significant_improvement"] == bool(improved))
        if stale >= 20 and first_stop is None:
            first_stop = epoch
    check("prespecified_training_stop_applied", (first_stop == len(curve) - 1 and train_summary["stop_reason"] == "training_patience20")
          or (first_stop is None and len(curve) == 201 and train_summary["stop_reason"] == "max_epochs"))
    for key, epoch in (("prediction_initial", 0), ("prediction_final", len(curve) - 1), ("prediction_direct_gain_regression", best)):
        error = np.where(train_mask, train_arrays[key] - original_train["Delta"], 0)
        state_mse = (error * error).sum(axis=1) / train_mask.sum(axis=1)
        objective = float(np.dot(original_train["training_weight"], state_mse) / s2)
        close("training_objective_" + key, objective, values[epoch], atol=1e-12, rtol=1e-12)
    raw = arrays(evaluation / "shared_states_and_predictions.npz")
    per_state = arrays(evaluation / "per_state_metrics.npz")
    bank = arrays(project / "outputs/reliability_v1/reference_bank.npz")
    val = arrays(project / "outputs/reliability_decision_exp012/experiment/tep/validation/validation_arrays.npz")
    check("method_order", raw["method_names"].tolist() == per_state["method_names"].tolist() == METHODS)
    mask_path = root / "frozen_inputs/masks.npy"
    freeze = load(root / "frozen_inputs/masks_frozen.json")
    masks = np.load(mask_path, allow_pickle=False)
    check("original_mask_bytes_frozen", sha(mask_path) == MASK_SHA == freeze["masks_sha256"] == eval_start["mask_sha256"])
    generator = np.random.default_rng(2026111817)
    expected_masks = np.zeros((278, 7, 41), dtype=bool)
    for source in range(278):
        for column, budget in enumerate(BUDGETS):
            expected_masks[source, column, generator.choice(41, int(budget), replace=False)] = True
    check("mask_generation_seed_and_order", np.array_equal(expected_masks, masks)
          and np.array_equal(raw["mask"], masks.reshape(1946, 41)))
    check("validation_source_budget_order", np.array_equal(raw["source"], np.repeat(np.arange(278), 7))
          and np.array_equal(raw["budget"], np.tile(BUDGETS, 278))
          and np.array_equal(raw["y"], np.repeat(val["y"], 7)))
    standardized = (val["X"] - bank["scaler_mean"]) / bank["scaler_scale"]
    source = raw["source"]
    mask, candidate = raw["mask"], raw["candidate_mask"]
    check("candidate_complement", np.array_equal(candidate, ~mask))
    close("observed_coordinates", raw["observed_x"], np.where(mask, standardized[source], np.nan), atol=1e-12, rtol=1e-12)
    all_terms = -.5 * (np.log(2 * np.pi * bank["variances"])[None, :, :]
                      + (standardized[source, None, :] - bank["means"][None, :, :]) ** 2 / bank["variances"][None, :, :])
    prior_scores = np.where(mask[:, None, :], all_terms, 0).sum(axis=2) - np.log(28)
    logq, _ = log_normalize(prior_scores, 1)
    close("all_development_posteriors_closed_form", logq, raw["logq"])
    close("all_development_probabilities_closed_form", np.exp(logq), raw["q"], atol=1e-12)
    _, denominator = log_normalize(logq[:, :, None] + all_terms, 1)
    delta = all_terms[np.arange(1946), val["y"][source], :] - denominator[:, 0, :]
    close("all_development_gain_targets_closed_form", np.where(candidate, delta, np.nan), raw["Delta"])
    check("all_method_legal_scores_finite", np.isfinite(raw["scores"][candidate]).all())
    choices = np.argmax(np.where(candidate[:, :, None], raw["scores"], -np.inf), axis=1)
    mse = (np.where(candidate[:, :, None], raw["scores"] - delta[:, :, None], 0) ** 2).sum(axis=1) / candidate.sum(axis=1)[:, None]
    gains = delta[np.arange(1946)[:, None], choices]
    check("all_method_choices_independent_argmax", np.array_equal(choices, raw["chosen"]) and np.array_equal(choices.reshape(278, 7, 3), per_state["chosen"]))
    close("all_method_candidate_errors", mse, raw["candidate_mse"])
    close("saved_per_state_errors", mse.reshape(278, 7, 3), per_state["candidate_mse"])
    close("all_method_realized_gains", gains, raw["selected_realized_gain"])
    close("saved_per_state_realized_gains", gains.reshape(278, 7, 3), per_state["selected_realized_gain"])
    prediction_digest = hashlib.sha256(raw["scores"].tobytes()).hexdigest()
    check("predictions_locked_before_targets", prediction_digest == load(evaluation / "predictions_before_targets.json")["predictions_sha256_array_bytes"])
    if not torch.cuda.is_available():
        raise RuntimeError("Checkpoint verification requires authorized CUDA device")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.3, 0)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = DirectGainRegressor().to("cuda:0")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    features = np.concatenate((np.where(mask, raw["observed_x"], 0), mask.astype(float), np.exp(logq)), axis=1)
    with torch.inference_mode():
        predicted = model.gains(torch.as_tensor(features, dtype=torch.float32, device="cuda:0"), s2).cpu().numpy().astype(float)
    close("saved_checkpoint_development_predictions", predicted, raw["scores"][:, :, 0], atol=1e-7, rtol=1e-7)
    labels = val["y"]
    counts = np.bincount(labels, minlength=28)
    bootstrap = arrays(evaluation / "bootstrap_indices.npz")
    rng = np.random.default_rng(2026111907)
    generated = np.concatenate([rng.choice(np.flatnonzero(labels == c), size=(2000, counts[c]), replace=True)
                                for c in range(28)], axis=1)
    check("bootstrap_seed_and_exact_indices", int(bootstrap["seed"]) == 2026111907
          and np.array_equal(bootstrap["indices"], generated) and np.array_equal(bootstrap["class_run_counts"], counts))
    check("bootstrap_class_strata_retained", all(np.array_equal(np.bincount(labels[row], minlength=28), counts) for row in generated))
    fixed_weight = np.broadcast_to((1 / (28 * counts[labels] * 7))[:, None], (278, 7))
    close("class_balanced_state_weights", fixed_weight, per_state["fixed_state_weight"], atol=1e-15)
    confidence = np.exp(logq).max(axis=1).reshape(278, 7)
    primary = np.broadcast_to(BUDGETS < 16, (278, 7))
    scopes = {"decision_budget_lt16": primary, "budget_eq16": np.broadcast_to(BUDGETS == 16, (278, 7)),
              "all_budgets": np.ones((278, 7), dtype=bool)}
    scopes.update({f"budget_{b}": np.broadcast_to(BUDGETS == b, (278, 7)) for b in BUDGETS})
    scopes.update({"decision_low_confidence_lt0.5": primary & (confidence < .5),
                   "decision_mid_confidence_0.5_to0.95": primary & (confidence >= .5) & (confidence < .95),
                   "decision_high_confidence_ge0.95": primary & (confidence >= .95)})
    saved_draws = arrays(evaluation / "bootstrap_metric_draws.npz")
    metric_map = {(r["scope"], r["metric"], r["method"]): r for r in summary["metrics"]}
    pair_map = {(r["scope"], r["metric"], r["method"], r["reference"]): r for r in summary["paired_comparisons"]}
    count_statistics = 0
    for name, take in scopes.items():
        weight = fixed_weight * take
        mass = weight.sum()
        run_mass = weight.sum(axis=1)
        denominator = run_mass[generated].sum(axis=1)
        valid = denominator > 0
        for metric, state_values in (("candidate_mse", mse), ("candidate_rmse", mse), ("selected_realized_gain", gains)):
            numerator = (weight[:, :, None] * state_values.reshape(278, 7, 3)).sum(axis=1)
            point = numerator.sum(axis=0) / mass if mass else np.full(3, np.nan)
            distribution = np.full((2000, 3), np.nan)
            distribution[valid] = numerator[generated[valid]].sum(axis=1) / denominator[valid, None]
            if metric == "candidate_rmse":
                point, distribution = np.sqrt(point), np.sqrt(distribution)
            close(name + "_" + metric + "_all_bootstrap_draws", distribution, saved_draws[name + "__" + metric])
            for j, method in enumerate(METHODS):
                row = metric_map[(name, metric, method)]
                ci = np.percentile(distribution[valid, j], [2.5, 97.5]) if valid.any() else [np.nan, np.nan]
                for field, value in (("value", point[j]), ("ci95_low", ci[0]), ("ci95_high", ci[1])):
                    scalar(name + "_" + metric + "_" + method + "_" + field, row[field], value)
                    count_statistics += 1
            for a, b in ((0, 1), (0, 2), (1, 2)):
                row = pair_map[(name, metric, METHODS[a], METHODS[b])]
                differences = distribution[:, a] - distribution[:, b]
                ci = np.percentile(differences[valid], [2.5, 97.5]) if valid.any() else [np.nan, np.nan]
                prefix = name + "_" + metric + "_" + METHODS[a] + "_vs_" + METHODS[b]
                for field, value in (("difference", point[a] - point[b]), ("ci95_low", ci[0]), ("ci95_high", ci[1])):
                    scalar(prefix + "_" + field, row[field], value)
                    count_statistics += 1
                if metric == "candidate_mse":
                    positive = valid & (distribution[:, b] > 0)
                    relative = 100 * differences[positive] / distribution[positive, b]
                    ci = np.percentile(relative, [2.5, 97.5]) if positive.any() else [np.nan, np.nan]
                    for field, value in (("relative_difference_percent", 100 * (point[a] - point[b]) / point[b] if point[b] > 0 else np.nan),
                                         ("relative_ci95_low_percent", ci[0]), ("relative_ci95_high_percent", ci[1])):
                        scalar(prefix + "_" + field, row[field], value)
                        count_statistics += 1
    previous = load(root / "provenance/previous_pilot_before.json")
    # The prior-pilot manifest is intentionally inspected rather than generated
    # by the experiment being verified; formats are explicit and reject unknowns.
    pilot_root = project / "experiments/direct_gain_regression_minimal"
    entries = previous.get("files", previous.get("artifacts")) if isinstance(previous, dict) else previous
    if isinstance(entries, dict):
        entries = [{"path": name, "sha256": value if isinstance(value, str) else value["sha256"]}
                   for name, value in entries.items()]
    if not isinstance(entries, list):
        raise ValueError("Unknown previous_pilot_before.json schema; inspect before extending parser")
    protected = []
    for entry in entries:
        path = Path(entry["path"])
        if not path.is_absolute():
            path = pilot_root / path
        check("previous_pilot_preserved_" + str(path.relative_to(pilot_root)), sha(path) == entry["sha256"])
        protected.append(path.resolve())
    actual_files = sorted(p.resolve() for p in pilot_root.rglob("*") if p.is_file())
    check("previous_pilot_file_set_preserved", sorted(protected) == actual_files, protected_files=len(protected))
    report = {"status": "PASS", "experiment": "DGR-002", "checks_passed": len(checks),
              "checks": checks, "maximum_absolute_residual": max(residuals.values()),
              "residuals": residuals, "verified_statistical_values": count_statistics,
              "verified_bootstrap_draws": 2000, "verified_development_states": 1946,
              "verified_primary_states": 1668, "preserved_prior_pilot_files": len(protected),
              "model_fits": 0, "evaluation_selection_performed": False,
              "independent_statistics": "No training/evaluation program imports; direct Gaussian formulas and independent bootstrap gather aggregation",
              "script_sha256": sha(__file__), "argv": sys.argv,
              "elapsed_seconds": time.perf_counter() - started,
              "completed_utc": datetime.now(timezone.utc).isoformat()}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "checks": len(checks), "statistics": count_statistics,
                      "max_absolute_residual": report["maximum_absolute_residual"],
                      "seconds": report["elapsed_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.project_root.resolve())


if __name__ == "__main__":
    main()
