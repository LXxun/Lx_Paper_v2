#!/usr/bin/env python3
"""EXP-014: frozen-path winner calibration, independent stopping confirmation.

The development phase reads only the original 278 validation runs. Evaluation
requires its immutable fit/policy/code lock, and never refits any rule.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np

import run_decision_exp012 as old
import run_decision_exp013 as provenance
import reliability_stopping_core as stopping

VERSION = "stopping_exp014_v1"
SEED, REPEATS = 2026111814, 2000
BUDGETS = (1, 4, 8, 12, 14, 16)
PATHS = ("q", "joint_gate")
CONDITIONS = {"clean": 0., "noise_005": .05, "noise_010": .10}
FAMILIES = {"joint_calibrated": "joint_gate", "q_calibrated": "q", "joint_affine": "joint_gate",
            "joint_raw_gain": "joint_gate", "q_raw_gain": "q",
            "joint_confidence": "joint_gate", "q_confidence": "q"}
METRICS = ("bac", "nll", "cost")
sha, dump, csv_write, utc = old.sha, old.dump, old.csv_write, old.utc
Sources, project_path = provenance.Sources, provenance.project_path


def load_frozen_tep(project, sources, out=None):
    prior = project / "outputs/reliability_decision_exp012/experiment"
    fit = sources.json(prior / "fit_lock_before_evaluation.json", "frozen_model")
    if (len(fit["artifact_sha256"]) != 42 or not fit["all_training_models_finished_before_evaluation"]
            or fit["evaluation_arrays_loaded"] or fit["primary"] != "joint_gate"):
        raise ValueError("Unexpected original EXP-012 model lock")
    for name, digest in fit["artifact_sha256"].items():
        if sha(sources.add(project_path(prior, name), "frozen_model")) != digest:
            raise ValueError("Frozen training artifact changed")
    model = sources.json(prior / "training/tep/model.json", "frozen_model")
    legacy = sources.json(prior / "training/tep/legacy_model.json", "frozen_model")
    if not all(v["success"] for v in model["optimization"].values()):
        raise ValueError("Frozen optimizer failed")
    bankpath = project / "outputs/reliability_v1/reference_bank.npz"
    banklock = sources.json(project / "outputs/reliability_v1/selection_lock_before_test.json", "frozen_model")
    bank = sources.npz(bankpath, "frozen_model")
    if bank["X"].shape != (1157, 41) or sha(bankpath) != banklock["artifact_sha256"]["reference_bank.npz"]:
        raise ValueError("Original reference bank changed")
    if out is not None:
        out.mkdir(parents=True)
        dump(out / "model.json", model)
        dump(out / "legacy_model.json", legacy)
        dump(out / "provenance.json", {"prior_fit_lock_sha256": sha(prior / "fit_lock_before_evaluation.json"),
                                       "reference_bank_sha256": sha(bankpath), "no_refitting": True})
    return bank, model, legacy


def verify_supplement(path, sources):
    supplement = sources.json(path, "existing_input_supplement")
    entries = supplement["files"]
    if isinstance(entries, dict):
        entries = [{"path": p, **({"sha256": v} if isinstance(v, str) else v)} for p, v in entries.items()]
    if not entries:
        raise ValueError("Empty existing-input supplement")
    for row in entries:
        p = sources.add(row["path"], "existing_development_source")
        if sha(p) != row["sha256"] or (row.get("bytes") is not None and p.stat().st_size != row["bytes"]):
            raise ValueError("Existing-input supplement checksum mismatch")
    return supplement


def winner_arrays(x, roll, bank):
    n, d = x.shape
    if d != 41 or roll["logp_states_0_to_16"].shape != (n, 17, 28):
        raise ValueError("Invalid frozen TEP path shape")
    masks, obs = np.zeros((n, d), bool), np.full_like(x, np.nan)
    features, neighbors, winners = [], [], []
    rows = np.arange(n)
    for t in range(1, 16):
        channel = roll["paths"][:, t - 1]
        masks[rows, channel] = True
        obs[rows, channel] = x[rows, channel]
        result = stopping.winner_features(roll["logp_states_0_to_16"][:, t], obs, masks, bank,
                                         roll["score_candidates"][:, t])
        np.testing.assert_array_equal(result["winner"], roll["paths"][:, t])
        np.testing.assert_array_equal(result["raw_max"], roll["maxgain"][:, t])
        features.append(result["features"]); neighbors.append(result["neighbor"]); winners.append(result["winner"])
    lp, y = roll["logp_states_0_to_16"], roll["ys"]
    actual = lp[rows[:, None], np.arange(2, 17), y[:, None]] - lp[rows[:, None], np.arange(1, 16), y[:, None]]
    np.testing.assert_allclose(actual, roll["realized_selected_gains"][:, 1:16], rtol=0, atol=1e-12)
    return {"features": np.stack(features, axis=1), "neighbor": np.stack(neighbors, axis=1),
            "winner": np.stack(winners, axis=1), "raw_max": roll["maxgain"][:, 1:16].copy(), "delta": actual,
            "confidence": 1 - np.exp(lp[:, 1:16]).max(axis=2), "ys": y.copy(),
            "source_seeds": roll["source_seeds"].copy(), "budgets": np.arange(1, 16)}


def lower_hull(budgets, nll):
    """Lower convex envelope, endpoints retained; equal slopes remove middle."""
    x, y = np.asarray(budgets, float), np.asarray(nll, float)
    if x.ndim != 1 or y.shape != x.shape or not np.isfinite(y).all() or not (np.diff(x) > 0).all():
        raise ValueError("Invalid development NLL frontier")
    vertices = []
    for i in range(len(x)):
        while len(vertices) >= 2:
            a, b = vertices[-2:]
            if (y[b] - y[a]) * (x[i] - x[b]) < (y[i] - y[b]) * (x[b] - x[a]):
                break
            vertices.pop()
        vertices.append(i)
    return {"budgets": x.astype(int).tolist(), "nll": y.tolist(),
            "vertices": [int(x[i]) for i in vertices], "vertex_indices": vertices,
            "selection": "development run-mean NLL lower convex envelope; equal slopes discard interior"}


def outcome_from_counts(roll, low, high=None, p=0.):
    low = np.asarray(low, dtype=int)
    high = low if high is None else np.asarray(high, dtype=int)
    applied = {"read_count_low": low, "read_count_high": high, "probability_high": float(p),
               "expected_reads": (1 - p) * low + p * high}
    value = stopping.expected_policy_outcomes(roll["logp_states_0_to_16"], roll["ys"], applied)
    return {"bac": value["expected_correct"], "nll": value["expected_nll"], "cost": value["expected_reads"]}, applied


def apply_policy(roll, scores, policy):
    applied = stopping.apply_budget_policy(scores, policy)
    return outcome_from_counts(roll, applied["read_count_low"], applied["read_count_high"], applied["probability_high"])


def scores_for(winners, models):
    values = {}
    for family, path in FAMILIES.items():
        item = winners[path]
        if family in models:
            values[family] = stopping.predict_calibrated(item["raw_max"], item["features"], models[family])
        else:
            values[family] = item["confidence" if family.endswith("confidence") else "raw_max"].copy()
    return values


def collect_policies(rolls, scores, locked):
    values, metadata, saved = {}, [], {}
    def add(key, path, family, budget, outcome, applied, extra=None):
        values[key] = outcome
        metadata.append({"policy_id": key, "path": path, "family": family, "budget": budget,
                         "probability_high": applied["probability_high"], **(extra or {})})
        for name, value in outcome.items():
            saved[key + "__" + ("correct" if name == "bac" else name)] = value
        saved[key + "__low_count"] = applied["read_count_low"]
        saved[key + "__high_count"] = applied["read_count_high"]
    for family, path in FAMILIES.items():
        for budget in BUDGETS:
            policy = locked["families"][family][str(budget)]
            outcome, applied = apply_policy(rolls[path], scores[family], policy)
            add(f"{family}_B{budget}", path, family, budget, outcome, applied, {"policy": policy})
    for path in PATHS:
        n = len(rolls[path]["ys"])
        for budget in range(1, 17):
            outcome, applied = outcome_from_counts(rolls[path], np.full(n, budget))
            add(f"{path}_fixed_{budget}", path, path + "_fixed", budget, outcome, applied)
        counts = stopping.threshold_counts(rolls[path]["maxgain"][:, 1:16], {"rule": "score_leq", "threshold": 0.})
        outcome, applied = outcome_from_counts(rolls[path], counts)
        add(path + "_tau0", path, path + "_tau0", None, outcome, applied)
    return values, metadata, saved


def bracket_cost(costs, target):
    """Stable cost-only matching; tied family cost keeps first prespecified B."""
    costs = np.asarray(costs, float)
    target = float(target)
    if costs.ndim != 1 or not np.isfinite(costs).all() or not np.isfinite(target):
        raise ValueError("Invalid cost matching inputs")
    order = np.argsort(costs, kind="stable")
    order = order[np.r_[True, np.diff(costs[order]) > 0]]
    if target < costs[order[0]] - 1e-10 or target > costs[order[-1]] + 1e-10:
        raise ValueError("Frozen comparator family does not cover target cost")
    if target <= costs[order[0]]:
        return int(order[0]), int(order[0]), 0.
    if target >= costs[order[-1]]:
        return int(order[-1]), int(order[-1]), 0.
    hi = int(np.searchsorted(costs[order], target, side="left"))
    if costs[order[hi]] == target:
        return int(order[hi]), int(order[hi]), 0.
    lo, hi = int(order[hi - 1]), int(order[hi])
    p = (target - costs[lo]) / (costs[hi] - costs[lo])
    return lo, hi, float(p)


def match_cost(values, ids, target, y, indices, edges):
    """Outer mixture rematched in every paired source bootstrap draw."""
    points, draws = zip(*(old.aggregate_tep(values[key], y, indices, edges) for key in ids))
    target_point, target_draws = old.aggregate_tep(target, y, indices, edges)
    low, high, p = bracket_cost([r["cost"] for r in points], target_point["cost"])
    mixed = {m: (1 - p) * values[ids[low]][m] + p * values[ids[high]][m] for m in METRICS}
    mixed_point = {m: (1 - p) * points[low][m] + p * points[high][m] for m in METRICS}
    cost_draws = np.stack([row["cost"] for row in draws], axis=1)
    choices = np.asarray([bracket_cost(row, c) for row, c in zip(cost_draws, target_draws["cost"])])
    lo, hi, probabilities = choices[:, 0].astype(int), choices[:, 1].astype(int), choices[:, 2]
    r = np.arange(len(indices))
    mixed_draws = {}
    for metric in METRICS:
        candidate = np.stack([d[metric] for d in draws], axis=1)
        mixed_draws[metric] = (1 - probabilities) * candidate[r, lo] + probabilities * candidate[r, hi]
    np.testing.assert_allclose(mixed_point["cost"], target_point["cost"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(mixed_draws["cost"], target_draws["cost"], atol=1e-11, rtol=0)
    metadata = {"candidate_policy_ids": ids, "low_policy_id": ids[low], "high_policy_id": ids[high],
                "probability_high": p, "target_cost": target_point["cost"],
                "matching": "label-free evaluation-cost accounting; stable cost sort, ties prespecified B order"}
    return mixed, mixed_point, mixed_draws, metadata, {"low_index": lo, "high_index": hi, "probability_high": probabilities}


def calibration_metrics(pred, actual, y):
    error = pred - actual
    weight = stopping.balanced_run_weights(y)
    return {"weighted_rmse": float(np.sqrt(np.sum(weight * np.mean(error ** 2, axis=1)))),
            "weighted_bias": float(np.sum(weight * error.mean(axis=1))),
            "run_mean_rmse": float(np.sqrt(np.mean(error ** 2))), "run_mean_bias": float(error.mean()),
            "actual_gain_near_zero_count": int(np.sum(np.abs(actual) <= .002)),
            "actual_gain_exact_zero_count": int(np.sum(actual == 0)),
            "actual_gain_sum": float(actual.sum()), "states": int(actual.size)}


def evaluate_statistics(folder, rolls, winners, scores, locked, y, indices, edges):
    values, metadata, saved = collect_policies(rolls, scores, locked)
    dump(folder / "policy_metadata.json", metadata)
    np.savez_compressed(folder / "policy_outcomes.npz", **saved)
    summaries, draws_saved, aggregates = [], {}, {}
    for row in metadata:
        key = row["policy_id"]
        point, draws = old.aggregate_tep(values[key], y, indices, edges)
        aggregates[key] = point, draws
        summaries.append({**row, "metrics": {m: old.interval(point[m], draws[m]) for m in METRICS},
                          "expected_cost_quantiles": np.percentile(values[key]["cost"], [0, 10, 25, 50, 75, 90, 100]).tolist()})
        for m in METRICS:
            draws_saved[f"deployment__{key}__{m}"] = draws[m]
    comparison_rows, comparison_meta, matched = [], [], {}
    for budget in BUDGETS:
        target_id = f"joint_calibrated_B{budget}"
        target_point, target_draws = aggregates[target_id]
        groups = {f: [f"{f}_B{b}" for b in BUDGETS] for f in FAMILIES if f != "joint_calibrated"}
        for path in PATHS:
            groups[path + "_fixed"] = [f"{path}_fixed_{b}" for b in range(1, 17)]
            groups[path + "_dev_hull"] = [f"{path}_fixed_{b}" for b in locked["hulls"][path]["vertices"]]
        for comparator, ids in groups.items():
            key = target_id + "_vs_" + comparator
            mix, point, draws, spec, boot_choices = match_cost(values, ids, values[target_id], y, indices, edges)
            differences = {}
            for m in METRICS:
                delta = target_point[m] - point[m]
                delta_draws = target_draws[m] - draws[m]
                if m == "cost":
                    delta, delta_draws = 0., np.zeros_like(delta_draws)
                differences[m] = old.interval(delta, delta_draws)
                draws_saved[f"difference__{key}__{m}"] = delta_draws
                draws_saved[f"matched__{key}__{m}"] = draws[m]
                matched[key + "__" + ("correct" if m == "bac" else m)] = mix[m]
            for name, array in boot_choices.items():
                draws_saved[f"matching__{key}__{name}"] = array
            comparison_rows.append({"comparison_id": key, "target_policy": target_id, "comparator": comparator,
                "budget": budget, "direction": "joint_calibrated minus matched comparator; negative NLL favors calibration",
                "target_metrics": target_point, "matched_metrics": point, "differences": differences})
            comparator_type = "family" if comparator in FAMILIES else "hull" if comparator.endswith("_dev_hull") else "integer"
            comparator_name = comparator if comparator_type == "family" else comparator.removesuffix("_dev_hull").removesuffix("_fixed")
            comparison_meta.append({"comparison_id": key, "target_policy_id": target_id,
                                    "comparator_type": comparator_type, "comparator_name": comparator_name, **spec})
    diag = {family: calibration_metrics(scores[family], winners[path]["delta"], y)
            for family, path in FAMILIES.items() if not family.endswith("confidence")}
    summary = {"scope": "independent_run_confirmation", "bootstrap_seed": SEED, "bootstrap_resamples": REPEATS,
               "runs": len(y), "deployment": summaries, "comparisons": comparison_rows,
               "winner_gain_diagnostics": diag, "cost_matching_all_draws_passed": True}
    dump(folder / "summary.json", summary)
    dump(folder / "comparison_metadata.json", comparison_meta)
    np.savez_compressed(folder / "bootstrap_draws.npz", **draws_saved)
    np.savez_compressed(folder / "matched_per_run.npz", **matched)
    csv_write(folder / "deployment.csv", [{"policy_id": r["policy_id"], "path": r["path"], "family": r["family"],
        "budget": r["budget"], **{f"{m}_{k}": v for m, d in r["metrics"].items() for k, v in
                                 (("mean", d["mean"]), ("ci_low", d["ci95"][0]), ("ci_high", d["ci95"][1]))}}
        for r in summaries])
    csv_write(folder / "matched_comparisons.csv", [{"comparison_id": r["comparison_id"], "budget": r["budget"],
        **{f"{m}_{k}": v for m, d in r["differences"].items() for k, v in
           (("difference", d["mean"]), ("ci_low", d["ci95"][0]), ("ci_high", d["ci95"][1]))}} for r in comparison_rows])
    return summary


def development(project, out, sources, fitted):
    prior = project / "outputs/reliability_decision_exp012/experiment"
    origin = prior / "tep/validation"
    inventory = sources.json(prior / "artifact_sha256.json", "development_provenance")
    names = ("validation_arrays.npz", "q.npz", "joint_gate.npz", "source_rows.json")
    for name in names:
        p = sources.add(origin / name, "development")
        if sha(p) != inventory["tep/validation/" + name]:
            raise ValueError("Original validation artifact changed: " + name)
    data = sources.npz(origin / "validation_arrays.npz", "development")
    if data["X"].shape != (278, 41) or len(np.unique(data["seed"])) != 278:
        raise ValueError("Stopping development must use the original 278 unique runs")
    np.testing.assert_array_equal(np.unique(data["y"]), np.arange(28))
    dev = out / "development"
    dev.mkdir()
    for name in names:
        shutil.copyfile(origin / name, dev / name)
    bank, _, _ = fitted
    x = (data["X"] - bank["scaler_mean"]) / bank["scaler_scale"]
    rolls, winners = {}, {}
    for path in PATHS:
        rolls[path] = sources.npz(origin / (path + ".npz"), "development")
        for key, other in (("ys", "y"), ("source_seeds", "seed"), ("original_rows", "original_rows")):
            np.testing.assert_array_equal(rolls[path][key], data[other])
        winners[path] = winner_arrays(x, rolls[path], bank)
        np.savez_compressed(dev / (path + "_winner.npz"), **winners[path])
    models, calibration_scores = {}, {}
    for name, path, mode in (("joint_calibrated", "joint_gate", "state"), ("q_calibrated", "q", "state"),
                             ("joint_affine", "joint_gate", "affine")):
        w = winners[path]
        model, diagnostics, arrays = stopping.fit_calibrator(w["features"], w["raw_max"], w["delta"],
                                                            data["y"], data["seed"], seed=SEED, mode=mode)
        if not diagnostics["all_ridge_solutions_finite"]:
            raise ValueError("Nonfinite calibration fit")
        folder = dev / name
        folder.mkdir()
        dump(folder / "model.json", model)
        dump(folder / "diagnostics.json", diagnostics)
        np.savez_compressed(folder / "arrays.npz", **arrays)
        models[name], calibration_scores[name] = model, arrays["oof_scores"]
    full_scores = scores_for(winners, models)
    policy_scores = {name: calibration_scores.get(name, score) for name, score in full_scores.items()}
    families, frontiers = {}, {}
    for family, scores in policy_scores.items():
        families[family] = {}
        for budget in BUDGETS:
            spec = stopping.fit_budget_policy(scores, budget)
            spec["calibrated_from"] = "selected-lambda OOF scores" if family in models else "frozen original development scores"
            families[family][str(budget)] = spec
        for key, array in stopping.threshold_frontier(scores).items():
            frontiers[family + "__" + key] = array
    hulls = {}
    for path in PATHS:
        _, nll = old.tep_values(rolls[path])
        hulls[path] = lower_hull(np.arange(1, 17), nll[:, 1:17].mean(axis=0))
    policies = {"families": families, "hulls": hulls, "budgets": BUDGETS, "primary_budget": 8,
                "family_order": list(FAMILIES), "cost_ties": "stable actual-cost sort, equal cost first prespecified B",
                "final_refit_does_not_change_thresholds": True}
    dump(dev / "policies.json", policies)
    np.savez_compressed(dev / "threshold_frontiers.npz", **frontiers)
    np.savez_compressed(dev / "policy_calibration_scores.npz", **policy_scores)
    np.savez_compressed(dev / "full_fit_scores.npz", **full_scores)
    values, metadata, saved = collect_policies(rolls, full_scores, policies)
    np.savez_compressed(dev / "full_fit_policy_outcomes.npz", **saved)
    dump(dev / "full_fit_policy_metadata.json", metadata)
    drift = [{"family": family, "budget": b, "oof_development_cost": families[family][str(b)]["development_expected_cost"],
              "full_refit_development_cost": float(values[f"{family}_B{b}"]["cost"].mean())}
             for family in FAMILIES for b in BUDGETS]
    dump(dev / "refit_cost_drift.json", drift)
    sources.verify()
    dump(out / "development_source_manifest_after.json", {"source_unchanged": True, "files": list(sources.files.values())})
    artifacts = {p.relative_to(out).as_posix(): sha(p) for folder in (dev, out / "code_frozen_before_run", out / "frozen_diagnostic")
                 for p in sorted(folder.rglob("*")) if p.is_file()}
    lock = {"locked_utc": utc(), "version": VERSION, "models": list(models), "families": list(FAMILIES),
            "budgets": BUDGETS, "development_runs": 278, "bootstrap_seed": SEED,
            "primary": "clean: joint_calibrated_B8 minus joint_raw_gain exact-cost NLL",
            "evaluation_arrays_loaded": False, "all_calibration_and_policies_finished": True,
            "artifact_sha256": artifacts, "source_sha256": {p: r["sha256"] for p, r in sources.files.items()}}
    dump(out / "stopping_lock_before_evaluation.json", lock)
    dump(out / "development_completion.json", {"status": "completed", "completed_utc": utc(), "models": 3,
                                               "families": 7, "budget_policies": 42, "validation_runs": 278})
    return lock


def verify_stopping_lock(out, sources):
    lock = sources.json(out / "stopping_lock_before_evaluation.json", "stopping_model")
    if (lock["version"] != VERSION or lock["evaluation_arrays_loaded"] or
            not lock["all_calibration_and_policies_finished"] or tuple(lock["budgets"]) != BUDGETS):
        raise ValueError("Unexpected stopping fit/policy lock")
    for relative, digest in lock["artifact_sha256"].items():
        if sha(sources.add(project_path(out, relative), "stopping_model")) != digest:
            raise ValueError("Stopping artifact changed after development lock: " + relative)
    for absolute, digest in lock["source_sha256"].items():
        if sha(sources.add(absolute, "frozen_development_source")) != digest:
            raise ValueError("Input or executable changed after development lock")
    return lock


def audit_tep_records(prior, current, protocol, extraction):
    old_positions = [(int(r["fault_id"]), int(r["run_id"])) for r in prior]
    old_seeds = [int(r["seed"]) for r in prior]
    if (len(prior) != 3360 or set(old_positions) != {(f, r) for f in range(1, 29) for r in range(1, 121)}
            or len(set(old_seeds)) != 3360):
        raise ValueError("Old TEP inventory must be exactly 3360 unique actual seeds")
    positions = [(int(r["fault_id"]), int(r["run_id"])) for r in current]
    seeds = [int(r["seed"]) for r in current]
    if len(current) != 560 or set(positions) != {(f, r) for f in range(1, 29) for r in range(121, 141)}:
        raise ValueError("Expected fixed 560 requests Run121--140")
    if set(seeds) & set(old_seeds) or len(set(seeds)) != 560 or set(positions) & set(old_positions):
        raise ValueError("Actual seed/identity collision, including excluded requests; no replacement")
    if (set(protocol["fault_ids"]) != set(range(1, 29)) or set(protocol["requested_run_ids_per_fault"]) != set(range(121, 141))
            or protocol["window_zero_based_rows"] != [600, 700] or protocol["columns_zero_based"] != list(range(1, 42))
            or protocol["mode"] != 1 or protocol["magnitude_percent"] != 100 or not extraction["all_requested_runs_accounted_for"]):
        raise ValueError("Unexpected new extraction settings")
    accepted, excluded = [], []
    reasons = {"run_ended_before_complete_fixed_window", "fixed_timestamp_grid_mismatch", "nonfinite_fixed_window_values"}
    for row in sorted(current, key=lambda r: (r["fault_id"], r["run_id"])):
        if row["status"] == "excluded" and row.get("reason") in reasons:
            excluded.append(row)
        elif row["status"] == "included":
            if (row["raw_row_interval_zero_based"] != [600, 700] or row["measurement_column_indices_zero_based"] != list(range(1, 42))
                    or row["mode"] != 1 or row["magnitude_percent"] != 100):
                raise ValueError("Included window metadata differs")
            accepted.append(row)
        else:
            raise ValueError("Unknown inclusion/exclusion status")
    counts = Counter(int(r["fault_id"]) for r in accepted)
    if any(counts[c] == 0 for c in range(1, 29)):
        raise ValueError("At least one class has no complete window")
    return accepted, {"requested": 560, "accepted": len(accepted), "excluded": excluded, "counts_by_fault": dict(counts),
                      "prior_records": 3360, "prior_unique_actual_seeds": 3360, "all_actual_seeds_unique_and_disjoint": True,
                      "no_replacements": True, "extractor_split_ignored": True}


def load_confirmation(project, directory, sources):
    prior = []
    for name in ("mode1_minimal_v1", "mode1_confirmation_v1", "mode1_confirmation_v2", "mode1_confirmation_exp013"):
        prior.extend(provenance.records(project / "data/tep" / name / "run_manifest.jsonl", sources, "prior_seed_metadata"))
    current = provenance.records(directory / "run_manifest.jsonl", sources, "evaluation")
    protocol = sources.json(directory / "protocol_frozen_before_extraction.json", "evaluation")
    extraction = sources.json(directory / "extraction_summary.json", "evaluation")
    accepted, audit = audit_tep_records(prior, current, protocol, extraction)
    features, metadata = [], []
    for i, row in enumerate(accepted):
        path = project_path(directory, row["npz_file"])
        raw = sources.npz(path, "evaluation")
        x, window = raw["mean_measurements"], raw["measurements"]
        if sha(path) != row["npz_sha256"] or window.shape != (100, 41) or x.shape != (41,) or not np.isfinite(window).all():
            raise ValueError("New TEP raw-window checksum or shape mismatch")
        np.testing.assert_array_equal(x, window.mean(axis=0))
        np.testing.assert_allclose(raw["time_hours"], np.arange(600, 700) * .05, atol=1e-8, rtol=0)
        if hashlib.sha256(np.asarray(window, np.float64).tobytes(order="C")).hexdigest() != row["measurements_float64_c_order_sha256"]:
            raise ValueError("Raw measurement content hash mismatch")
        features.append(x)
        metadata.append({**row, "original_row": i, "partition": "confirmation", "extractor_split_ignored": row["split"]})
    data = {"X": np.stack(features), "y": np.asarray([r["fault_id"] - 1 for r in metadata], int),
            "seed": np.asarray([r["seed"] for r in metadata], np.uint64), "original_rows": np.arange(len(metadata)),
            "run_id": np.asarray([r["run_id"] for r in metadata], int)}
    inventory = {"fault_id": np.asarray([r["fault_id"] for r in prior], int), "run_id": np.asarray([r["run_id"] for r in prior], int),
                 "seed": np.asarray([r["seed"] for r in prior], np.uint64)}
    return data, metadata, audit, inventory


def noise_directions(seeds, dimension=41):
    return np.stack([np.random.default_rng(np.random.SeedSequence([SEED, int(seed), 1401])).normal(size=dimension) for seed in seeds])


def evaluate(project, out, directory, sources, fitted, device):
    lock = verify_stopping_lock(out, sources)
    evaluation = out / "evaluation"
    if evaluation.exists():
        raise ValueError("Evaluation output already exists; preserve prior attempts")
    models = {name: sources.json(out / "development" / name / "model.json", "stopping_model") for name in lock["models"]}
    policies = sources.json(out / "development/policies.json", "stopping_model")
    sources.verify()
    dump(out / "source_manifest_before_evaluation.json", {"files": list(sources.files.values()), "locked_utc": utc()})
    sources.evaluation_allowed = True
    data, rows, audit, inventory = load_confirmation(project, directory, sources)
    evaluation.mkdir()
    np.savez_compressed(evaluation / "confirmation_arrays.npz", **data)
    np.savez_compressed(evaluation / "prior_run_inventory.npz", **inventory)
    dump(evaluation / "source_rows.json", rows)
    dump(evaluation / "input_audit.json", audit)
    shutil.copyfile(directory / "run_manifest.jsonl", evaluation / "request_manifest.jsonl")
    bank, model, legacy = fitted
    standardized = (data["X"] - bank["scaler_mean"]) / bank["scaler_scale"]
    epsilon = noise_directions(data["seed"])
    np.savez_compressed(evaluation / "noise_directions.npz", epsilon=epsilon, source_seeds=data["seed"], standardized_clean=standardized)
    indices, edges = old.draw_runs(data["y"], repeats=REPEATS, seed=SEED)
    np.savez_compressed(evaluation / "bootstrap_indices.npz", indices=indices, edges=edges, ys=data["y"], source_seeds=data["seed"])
    summaries = {}
    for condition, sigma in CONDITIONS.items():
        folder = evaluation / condition
        folder.mkdir()
        x = standardized + sigma * epsilon
        rolls, winners = {}, {}
        for path in PATHS:
            roll = old.rollout(x, data["y"], data["original_rows"], bank, model, legacy, path, device=device)
            roll["source_seeds"] = data["seed"]
            np.savez_compressed(folder / (path + ".npz"), **roll)
            rolls[path] = roll
            winners[path] = winner_arrays(x, roll, bank)
            np.savez_compressed(folder / (path + "_winner.npz"), **winners[path])
            print(json.dumps({"stage": "confirmation_rollout", "condition": condition, "path": path,
                              "seconds": float(roll["elapsed_seconds"])}), flush=True)
        np.testing.assert_allclose(rolls["q"]["logp_full41"], rolls["joint_gate"]["logp_full41"], rtol=1e-10, atol=1e-9)
        scores = scores_for(winners, models)
        np.savez_compressed(folder / "scores.npz", **scores)
        summaries[condition] = evaluate_statistics(folder, rolls, winners, scores, policies, data["y"], indices, edges)
        summaries[condition]["noise_sigma"] = sigma
        dump(folder / "summary.json", summaries[condition])
    primary = next(row for row in summaries["clean"]["comparisons"]
                   if row["comparison_id"] == "joint_calibrated_B8_vs_joint_raw_gain")
    dump(evaluation / "summary.json", {"conditions": summaries, "primary": primary, "bootstrap_seed": SEED,
                                      "noise_conditions_share_source_runs_and_bootstrap": True})
    return {"input_audit": audit, "conditions": list(CONDITIONS), "policies_per_condition": 76,
            "comparisons_per_condition": 60, "primary": primary, "no_refitting": True}


def code_files():
    return [Path(module.__file__).resolve() for module in (old, provenance, stopping, old.core, old.weight, old.decision)] + [
        Path(__file__).resolve(), Path(__file__).with_name("test_stopping_exp014.py"),
        Path(__file__).with_name("test_stopping_core.py")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "output-dir", "protocol-file", "pre-evaluation-lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tep-source-dir", type=Path)
    parser.add_argument("--phase", choices=("development", "evaluate"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.perf_counter()
    project = args.project_root.resolve()
    out = project_path(project, args.output_dir)
    protocol = project_path(project, args.protocol_file)
    freeze = project_path(project, args.pre_evaluation_lock)
    supplement = freeze.with_name("existing_input_supplement.json")
    directory = project_path(project, args.tep_source_dir or "data/tep/mode1_confirmation_exp014")
    if out == project or (args.phase == "development" and out.exists()) or (args.phase == "evaluate" and not out.is_dir()):
        raise ValueError("Development requires fresh output; evaluation requires completed development")
    if args.phase == "development":
        out.mkdir(parents=True)
    sources = Sources(project)
    provenance.verify_generation_lock(freeze, sources, protocol)
    verify_supplement(supplement, sources)
    sources.add(protocol, "protocol")
    for path in code_files():
        sources.add(path, "code")
    if args.phase == "development":
        code = out / "code_frozen_before_run"
        code.mkdir()
        for path in code_files():
            shutil.copyfile(path, code / path.name)
        shutil.copyfile(protocol, out / "protocol_frozen_before_run.md")
        shutil.copyfile(freeze, out / "before_generation_lock.json")
        shutil.copyfile(supplement, out / "existing_input_supplement.json")
    from threadpoolctl import threadpool_info, threadpool_limits
    thread_limit = threadpool_limits(limits=2)
    environment = {"python": platform.python_version(), "numpy": np.__version__, "device": args.device, "threads": 2,
                   "phase": args.phase, "threadpools_at_start": threadpool_info(), "started_utc": utc()}
    if args.device not in ("cpu", "numpy"):
        import torch
        torch.set_num_threads(2)
        environment.update(torch=torch.__version__, cuda_runtime=torch.version.cuda)
        if args.device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(.3, args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
            environment["cuda_memory_free_before_bytes"] = torch.cuda.mem_get_info(args.device)[0]
    if args.phase == "development":
        dump(out / "configuration_frozen_before_run.json", {"version": VERSION, "seed": SEED, "bootstrap_resamples": REPEATS,
            "budgets": BUDGETS, "families": FAMILIES, "conditions": CONDITIONS, "paths": PATHS,
            "protocol_sha256": sha(protocol), "before_generation_lock_sha256": sha(freeze), "environment": environment})
        fitted = load_frozen_tep(project, sources, out / "frozen_diagnostic")
        result = development(project, out, sources, fitted)
    else:
        verify_stopping_lock(out, sources)
        fitted = load_frozen_tep(project, sources)
        result = evaluate(project, out, directory, sources, fitted, args.device)
    sources.verify()
    dump(out / (args.phase + "_source_manifest_after.json"), {"source_unchanged": True, "files": list(sources.files.values())})
    if args.device.startswith("cuda"):
        environment["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
        environment["cuda_memory_free_after_bytes"] = torch.cuda.mem_get_info(args.device)[0]
    environment["seconds"] = time.perf_counter() - started
    dump(out / (args.phase + "_environment.json"), environment)
    dump(out / (args.phase + "_completion.json"), {"version": VERSION, "status": "completed", "completed_utc": utc(),
        "seconds": environment["seconds"], "phase": args.phase, "source_files": len(sources.files),
        "result": result if args.phase == "evaluate" else {"models": 3, "families": 7, "validation_runs": 278}})
    if args.phase == "evaluate":
        dump(out / "source_manifest_after.json", {"source_unchanged": True, "files": list(sources.files.values())})
        shutil.copyfile(out / "evaluate_completion.json", out / "completion.json")
        dump(out / "artifact_sha256.json", {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})


if __name__ == "__main__":
    main()
