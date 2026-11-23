#!/usr/bin/env python3
"""Independent NumPy audit and scientific report for frozen EXP-014 outputs.

Does not import the experiment driver or calibration core, fit new choices,
change thresholds, or select a policy from confirmation losses.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

from summarize_decision_exp012 import (sha, manifest, read, load, dump, csv_write,
    close, tree, logsoftmax, class_mean, ci, check_indices, save_figure)

SEED = 2026111814
BUDGETS = (1, 4, 8, 12, 14, 16)
LAMBDAS = np.array([.001, .01, .1, 1.])
FAMILIES = ("joint_calibrated", "q_calibrated", "joint_affine", "joint_raw_gain",
            "q_raw_gain", "joint_confidence", "q_confidence")
PRIMARY = "joint_calibrated"
LABELS = {"joint_calibrated": "State-calibrated joint", "q_calibrated": "State-calibrated q",
    "joint_affine": "Affine joint", "joint_raw_gain": "Raw joint gain", "q_raw_gain": "Raw q gain",
    "joint_confidence": "Joint confidence", "q_confidence": "q confidence"}
COLORS = dict(zip(FAMILIES, ["#D55E00", "#CC79A7", "#009E73", "#0072B2", "#56B4E9", "#E69F00", "#777777"]))


def run_weights(labels):
    classes, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return 1. / (len(classes) * counts[inv])


def predicted(raw, features, model):
    idx = np.asarray(model["feature_indices"], int)
    z = (features[..., idx] - np.asarray(model["feature_mean"])) / np.asarray(model["feature_scale"])
    return raw - model["gain_scale"] * (model["intercept"] + z @ np.asarray(model["slopes"]))


def audit_ridge(features, raw, delta, labels, model):
    idx = np.asarray(model["feature_indices"], int)
    x = features[..., idx].reshape(-1, len(idx))
    w = np.repeat(run_weights(labels) / 15., 15)
    mean = np.sum(w[:, None] * x, axis=0)
    scale = np.sqrt(np.sum(w[:, None] * (x - mean) ** 2, axis=0))
    scale = np.where(scale > 1e-12, scale, 1.)
    s = max(float(np.sqrt(np.sum(w * delta.ravel() ** 2))), 1e-4)
    close(model["feature_mean"], mean, "ridge training-only feature mean")
    close(model["feature_scale"], scale, "ridge training-only feature scale")
    close(model["gain_scale"], s, "ridge training-only delta RMS")
    x = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    y = (raw.ravel() - delta.ravel()) / s
    penalty = np.diag(np.r_[0., np.full(len(idx), model["lambda"])])
    gram = (x.T * w) @ x + penalty
    rhs = x.T @ (w * y)
    beta = np.r_[model["intercept"], model["slopes"]]
    close(beta, np.linalg.solve(gram, rhs), "independent ridge normal equation", atol=2e-8)
    objective = np.sum(w * (x @ beta - y) ** 2) + model["lambda"] * np.sum(beta[1:] ** 2)
    close(model["ridge_objective"], objective, "ridge objective")
    close(model["normal_equation_max_abs_residual"], np.max(np.abs(2 * (gram @ beta - rhs))), "ridge residual", atol=2e-8)
    assert model["fit_runs"] == len(labels) and model["fit_states"] == len(labels) * 15
    assert model["finite_solution"] and np.isfinite(beta).all()


def audit_training(model, diagnostics, arrays):
    a = arrays
    f, raw, delta, y = a["features"], a["raw_max"], a["realized_winner_gain"], a["labels"]
    assert f.shape == (278, 15, 5) and raw.shape == delta.shape == (278, 15)
    assert len(np.unique(a["source_ids"])) == 278 and len(np.unique(y)) == 28
    close(f[:, :, 0], raw, "raw feature identity")
    close(f[:, :, 4], np.broadcast_to(np.arange(1, 16) / 41., raw.shape), "budget feature")
    np.testing.assert_array_equal(a["training_budgets"], np.arange(1, 16))
    np.testing.assert_array_equal(a["lambda_grid"], LAMBDAS)
    rng = np.random.default_rng(SEED)
    folds = np.full(len(y), -1, dtype=int)
    for cls in np.unique(y):
        rows = np.flatnonzero(y == cls)
        rows = rows[np.argsort(a["source_ids"][rows], kind="stable")]
        rng.shuffle(rows)
        for fold, held in enumerate(np.array_split(rows, 5)):
            folds[held] = fold
    np.testing.assert_array_equal(a["fold_ids"], folds)
    cv = np.full((4, len(y), 15), np.nan)
    assert len(diagnostics["fold_models"]) == 20
    seen = set()
    for record in diagnostics["fold_models"]:
        grid, fold, fit_model = record["grid_index"], record["fold"], record["model"]
        assert (grid, fold) not in seen
        seen.add((grid, fold))
        fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        np.testing.assert_array_equal(record["fit_source_rows"], fit)
        np.testing.assert_array_equal(record["heldout_source_rows"], held)
        assert fit_model["lambda"] == LAMBDAS[grid]
        audit_ridge(f[fit], raw[fit], delta[fit], y[fit], fit_model)
        cv[grid, held] = predicted(raw[held], f[held], fit_model)
    close(cv, a["cv_predictions"], "all grouped OOF predictions")
    w = run_weights(y)
    close(w, a["run_weight"], "class/run weights")
    mse = np.sum(w[None] * np.mean((cv - delta[None]) ** 2, axis=2), axis=1)
    close(mse, diagnostics["oof_weighted_mse"], "OOF lambda MSE")
    selected = int(np.flatnonzero(mse == mse.min())[-1])
    assert selected == model["selected_grid_index"] == diagnostics["selected_grid_index"]
    assert model["lambda"] == diagnostics["selected_lambda"] == LAMBDAS[selected]
    audit_ridge(f, raw, delta, y, model)
    full = predicted(raw, f, model)
    close(cv[selected], a["oof_scores"], "chosen OOF score")
    close(full, a["full_fit_scores"], "full-refit score")
    close(diagnostics["selected_oof_weighted_mse"], mse[selected], "chosen OOF error")
    close(diagnostics["raw_weighted_mse"], np.sum(w * np.mean((raw - delta) ** 2, axis=1)), "raw development error")
    close(diagnostics["full_fit_weighted_mse"], np.sum(w * np.mean((full - delta) ** 2, axis=1)), "refit development error")
    return {"runs": len(y), "states": int(raw.size), "lambda": model["lambda"],
            "raw_rmse": float(np.sqrt(diagnostics["raw_weighted_mse"])),
            "oof_rmse": float(np.sqrt(mse[selected])), "full_fit_rmse": float(np.sqrt(diagnostics["full_fit_weighted_mse"])),
            "fold_models_verified": len(seen), "source_ids": a["source_ids"].tolist()}


def threshold_count(score, specification):
    assert score.ndim == 2 and score.shape[1] == 15 and np.isfinite(score).all()
    rule = specification["rule"]
    if rule == "always_continue":
        return np.full(len(score), 16, int)
    if rule == "always_stop":
        return np.ones(len(score), int)
    assert rule == "score_leq" and np.isfinite(specification["threshold"])
    events = score <= specification["threshold"]
    return np.where(events.any(axis=1), events.argmax(axis=1) + 1, 16)


def policy_outcomes(score, policy, logp, labels):
    low, high = threshold_count(score, policy["low"]), threshold_count(score, policy["high"])
    p = policy["probability_high"]
    assert 0 <= p <= 1 and (low >= high).all()
    rows = np.arange(len(labels))
    ql, qh = logp[rows, low], logp[rows, high]
    correct_low, correct_high = (ql.argmax(axis=1) == labels), (qh.argmax(axis=1) == labels)
    nll_low, nll_high = -ql[rows, labels], -qh[rows, labels]
    return {"read_count_low": low, "read_count_high": high, "probability_high": p,
        "expected_reads": (1 - p) * low + p * high,
        "expected_correct": (1 - p) * correct_low + p * correct_high,
        "expected_nll": (1 - p) * nll_low + p * nll_high,
        "correct_low": correct_low, "correct_high": correct_high, "nll_low": nll_low, "nll_high": nll_high}


def verify_policy_fit(score, policy):
    target = policy["target_budget"]
    low, high = threshold_count(score, policy["low"]), threshold_count(score, policy["high"])
    close(low.mean(), policy["development_low_cost"], "OOF low endpoint cost")
    close(high.mean(), policy["development_high_cost"], "OOF high endpoint cost")
    close((1 - policy["probability_high"]) * low.mean() + policy["probability_high"] * high.mean(), target, "OOF exact budget")
    if target in (1, 16):
        np.testing.assert_array_equal(low, target)
        np.testing.assert_array_equal(high, target)
        return
    values, counts = np.unique(np.minimum.accumulate(score, axis=1), return_counts=True)
    costs = np.r_[16., 16. - np.cumsum(counts) / len(score)]
    values = np.r_[-np.inf, values]
    high_index = int(np.flatnonzero(costs <= target)[0])
    low_index = high_index if abs(costs[high_index] - target) <= 1e-12 else high_index - 1
    for name, idx in (("low", low_index), ("high", high_index)):
        expected = {"rule": "always_continue", "threshold": None} if idx == 0 else {"rule": "score_leq", "threshold": float(values[idx])}
        assert policy[name] == expected


def draw_means(values, labels, indices, edges, balanced=False):
    if balanced:
        point = class_mean(values, labels)
        draws = np.mean([values[indices[:, a:b]].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=0)
    else:
        point, draws = float(np.mean(values)), np.mean(values[indices], axis=1)
    return point, draws


def lower_hull(nll):
    hull = []
    for i, value in enumerate(nll, 1):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (nll[b-1] - nll[a-1]) * (i-b) >= (value - nll[b-1]) * (b-a):
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def bracket_by_cost(costs, target):
    """Cost only; stable original order resolves exactly equal mean costs."""
    costs = np.asarray(costs, float)
    order = np.argsort(costs, kind="stable")
    unique = []
    for index in order:
        if not unique or costs[index] != costs[unique[-1]]:
            unique.append(int(index))
    v = costs[unique]
    assert v[0] - 1e-10 <= target <= v[-1] + 1e-10
    if target <= v[0]:
        return unique[0], unique[0], 0.
    if target >= v[-1]:
        return unique[-1], unique[-1], 0.
    hi = int(np.searchsorted(v, target, side="left"))
    if v[hi] == target:
        return unique[hi], unique[hi], 0.
    a, b = unique[hi-1], unique[hi]
    return a, b, float((target - costs[a]) / (costs[b] - costs[a]))


def audit_rollout(roll, winner, path_name, confirmation):
    y, lp, paths = roll["ys"], roll["logp_states_0_to_16"], roll["paths"]
    n = len(y)
    assert lp.shape == (n, 17, 28) and paths.shape == (n, 41)
    assert len(np.unique(roll["source_seeds"])) == n
    np.testing.assert_array_equal(np.unique(y), np.arange(28))
    if confirmation:
        assert n <= 560 and np.max(np.bincount(y)) <= 20
    else:
        assert n == 278
    np.testing.assert_array_equal(np.sort(paths, axis=1), np.broadcast_to(np.arange(41), paths.shape))
    close(np.exp(lp).sum(axis=2), 1, "trajectory probability normalization")
    true_lp = lp[np.arange(n)[:, None], np.arange(17), y[:, None]]
    close(np.diff(true_lp, axis=1), roll["realized_selected_gains"], "winner actual delta")
    score = roll["score_candidates"]
    assert score.shape == (n, 16, 41)
    mask = np.zeros((n, 41), bool)
    gaps = []
    for t in range(16):
        values = score[:, t]
        assert np.isneginf(values[mask]).all() and np.isfinite(values[~mask]).all()
        np.testing.assert_array_equal(values.argmax(axis=1), paths[:, t])
        close(values.max(axis=1), roll["maxgain"][:, t], "raw maximum")
        second = values.copy()
        second[np.arange(n), paths[:, t]] = -np.inf
        gaps.append(values.max(axis=1) - second.max(axis=1))
        mask[np.arange(n), paths[:, t]] = True
    close(winner["raw_max"], roll["maxgain"][:, 1:16], "winner stopping-state raw gain")
    close(winner["delta"], np.diff(true_lp, axis=1)[:, 1:16], "winner stopping-state delta")
    np.testing.assert_array_equal(winner["winner"], paths[:, 1:16])
    for key in ("ys", "source_seeds"):
        np.testing.assert_array_equal(winner[key], roll[key])
    q = np.exp(lp[:, 1:16])
    neighbor = winner["neighbor"]
    assert neighbor.shape == q.shape and (neighbor >= 0).all()
    close(neighbor.sum(axis=2), 1., "neighbor probability normalization")
    features = np.stack([roll["maxgain"][:, 1:16], np.asarray(gaps).T[:, 1:16],
        -np.sum(q * lp[:, 1:16], axis=2) / np.log(28),
        .5 * np.abs(q - neighbor).sum(axis=2), np.broadcast_to(np.arange(1, 16)/41., (n, 15))], axis=2)
    close(features, winner["features"], "all stopping features")
    close(winner["confidence"], 1. - q.max(axis=2), "confidence direction and state")
    return {"correct": (lp.argmax(axis=2) == y[:, None]).astype(float), "nll": -true_lp,
            "cost": np.broadcast_to(np.arange(17), (n, 17)).astype(float)}


def calibration_metrics(score, delta, labels):
    error = score - delta
    weight = run_weights(labels)
    return {"rmse": float(np.sqrt(np.sum(weight * np.mean(error**2, axis=1)))),
            "bias": float(np.sum(weight * np.mean(error, axis=1))),
            "runs": len(labels), "states": int(delta.size),
            "mean_predicted": float(np.sum(weight * score.mean(axis=1))),
            "mean_realized": float(np.sum(weight * delta.mean(axis=1)))}


def calibration_bins(score, delta, labels, condition, family):
    """Descriptive score-quantile bins; labels do not determine bin membership."""
    w = np.repeat(run_weights(labels)/15., 15)
    flat, actual = score.ravel(), delta.ravel()
    order = np.argsort(flat, kind="stable")
    rows = []
    for index, group in enumerate(np.array_split(order, 10)):
        mass = w[group].sum()
        rows.append({"condition": condition, "family": family, "bin": index+1,
            "states": len(group), "weight": float(mass), "predicted_mean": float(np.sum(w[group]*flat[group])/mass),
            "realized_mean": float(np.sum(w[group]*actual[group])/mass),
            "minimum_score": float(flat[group].min()), "maximum_score": float(flat[group].max())})
    return rows


def resolve_path(value, project):
    path = Path(value)
    if path.is_file():
        return path
    if not path.is_absolute() and (project / path).is_file():
        return project / path
    normalized = str(value).replace("\\", "/")
    marker = "/industrial_fault_evidence/"
    if marker in normalized:
        candidate = project / normalized.split(marker, 1)[1]
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(value)


def audit_file_records(value, project, checked):
    if isinstance(value, list):
        for item in value:
            audit_file_records(item, project, checked)
    elif isinstance(value, dict):
        if "path" in value and "sha256" in value and isinstance(value["path"], str):
            path = resolve_path(value["path"], project)
            digest = sha(path)
            if digest != value["sha256"]:
                raise ValueError("Frozen source hash changed: " + str(path))
            if "bytes" in value:
                assert path.stat().st_size == value["bytes"]
            checked[str(path.resolve())] = {"sha256": digest, "bytes": path.stat().st_size}
        for item in value.values():
            if isinstance(item, (dict, list)):
                audit_file_records(item, project, checked)


def audit_observations(x, roll, winner, bank):
    """Reconstruct diagnostic updates and observed-only neighbor features."""
    n = len(x)
    ell = -.5 * (np.log(2*np.pi*bank["variances"])[None] +
                 (x[:, None, :] - bank["means"][None])**2 / bank["variances"][None])
    lp = np.full((n, 28), -np.log(28.))
    close(lp, roll["logp_states_0_to_16"][:, 0], "uniform initial diagnosis")
    center = bank["X"].mean(axis=0)
    scale = bank["X"].std(axis=0)
    scale = np.where(scale > 0, scale, 1.)
    references = (bank["X"] - center)/scale
    counts = np.bincount(bank["y"], minlength=28)
    masks = np.zeros_like(x, dtype=bool)
    obs = np.full_like(x, np.nan)
    rows = np.arange(n)
    for t in range(1, 17):
        channel = roll["paths"][:, t-1]
        lp = logsoftmax(lp + ell[rows, :, channel])
        close(lp, roll["logp_states_0_to_16"][:, t], "fixed Gaussian diagnostic update", atol=2e-8)
        masks[rows, channel] = True
        obs[rows, channel] = x[rows, channel]
        if t == 16:
            continue
        neighbor = np.empty((n, 28))
        for row in range(n):
            value = (obs[row] - center)/scale
            diff = np.where(masks[row][None], np.nan_to_num(value)[None] - references, 0.)
            nearest = np.argsort(np.square(diff).sum(axis=1)/t, kind="stable")[:40]
            mass = np.bincount(bank["y"][nearest], minlength=28)/counts
            mass /= mass.sum()
            neighbor[row] = (40*mass+1/28)/41
        close(neighbor, winner["neighbor"][:, t-1], "observed-only neighbor posterior")
    close(logsoftmax(ell.sum(axis=2)), roll["logp_full41"], "shared full-feature endpoint", atol=2e-8)


def reconstruct_policies(rolls, scores, locked, metadata, saved):
    expected_ids = []
    meta = {row["policy_id"]: row for row in metadata}
    assert len(meta) == 76
    values, histograms = {}, []
    for family in FAMILIES:
        path = "q" if family.startswith("q_") else "joint_gate"
        for b in BUDGETS:
            key = f"{family}_B{b}"
            policy = locked["families"][family][str(b)]
            value = policy_outcomes(scores[family], policy, rolls[path]["logp_states_0_to_16"], rolls[path]["ys"])
            expected_ids.append(key)
            assert meta[key]["path"] == path and meta[key]["family"] == family and meta[key]["budget"] == b
            assert meta[key]["policy"] == policy
            close(meta[key]["probability_high"], policy["probability_high"], "fixed deployment mixture")
            values[key] = {"bac": value["expected_correct"], "nll": value["expected_nll"], "cost": value["expected_reads"]}
            for suffix, array_key in (("correct", "expected_correct"), ("nll", "expected_nll"), ("cost", "expected_reads"),
                                     ("low_count", "read_count_low"), ("high_count", "read_count_high")):
                close(saved[key+"__"+suffix], value[array_key], "saved deployment per-run outcome")
            p = policy["probability_high"]
            for t in range(1, 17):
                mass = (1-p)*np.sum(value["read_count_low"] == t)+p*np.sum(value["read_count_high"] == t)
                histograms.append({"policy_id": key, "family": family, "budget": b, "read_count": t,
                                   "expected_run_count": float(mass), "probability": float(mass/len(value["expected_reads"]))})
    for path in ("q", "joint_gate"):
        roll = rolls[path]
        lp, y = roll["logp_states_0_to_16"], roll["ys"]
        rows = np.arange(len(y))
        for b in list(range(1, 17)) + [None]:
            key = f"{path}_fixed_{b}" if b is not None else path+"_tau0"
            expected_ids.append(key)
            count = np.full(len(y), b, int) if b is not None else threshold_count(roll["maxgain"][:, 1:16], {"rule": "score_leq", "threshold": 0.})
            selected = lp[rows, count]
            value = {"bac": (selected.argmax(axis=1)==y).astype(float), "nll": -selected[rows, y], "cost": count.astype(float)}
            values[key] = value
            assert meta[key]["path"] == path and meta[key]["budget"] == b and meta[key]["probability_high"] == 0
            for metric, array in value.items():
                close(saved[key+"__"+("correct" if metric == "bac" else metric)], array, "fixed or tau0 per-run value")
            np.testing.assert_array_equal(saved[key+"__low_count"], count)
            np.testing.assert_array_equal(saved[key+"__high_count"], count)
    assert set(expected_ids) == set(meta)
    return values, histograms


def independent_statistics(folder, rolls, winners, scores, locked, indices, edges, condition):
    y = rolls["q"]["ys"]
    metadata = read(folder/"policy_metadata.json")
    summary = read(folder/"summary.json")
    saved = load(folder/"policy_outcomes.npz")
    frozen_draws = load(folder/"bootstrap_draws.npz")
    matched = load(folder/"matched_per_run.npz")
    matching_meta = {r["comparison_id"]: r for r in read(folder/"comparison_metadata.json")}
    values, hist = reconstruct_policies(rolls, scores, locked, metadata, saved)
    points, draws, deployment_rows = {}, {}, []
    summary_deploy = {r["policy_id"]: r for r in summary["deployment"]}
    for row in metadata:
        key = row["policy_id"]
        points[key], draws[key] = {}, {}
        output = {"condition": condition, "policy_id": key, "family": row["family"], "path": row["path"], "budget": row["budget"]}
        for metric, array in values[key].items():
            point, distribution = draw_means(array, y, indices, edges, metric == "bac")
            points[key][metric], draws[key][metric] = point, distribution
            close(distribution, frozen_draws[f"deployment__{key}__{metric}"], "all deployment bootstrap draws")
            interval = ci(point, distribution)
            tree(interval, summary_deploy[key]["metrics"][metric], "deployment interval")
            output.update({metric: point, metric+"_low": interval["ci95"][0], metric+"_high": interval["ci95"][1]})
        close(np.percentile(values[key]["cost"], [0,10,25,50,75,90,100]), summary_deploy[key]["expected_cost_quantiles"], "cost quantiles")
        deployment_rows.append(output)
    comparisons = []
    assert len(summary["comparisons"]) == 60
    for row in summary["comparisons"]:
        key, target, comparator = row["comparison_id"], row["target_policy"], row["comparator"]
        assert target == f"joint_calibrated_B{row['budget']}"
        if comparator in FAMILIES:
            ids = [f"{comparator}_B{b}" for b in BUDGETS]
        else:
            path = "joint_gate" if comparator.startswith("joint_gate_") else "q"
            budgets = locked["hulls"][path]["vertices"] if comparator.endswith("_dev_hull") else list(range(1,17))
            ids = [f"{path}_fixed_{b}" for b in budgets]
        cm = matching_meta[key]
        assert cm["candidate_policy_ids"] == ids
        a, b, p = bracket_by_cost([points[k]["cost"] for k in ids], points[target]["cost"])
        assert cm["low_policy_id"] == ids[a] and cm["high_policy_id"] == ids[b]
        close(cm["probability_high"], p, "accounting point mixture probability")
        close(cm["target_cost"], points[target]["cost"], "accounting target cost")
        costs = np.column_stack([draws[k]["cost"] for k in ids])
        choices = [bracket_by_cost(c, target_cost) for c, target_cost in zip(costs, draws[target]["cost"])]
        low, high, probability = (np.asarray(v) for v in zip(*choices))
        low, high = low.astype(int), high.astype(int)
        np.testing.assert_array_equal(low, frozen_draws[f"matching__{key}__low_index"])
        np.testing.assert_array_equal(high, frozen_draws[f"matching__{key}__high_index"])
        close(probability, frozen_draws[f"matching__{key}__probability_high"], "accounting bootstrap probability")
        output = {"condition": condition, "comparison_id": key, "target_policy": target, "comparator": comparator,
                  "budget": row["budget"], "target_cost": points[target]["cost"],
                  "low_policy": ids[a], "high_policy": ids[b], "probability_high": p}
        for metric in ("bac", "nll", "cost"):
            per_run = (1-p)*values[ids[a]][metric]+p*values[ids[b]][metric]
            close(matched[key+"__"+("correct" if metric == "bac" else metric)], per_run, "matched per-run expected outcome")
            point = (1-p)*points[ids[a]][metric]+p*points[ids[b]][metric]
            matrix = np.column_stack([draws[k][metric] for k in ids])
            boot = (1-probability)*matrix[np.arange(2000),low]+probability*matrix[np.arange(2000),high]
            close(boot, frozen_draws[f"matched__{key}__{metric}"], "matched bootstrap outcome")
            close(row["target_metrics"][metric], points[target][metric], "target point")
            close(row["matched_metrics"][metric], point, "matched point")
            delta, delta_boot = points[target][metric]-point, draws[target][metric]-boot
            if metric == "cost":
                close(delta, 0, "exact matched point cost", atol=1e-11)
                close(delta_boot, 0, "exact matched cost in every bootstrap draw", atol=1e-11)
                delta, delta_boot = 0., np.zeros(2000)
            close(delta_boot, frozen_draws[f"difference__{key}__{metric}"], "paired difference draws")
            interval = ci(delta, delta_boot)
            tree(interval, row["differences"][metric], "paired exact-cost interval")
            output.update({metric+"_difference": float(delta), metric+"_low": interval["ci95"][0], metric+"_high": interval["ci95"][1],
                           "matched_"+metric: point, "target_"+metric: points[target][metric]})
        comparisons.append(output)
    calibration, bins = [], []
    for family in FAMILIES:
        if family.endswith("confidence"):
            continue
        path = "q" if family.startswith("q_") else "joint_gate"
        delta, score = winners[path]["delta"], scores[family]
        measured = calibration_metrics(score, delta, y)
        error = score-delta
        expected = {"weighted_rmse": measured["rmse"], "weighted_bias": measured["bias"],
            "run_mean_rmse": float(np.sqrt(np.mean(error**2))), "run_mean_bias": float(error.mean()),
            "actual_gain_near_zero_count": int(np.sum(np.abs(delta)<=.002)), "actual_gain_exact_zero_count": int(np.sum(delta==0)),
            "actual_gain_sum": float(delta.sum()), "states": int(delta.size)}
        tree(expected, summary["winner_gain_diagnostics"][family], "independent winner diagnostics")
        calibration.append({"condition": condition, "family": family, **measured, **expected})
        bins.extend(calibration_bins(score, delta, y, condition, family))
    return deployment_rows, comparisons, [{"condition":condition, **r} for r in hist], calibration, bins


def verify_new_data(source, project, bank):
    folder = source/"evaluation"
    data = load(folder/"confirmation_arrays.npz")
    prior = load(folder/"prior_run_inventory.npz")
    rows = read(folder/"source_rows.json")
    requests = [json.loads(line) for line in (folder/"request_manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    positions = {(int(r["fault_id"]), int(r["run_id"])) for r in requests}
    assert len(requests) == 560 and positions == {(f,r) for f in range(1,29) for r in range(121,141)}
    assert len(prior["seed"]) == len(np.unique(prior["seed"])) == 3360
    assert set(zip(prior["fault_id"],prior["run_id"])) == {(f,r) for f in range(1,29) for r in range(1,121)}
    requested_seeds = [int(r["seed"]) for r in requests]
    assert len(set(requested_seeds)) == 560 and not set(requested_seeds).intersection(map(int,prior["seed"]))
    accepted = sorted([r for r in requests if r["status"] == "included"], key=lambda r:(r["fault_id"],r["run_id"]))
    excluded = [r for r in requests if r["status"] == "excluded"]
    assert len(accepted)+len(excluded) == 560 and len(accepted) == len(rows) == len(data["y"])
    assert all(r["reason"] in {"run_ended_before_complete_fixed_window", "fixed_timestamp_grid_mismatch", "nonfinite_fixed_window_values"} for r in excluded)
    for i, (request,row) in enumerate(zip(accepted,rows)):
        for key in ("fault_id","run_id","seed","npz_file","npz_sha256"):
            assert request[key] == row[key]
        assert data["y"][i] == row["fault_id"]-1 and data["seed"][i] == row["seed"] and data["run_id"][i] == row["run_id"]
        raw_path = project/"data/tep/mode1_confirmation_exp014"/row["npz_file"]
        assert sha(raw_path) == row["npz_sha256"]
        raw = load(raw_path)
        assert raw["measurements"].shape == (100,41) and np.isfinite(raw["measurements"]).all()
        np.testing.assert_array_equal(raw["mean_measurements"], raw["measurements"].mean(axis=0))
        np.testing.assert_array_equal(data["X"][i], raw["mean_measurements"])
        close(raw["time_hours"], np.arange(600,700)*.05, "TEP raw-window time grid", atol=1e-8)
        digest = hashlib.sha256(np.asarray(raw["measurements"],np.float64).tobytes(order="C")).hexdigest()
        assert digest == row["measurements_float64_c_order_sha256"]
    audit = read(folder/"input_audit.json")
    assert audit["requested"] == 560 and audit["accepted"] == len(rows) and len(audit["excluded"]) == len(excluded)
    assert audit["no_replacements"] and audit["all_actual_seeds_unique_and_disjoint"]
    noise = load(folder/"noise_directions.npz")
    epsilon = np.stack([np.random.default_rng(np.random.SeedSequence([SEED,int(seed),1401])).normal(size=41) for seed in data["seed"]])
    np.testing.assert_array_equal(noise["source_seeds"],data["seed"])
    np.testing.assert_array_equal(noise["epsilon"],epsilon)
    standardized = (data["X"]-bank["scaler_mean"])/bank["scaler_scale"]
    np.testing.assert_array_equal(noise["standardized_clean"],standardized)
    return data, standardized, epsilon, {"requests":560,"included_runs":len(rows),"excluded_runs":len(excluded),
        "old_seed_inventory":3360,"overlapping_seeds":0,"raw_windows_and_means_verified":True,"paired_noise_reconstructed":True}


def read_usage(rolls, folder, condition):
    meta = read(folder/"policy_metadata.json")
    saved = load(folder/"policy_outcomes.npz")
    result = []
    for row in meta:
        key, p = row["policy_id"],row["probability_high"]
        delta = rolls[row["path"]]["realized_selected_gains"]
        total = {"read_total":0.,"realized_logscore_gain_sum":0.,"exact_zero_read_total":0.,"near_zero_read_total":0.}
        for suffix, weight in (("low",1-p),("high",p)):
            counts = saved[key+"__"+suffix+"_count"]
            included = np.arange(16)[None] < counts[:,None]
            total["read_total"] += weight*included.sum()
            total["realized_logscore_gain_sum"] += weight*delta[included].sum()
            total["exact_zero_read_total"] += weight*np.sum(included & (delta==0))
            total["near_zero_read_total"] += weight*np.sum(included & (np.abs(delta)<=.002))
        close(total["read_total"],saved[key+"__cost"].sum(),"consumed-step cost identity")
        result.append({"condition":condition,"policy_id":key,"family":row["family"],"budget":row["budget"],
                       **{k:float(v) for k,v in total.items()}})
    return result


def figures(out, deployments, comparisons, bins):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "svg.fonttype":"none","pdf.fonttype":42,"figure.dpi":140})
    fig,axes = plt.subplots(1,2,figsize=(12.8,4.8))
    for family in FAMILIES:
        rows = sorted([r for r in deployments if r["condition"]=="clean" and r["family"]==family],key=lambda r:r["budget"])
        for ax,metric,label in zip(axes,("nll","bac"),("Diagnostic NLL (lower is better)","Balanced accuracy")):
            factor = 100 if metric=="bac" else 1
            ax.plot([r["cost"] for r in rows],[factor*r[metric] for r in rows],marker="o",markersize=4,
                    linewidth=2.2 if family==PRIMARY else 1.3,color=COLORS[family],
                    linestyle="-" if family in (PRIMARY,"joint_raw_gain","joint_confidence") else "--",label=LABELS[family])
            ax.set(xlabel="Actual expected channel reads",ylabel=label+(" (%)" if metric=="bac" else ""),xticks=[1,4,8,12,14,16])
            ax.grid(alpha=.2)
    fig.suptitle("Clean confirmation: locked deployment policies\nMarkers correspond to development targets B=1,4,8,12,14,16; actual cost may drift",fontsize=12)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=9)
    fig.subplots_adjust(top=.80,bottom=.23,wspace=.27)
    save_figure(fig,out/"clean_deployment_cost_quality")
    plt.close(fig)
    conditions = ("clean","noise_005","noise_010")
    titles = ("Clean","Input noise σ=0.05","Input noise σ=0.10")
    fig,axes = plt.subplots(1,3,figsize=(13.2,4.7),sharey=True)
    budgets = (4,8,12,14,16)
    for ax,condition,title in zip(axes,conditions,titles):
        rows = [next(r for r in comparisons if r["condition"]==condition and r["budget"]==b and r["comparator"]=="joint_raw_gain") for b in budgets]
        for i,row in enumerate(rows):
            color = "#D55E00" if condition=="clean" and row["budget"]==8 else "#0072B2"
            marker = "*" if condition=="clean" and row["budget"]==8 else "o"
            ax.hlines(i,row["nll_low"],row["nll_high"],color=color,linewidth=1.8)
            ax.scatter(row["nll_difference"],i,c=color,marker=marker,s=100 if marker=="*" else 35,zorder=3)
        ax.axvline(0,color=".5",linestyle="--",linewidth=1)
        ax.set(title=title,xlabel="Δ NLL: calibrated − matched raw joint",yticks=np.arange(len(budgets)),yticklabels=[f"B={b}" for b in budgets])
        ax.grid(axis="x",alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle("Cost-matched raw-gain comparison: paired 95% intervals\nNegative favors calibration; star marks the sole prespecified primary endpoint",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.87))
    save_figure(fig,out/"raw_gain_matched_budget_intervals")
    plt.close(fig)
    comp_names = ("joint_raw_gain","joint_confidence","joint_gate_dev_hull","joint_affine","q_calibrated","q_raw_gain")
    comp_labels = ("Raw joint gain family","Joint confidence family","Joint development-NLL hull","Affine joint family","Calibrated q family","Raw q gain family")
    fig,axes = plt.subplots(1,3,figsize=(14,5),sharey=True)
    for ax,condition,title in zip(axes,conditions,titles):
        rows = [next(r for r in comparisons if r["condition"]==condition and r["budget"]==8 and r["comparator"]==c) for c in comp_names]
        for i,row in enumerate(rows):
            color = "#D55E00" if condition=="clean" and i==0 else "#0072B2"
            ax.hlines(i,row["nll_low"],row["nll_high"],color=color,linewidth=1.8)
            ax.scatter(row["nll_difference"],i,color=color,s=35,zorder=3)
        ax.axvline(0,color=".5",linestyle="--",linewidth=1)
        ax.set(title=title+f"\nTarget actual cost={rows[0]['target_cost']:.2f}",xlabel="Δ NLL: calibrated − matched comparator",
               yticks=np.arange(len(comp_names)),yticklabels=comp_labels)
        ax.grid(axis="x",alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle("B=8 target: key cost-accounting controls and ablations\nAll other intervals are descriptive, pointwise 95% intervals",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.86))
    save_figure(fig,out/"budget8_matched_controls")
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(13.3,4.6))
    for ax,condition,title in zip(axes,conditions,titles):
        all_coordinates = []
        for family in ("joint_raw_gain",PRIMARY):
            rows = sorted([r for r in bins if r["condition"]==condition and r["family"]==family],key=lambda r:r["bin"])
            xx,yy = np.array([r["predicted_mean"] for r in rows]),np.array([r["realized_mean"] for r in rows])
            ax.plot(xx,yy,"o-",color=COLORS[family],markersize=4,linewidth=1.4,label=LABELS[family])
            all_coordinates.extend(xx.tolist()+yy.tolist())
        lower,upper = min(all_coordinates),max(all_coordinates)
        pad = max((upper-lower)*.07,1e-4)
        ax.plot([lower-pad,upper+pad],[lower-pad,upper+pad],"--",color=".55",linewidth=1,label="Identity")
        ax.axhline(0,color=".75",linewidth=.7)
        ax.set(title=title,xlabel="Mean predicted winner gain (nats)",ylabel="Mean realized next-step gain (nats)")
        ax.grid(alpha=.15)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,frameon=False)
    fig.suptitle("Confirmation winner-gain calibration along the frozen joint path\nDescriptive score-quantile bins; no confirmation labels were used for fitting or bin boundaries",fontsize=12)
    fig.subplots_adjust(left=.075,right=.985,top=.77,bottom=.23,wspace=.32)
    save_figure(fig,out/"confirmation_winner_calibration")
    plt.close(fig)


def write_report(out, result, usage):
    primary = result["primary"]
    def outcome(row,metric="nll"):
        factor = 100 if metric=="bac" else 1
        unit = " pp" if metric=="bac" else ""
        return f"{row[metric+'_difference']*factor:+.6f}{unit} [{row[metric+'_low']*factor:+.6f}, {row[metric+'_high']*factor:+.6f}]"
    if primary["nll_high"] < 0:
        verdict = "预设主比较支持：在相同平均读取成本下，状态校准停止的 NLL 低于固定 raw-joint 策略族的成本插值对照。"
    elif primary["nll_low"] > 0:
        verdict = "预设主比较显示：在相同平均读取成本下，状态校准停止的 NLL 高于固定 raw-joint 策略族的成本插值对照。"
    else:
        verdict = "预设主比较的 95% 区间跨越 0；本轮不能据该主终点确认状态校准停止优于固定 raw-joint 策略族。"
    lines = ["# EXP-014：获胜候选收益校准与同成本停止", "",
        f"{verdict} 唯一主终点 clean、B8 的 NLL 差值为 {outcome(primary)} nats，方向均为校准−对照。", "",
        f"本轮纳入 {result['input_audit']['included_runs']} 条全新 TEP Run121–140，排除 {result['input_audit']['excluded_runs']} 条；与旧 3360 个来源 seed 无重合。三种输入条件共享这些来源运行及 2000 次按故障类分层的运行配对 bootstrap，不能计作三倍独立样本。", "",
        "## 固定内容与评价口径", "",
        "原 q/joint 选证路径、类内收益表和诊断更新均未重训。本轮仅使用旧 278 条 validation 运行拟合三个 winner 偏差校准器：joint 状态模型、q 状态模型、joint M-only affine。各运行 15 个前缀同折；fold 内拟合特征尺度及实际增量 RMS，四个固定 ridge λ 按 class/run 平衡 OOF MSE 选择。EXP-013 和本轮确认标签均未用于拟合或阈值选择。", "",
        "七个策略族各有 B=1/4/8/12/14/16 六个开发锁定策略；部署在每个运行开始时随机选择一次阈值，报告使用逐运行 NLL、正确性和成本的精确期望，不混合诊断概率。新运行实际成本可能偏离开发目标。", "",
        "同成本核算只使用确认样本的平均读取成本，对预锁策略族按成本排序并在相邻成员间插值；确认 NLL/BAC 不用于选择成员。每次 bootstrap 重新进行相同的 cost-only 插值，成本差逐 draw 为零。这是评价批次上的成本核算，不能称为事先锁定到相同确认成本的部署策略。development-NLL hull 的顶点由旧开发标签预先锁定；相邻整数预算混合另作辅助对照。", "",
        "## 唯一主比较与关键对照", "",
        "| 条件 | B | 成本核算对照 | 实际目标成本 | ΔNLL [95% CI] | ΔBAC [95% CI] |", "|---|---:|---|---:|---|---|" ]
    show = ("joint_raw_gain","joint_confidence","joint_gate_dev_hull","joint_affine","q_calibrated","q_raw_gain")
    for condition in ("clean","noise_005","noise_010"):
        for comparator in show:
            row = next(r for r in result["comparisons"] if r["condition"]==condition and r["budget"]==8 and r["comparator"]==comparator)
            lines.append(f"| {condition} | 8 | {comparator} | {row['target_cost']:.6f} | {outcome(row)} | {outcome(row,'bac')} |")
    lines += ["", "只有 clean B8 对 raw_joint 固定六策略族的 NLL 是预设唯一主终点。其余区间均为逐项辅助区间，不具有同时覆盖含义；不能从多个预算或噪声条件中挑选有利结果替代主终点。BAC 是次指标，回归 RMSE 与节省读取数均不替代同成本 NLL。", "",
        "## 部署策略的实际成本与诊断", "", "下表仅展示 clean 的 B8；完整七族六预算及固定读取、τ=0 均保存在 deployment.csv。", "",
        "| 开发锁定策略 | 实际期望读取 | NLL | BAC |", "|---|---:|---:|---:|" ]
    for family in FAMILIES:
        row = next(r for r in result["deployment"] if r["condition"]=="clean" and r["family"]==family and r["budget"]==8)
        lines.append(f"| {family} | {row['cost']:.6f} | {row['nll']:.6f} | {row['bac']*100:.3f}% |")
    lines += ["", "部署策略的成本不同，不能直接把这张表的损失差称为同成本改善；严格匹配的主结论使用上一表。完整读取分布为阈值随机化的期望直方图。", "",
        "## 开发校准与独立确认校准诊断", "",
        "| 校准器 | 所选 λ | 原始开发 RMSE | 所选 λ 的 OOF RMSE | 全开发拟合 RMSE |", "|---|---:|---:|---:|---:|" ]
    for family,row in result["training"].items():
        lines.append(f"| {family} | {row['lambda']:g} | {row['raw_rmse']:.6f} | {row['oof_rmse']:.6f} | {row['full_fit_rmse']:.6f} |")
    lines += ["", "所选 λ 本身使用这些 OOF 误差确定，因此本表为开发诊断，不是第二个独立确认集。阈值使用 OOF 分数校准后保持不变；refit_cost_drift.csv 完整记录全量 refit 后的成本漂移。", "",
        "| 新运行条件 | 赢家评分 | RMSE | 有符号 bias |", "|---|---|---:|---:|" ]
    for row in result["winner_gain_diagnostics"]:
        lines.append(f"| {row['condition']} | {row['family']} | {row['rmse']:.6f} | {row['bias']:+.6f} |")
    lines += ["", "赢家误差沿各自冻结完整路径的 t=1…15 计算，class/run/state 等权；不同路径不能把单步误差差异解释成同一候选上的纯校准效应。图中分箱仅由预测分数确定；它们描述已选候选的实际一步 log-score 增量，不表示所有未读候选的收益已被验证。", "",
        "## 读取与已实现增量的辅助核算", "",
        "| clean B8 策略 | 期望总读取 | 精确零增量读取 | 绝对Δ≤0.002 读取 | 已读步骤 Δ 总量 |", "|---|---:|---:|---:|---:|" ]
    for family in (PRIMARY,"joint_raw_gain","joint_confidence"):
        row = next(r for r in usage if r["condition"]=="clean" and r["family"]==family and r["budget"]==8)
        lines.append(f"| {family} | {row['read_total']:.3f} | {row['exact_zero_read_total']:.3f} | {row['near_zero_read_total']:.3f} | {row['realized_logscore_gain_sum']:+.6f} |")
    lines += ["", "该表按策略自身路径及两阈值随机化的精确期望核算，包含强制第一步；零/近零仅为离线实际标签增量描述，不进入策略。不同实际成本不能用零增量读取数单独宣称更高诊断效率。完整方法、预算、噪声核算见 consumed_step_accounting.csv。", "",
        "## 预设辅助条件及复核", "",
        "σ=0.05/0.10 在冻结训练尺度下向通道窗口均值叠加同一 Gaussian 方向，不改变标签、不重拟合模型或阈值。这是受控输入扰动稳健性，不是实际跨设备/跨工况外推。全部 B4/8/12/14/16 的 raw-family 同成本区间及 B8 关键对照均绘出，端点与其他预算完整保留在 CSV/JSON。", "",
        "独立 NumPy 报告未导入实验 driver 或校准 core。已从原数组重解 60 个折模型及三个最终 ridge，复算 OOF 选择、阈值策略、开发 hull、Gaussian 诊断更新、已观察通道近邻、全部逐运行结果及每项 2000 bootstrap draws。原始文件和外部来源 hash 在报告前后逐项一致。", "",
        "论文表述应以唯一主终点为核心，并分别陈述状态校准、仿射消融、confidence/hull 强对照和输入扰动。任何局部辅助改善都不能扩写成所有预算、所有噪声或全部停止场景有效。", "" ]
    (out/"report_zh.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    source, project = args.source_dir.resolve(),args.project_root.resolve()
    out = args.output_dir.resolve() if args.output_dir else None
    if not source.is_dir() or (not args.check_only and out is None):
        raise ValueError("Source directory and fresh output directory are required")
    if out is not None and (out == source or source in out.parents or out in source.parents or out.exists()):
        raise ValueError("Report must use a fresh directory disjoint from frozen experiment")
    external = {}
    before = manifest(source)
    inventory = read(source/"artifact_sha256.json")
    for name,digest in inventory.items():
        assert sha(source/name) == digest
    for name in ("source_manifest_after.json","development_source_manifest_after.json","source_manifest_before_evaluation.json"):
        audit_file_records(read(source/name),project,external)
    lock = read(source/"stopping_lock_before_evaluation.json")
    assert lock["all_calibration_and_policies_finished"] and not lock["evaluation_arrays_loaded"]
    assert lock["development_runs"] == 278 and tuple(lock["budgets"]) == BUDGETS
    for relative,digest in lock["artifact_sha256"].items():
        assert sha(source/relative) == digest
    for absolute,digest in lock["source_sha256"].items():
        path = resolve_path(absolute,project)
        assert sha(path) == digest
        external[str(path.resolve())] = {"sha256":digest,"bytes":path.stat().st_size}
    assert read(source/"evaluate_completion.json")["status"] == "completed"
    configuration = read(source/"configuration_frozen_before_run.json")
    assert configuration["conditions"] == {"clean":0.,"noise_005":.05,"noise_010":.1}
    assert configuration["seed"] == SEED and configuration["bootstrap_resamples"] == 2000
    bank_path = project/"outputs/reliability_v1/reference_bank.npz"
    bank = load(bank_path)
    assert sha(bank_path) == read(source/"frozen_diagnostic/provenance.json")["reference_bank_sha256"]
    dev = source/"development"
    locked = read(dev/"policies.json")
    assert tuple(locked["budgets"]) == BUDGETS and tuple(locked["family_order"]) == FAMILIES
    train_data = load(dev/"validation_arrays.npz")
    train_x = (train_data["X"]-bank["scaler_mean"])/bank["scaler_scale"]
    dev_rolls,dev_winners,models,fit_arrays,training = {},{},{},{},{}
    for path in ("q","joint_gate"):
        dev_rolls[path],dev_winners[path] = load(dev/(path+".npz")),load(dev/(path+"_winner.npz"))
        for key,other in (("ys","y"),("source_seeds","seed")):
            np.testing.assert_array_equal(dev_rolls[path][key],train_data[other])
        diag = audit_rollout(dev_rolls[path],dev_winners[path],path,False)
        audit_observations(train_x,dev_rolls[path],dev_winners[path],bank)
        nll = diag["nll"][:,1:17].mean(axis=0)
        close(locked["hulls"][path]["nll"],nll,"frozen development NLL hull values")
        assert locked["hulls"][path]["vertices"] == lower_hull(nll)
    for family in ("joint_calibrated","q_calibrated","joint_affine"):
        models[family] = read(dev/family/"model.json")
        a = fit_arrays[family] = load(dev/family/"arrays.npz")
        path = "q" if family.startswith("q_") else "joint_gate"
        for left,right in (("features","features"),("raw_max","raw_max"),("realized_winner_gain","delta")):
            close(a[left],dev_winners[path][right],"training uses only original frozen validation states")
        np.testing.assert_array_equal(a["labels"],dev_winners[path]["ys"])
        np.testing.assert_array_equal(a["source_ids"],dev_winners[path]["source_seeds"])
        training[family] = audit_training(models[family],read(dev/family/"diagnostics.json"),a)
    policy_scores,full_scores = load(dev/"policy_calibration_scores.npz"),load(dev/"full_fit_scores.npz")
    frontiers = load(dev/"threshold_frontiers.npz")
    for family in FAMILIES:
        path = "q" if family.startswith("q_") else "joint_gate"
        w = dev_winners[path]
        expected = predicted(w["raw_max"],w["features"],models[family]) if family in models else w["confidence" if family.endswith("confidence") else "raw_max"]
        close(full_scores[family],expected,"development full-refit scores")
        calibration = fit_arrays[family]["oof_scores"] if family in models else expected
        close(policy_scores[family],calibration,"OOF-only cost calibration scores")
        thresholds,counts = np.unique(np.minimum.accumulate(calibration,axis=1),return_counts=True)
        close(frontiers[family+"__thresholds"],np.r_[-np.inf,thresholds],"complete cost-only development thresholds")
        close(frontiers[family+"__expected_reads"],np.r_[16.,16.-np.cumsum(counts)/278],"development threshold costs")
        for b in BUDGETS:
            verify_policy_fit(calibration,locked["families"][family][str(b)])
    dev_values,_ = reconstruct_policies(dev_rolls,full_scores,locked,read(dev/"full_fit_policy_metadata.json"),load(dev/"full_fit_policy_outcomes.npz"))
    drift = read(dev/"refit_cost_drift.json")
    assert len(drift) == 42
    for row in drift:
        close(row["oof_development_cost"],row["budget"],"locked OOF budget")
        close(row["full_refit_development_cost"],dev_values[f"{row['family']}_B{row['budget']}"]["cost"].mean(),"refit cost drift")
    data,x,epsilon,input_audit = verify_new_data(source,project,bank)
    boot = load(source/"evaluation/bootstrap_indices.npz")
    indices,edges,y = boot["indices"],boot["edges"],data["y"]
    check_indices(indices,edges,y)
    for key,other in (("ys","y"),("source_seeds","seed")):
        np.testing.assert_array_equal(boot[key],data[other])
    rng = np.random.default_rng(SEED)
    expected_indices = np.concatenate([rng.choice(np.flatnonzero(y==c),size=(2000,np.sum(y==c)),replace=True) for c in np.unique(y)],axis=1)
    np.testing.assert_array_equal(indices,expected_indices)
    deployments,comparisons,histograms,calibration,bins,usage = [],[],[],[],[],[]
    combined = read(source/"evaluation/summary.json")
    for condition,sigma in (("clean",0.),("noise_005",.05),("noise_010",.10)):
        folder = source/"evaluation"/condition
        rolls,winners = {},{}
        for path in ("q","joint_gate"):
            rolls[path],winners[path] = load(folder/(path+".npz")),load(folder/(path+"_winner.npz"))
            np.testing.assert_array_equal(rolls[path]["ys"],y)
            np.testing.assert_array_equal(rolls[path]["source_seeds"],data["seed"])
            audit_rollout(rolls[path],winners[path],path,True)
            audit_observations(x+sigma*epsilon,rolls[path],winners[path],bank)
        scores = load(folder/"scores.npz")
        for family in FAMILIES:
            path = "q" if family.startswith("q_") else "joint_gate"
            w = winners[path]
            expected = predicted(w["raw_max"],w["features"],models[family]) if family in models else w["confidence" if family.endswith("confidence") else "raw_max"]
            close(scores[family],expected,"frozen final calibrated confirmation scores")
        result = independent_statistics(folder,rolls,winners,scores,locked,indices,edges,condition)
        for sink,rows in zip((deployments,comparisons,histograms,calibration,bins),result):
            sink.extend(rows)
        usage.extend(read_usage(rolls,folder,condition))
        assert combined["conditions"][condition] == read(folder/"summary.json")
    primary = next(r for r in comparisons if r["condition"] == "clean" and r["budget"] == 8 and r["comparator"] == "joint_raw_gain")
    close(primary["nll_difference"],combined["primary"]["differences"]["nll"]["mean"],"unique primary outcome")
    close([primary["nll_low"],primary["nll_high"]],combined["primary"]["differences"]["nll"]["ci95"],"unique primary interval")
    after = manifest(source)
    assert before == after
    for name,record in external.items():
        assert sha(name) == record["sha256"]
    checks = {"training_models":3,"fold_models":60,"development_runs":278,"policy_families":7,"locked_budget_policies":42,
        "confirmation_conditions":3,"independent_confirmation_runs":len(y),"deployment_rows":len(deployments),
        "same_cost_comparisons":len(comparisons),"bootstrap_draws_per_statistic":2000,"all_cost_identities_passed":True,
        "all_metrics_and_intervals_independently_reproduced":True,"all_neighbor_features_observed_only_reconstructed":True,
        "source_files_unchanged":True}
    result = {"checks":checks,"input_audit":input_audit,"primary":primary,"training":training,"refit_cost_drift":drift,
        "deployment":deployments,"comparisons":comparisons,"winner_gain_diagnostics":calibration}
    if args.check_only:
        print(json.dumps({"checks_passed":True,**checks},ensure_ascii=False))
        return
    out.mkdir(parents=True)
    dump(out/"recomputed.json",result)
    for name,rows in (("deployment",deployments),("matched_comparisons",comparisons),("read_count_histograms",histograms),
                      ("winner_gain_diagnostics",calibration),("winner_calibration_bins",bins),("consumed_step_accounting",usage),
                      ("refit_cost_drift",drift)):
        csv_write(out/(name+".csv"),rows)
    figures(out,deployments,comparisons,bins)
    write_report(out,result,usage)
    frozen_manifest = {"experiment":before,"external":external}
    dump(out/"source_manifest_before.json",frozen_manifest)
    assert manifest(source) == before
    for name,record in external.items():
        assert sha(name) == record["sha256"]
    dump(out/"source_manifest_after.json",frozen_manifest)
    dump(out/"completion.json",{"checks_passed":True,"completed_utc":datetime.now(timezone.utc).isoformat(),"source_dir":str(source),
        "script_sha256":sha(Path(__file__)),"helper_sha256":sha(Path(__file__).with_name("summarize_decision_exp012.py")),"checks":checks})
    print(json.dumps({"checks_passed":True,"output_dir":str(out),**checks},ensure_ascii=False))


if __name__ == "__main__":
    main()

