#!/usr/bin/env python3
"""Independent, read-only EXP-012 development report from frozen raw outputs.

This report does not fit models, select a method, draw new bootstrap samples,
or access an EXP-013 confirmation set. Training fit diagnostics are explicitly
separate from the reused SCM states and TEP validation evaluation.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

METHODS = ("q", "neighbor", "legacy_gate", "nll_gate", "rank_gate", "level_gate", "joint_gate", "joint_global")
SCM_METHODS = METHODS + ("true_weight_probe",)
PRIMARY = "joint_gate"
TOLERANCE = .002
LABELS = {"q": "Original q", "neighbor": "Neighbor", "legacy_gate": "Legacy NLL gate",
          "nll_gate": "Matched NLL gate", "rank_gate": "Centered-loss gate",
          "level_gate": "Level-loss gate", "joint_gate": "Joint-loss gate",
          "joint_global": "Joint global", "true_weight_probe": "True-weight probe"}
COLORS = dict(zip(METHODS, ["#0072B2", "#009E73", "#999999", "#E69F00", "#CC79A7", "#8C564B", "#D55E00", "#56B4E9"]))
METRIC_MAP = {key: (key, False) for key in ("selection_regret", "selected_true_gain", "candidate_bias",
    "selected_gain_error", "max_gain_error", "stop_aware_regret", "false_stop", "false_continue", "negative_continue",
    "false_stop_robust", "false_continue_robust", "negative_continue_robust", "near_zero_best", "continue_rate", "weight_tv",
    "weight_kl", "selected_negative", "selected_negative_robust")}
METRIC_MAP.update(candidate_rmse=("candidate_mse", True), centered_rmse=("centered_mse", True), level_rmse=("level_squared", True))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(folder):
    return {p.relative_to(folder).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(folder.rglob("*")) if p.is_file()}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def csv_write(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(safe(row) for row in rows)


def close(actual, expected, note, atol=2e-10):
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=atol, err_msg=note)


def tree(actual, expected, note=""):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Scientific summary keys differ: " + note)
        for key in actual:
            tree(actual[key], expected[key], note + "/" + key)
    elif actual is None or expected is None:
        if actual is not expected:
            raise ValueError("Undefined subgroup mismatch: " + note)
    else:
        close(actual, expected, note)


def logsumexp(values, axis, keepdims=False):
    maximum = values.max(axis=axis, keepdims=True)
    result = maximum + np.log(np.exp(values - maximum).sum(axis=axis, keepdims=True))
    return result if keepdims else np.squeeze(result, axis=axis)


def logsoftmax(values):
    return values - logsumexp(values, axis=-1, keepdims=True)


def class_mean(value, labels):
    means = []
    for cls in np.unique(labels):
        selected = value[labels == cls]
        selected = selected[np.isfinite(selected)]
        if not len(selected):
            raise ValueError("Class has no eligible values")
        means.append(selected.mean())
    return float(np.mean(means))


def ci(point, distribution):
    if not np.isfinite(point) or not np.isfinite(distribution).all():
        raise ValueError("Nonfinite scientific estimate")
    return {"mean": float(point), "ci95": np.percentile(distribution, [2.5, 97.5])}


def check_indices(indices, edges, labels):
    if indices.shape != (2000, len(labels)) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Expected 2000 frozen class-stratified resamples")
    if np.any((indices < 0) | (indices >= len(labels))):
        raise ValueError("Resampled source row out of range")
    classes = np.unique(labels)
    expected = np.r_[0, np.cumsum([np.sum(labels == c) for c in classes])]
    np.testing.assert_array_equal(edges, expected)
    for c, a, b in zip(classes, edges[:-1], edges[1:]):
        np.testing.assert_array_equal(labels[indices[:, a:b]], c)


def scm_raw(arrays):
    mask, oracle, h = arrays["mask"], arrays["oracle_gain"], arrays["H"]
    truth, logq = arrays["true_conditional_class_posterior"], arrays["logq"]
    if mask.dtype != bool or h.shape != (len(mask), logq.shape[1], mask.shape[1]):
        raise ValueError("Invalid SCM H/mask dimensions")
    if not np.isfinite(h).all() or np.any(h[np.broadcast_to(mask[:, None], h.shape)] != 0):
        raise ValueError("Invalid H observed entries")
    if not np.isnan(oracle[mask]).all() or not np.isfinite(oracle[~mask]).all():
        raise ValueError("Invalid conditional oracle masking")
    close(np.exp(logq).sum(axis=1), 1, "SCM original q normalization")
    close(truth.sum(axis=1), 1, "SCM true posterior normalization")
    valid, counts = ~mask, (~mask).sum(axis=1)
    if (counts == 0).any():
        raise ValueError("SCM states require unread candidates")
    allowed, best = mask.sum(axis=1) >= 1, np.nanmax(oracle, axis=1)
    result, descriptives, records = {}, {}, []
    for method in SCM_METHODS:
        scores, r = arrays["score_" + method], arrays["weight_" + method]
        if scores.shape != mask.shape or not np.isneginf(scores[mask]).all() or not np.isfinite(scores[valid]).all():
            raise ValueError("Invalid SCM candidate scores for " + method)
        close(r.sum(axis=1), 1, "SCM outer weight normalization")
        if (r < 0).any() or not np.isfinite(r).all():
            raise ValueError("Invalid SCM class probability")
        close(np.einsum("bcd,bc->bd", h, r)[valid], scores[valid], "SCM shared H projection")
        if method == "q":
            close(r, np.exp(logq), "SCM q unchanged")
            if "score_ccg" in arrays:
                close(scores, arrays["score_ccg"], "SCM original CCG reproduced")
        if method == "true_weight_probe":
            close(r, truth, "SCM true-weight probe")
        action = scores.argmax(axis=1)
        gain, maximum = oracle[np.arange(len(mask)), action], scores.max(axis=1)
        error = np.where(valid, scores, 0) - np.where(valid, oracle, 0)
        bias = error.sum(axis=1) / counts
        centered = np.where(valid, error - bias[:, None], 0)
        continuing = maximum > 0
        def eligible(x):
            return np.where(allowed, np.asarray(x, dtype=float), np.nan)
        values = {"chosen_channel": action, "selection_regret": best - gain,
            "selected_true_gain": gain, "candidate_bias": bias,
            "candidate_mse": np.square(error).sum(axis=1) / counts,
            "centered_mse": np.square(centered).sum(axis=1) / counts, "level_squared": bias ** 2,
            "selected_gain_error": maximum - gain, "max_gain_error": maximum - best,
            "stop_aware_regret": eligible(np.maximum(0, best) - np.where(continuing, gain, 0)),
            "false_stop": eligible((~continuing) & (best > 0)),
            "false_continue": eligible(continuing & (best <= 0)),
            "negative_continue": eligible(continuing & (gain < 0)),
            "false_stop_robust": eligible((~continuing) & (best > TOLERANCE)),
            "false_continue_robust": eligible(continuing & (best < -TOLERANCE)),
            "negative_continue_robust": eligible(continuing & (gain < -TOLERANCE)),
            "near_zero_best": eligible(np.abs(best) <= TOLERANCE), "continue_rate": eligible(continuing),
            "selected_negative": (gain < 0).astype(float), "selected_negative_robust": (gain < -TOLERANCE).astype(float),
            "weight_tv": np.abs(r - truth).sum(axis=1) / 2,
            "weight_kl": np.maximum(0, np.sum(truth * (np.log(np.maximum(truth, 1e-300)) - np.log(np.maximum(r, 1e-300))), axis=1))}
        close(values["candidate_mse"], values["centered_mse"] + values["level_squared"], "SCM MSE decomposition")
        for key, value in values.items():
            close(value, arrays[f"metric_{method}__{key}"], f"SCM saved {method}/{key}")
        result[method] = values
        alpha = arrays.get("alpha_" + method, np.full(len(mask), np.nan))
        kl = np.maximum(0, np.sum(truth * (np.log(np.maximum(truth, 1e-300)) - np.log(np.maximum(r, 1e-300))), axis=1))
        descriptives[method] = {"selected_negative_beyond_tolerance_rate": float((gain < -TOLERANCE).mean()),
            "selected_raw_negative_rate": float((gain < 0).mean()), "weight_kl_true_to_r": float(kl.mean()),
            "alpha_mean": float(alpha.mean()) if np.isfinite(alpha).all() else None,
            "alpha_p10_p50_p90": np.quantile(alpha, [.1, .5, .9]) if np.isfinite(alpha).all() else None}
        for i in range(len(mask)):
            records.append({"method": method, "state": i, "source_run": int(arrays["source_rows"][i]),
                "class": int(arrays["source_y"][i]), "budget": int(mask[i].sum()), "stop_allowed": bool(allowed[i]),
                "alpha": alpha[i], "weight_kl": kl[i], **{key: value[i] for key, value in values.items()}})
    if "stop_allowed" in arrays:
        np.testing.assert_array_equal(allowed, arrays["stop_allowed"])
    return result, descriptives, records


def scm_intervals(values, arrays, draws, summary, paired):
    indices, edges, labels = draws["sampled_source_rows"], draws["class_block_edges"], draws["source_y"]
    check_indices(indices, edges, labels)
    rows, state_y = arrays["source_rows"], arrays["source_y"]
    np.testing.assert_array_equal(state_y, labels[rows])
    clusters = [np.flatnonzero(rows == i) for i in range(len(labels))]
    if any(len(row) != 2 for row in clusters):
        raise ValueError("SCM cluster must retain the two states of each run")
    cluster_rows = np.stack(clusters)
    recomputed, distributions = {}, {}
    for method, raw in values.items():
        recomputed[method] = {}
        for metric, (key, square_root) in METRIC_MAP.items():
            point = class_mean(raw[key], state_y)
            class_draws = []
            for a, b in zip(edges[:-1], edges[1:]):
                sampled = raw[key][cluster_rows[indices[:, a:b]]]
                valid = np.isfinite(sampled)
                denominator = valid.sum(axis=(1, 2))
                if (denominator == 0).any():
                    raise ValueError("Resample lacks an eligible SCM state")
                class_draws.append(np.where(valid, sampled, 0).sum(axis=(1, 2)) / denominator)
            distribution = np.stack(class_draws).mean(axis=0)
            if square_root:
                point, distribution = np.sqrt(max(0, point)), np.sqrt(np.maximum(0, distribution))
            close(distribution, draws[f"{method}__{metric}"], "SCM original bootstrap distribution")
            recomputed[method][metric] = {**ci(point, distribution), "valid_states": int(np.isfinite(raw[key]).sum())}
            distributions[(method, metric)] = distribution
        alpha = arrays["alpha_" + method]
        finite_alpha = alpha[np.isfinite(alpha)]
        recomputed[method]["alpha"] = {"mean": float(finite_alpha.mean()), "p10_p50_p90": np.quantile(finite_alpha, [.1, .5, .9])} if len(finite_alpha) else None
    tree(recomputed, summary, "SCM absolute summaries")
    differences = {}
    for method in SCM_METHODS:
        if method == PRIMARY:
            continue
        differences[method] = {}
        for metric in METRIC_MAP:
            distribution = distributions[(PRIMARY, metric)] - distributions[(method, metric)]
            point = recomputed[PRIMARY][metric]["mean"] - recomputed[method][metric]["mean"]
            close(distribution, draws[f"joint_minus_{method}__{metric}"], "SCM original paired draws")
            differences[method][metric] = ci(point, distribution)
    tree(differences, paired["comparisons"], "SCM paired summaries")
    return recomputed, differences


def tep_validate(roll, method):
    labels, lp, paths = roll["ys"], roll["logp_states_0_to_16"], roll["paths"]
    n = len(labels)
    if n != 278 or lp.shape != (n, 17, 28) or paths.shape != (n, 41):
        raise ValueError("Only the original 278-run TEP validation is allowed")
    np.testing.assert_array_equal(np.unique(labels), np.arange(28))
    np.testing.assert_array_equal(np.sort(paths, axis=1), np.broadcast_to(np.arange(41), (n, 41)))
    close(np.exp(lp).sum(axis=2), 1, "TEP posterior normalization")
    close(np.exp(roll["logp_full41"]).sum(axis=1), 1, "TEP full posterior normalization")
    true_logp = lp[np.arange(n)[:, None], np.arange(17), labels[:, None]]
    close(np.diff(true_logp, axis=1), roll["realized_selected_gains"], "TEP realized gains")
    scores = roll["score_candidates"]
    if scores.shape != (n, 16, 41):
        raise ValueError("Missing complete candidate scores")
    mask = np.zeros((n, 41), bool)
    for budget in range(16):
        s = scores[:, budget]
        if not np.isneginf(s[mask]).all() or not np.isfinite(s[~mask]).all():
            raise ValueError("TEP candidate masking incorrect")
        chosen = paths[:, budget]
        np.testing.assert_array_equal(s.argmax(axis=1), chosen)
        close(s.max(axis=1), roll["maxgain"][:, budget], "TEP selected maximum")
        mask[np.arange(n), chosen] = True
    close(roll["maxgain"], roll["predicted_selected_gains"], "TEP saved selected gains")
    mass = roll["auxiliary_class_weights_0_to_15"]
    if mass.shape != (n, 16, 28) or not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError("TEP auxiliary weights invalid")
    close(mass.sum(axis=2), 1, "TEP auxiliary weights normalization")
    if method == "q":
        close(mass, np.exp(lp[:, :16]), "TEP original q weights")
    alpha = roll["mixture_alpha_0_to_15"]
    if method in ("q", "neighbor"):
        if not np.isnan(alpha).all():
            raise ValueError("Non-mixture methods must have undefined alpha")
    elif not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("Invalid gate alpha")
    if len(np.unique(roll["source_seeds"])) != n:
        raise ValueError("Repeated validation source runs")
    correct = (lp.argmax(axis=2) == labels[:, None]).astype(float)
    return correct, -true_logp


def tep_point_and_draw(value, labels, indices, edges, balanced):
    point = class_mean(value, labels) if balanced else float(value.mean())
    if balanced:
        distribution = np.stack([value[indices[:, a:b]].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])]).mean(axis=0)
    else:
        distribution = value[indices].mean(axis=1)
    return point, distribution


def tep_metrics(rolls, draws, summary, paired):
    indices, edges = draws["sampled_source_rows"], draws["class_block_edges"]
    labels = rolls[PRIMARY]["ys"]
    check_indices(indices, edges, labels)
    metrics, curves, distributions, validated = {}, [], {}, {}
    for method in METHODS:
        roll = rolls[method]
        for key in ("ys", "original_rows", "source_seeds"):
            np.testing.assert_array_equal(roll[key], rolls[PRIMARY][key])
        close(roll["logp_full41"], rolls[PRIMARY]["logp_full41"], "Shared full-feature endpoint", atol=1e-8)
        correct, nll = tep_validate(roll, method)
        validated[method] = correct, nll
        raw = {"auc_0_8": np.trapezoid(correct[:, [0, 1, 2, 4, 8]], [0, 1, 2, 4, 8], axis=1) / 8,
               "bac8": correct[:, 8], "bac16": correct[:, 16], "nll8": nll[:, 8], "nll16": nll[:, 16]}
        metrics[method] = {}
        for metric, values in raw.items():
            point, distribution = tep_point_and_draw(values, labels, indices, edges, not metric.startswith("nll"))
            close(distribution, draws[f"{method}__{metric}"], "TEP saved absolute draws")
            metrics[method][metric] = ci(point, distribution)
            distributions[(method, metric)] = distribution
        for budget in list(range(17)) + [41]:
            lp = roll["logp_full41"] if budget == 41 else roll["logp_states_0_to_16"][:, budget]
            hit = (lp.argmax(axis=1) == labels).astype(float)
            curves.append({"split": "validation", "method": method, "budget": budget, "n": len(labels),
                           "bac": class_mean(hit, labels), "accuracy": float(hit.mean()),
                           "nll": float(-lp[np.arange(len(labels)), labels].mean())})
    tree(metrics, summary, "TEP endpoint metrics")
    differences = {}
    for method in METHODS:
        if method == PRIMARY:
            continue
        differences[method] = {}
        for metric in metrics[PRIMARY]:
            distribution = distributions[(PRIMARY, metric)] - distributions[(method, metric)]
            close(distribution, draws[f"joint_minus_{method}__{metric}"], "TEP saved paired draws")
            differences[method][metric] = ci(metrics[PRIMARY][metric]["mean"] - metrics[method][metric]["mean"], distribution)
    tree(differences, paired["comparisons"], "TEP paired summary")
    return metrics, curves, differences, validated


def tep_stopping(rolls, validated, draws, saved, original):
    indices, edges = draws["sampled_source_rows"], draws["class_block_edges"]
    labels = rolls[PRIMARY]["ys"]
    check_indices(indices, edges, labels)
    old_policies = {r["policy"]: r for r in original["policies"]}
    expected = {m + suffix for m in METHODS for suffix in ("_tau0", "_own_exact_cost_mix")}
    if set(old_policies) != expected:
        raise ValueError("Missing own-order stopping/cost-accounting policies")
    policies, stats, distributions, perrun = [], {}, {}, []
    for method in METHODS:
        correct, nll = validated[method]
        gain = rolls[method]["maxgain"]
        event = gain[:, 1:16] <= 0
        cost = np.where(event.any(axis=1), event.argmax(axis=1) + 1, 16).astype(int)
        ix = np.arange(len(labels))
        stop = {"bac": correct[ix, cost], "nll": nll[ix, cost], "cost": cost.astype(float)}
        stop_point, stop_draw = {}, {}
        for key, value in stop.items():
            stop_point[key], stop_draw[key] = tep_point_and_draw(value, labels, indices, edges, key == "bac")
        mean_cost = stop_point["cost"]
        low, high = int(np.floor(mean_cost)), int(np.ceil(mean_cost))
        probability = mean_cost - low
        spec = {"low_budget": low, "high_budget": high, "high_probability": probability, "expected_cost": mean_cost}
        mix = {"bac": (1-probability)*correct[:, low] + probability*correct[:, high],
               "nll": (1-probability)*nll[:, low] + probability*nll[:, high], "cost": np.full(len(labels), mean_cost)}
        low_d, high_d = np.floor(stop_draw["cost"]).astype(int), np.ceil(stop_draw["cost"]).astype(int)
        p = (stop_draw["cost"] - low_d)[:, None]
        mix_draw = {}
        for key, matrix in (("bac", correct), ("nll", nll)):
            sampled = (1-p)*matrix[indices, low_d[:, None]] + p*matrix[indices, high_d[:, None]]
            mix_draw[key] = (np.stack([sampled[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])]).mean(axis=0)
                             if key == "bac" else sampled.mean(axis=1))
        mix_draw["cost"] = stop_draw["cost"].copy()
        for kind, values, distribution in (("tau0", stop, stop_draw), ("own_exact_cost_mix", mix, mix_draw)):
            name = method + "_" + kind
            point = {key: class_mean(value, labels) if key == "bac" else float(value.mean()) for key, value in values.items()}
            row = {"policy": name, "method": method, "kind": kind, "specification": None if kind == "tau0" else spec,
                   "metrics": {key: ci(point[key], distribution[key]) for key in point}}
            if kind == "tau0":
                row["cost_distribution"] = {"median": float(np.median(cost)), "p10_p90": np.percentile(cost, [10, 90]),
                                            "histogram_1_to_16": np.bincount(cost, minlength=17)[1:]}
            else:
                row["own_stop_minus_mix"] = {}
                for key in point:
                    delta, diff = stop_point[key] - point[key], stop_draw[key] - distribution[key]
                    if key == "cost":
                        close(delta, 0, "Own-order equal-cost point")
                        np.testing.assert_array_equal(diff, 0)
                        delta = 0.
                    close(diff, draws[name + "__own_stop_minus_" + key], "Own-order stopping paired draws")
                    row["own_stop_minus_mix"][key] = ci(delta, diff)
            # Non-numerical policy labels are checked separately from numeric trees.
            original_row = old_policies[name]
            for field in ("policy", "method", "kind"):
                if row[field] != original_row[field]:
                    raise ValueError("Stopping policy label mismatch")
            for field in ("specification", "metrics", "cost_distribution", "own_stop_minus_mix"):
                if field in row:
                    tree(row[field], original_row[field], "TEP stop " + name + "/" + field)
            for key in point:
                close(values[key], saved[name + "__" + key], "TEP stopping per-run expectations")
                close(distribution[key], draws[name + "__" + key], "TEP stopping absolute draws")
                stats[(name, key)], distributions[(name, key)] = point[key], distribution[key]
            policies.append(row)
            for i in range(len(labels)):
                perrun.append({"policy": name, "source_row": i, "class": int(labels[i]),
                               **{key: value[i] for key, value in values.items()}})
    differences = {}
    for method in METHODS:
        if method == PRIMARY:
            continue
        differences[method] = {}
        for key in ("bac", "nll", "cost"):
            name = method + "_tau0"
            point = stats[(PRIMARY + "_tau0", key)] - stats[(name, key)]
            distribution = distributions[(PRIMARY + "_tau0", key)] - distributions[(name, key)]
            close(distribution, draws["joint_minus_" + name + "__" + key], "TEP stopping joint comparisons")
            differences[method][key] = ci(point, distribution)
    tree(differences, original["comparisons"], "TEP stopping comparisons")
    return policies, differences, perrun


def audit_training(folder):
    """Recompute supervision/objectives without fitting any model or H bank."""
    model, diagnostic = read(folder / "model.json"), read(folder / "fit_diagnostics.json")
    states, nested = load(folder / "states.npz"), load(folder / "nested_arrays.npz")
    audit = read(folder / "audit.json")
    x, y, folds = nested["source_X_native"], nested["source_y"], nested["source_fold_ids"]
    rows, mask = states["source_row"], states["mask"]
    valid, classes = ~mask, len(np.unique(y))
    np.testing.assert_array_equal(states["candidate_mask"], valid)
    np.testing.assert_array_equal(states["fold_id"], folds[rows])
    np.testing.assert_array_equal(states["labels"], y[rows])
    np.testing.assert_array_equal(states["budget"], mask.sum(axis=1))
    if not np.isnan(states["observed_x"][~mask]).all():
        raise ValueError("Training input contains hidden values")
    for outer in np.unique(folds):
        eligible = folds != outer
        np.testing.assert_array_equal(nested["outer_fit_mask"][outer], eligible)
        np.testing.assert_array_equal(audit["outer"][outer]["query_rows"], np.flatnonzero(~eligible))
        np.testing.assert_array_equal(audit["outer"][outer]["fit_rows"], np.flatnonzero(eligible))
        selected = np.flatnonzero(states["fold_id"] == outer)
        scale, center = nested["outer_scaler_scale"][outer], nested["outer_scaler_mean"][outer]
        query = (x[rows[selected]] - center) / scale
        close(states["observed_x"][selected][mask[selected]], query[mask[selected]], "Outer-coordinate observed input")
        mu, var = nested["outer_means"][outer], nested["outer_variances"][outer]
        ell = -.5 * (np.log(2*np.pi*var)[None] + (query[:, None] - mu[None]) ** 2 / var[None])
        q = logsoftmax(np.where(mask[selected, None], ell, 0).sum(axis=2))
        close(q, states["logq"][selected], "Outer query posterior")
        target = ell[np.arange(len(selected)), y[rows[selected]]] - logsumexp(q[:, :, None] + ell, axis=1)
        close(target[valid[selected]], states["Delta"][selected][valid[selected]], "Outer held-out actual gain targets")
    for p, (f, g) in enumerate(nested["pair_folds"]):
        fit = (folds != f) & (folds != g)
        np.testing.assert_array_equal(nested["pair_fit_mask"][p], fit)
        np.testing.assert_array_equal(audit["pairs"][p]["fit_rows"], np.flatnonzero(fit))
        for key in ("pair_bootstrap_prefault_global_rows", "pair_bootstrap_fault_global_rows"):
            if key in nested:
                indices = nested[key][p]
                indices = indices[indices >= 0]
                if not np.all(fit[indices]):
                    raise ValueError("SCM nested fit includes an excluded trajectory")
    counts = np.bincount(y, minlength=classes)
    state_counts = np.bincount(rows, minlength=len(y))
    for row in range(len(y)):
        np.testing.assert_array_equal(np.sort(states["budget"][rows == row]), model["state_budgets"])
    weights = 1 / (classes * counts[y[rows]] * state_counts[rows])
    close(weights, states["training_weight"], "Balanced training weights")
    close(weights.sum(), 1, "Normalized training weights")
    q, neighbor = states["q"], states["r"]
    close(q, np.exp(states["logq"]), "Training q probabilities")
    for i, query_fold in enumerate(states["fold_id"]):
        refs = states["neighbor_indices"][i]
        refs = refs[refs >= 0]
        if (folds[refs] == query_fold).any():
            raise ValueError("Query outer fold enters its neighbor pool")
        eligible_counts = np.bincount(y[folds != query_fold], minlength=classes)
        neighbor_counts = np.bincount(y[refs], minlength=classes)
        np.testing.assert_array_equal(eligible_counts, states["eligible_class_counts"][i])
        np.testing.assert_array_equal(neighbor_counts, states["neighbor_class_counts"][i])
        if len(refs):
            corrected = neighbor_counts / eligible_counts
            corrected /= corrected.sum()
            close(neighbor[i], (len(refs)*corrected + 1/classes)/(len(refs)+1), "Training neighbor prior correction")
        else:
            if mask[i].any():
                raise ValueError("Observed training state has no neighbors")
            close(neighbor[i], 1/classes, "Empty-state uniform neighbor")
    def entropy(p):
        logs = np.zeros_like(p)
        np.log(p, out=logs, where=p > 0)
        return -(p*logs).sum(axis=1)/np.log(classes)
    features = np.column_stack([mask.mean(axis=1), entropy(q), entropy(neighbor), .5*np.abs(q-neighbor).sum(axis=1),
                                q.max(axis=1), neighbor.max(axis=1), np.log1p(states["mean_squared_distance"])])
    close(features, states["features_raw"], "Seven fixed training features")
    mean = (weights[:, None]*features).sum(axis=0)
    scale = np.sqrt((weights[:, None]*(features-mean)**2).sum(axis=0))
    scale = np.where(scale > 1e-12, scale, 1.)
    close(mean, model["feature_mean"], "Training feature mean")
    close(scale, model["feature_scale"], "Training feature scale")
    z = (features-mean)/scale
    count = valid.sum(axis=1)
    for name in ("Gq", "GNN", "Delta"):
        if not np.isfinite(states[name][valid]).all() or not np.isnan(states[name][~valid]).all():
            raise ValueError("Training candidate gains have incorrect masking")
    gq, slope, target = (np.where(valid, states[k], 0) for k in ("Gq", "GNN", "Delta"))
    slope -= gq
    s2 = max(float(weights @ ((target**2).sum(axis=1)/count)), 1e-8)
    close(s2, model["s2"], "Common training gain normalization")
    logq_y = states["logq"][np.arange(len(rows)), states["labels"]]
    logr_y = np.log(neighbor[np.arange(len(rows)), states["labels"]])
    summaries = {}
    for method in ("joint_gate", "rank_gate", "level_gate", "nll_gate", "joint_global", "q", "neighbor"):
        if method.endswith("_gate"):
            parameters = model["gates"][method]
            beta = np.asarray(parameters["slopes"])
            eta = parameters["intercept"] + z @ beta
            alpha = np.exp(-np.logaddexp(0, -eta))
        else:
            alpha = np.full(len(rows), {"joint_global": model["joint_global_alpha"], "q": 0., "neighbor": 1.}[method])
        error = np.where(valid, gq + alpha[:, None]*slope - target, 0)
        bias = error.sum(axis=1)/count
        centered = np.where(valid, error - bias[:, None], 0)
        rank, level = (centered**2).sum(axis=1)/count, bias**2
        close(rank + level, (error**2).sum(axis=1)/count, "Training MSE decomposition")
        with np.errstate(divide="ignore"):
            logmix = np.logaddexp(np.log1p(-alpha)+logq_y, np.log(alpha)+logr_y)
        summaries[method] = {"R": float(weights@rank), "Z": float(weights@level),
            "candidate_mse": float(weights@(rank+level)), "normalized_joint": float(weights@(rank+level)/s2),
            "nll": float(-weights@logmix), "weighted_alpha_mean": float(weights@alpha)}
        if method.endswith("_gate"):
            regularization = .5*model["slope_l2"]*np.square(beta).sum()
            if method == "nll_gate":
                loss = float(-weights@logmix)
                derivative = weights*(alpha - np.exp(-np.logaddexp(0, -eta)+logr_y-logmix))
            else:
                selected_error = centered if method == "rank_gate" else error
                selected_slope = np.where(valid, slope - (slope.sum(axis=1)/count)[:, None], 0) if method == "rank_gate" else slope
                gradient_alpha = 2*(selected_error*selected_slope).sum(axis=1)/count
                value = rank if method == "rank_gate" else rank+level
                if method == "level_gate":
                    gradient_alpha, value = 2*bias*slope.sum(axis=1)/count, level
                loss = float(weights@value/s2)
                derivative = weights*gradient_alpha/s2*alpha*(1-alpha)
            gradient = np.r_[derivative.sum(), z.T@derivative + model["slope_l2"]*beta]
            close(loss+regularization, model["optimization"][method]["final_objective"], "Fitted training objective")
            close(np.max(np.abs(gradient)), model["optimization"][method]["gradient_inf_norm"], "Fitted training gradient", atol=2e-8)
    tree(summaries, diagnostic["methods"], "Training fit diagnostics")
    a = float(weights @ ((slope**2).sum(axis=1)/count))
    b = float(weights @ ((slope*(gq-target)).sum(axis=1)/count))
    alpha = float(np.clip(-b/a, 0, 1)) if a > 0 else .5
    close(alpha, model["joint_global_alpha"], "Joint global closed form")
    if not diagnostic["all_optimizers_success"] or not all(item["success"] for item in model["optimization"].values()):
        raise ValueError("A frozen training optimizer failed")
    return {"runs": len(y), "states": len(rows), "classes": classes, "s2": s2, "methods": summaries,
            "whole_outer_and_reference_fold_exclusion_verified": True,
            "targets_recomputed_from_outer_models": True, "fit_losses_and_gradients_recomputed": True}


def save_figure(fig, path):
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix("." + ext), dpi=185, bbox_inches="tight", pad_inches=.15)


def figures(out, scm, curves, stopping):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    condition_names = [f"G{c['graph_seed'] % 10}\n{c['quality']}" for c in scm]
    def matrix_figure(metrics, titles, filename, headline):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.2), constrained_layout=True)
        for ax, metric, title in zip(axes, metrics, titles):
            matrix = np.array([[c["summary"][m][metric]["mean"] for c in scm] for m in SCM_METHODS])
            # Values are shown explicitly; a common log color transform keeps
            # small clean-condition errors visible. This affects color only.
            floor = 1e-7
            colored = np.log10(np.maximum(matrix, floor))
            norm = Normalize(vmin=float(colored.min()), vmax=max(float(colored.max()), float(colored.min())+1e-8))
            im = ax.imshow(colored, cmap="viridis", aspect="auto", norm=norm)
            for i in range(len(SCM_METHODS)):
                for j in range(len(scm)):
                    color = "white" if norm(colored[i,j]) < .52 else "black"
                    ax.text(j, i, f"{matrix[i,j]:.3g}", ha="center", va="center", color=color, fontsize=8)
            ax.set_xticks(np.arange(len(scm)), condition_names)
            ax.set_yticks(np.arange(len(SCM_METHODS)), [LABELS[m] for m in SCM_METHODS])
            ax.set_title(title + " (nats; lower is better)", loc="left", fontsize=10)
            for label in ax.get_yticklabels():
                if label.get_text() == LABELS[PRIMARY]:
                    label.set_fontweight("bold")
            colorbar = fig.colorbar(im, ax=ax, shrink=.78, pad=.02)
            colorbar.set_label("log10(error), color floor 1e-7", fontsize=8)
        fig.suptitle(headline + "\nEXP-012 development: reused SCM states", fontsize=12)
        save_figure(fig, out / filename)
        plt.close(fig)
    matrix_figure(("selection_regret", "stop_aware_regret"), ("(a) Selection regret", "(b) Stop-aware regret, budget >= 1"),
                  "scm_decision_regret", "Candidate choice and the stop decision")
    matrix_figure(("centered_rmse", "level_rmse"), ("(a) Centered candidate RMSE", "(b) Candidate-mean RMSE"),
                  "scm_centered_and_level_error", "Two components of candidate-gain regression error")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    fig.subplots_adjust(left=.07, right=.98, top=.73, bottom=.14, wspace=.27)
    line_styles = ("-", "--", ":", "-.", "--", ":", "-", "-.")
    markers = ("o", "v", ".", "s", "^", "D", "o", "x")
    for method, linestyle, marker in zip(METHODS, line_styles, markers):
        data = sorted([r for r in curves if r["method"] == method and r["budget"] <= 16], key=lambda r:r["budget"])
        for ax, metric in zip(axes, ("bac", "nll")):
            ax.plot([r["budget"] for r in data], [r[metric] * (100 if metric == "bac" else 1) for r in data],
                    color=COLORS[method], linestyle=linestyle, marker=marker, markevery=2, markersize=3.5,
                    linewidth=2.2 if method == PRIMARY else 1.1, label=LABELS[method])
            ax.grid(color=".91", linewidth=.6)
            ax.set_xlabel("Acquired channels")
            ax.set_xticks([0, 2, 4, 8, 12, 16])
    axes[0].set_ylabel("Balanced accuracy (%)"); axes[0].set_title("(a) Diagnostic accuracy", loc="left")
    axes[1].set_ylabel("Mean NLL (nats)"); axes[1].set_title("(b) Diagnostic log loss", loc="left")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(.52,.94), ncol=4, fontsize=8, frameon=False)
    fig.suptitle("EXP-012 development: 278 reused TEP validation runs", y=.995, fontsize=12)
    save_figure(fig, out / "tep_validation_budget_curves"); plt.close(fig)
    by_policy = {r["policy"]: r for r in stopping}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), sharey=True, constrained_layout=True)
    for i, method in enumerate(METHODS):
        stop, mixture = by_policy[method+"_tau0"], by_policy[method+"_own_exact_cost_mix"]
        for ax, item, multiplier in ((axes[0], stop["metrics"]["cost"], 1),
                                    (axes[1], mixture["own_stop_minus_mix"]["bac"], 100)):
            point, (lo, hi) = item["mean"]*multiplier, np.array(item["ci95"])*multiplier
            ax.plot([lo,hi], [i,i], color=COLORS[method], linewidth=1.3)
            ax.plot([lo,hi], [i,i], "|", color=COLORS[method], markersize=6)
            ax.scatter([point], [i], color=COLORS[method], marker="s" if method==PRIMARY else "o", s=37, zorder=3)
        axes[0].set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
    axes[0].set_ylim(len(METHODS)-.5,-.5)
    axes[0].set_xlabel("Mean acquired channels"); axes[0].set_title("(a) Frozen zero-threshold stopping", loc="left")
    axes[0].set_xlim(.8,16.5)
    axes[1].axvline(0, linestyle="--", color=".4", linewidth=.8)
    axes[1].set_xlabel("Stop minus own-order exact-cost mix\nBAC difference (percentage points)")
    axes[1].set_title("(b) Matched-cost stopping diagnostic", loc="left")
    for ax in axes:
        ax.grid(axis="x", color=".9", linewidth=.6)
    fig.suptitle("TEP validation development only: paired 95% intervals", fontsize=12)
    save_figure(fig, out / "tep_validation_stopping_diagnostic"); plt.close(fig)


def report(out, scm, tep, paired, stopping, training, behavior):
    n = len(scm)
    def count_better(metric, comparator):
        return sum(c["summary"][PRIMARY][metric]["mean"] < c["summary"][comparator][metric]["mean"] for c in scm)
    def fmt(item, scale=1):
        return f"{item['mean']*scale:+.6f} [{item['ci95'][0]*scale:+.6f}, {item['ci95'][1]*scale:+.6f}]"
    lines = ["# EXP-012：实际候选收益监督的开发实验", "",
        "本轮主规则在训练前固定为 joint_gate；不根据结果更换成最佳消融。SCM 是原六条件共享状态复用，TEP 只评价原验证集278条运行。下面所有区间均属于开发/复用分析，不是 EXP-013 新增独立确认。本报告没有训练模型、选择参数或生成新bootstrap抽样。", "",
        "## 预设方法与监督核验", "",
        "保持原诊断 q、参考库、H 内部及最终诊断更新不变，仅学习 q 与邻域类别概率的外层混合。rank_gate 使用中心化候选回归误差 R；level_gate 使用候选平均误差 Z；joint_gate 使用 R+Z，即普通候选均方误差。这里的 rank 名称不代表排序保证，也不把平方损失分解当作原创损失。nll_gate 在相同状态池训练，用于隔离监督目标；legacy_gate 保留冻结 v2。joint_global 检验是否需要状态依赖；true_weight_probe 只用于SCM，不能称为性能上界。", "",
        f"已独立核验 {len(training)} 个训练条件的整折/双折排除、outer模型监督增量、近邻计数、状态/类别权重、归一化及拟合目标/梯度。训练损失另存 training_audit.json，不将其下降作为验证证据。", "",
        "## SCM：候选选择与允许停止的决策", "",
        f"joint_gate 相对原 q 的排序 regret 在 {count_better('selection_regret','q')}/{n} 个条件点估计下降；相对同池 NLL 门控在 {count_better('selection_regret','nll_gate')}/{n} 个条件下降。允许停止的 regret 相对 q 在 {count_better('stop_aware_regret','q')}/{n} 个条件下降；点估计和配对区间完整列于下表。", "",
        "停止动作仅在已读预算≥1时允许，其收益为0；预算0强制采集，只进入排序和误差统计。停止阈值始终为0，±0.002 nats仅用于另列明确偏离零的错误，不改变策略。SCM抽样以来源运行聚类，保留两状态；允许停止指标按每类有效状态分子/分母计算后再类均衡，避免不同有效状态数的运行被错误等权。", "",
        "| 图/条件 | joint 排序regret | joint 停止regret | joint−q 排序 [95% CI] | joint−q 停止 [95% CI] |", "|---|---:|---:|---|---|"]
    for c in scm:
        s, p = c["summary"][PRIMARY], c["comparisons"]["q"]
        lines.append(f"| {c['graph_seed']} / {c['quality']} | {s['selection_regret']['mean']:.6f} | {s['stop_aware_regret']['mean']:.6f} | {fmt(p['selection_regret'])} | {fmt(p['stop_aware_regret'])} |")
    if all(c["summary"][m]["continue_rate"]["mean"] == 1 for c in scm for m in ("q", PRIMARY)):
        lines += ["", "本次六条件中，q与joint_gate在允许停止状态上的继续率均为100%。因此，这两者的停止感知regret差异来自预算≥1子集上的候选排序差异，不能解释为joint_gate已经学会实际停止。允许stop的基准仍有效，但这批结果没有展示停止动作的学习成功。"]
    lines += ["", "regret和RMSE差值为 joint−对照，负值更好。未跨零的区间支持对应条件的方向，跨零则不作为明确胜负。六条件分别报告，不视为六个新的独立数据集。", "",
        "完整九方法的排序、停止、候选偏差、总RMSE、中心化RMSE、候选均值RMSE、错误停止/继续、类别TV/KL和α均存于 scm_metrics.csv 与 recomputed_summary.json。图 scm_decision_regret 和 scm_centered_and_level_error 显示原始均值；颜色使用固定下限1e−7的log10映射，格内数字仍为原始nats值。中心化和水平RMSE不能直接相加，平方后才满足总MSE分解。", "",
        f"joint_gate的候选总RMSE相对q在{count_better('candidate_rmse','q')}/{n}个条件下降，相对同池NLL门控在{count_better('candidate_rmse','nll_gate')}/{n}个条件下降。收益回归误差、候选最大值的相对次序和停止动作是不同终点，不能以RMSE改善替代regret或停止表现。", "",
        "| 图/条件 | q候选RMSE | NLL门控候选RMSE | joint候选RMSE | joint相对q变化 (%) |", "|---|---:|---:|---:|---:|"]
    for c in scm:
        s = c["summary"]
        baseline, candidate = s["q"]["candidate_rmse"]["mean"], s[PRIMARY]["candidate_rmse"]["mean"]
        change = 100*(candidate/baseline-1) if baseline else float("nan")
        lines.append(f"| {c['graph_seed']} / {c['quality']} | {baseline:.6f} | {s['nll_gate']['candidate_rmse']['mean']:.6f} | {candidate:.6f} | {change:+.2f} |")
    lines += ["", "## TEP：仅验证集的预算表现", "",
        "| 方法 | BAC AUC₀–₈ | BAC@8 (%) | BAC@16 (%) | NLL@8 | NLL@16 |", "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        s = tep[method]
        lines.append(f"| {method} | {s['auc_0_8']['mean']:.6f} | {100*s['bac8']['mean']:.3f} | {100*s['bac16']['mean']:.3f} | {s['nll8']['mean']:.6f} | {s['nll16']['mean']:.6f} |")
    lines += ["", "| 对照 | joint−对照 AUC [95% CI] | ΔBAC@8 (百分点) | ΔNLL@8 (nats) |", "|---|---|---|---|"]
    for method, p in paired.items():
        lines.append(f"| {method} | {fmt(p['auc_0_8'])} | {fmt(p['bac8'],100)} | {fmt(p['nll8'])} |")
    if all(abs(tep[PRIMARY][key]["mean"]-tep["q"][key]["mean"]) < 1e-12 for key in ("auc_0_8","bac8","bac16")):
        lines += ["", "本轮joint_gate的AUC、BAC@8和BAC@16与原q完全相同。若相对旧NLL门控更好，应解释为恢复原q的诊断表现，不能称为超过CCG v1。终点相同也不意味着采集路径完全相同，下面另列路径一致率与混合强度。"]
    lines += ["", "| 方法 | 评价轨迹α均值 | α最大值 | 与q前16步路径完全相同比例 (%) |", "|---|---:|---:|---:|"]
    for b in behavior:
        a = "—" if b["alpha_mean"] is None else f"{b['alpha_mean']:.6g}"
        maximum = "—" if b["alpha_max"] is None else f"{b['alpha_max']:.6g}"
        lines.append(f"| {b['method']} | {a} | {maximum} | {100*b['same_first16_path_fraction_as_q']:.2f} |")
    lines += ["", "BAC/AUC正差值更好；NLL负差值更好。预算0–16完整整数曲线及41通道共同终点均已复算，41通道用于检查最终诊断一致，不用于选策略。验证集区间只描述本轮开发结果，不替代新运行确认。", "",
        "## TEP：停止及同排序等成本核算", "",
        "τ=0，至少1、最多16通道；到达16上限不视为一次收益阈值判断。每种方法只与其自身通道排序的相邻整数随机预算混合进行精确等平均成本比较。混合采用逐运行正确率/NLL的精确期望，bootstrap每次按重采样停止成本重算概率；不混合预测概率，不重新调阈值。", "",
        "| 方法 | 停止平均成本 | 停止BAC (%) | 停止NLL | stop−同成本混合 ΔBAC [95% CI] (百分点) | ΔNLL [95% CI] |", "|---|---:|---:|---:|---|---|"]
    index = {r["policy"]: r for r in stopping}
    for method in METHODS:
        s, m = index[method+"_tau0"], index[method+"_own_exact_cost_mix"]
        lines.append(f"| {method} | {s['metrics']['cost']['mean']:.4f} | {100*s['metrics']['bac']['mean']:.3f} | {s['metrics']['nll']['mean']:.6f} | {fmt(m['own_stop_minus_mix']['bac'],100)} | {fmt(m['own_stop_minus_mix']['nll'])} |")
    lines += ["", "这是 EXP-012 的开发诊断；成本减少不能单独替代同成本的诊断表现。所有方法的同成本差值逐抽样为0已核验。完整停止分布、主方法对照差值与逐运行期望见JSON/CSV。", "",
        "## 数据完整性与解释边界", "",
        "全部原始分数、真实条件收益、TEP逐步诊断、bootstrap抽样索引及其分布独立复算；来源文件在报告生成前后SHA256一致。所有八种可部署方法、SCM真实权重探针以及正负结果完整保留。训练、SCM机制与TEP验证的角色分别记录；是否进入EXP-013应结合本轮预设主规则结果判断，不能把表现最好的消融改名为预设主方法。", ""]
    (out / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    source, out = args.source_dir.resolve(), args.output_dir.resolve()
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError("New report must be disjoint from the frozen experiment directory")
    if not args.check_only and out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("A fresh, empty report output is required")
    before = manifest(source)
    for name, item in read(source / "artifact_sha256.json").items():
        expected = item["sha256"] if isinstance(item, dict) else item
        if name not in before or before[name]["sha256"] != expected:
            raise ValueError("Frozen experiment artifact hash mismatch: " + name)
    lock = read(source / "fit_lock_before_evaluation.json")
    if not lock["all_training_models_finished_before_evaluation"] or lock["evaluation_arrays_loaded"] or lock["training_conditions"] != 7:
        raise ValueError("The global fit-before-evaluation lock is invalid")
    for name, expected in lock["artifact_sha256"].items():
        if before[name]["sha256"] != expected:
            raise ValueError("Locked fitted artifact changed: " + name)
    training = []
    for folder in sorted((source / "training").rglob("model.json")):
        training.append({"condition": folder.parent.relative_to(source / "training").as_posix(), **audit_training(folder.parent)})
    if len(training) != 7:
        raise ValueError("Expected all seven nested training conditions")
    old_scm = read(source / "scm/summary.json")["conditions"]
    conditions, state_rows, metric_rows, comparison_rows = [], [], [], []
    for entry in old_scm:
        seed, quality = int(entry["graph_seed"]), entry["quality"]
        folder = source / "scm" / f"seed_{seed}"
        arrays = load(folder / f"state_results_{quality}.npz")
        source_arrays = load(folder / "original_state_sources.npz")
        for state_key, source_key in (("source_rows", "source_rows"), ("mask", "masks")):
            np.testing.assert_array_equal(arrays[state_key], source_arrays[source_key])
        np.testing.assert_array_equal(arrays["source_y"], source_arrays["y"][arrays["source_rows"]])
        values, descriptive, raw_rows = scm_raw(arrays)
        summary, paired = scm_intervals(values, arrays, load(folder / f"bootstrap_{quality}.npz"),
                                        read(folder / f"summary_{quality}.json"), read(folder / f"paired_bootstrap_{quality}.json"))
        tree(summary, entry["summary"], "Top-level SCM summary")
        tree(paired, entry["bootstrap"]["comparisons"], "Top-level SCM paired differences")
        conditions.append({"graph_seed": seed, "quality": quality, "states": len(arrays["mask"]),
                           "stop_allowed_states": int(arrays["stop_allowed"].sum()), "summary": summary,
                           "comparisons": paired, "descriptive": descriptive})
        state_rows.extend({"graph_seed": seed, "quality": quality, **row} for row in raw_rows)
        for method, metrics in summary.items():
            for metric, value in metrics.items():
                if metric != "alpha":
                    metric_rows.append({"graph_seed": seed, "quality": quality, "method": method, "metric": metric,
                                        "mean": value["mean"], "ci95_low": value["ci95"][0], "ci95_high": value["ci95"][1], "valid_states": value["valid_states"]})
        for comparator, metrics in paired.items():
            for metric, value in metrics.items():
                comparison_rows.append({"graph_seed": seed, "quality": quality, "comparator": comparator,
                    "metric": metric, "joint_minus_comparator": value["mean"], "ci95_low": value["ci95"][0], "ci95_high": value["ci95"][1]})
    if len(conditions) != 6:
        raise ValueError("Expected six reused SCM conditions")
    folder = source / "tep/validation"
    rolls = {method: load(folder / (method + ".npz")) for method in METHODS}
    tep, curves, paired, validated = tep_metrics(rolls, load(folder / "paired_bootstrap_draws.npz"),
        read(folder / "summary.json"), read(folder / "paired_bootstrap.json"))
    old_curves = {(r["method"], r["budget"]): r for r in read(folder / "metrics_full.json")}
    for row in curves:
        expected = old_curves[(row["method"], row["budget"])]
        for metric in ("n", "bac", "accuracy", "nll"):
            close(row[metric], expected[metric], "All-budget TEP metrics")
    stopping, stop_pairs, stopping_rows = tep_stopping(rolls, validated, load(folder / "stopping_bootstrap_draws.npz"),
        load(folder / "stopping_per_run.npz"), read(folder / "stopping_summary.json"))
    behavior = []
    for method, roll in rolls.items():
        alpha = roll["mixture_alpha_0_to_15"]
        finite = alpha[np.isfinite(alpha)]
        behavior.append({"method": method, "alpha_mean": float(finite.mean()) if len(finite) else None,
                         "alpha_max": float(finite.max()) if len(finite) else None,
                         "same_first16_path_fraction_as_q": float(np.all(roll["paths"][:,:16] == rolls["q"]["paths"][:,:16],axis=1).mean())})
    checks = {"training_conditions": len(training), "nested_training_supervision_and_fit_verified": True,
        "scm_conditions": len(conditions), "scm_state_method_rows": len(state_rows), "scm_all_metrics_and_bootstrap_recomputed": True,
        "tep_validation_runs": 278, "tep_methods": len(rolls), "tep_budget_rows": len(curves),
        "tep_trajectories_and_candidate_actions_verified": True, "tep_all_original_bootstrap_distributions_recomputed": True,
        "stopping_policies": len(stopping), "own_cost_matching_exact_in_every_draw": True,
        "scope": "EXP-012 development reuse; not independent EXP-013 confirmation"}
    if args.check_only:
        checks["source_files_unchanged"] = before == manifest(source)
        if not checks["source_files_unchanged"]:
            raise RuntimeError("Source changed during check")
        print(json.dumps(checks, ensure_ascii=False))
        return
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "source_manifest_before.json", before)
    dump(out / "training_audit.json", {"scope": "training fit checks, not validation evidence", "conditions": training})
    dump(out / "recomputed_summary.json", {"scope": checks["scope"], "primary": PRIMARY, "scm_conditions": conditions,
        "tep_validation": {"metrics": tep, "comparisons": paired, "stopping": stopping, "stopping_comparisons": stop_pairs,
                           "policy_behavior_descriptive": behavior}})
    csv_write(out / "scm_state_metrics.csv", state_rows)
    csv_write(out / "scm_metrics.csv", metric_rows)
    csv_write(out / "scm_paired_differences.csv", comparison_rows)
    csv_write(out / "tep_budget_metrics.csv", curves)
    csv_write(out / "tep_stopping_per_run.csv", stopping_rows)
    csv_write(out / "tep_policy_behavior.csv", behavior)
    endpoint_rows = [{"method": method, "metric": metric, "mean": value["mean"], "ci95_low": value["ci95"][0], "ci95_high": value["ci95"][1]}
                     for method, metrics in tep.items() for metric, value in metrics.items()]
    csv_write(out / "tep_endpoint_metrics.csv", endpoint_rows)
    csv_write(out / "tep_paired_differences.csv", [{"comparator": method, "metric": metric, "joint_minus_comparator": value["mean"],
              "ci95_low": value["ci95"][0], "ci95_high": value["ci95"][1]} for method, metrics in paired.items() for metric, value in metrics.items()])
    report(out, conditions, tep, paired, stopping, training, behavior)
    figures(out, conditions, curves, stopping)
    after = manifest(source)
    checks["source_files_unchanged"] = before == after
    dump(out / "source_manifest_after.json", after)
    dump(out / "checks.json", checks)
    if before != after:
        raise RuntimeError("Frozen source changed while reporting")
    dump(out / "completion.json", {"completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source), "script_sha256": sha(__file__), "figure_count": 4, "checks_passed": True})
    dump(out / "artifact_sha256.json", manifest(out))
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
