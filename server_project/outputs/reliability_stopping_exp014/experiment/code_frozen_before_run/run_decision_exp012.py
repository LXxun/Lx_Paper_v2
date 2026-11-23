#!/usr/bin/env python3
"""EXP-012 development evaluation of actual-gain-supervised outer weights.

All seven training fits finish and are locked before any evaluation is loaded.
Evaluation is limited to six frozen SCM shared-state conditions and 278 TEP
validation runs. No test or confirmation loader is called by this program.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np

import reliability_core as core
import reliability_weight_core as weight
import reliability_decision_core as decision

VERSION = "decision_exp012_v1"
METHODS = ("q", "neighbor", "legacy_gate", "nll_gate", "rank_gate", "level_gate", "joint_gate", "joint_global")
SCM_METHODS = METHODS + ("true_weight_probe",)
PRIMARY = "joint_gate"
GRAPH_SEEDS = (2026111801, 2026111802, 2026111803)
QUALITIES = ("clean", "perturbed")
TRAIN_SEED = 2026111809
BOOTSTRAP_SEED = 2026111812
REPEATS = 2000
TOLERANCE = .002
AUC_BUDGETS = np.array([0, 1, 2, 4, 8])


def utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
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
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(safe(row) for row in rows)


class Sources:
    """Track every actual input; the gate forbids early evaluation reads."""
    def __init__(self, project):
        self.project = Path(project).resolve()
        self.files = {}
        self.evaluation_allowed = False

    def add(self, path, role):
        path = Path(path).resolve()
        if not path.is_relative_to(self.project):
            raise ValueError("Input outside project: " + str(path))
        if role == "evaluation" and not self.evaluation_allowed:
            raise RuntimeError("Evaluation cannot be read before all training fits are locked")
        entry = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path), "role": role}
        if str(path) in self.files and self.files[str(path)] != entry:
            raise RuntimeError("Source changed during execution: " + str(path))
        self.files[str(path)] = entry
        return path

    def json(self, path, role="training"):
        return json.loads(self.add(path, role).read_text(encoding="utf-8"))

    def npz(self, path, role="training"):
        with np.load(self.add(path, role), allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}

    def verify(self):
        for row in list(self.files.values()):
            self.add(row["path"], row["role"])


def draw_runs(y, repeats=REPEATS, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    indices = np.concatenate([rng.choice(g, size=(repeats, len(g)), replace=True) for g in groups], axis=1)
    edges = np.r_[0, np.cumsum([len(g) for g in groups])]
    return indices, edges


def mean_classes(values, y):
    result = []
    for c in np.unique(y):
        selected = values[y == c]
        selected = selected[np.isfinite(selected)]
        if not len(selected):
            return float("nan")
        result.append(selected.mean())
    return float(np.mean(result))


def interval(point, draws):
    if not np.isfinite(draws).all() or not np.isfinite(point):
        raise ValueError("Nonfinite point or bootstrap distribution")
    return {"mean": float(point), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def all_weights(logq, obs, mask, bank, model, legacy_model):
    result = decision.predict_outer(logq, obs, mask, bank, model)
    masses, alpha = dict(result["weights"]), dict(result["alpha"])
    if set(masses) != set(METHODS) - {"legacy_gate"}:
        raise ValueError("Decision core returned unexpected methods")
    old = weight.outer_weights(logq, obs, mask, bank, legacy_model)
    masses["legacy_gate"] = old["weights"]["gate"]
    alpha["legacy_gate"] = old["alpha"]["gate"]
    for name, mass in masses.items():
        if mass.shape != logq.shape or not np.isfinite(mass).all() or (mass < 0).any():
            raise ValueError("Invalid outer weights: " + name)
        np.testing.assert_allclose(mass.sum(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(masses["q"], np.exp(logq), rtol=1e-12, atol=1e-12)
    return masses, alpha


def rollout(x, y, ids, bank, model, legacy_model, method, device="cpu"):
    """Only selected x values enter scoring; y/ids are output-only metadata."""
    started = time.perf_counter()
    n, d = x.shape
    c = len(bank["means"])
    if d < 16 or method not in METHODS:
        raise ValueError("TEP rollout requires at least 16 channels and a frozen method")
    mask = np.zeros((n, d), bool)
    obs = np.full_like(x, np.nan)
    state = np.full((n, c), -np.log(c))
    lp = np.empty((n, 17, c)); lp[:, 0] = core.log_softmax(state)
    paths = np.full((n, d), -1, np.int16)
    scores = np.full((n, 16, d), -np.inf)
    pred, actual = np.empty((n, 16)), np.empty((n, 16))
    masses, alphas = np.empty((n, 16, c)), np.full((n, 16), np.nan)
    rows = np.arange(n)
    identity_error = 0.
    for t in range(16):
        logq = lp[:, t]
        h = weight.class_conditional_gains(logq, obs, mask, bank, device=device, h=.5, kappa=8)
        choices, alpha = all_weights(logq, obs, mask, bank, model, legacy_model)
        value = weight.weighted_scores(h, choices[method], mask)
        if method == "q":
            original = core.scores(logq, obs, mask, bank, bandwidth=.5, kappa=8, device=device)
            identity_error = max(identity_error, float(np.max(np.abs(original[~mask] - value[~mask]))))
            np.testing.assert_allclose(value[~mask], original[~mask], rtol=1e-9, atol=1e-10)
        chosen = value.argmax(axis=1)
        if mask[rows, chosen].any() or not np.isfinite(value[rows, chosen]).all():
            raise ValueError("Selected an observed or nonfinite candidate")
        scores[:, t], masses[:, t] = value, choices[method]
        if method in alpha:
            alphas[:, t] = alpha[method]
        pred[:, t] = value[rows, chosen]
        read_x = x[rows, chosen]
        mu, var = bank["means"][:, chosen].T, bank["variances"][:, chosen].T
        state += -.5 * (np.log(2 * np.pi * var) + (read_x[:, None] - mu) ** 2 / var)
        obs[rows, chosen], mask[rows, chosen], paths[:, t] = read_x, True, chosen
        lp[:, t + 1] = core.log_softmax(state)
        actual[:, t] = lp[rows, t + 1, y] - logq[rows, y]
    for i in range(n):
        paths[i, 16:] = np.flatnonzero(~mask[i])
    for t in range(16, d):
        j = paths[:, t]
        mu, var = bank["means"][:, j].T, bank["variances"][:, j].T
        state += -.5 * (np.log(2 * np.pi * var) + (x[rows, j, None] - mu) ** 2 / var)
    full = core.log_softmax(state)
    direct = core.log_softmax(core.likelihood_terms(x, bank["means"], bank["variances"]).sum(axis=2) - np.log(c))
    np.testing.assert_allclose(full, direct, rtol=1e-10, atol=1e-9)
    np.testing.assert_array_equal(np.sort(paths, axis=1), np.broadcast_to(np.arange(d), (n, d)))
    return {"ys": y, "original_rows": ids, "logp_states_0_to_16": lp, "logp_full41": full,
            "paths": paths, "score_candidates": scores, "predicted_selected_gains": pred,
            "realized_selected_gains": actual, "maxgain": pred.copy(),
            "auxiliary_class_weights_0_to_15": masses, "mixture_alpha_0_to_15": alphas,
            "gain_unit": np.asarray("nats"), "elapsed_seconds": np.asarray(time.perf_counter() - started),
            "q_identity_max_absolute_error": np.asarray(identity_error)}


def tep_values(roll):
    lp, y = roll["logp_states_0_to_16"], roll["ys"]
    correct = (lp.argmax(axis=2) == y[:, None]).astype(float)
    nll = -lp[np.arange(len(y))[:, None], np.arange(17), y[:, None]]
    return correct, nll


def stop_values(roll):
    correct, nll = tep_values(roll)
    condition = roll["maxgain"][:, 1:16] <= 0
    budget = np.where(condition.any(axis=1), condition.argmax(axis=1) + 1, 16).astype(int)
    rows = np.arange(len(budget))
    return {"bac": correct[rows, budget], "nll": nll[rows, budget], "cost": budget.astype(float)}, correct, nll


def mix_spec(cost):
    return {"low_budget": int(np.floor(cost)), "high_budget": int(np.ceil(cost)),
            "high_probability": float(cost - np.floor(cost)), "expected_cost": float(cost)}


def aggregate_tep(values, y, indices, edges):
    point = {key: mean_classes(value, y) if key == "bac" else float(value.mean()) for key, value in values.items()}
    draws = {}
    for key, value in values.items():
        selected = value[indices]
        draws[key] = np.stack([selected[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])]).mean(axis=0) if key == "bac" else selected.mean(axis=1)
    return point, draws


def tep_stopping(rolls, indices, edges):
    y = rolls[PRIMARY]["ys"]
    policies, saved, distributions = [], {}, {}
    all_points, all_draws = {}, {}
    for method, roll in rolls.items():
        values, correct, nll = stop_values(roll)
        pt, ds = aggregate_tep(values, y, indices, edges)
        spec = mix_spec(pt["cost"])
        a, b, p = spec["low_budget"], spec["high_budget"], spec["high_probability"]
        mixed = {"bac": (1 - p) * correct[:, a] + p * correct[:, b],
                 "nll": (1 - p) * nll[:, a] + p * nll[:, b], "cost": np.full(len(y), pt["cost"])}
        mix_pt, _ = aggregate_tep(mixed, y, indices, edges)
        # Each resample matches only its own stopped mean cost, without labels.
        low, high = np.floor(ds["cost"]).astype(int), np.ceil(ds["cost"]).astype(int)
        probability = (ds["cost"] - low)[:, None]
        mixed_correct = (1 - probability) * correct[indices, low[:, None]] + probability * correct[indices, high[:, None]]
        mixed_nll = (1 - probability) * nll[indices, low[:, None]] + probability * nll[indices, high[:, None]]
        mix_draws = {"bac": np.stack([mixed_correct[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])]).mean(axis=0),
                     "nll": mixed_nll.mean(axis=1), "cost": ds["cost"].copy()}
        for name, kind, policy_values, point, draws in [(method + "_tau0", "tau0", values, pt, ds),
                (method + "_own_exact_cost_mix", "own_exact_cost_mix", mixed, mix_pt, mix_draws)]:
            all_points[name], all_draws[name] = point, draws
            entry = {"policy": name, "method": method, "kind": kind,
                     "specification": spec if kind != "tau0" else None,
                     "metrics": {key: interval(point[key], draws[key]) for key in point}}
            if kind == "tau0":
                entry["cost_distribution"] = {"median": float(np.median(values["cost"])),
                    "p10_p90": np.percentile(values["cost"], [10, 90]).tolist(),
                    "histogram_1_to_16": np.bincount(values["cost"].astype(int), minlength=17)[1:].tolist()}
            else:
                entry["own_stop_minus_mix"] = {}
                for key in point:
                    delta, difference = pt[key] - point[key], ds[key] - draws[key]
                    if key == "cost":
                        np.testing.assert_allclose([delta], 0, atol=1e-12)
                        np.testing.assert_array_equal(difference, 0)
                        delta = 0.
                    entry["own_stop_minus_mix"][key] = interval(delta, difference)
                    distributions[name + "__own_stop_minus_" + key] = difference
            policies.append(entry)
            for key in point:
                saved[name + "__" + key] = policy_values[key]
                distributions[name + "__" + key] = draws[key]
    comparisons = {}
    for method in METHODS:
        if method == PRIMARY:
            continue
        name = method + "_tau0"
        comparisons[method] = {}
        for key in ("bac", "nll", "cost"):
            delta = all_points[PRIMARY + "_tau0"][key] - all_points[name][key]
            diff = all_draws[PRIMARY + "_tau0"][key] - all_draws[name][key]
            comparisons[method][key] = interval(delta, diff)
            distributions["joint_minus_" + name + "__" + key] = diff
    distributions.update(sampled_source_rows=indices, class_block_edges=edges)
    return {"policies": policies, "comparisons": comparisons, "direction": "joint_gate stopping minus comparator stopping",
            "scope": "development validation; per-method exact-cost accounting, no new deployment policy",
            "seed": BOOTSTRAP_SEED, "resamples": len(indices)}, distributions, saved


def tep_metrics(rolls, indices, edges):
    rows, summaries, per_method, absolute = [], {}, {}, {}
    y = rolls[PRIMARY]["ys"]
    for method, roll in rolls.items():
        correct, nll = tep_values(roll)
        per_method[method] = {"auc_0_8": np.trapezoid(correct[:, AUC_BUDGETS], AUC_BUDGETS, axis=1) / 8,
            "bac8": correct[:, 8], "bac16": correct[:, 16], "nll8": nll[:, 8], "nll16": nll[:, 16]}
        for budget in list(range(17)) + [41]:
            lp = roll["logp_full41"] if budget == 41 else roll["logp_states_0_to_16"][:, budget]
            hit = (lp.argmax(axis=1) == y).astype(float)
            rows.append({"split": "validation", "method": method, "budget": budget, "n": len(y),
                         "bac": mean_classes(hit, y), "accuracy": float(hit.mean()),
                         "nll": float(-lp[np.arange(len(y)), y].mean())})
        summaries[method], absolute[method] = {}, {}
        for metric, values in per_method[method].items():
            if metric.startswith("nll"):
                point, ds = float(values.mean()), values[indices].mean(axis=1)
            else:
                point = mean_classes(values, y)
                ds = np.stack([values[indices[:, a:b]].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])]).mean(axis=0)
            summaries[method][metric] = interval(point, ds)
            absolute[method][metric] = ds
    paired, saved = {}, {"sampled_source_rows": indices, "class_block_edges": edges}
    for method in METHODS:
        for metric, distribution in absolute[method].items():
            saved[method + "__" + metric] = distribution
        if method == PRIMARY:
            continue
        paired[method] = {}
        for metric in per_method[method]:
            difference = absolute[PRIMARY][metric] - absolute[method][metric]
            delta = summaries[PRIMARY][metric]["mean"] - summaries[method][metric]["mean"]
            paired[method][metric] = interval(delta, difference)
            saved["joint_minus_" + method + "__" + metric] = difference
    return rows, summaries, {"comparisons": paired, "direction": "joint_gate minus comparator", "seed": BOOTSTRAP_SEED,
                              "resamples": len(indices), "scope": "development validation only"}, saved


SCM_METRICS = {key: (key, False) for key in ["selection_regret", "selected_true_gain", "candidate_bias",
    "selected_gain_error", "max_gain_error", "stop_aware_regret", "false_stop", "false_continue", "negative_continue",
    "false_stop_robust", "false_continue_robust", "negative_continue_robust", "near_zero_best", "continue_rate", "weight_tv",
    "weight_kl", "selected_negative", "selected_negative_robust"]}
SCM_METRICS.update(candidate_rmse=("candidate_mse", True), centered_rmse=("centered_mse", True), level_rmse=("level_squared", True))


def scm_measurements(states, scores, masses):
    mask, oracle = states["mask"], states["oracle_gain"]
    candidate = ~mask
    allowed = mask.sum(axis=1) >= 1
    best = np.nanmax(oracle, axis=1)
    values = {}
    for method, score in scores.items():
        chosen = score.argmax(axis=1)
        gain = oracle[np.arange(len(mask)), chosen]
        maximum = score[np.arange(len(mask)), chosen]
        error = np.where(candidate, score, 0.) - np.where(candidate, oracle, 0.)
        bias = error.sum(axis=1) / candidate.sum(axis=1)
        centered = np.where(candidate, error - bias[:, None], 0.)
        continuing = maximum > 0
        stop_regret = np.maximum(0, best) - np.where(continuing, gain, 0.)
        if (best - gain < -1e-10).any() or (stop_regret < -1e-10).any():
            raise ValueError("Negative oracle regret")
        def stopped(value):
            return np.where(allowed, np.asarray(value, dtype=float), np.nan)
        values[method] = {"chosen_channel": chosen, "selection_regret": best - gain,
            "selected_true_gain": gain, "candidate_bias": bias, "candidate_mse": np.square(error).sum(axis=1) / candidate.sum(axis=1),
            "centered_mse": np.square(centered).sum(axis=1) / candidate.sum(axis=1), "level_squared": np.square(bias),
            "selected_gain_error": maximum - gain, "max_gain_error": maximum - best,
            "stop_aware_regret": stopped(stop_regret), "false_stop": stopped((~continuing) & (best > 0)),
            "false_continue": stopped(continuing & (best <= 0)), "negative_continue": stopped(continuing & (gain < 0)),
            "false_stop_robust": stopped((~continuing) & (best > TOLERANCE)),
            "false_continue_robust": stopped(continuing & (best < -TOLERANCE)),
            "negative_continue_robust": stopped(continuing & (gain < -TOLERANCE)),
            "near_zero_best": stopped(np.abs(best) <= TOLERANCE), "continue_rate": stopped(continuing),
            "selected_negative": (gain < 0).astype(float), "selected_negative_robust": (gain < -TOLERANCE).astype(float),
            "weight_tv": .5 * np.abs(masses[method] - states["true_conditional_class_posterior"]).sum(axis=1),
            "weight_kl": np.maximum(0., np.sum(states["true_conditional_class_posterior"] *
                (np.log(np.maximum(states["true_conditional_class_posterior"], 1e-300)) - np.log(np.maximum(masses[method], 1e-300))), axis=1))}
        np.testing.assert_allclose(values[method]["candidate_mse"], values[method]["centered_mse"] + values[method]["level_squared"], atol=1e-10)
    return values, allowed


def scm_bootstrap(values, source_rows, source_y, state_y, indices=None, edges=None):
    if indices is None:
        indices, edges = draw_runs(source_y)
    clusters = [np.flatnonzero(source_rows == i) for i in range(len(source_y))]
    if any(len(rows) != 2 for rows in clusters):
        raise ValueError("Each SCM source run must retain two states")
    cluster_rows = np.stack(clusters)
    np.testing.assert_array_equal(state_y, source_y[source_rows])
    summary, distributions, comparisons = {}, {}, {}
    for method, metrics in values.items():
        summary[method] = {}
        for metric, (raw_key, root) in SCM_METRICS.items():
            raw = metrics[raw_key]
            point = mean_classes(raw, state_y)
            # Conditional metrics use pooled valid-state numerators/denominators
            # within each sampled class, never equal means of uneven run counts.
            chunks = []
            for a, b in zip(edges[:-1], edges[1:]):
                selected = raw[cluster_rows[indices[:, a:b]]]
                finite = np.isfinite(selected)
                count = finite.sum(axis=(1, 2))
                if (count == 0).any():
                    raise ValueError("Bootstrap class has no eligible states")
                chunks.append(np.where(finite, selected, 0.).sum(axis=(1, 2)) / count)
            draws = np.stack(chunks).mean(axis=0)
            if root:
                point, draws = float(np.sqrt(max(0., point))), np.sqrt(np.maximum(0., draws))
            summary[method][metric] = {**interval(point, draws), "valid_states": int(np.isfinite(raw).sum())}
            distributions[method + "__" + metric] = draws
    for method in values:
        if method == PRIMARY:
            continue
        comparisons[method] = {}
        for metric in SCM_METRICS:
            delta = summary[PRIMARY][metric]["mean"] - summary[method][metric]["mean"]
            difference = distributions[PRIMARY + "__" + metric] - distributions[method + "__" + metric]
            comparisons[method][metric] = interval(delta, difference)
            distributions["joint_minus_" + method + "__" + metric] = difference
    distributions.update(sampled_source_rows=indices, class_block_edges=edges, source_y=source_y)
    record = {"comparisons": comparisons, "seed": BOOTSTRAP_SEED, "resamples": len(indices),
        "direction": "joint_gate minus comparator; lower regret/RMSE/error rates better; signed bias has no monotonic preference",
        "unit": "source run retaining both states, class stratified; eligible-state class means before macro averaging"}
    return summary, record, distributions


def training_audit(states, bank, folds):
    rows, mask = states["source_row"], states["mask"]
    n, d = bank["X"].shape
    budgets = [b for b in (0, 1, 2, 4, 8, 12, 16) if b < d]
    if mask.dtype != bool or mask.shape != (n * len(budgets), d):
        raise ValueError("Unexpected training state pool")
    np.testing.assert_array_equal(states["candidate_mask"], ~mask)
    np.testing.assert_array_equal(states["fold_id"], folds[rows])
    np.testing.assert_array_equal(states["labels"], bank["y"][rows])
    np.testing.assert_array_equal(mask.sum(axis=1), states["budget"])
    np.testing.assert_array_equal(np.bincount(rows, minlength=n), len(budgets))
    if not np.isnan(states["observed_x"][~mask]).all() or not np.isfinite(states["observed_x"][mask]).all():
        raise ValueError("Training state exposes hidden query values")
    for key in ("Gq", "GNN", "Delta"):
        if states[key].shape != mask.shape or not np.isfinite(states[key][~mask]).all():
            raise ValueError("Invalid candidate training supervision: " + key)
    np.testing.assert_allclose(np.exp(states["logq"]), states["q"], atol=1e-12)
    np.testing.assert_allclose(states["q"].sum(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(states["r"].sum(axis=1), 1, atol=1e-12)
    c = len(bank["means"])
    expected = 1 / (c * np.bincount(bank["y"], minlength=c)[states["labels"]] * len(budgets))
    np.testing.assert_allclose(states["training_weight"], expected, atol=1e-14)
    if "neighbor_indices" in states:
        indices = states["neighbor_indices"]
        valid = indices >= 0
        if (indices[valid] >= n).any() or (folds[indices[valid]] == np.broadcast_to(folds[rows, None], indices.shape)[valid]).any():
            raise ValueError("A neighbor is outside training or belongs to the excluded query fold")
    return {"runs": n, "states": len(rows), "budgets": budgets, "input_mask_passed": True,
            "class_run_weights_passed": True, "query_fold_excluded_from_neighbors": True}


def save_fit(folder, model, states, nested, audit, diagnostics, legacy_model):
    folder.mkdir(parents=True)
    for name, arrays in (("states", states), ("nested_arrays", nested)):
        if any(not isinstance(value, np.ndarray) or value.dtype.hasobject for value in arrays.values()):
            raise ValueError("Training archives must contain only non-object ndarrays")
        np.savez_compressed(folder / (name + ".npz"), **arrays)
    for name, body in (("model", model), ("audit", audit), ("fit_diagnostics", diagnostics), ("legacy_model", legacy_model)):
        dump(folder / (name + ".json"), body)
    if not diagnostics["all_optimizers_success"] or not all(item["success"] for item in model["optimization"].values()):
        raise RuntimeError("Training optimizer did not converge; failed fit saved, no evaluation performed")
    return {str(path): sha(path) for path in sorted(folder.iterdir()) if path.is_file()}


def load_validation(data_dir, sources):
    """Read only the 278 allowlisted validation windows, never mixed arrays."""
    path = sources.add(data_dir / "run_manifest.jsonl", "evaluation")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    included = [r for r in records if r["status"] == "included"]
    selected = [(i, r) for i, r in enumerate(included) if r["split"] == "validation"]
    if len(selected) != 278:
        raise ValueError("Expected exactly 278 original validation runs")
    arrays, metadata = [], []
    for i, row in selected:
        archive = (data_dir / row["npz_file"]).resolve()
        if not archive.is_relative_to(data_dir.resolve()):
            raise ValueError("Validation archive escapes its source directory")
        raw = sources.npz(archive, "evaluation")
        if sha(archive) != row["npz_sha256"]:
            raise ValueError("Validation raw-window hash differs")
        window, x = raw["measurements"], raw["mean_measurements"]
        if window.shape != (100, 41) or not np.isfinite(window).all():
            raise ValueError("Invalid validation window")
        np.testing.assert_array_equal(x, window.mean(axis=0))
        arrays.append(x)
        metadata.append({"original_row": i, "fault_id": row["fault_id"], "run_id": row["run_id"],
                         "seed": row["seed"], "npz_file": row["npz_file"], "npz_sha256": row["npz_sha256"], "split": "validation"})
    x = np.stack(arrays)
    y = np.array([r["fault_id"] - 1 for r in metadata], dtype=int)
    seeds = np.array([r["seed"] for r in metadata])
    np.testing.assert_array_equal(np.unique(y), np.arange(28))
    if len(np.unique(seeds)) != len(seeds):
        raise ValueError("Validation seeds are not unique")
    return {"X": x, "y": y, "seed": seeds, "original_rows": np.array([r["original_row"] for r in metadata])}, metadata


def validate_scm(states, source):
    mask, obs = states["mask"], states["observed_x"]
    rows, y = states["source_rows"], states["source_y"]
    if mask.dtype != bool or len(mask) != 320:
        raise ValueError("Expected 320 frozen SCM shared states")
    np.testing.assert_array_equal(rows, source["source_rows"])
    np.testing.assert_array_equal(mask, source["masks"])
    np.testing.assert_array_equal(y, source["y"][rows])
    np.testing.assert_array_equal(np.bincount(rows, minlength=len(source["y"])), 2)
    np.testing.assert_array_equal(obs[mask], source["x"][rows][mask])
    if not np.isnan(obs[~mask]).all() or not np.isfinite(obs[mask]).all():
        raise ValueError("SCM hidden-value mask differs")
    oracle = states["oracle_gain"]
    if not np.isnan(oracle[mask]).all() or not np.isfinite(oracle[~mask]).all():
        raise ValueError("Invalid frozen conditional oracle")
    np.testing.assert_allclose(np.exp(states["logq"]).sum(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(states["true_conditional_class_posterior"].sum(axis=1), 1, atol=1e-12)


def evaluate_scm(out, scm_source, fitted, sources, device):
    conditions, state_rows, candidate_rows = [], [], []
    for seed in GRAPH_SEEDS:
        original = scm_source / f"seed_{seed}"
        destination = out / f"seed_{seed}"
        destination.mkdir(parents=True)
        source = sources.npz(original / "independent_state_sources.npz", "evaluation")
        np.savez_compressed(destination / "original_state_sources.npz", **source)
        indices, edges = draw_runs(source["y"])
        for quality in QUALITIES:
            states = sources.npz(original / f"shared_states_{quality}.npz", "evaluation")
            validate_scm(states, source)
            bank, model, legacy = fitted[(seed, quality)]
            logq, obs, mask = (states[k] for k in ("logq", "observed_x", "mask"))
            h = weight.class_conditional_gains(logq, obs, mask, bank, device=device, h=.5, kappa=8)
            masses, alpha = all_weights(logq, obs, mask, bank, model, legacy)
            masses["true_weight_probe"] = states["true_conditional_class_posterior"].copy()
            alpha.update(q=np.zeros(len(mask)), neighbor=np.ones(len(mask)))
            scores = {m: weight.weighted_scores(h, masses[m], mask) for m in SCM_METHODS}
            np.testing.assert_allclose(scores["q"][~mask], states["score_ccg"][~mask], rtol=1e-9, atol=1e-9)
            values, allowed = scm_measurements(states, scores, masses)
            summary, paired, draws = scm_bootstrap(values, states["source_rows"], source["y"], states["source_y"], indices, edges)
            for method in SCM_METHODS:
                a = np.asarray(alpha.get(method, np.full(len(mask), np.nan)))
                finite = a[np.isfinite(a)]
                summary[method]["alpha"] = {"mean": float(finite.mean()), "p10_p50_p90": np.quantile(finite, [.1, .5, .9]).tolist()} if len(finite) else None
            arrays = {**states, "H": h, "stop_allowed": allowed,
                **{f"weight_{m}": masses[m] for m in SCM_METHODS},
                **{f"score_{m}": scores[m] for m in SCM_METHODS},
                **{f"alpha_{m}": np.asarray(alpha.get(m, np.full(len(mask), np.nan))) for m in SCM_METHODS},
                **{f"metric_{m}__{key}": value for m, body in values.items() for key, value in body.items()}}
            np.savez_compressed(destination / f"state_results_{quality}.npz", **arrays)
            np.savez_compressed(destination / f"bootstrap_{quality}.npz", **draws)
            dump(destination / f"summary_{quality}.json", summary)
            dump(destination / f"paired_bootstrap_{quality}.json", paired)
            condition = {"graph_seed": seed, "quality": quality, "states": len(mask), "stop_allowed_states": int(allowed.sum()),
                "summary": summary, "bootstrap": paired, "q_reproduction_max_absolute_error": float(np.max(np.abs(scores["q"][~mask] - states["score_ccg"][~mask])))}
            conditions.append(condition)
            for i in range(len(mask)):
                for method in SCM_METHODS:
                    state_rows.append({"graph_seed": seed, "quality": quality, "state": i, "source_run": int(states["source_rows"][i]),
                        "class": int(states["source_y"][i]), "budget": int(mask[i].sum()), "stop_allowed": bool(allowed[i]), "method": method,
                        **{key: value[i] for key, value in values[method].items()}, "alpha": arrays[f"alpha_{method}"][i]})
                for j in np.flatnonzero(~mask[i]):
                    candidate_rows.append({"graph_seed": seed, "quality": quality, "state": i, "source_run": int(states["source_rows"][i]),
                        "class": int(states["source_y"][i]), "budget": int(mask[i].sum()), "channel": int(j), "oracle_gain": states["oracle_gain"][i, j],
                        **{f"H_class_{c}": h[i, c, j] for c in range(h.shape[1])}, **{f"score_{m}": scores[m][i, j] for m in SCM_METHODS}})
            print(json.dumps({"stage": "scm_evaluation", "graph_seed": seed, "quality": quality,
                "joint_ranking_regret": summary[PRIMARY]["selection_regret"]["mean"], "joint_stop_regret": summary[PRIMARY]["stop_aware_regret"]["mean"]}), flush=True)
    dump(out / "summary.json", {"scope": "reused shared states, development mechanism analysis", "conditions": conditions})
    csv_write(out / "state_method_metrics.csv", state_rows)
    csv_write(out / "candidate_scores.csv", candidate_rows)
    return {"conditions": len(conditions), "state_method_rows": len(state_rows), "candidate_rows": len(candidate_rows)}


def evaluate_tep(out, data_dir, legacy_source, fitted, sources, device):
    out.mkdir(parents=True)
    data, metadata = load_validation(data_dir, sources)
    np.savez_compressed(out / "validation_arrays.npz", **data)
    dump(out / "source_rows.json", metadata)
    bank, model, legacy = fitted
    x = (data["X"] - bank["scaler_mean"]) / bank["scaler_scale"]
    rolls, checks = {}, []
    for method in METHODS:
        roll = rollout(x, data["y"], data["original_rows"], bank, model, legacy, method, device)
        roll["source_seeds"] = data["seed"]
        np.savez_compressed(out / (method + ".npz"), **roll)
        rolls[method] = roll
        if method in ("q", "legacy_gate"):
            old_name = "q" if method == "q" else "gate"
            previous = sources.npz(legacy_source / "tep" / "validation" / (old_name + ".npz"), "evaluation")
            for key in ("ys", "original_rows", "source_seeds", "paths"):
                np.testing.assert_array_equal(roll[key], previous[key], err_msg="Frozen validation identity: " + method + "/" + key)
            for key in ("logp_states_0_to_16", "logp_full41", "predicted_selected_gains"):
                np.testing.assert_allclose(roll[key], previous[key], rtol=1e-10, atol=1e-9)
            checks.append({"method": method, "old_method": old_name, "same_paths": True,
                "max_logp_error": float(np.max(np.abs(roll["logp_states_0_to_16"] - previous["logp_states_0_to_16"])))})
        np.testing.assert_allclose(roll["logp_full41"], rolls["q"]["logp_full41"], rtol=1e-10, atol=1e-9)
        print(json.dumps({"stage": "tep_validation", "method": method, "seconds": float(roll["elapsed_seconds"])}), flush=True)
    indices, edges = draw_runs(data["y"])
    rows, summary, paired, draws = tep_metrics(rolls, indices, edges)
    dump(out / "metrics_full.json", rows)
    csv_write(out / "metrics.csv", rows)
    dump(out / "summary.json", summary)
    dump(out / "paired_bootstrap.json", paired)
    np.savez_compressed(out / "paired_bootstrap_draws.npz", **draws)
    stopping, draws, perrun = tep_stopping(rolls, indices, edges)
    dump(out / "stopping_summary.json", stopping)
    np.savez_compressed(out / "stopping_bootstrap_draws.npz", **draws)
    np.savez_compressed(out / "stopping_per_run.npz", **perrun)
    dump(out / "reproduction_checks.json", checks)
    return {"runs": len(data["y"]), "methods": len(METHODS), "budget_metric_rows": len(rows), "old_validation_reproduction": checks,
            "same_full41_endpoint": True, "opened_validation_run_archives": len(metadata)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-file", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.perf_counter()
    project, out, protocol = args.project_root.resolve(), args.output_dir.resolve(), args.protocol_file.resolve()
    if not out.is_relative_to(project) or out == project or out.exists():
        raise ValueError("Use a fresh result directory inside the project")
    out.mkdir(parents=True)
    sources = Sources(project)
    script_dir = Path(__file__).resolve().parent
    code = [Path(__file__).resolve(), Path(decision.__file__).resolve(), Path(weight.__file__).resolve(), Path(core.__file__).resolve()]
    code += [script_dir / name for name in ["validate_shared_state_gain.py", "scm_generate.py", "run_reliability_v1.py", "tep_baselines.py",
                                            "test_decision_core.py", "test_decision_driver.py"]]
    (out / "code_frozen_before_run").mkdir()
    for path in code:
        sources.add(path, "code")
        shutil.copyfile(path, out / "code_frozen_before_run" / path.name)
    sources.add(protocol, "protocol")
    shutil.copyfile(protocol, out / "protocol_frozen_before_run.md")
    environment = {"python": platform.python_version(), "numpy": np.__version__, "device": args.device, "threads": 2}
    import scipy
    from threadpoolctl import threadpool_info, threadpool_limits
    thread_limit = threadpool_limits(limits=2)
    environment["scipy"] = scipy.__version__
    environment["threadpools_at_start"] = threadpool_info()
    if args.device not in ("cpu", "numpy"):
        import torch
        torch.set_num_threads(2)
        environment.update(torch=torch.__version__, cuda_runtime=torch.version.cuda)
        if args.device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(.3, args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
            environment["cuda_memory_free_before_bytes"] = torch.cuda.mem_get_info(args.device)[0]
    dump(out / "configuration_frozen_before_run.json", {"version": VERSION, "started_utc": utc(), "primary": PRIMARY,
        "methods": METHODS, "scm_methods": SCM_METHODS, "training_seed": TRAIN_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": REPEATS, "h": .5, "kappa": 8, "negative_tolerance": TOLERANCE,
        "scope": "SCM reused states plus TEP validation only; no selection and no new independent confirmation", "environment": environment})
    legacy_source = project / "outputs/reliability_weight_v2"
    scm_source = project / "outputs/reliability_confirmation_v1/scm"
    tep_bank_path = project / "outputs/reliability_v1/reference_bank.npz"
    bank = sources.npz(tep_bank_path)
    lock = sources.json(project / "outputs/reliability_v1/selection_lock_before_test.json")
    if sha(tep_bank_path) != lock["artifact_sha256"]["reference_bank.npz"]:
        raise ValueError("Frozen TEP training bank hash changed")
    if bank["X"].shape != (1157, 41):
        raise ValueError("Expected the original 1157 TEP training runs")
    legacy = sources.json(legacy_source / "tep/calibration_model.json")
    fitted, fitted_artifacts, training_checks = {}, {}, []
    states, audit, nested = decision.build_tep_training_states(bank, TRAIN_SEED, device=args.device)
    audit["driver_checks"] = training_audit(states, bank, bank["fold_ids"])
    model, diagnostics = decision.fit_decision_calibrators(states)
    fitted_artifacts.update(save_fit(out / "training/tep", model, states, nested, audit, diagnostics, legacy))
    training_checks.append({"dataset": "tep", **audit["driver_checks"]})
    fitted["tep"] = bank, model, legacy
    print(json.dumps({"stage": "fit_locked", "dataset": "tep", "states": len(states["source_row"])}), flush=True)
    del states, nested
    for seed in GRAPH_SEEDS:
        training = sources.npz(scm_source / f"seed_{seed}" / "training_and_models.npz")
        for quality_index, quality in enumerate(QUALITIES):
            bank = {"X": training["train_x"], "y": training["train_y"], "means": training[f"mu_{quality}"][0],
                    "variances": training[f"var_{quality}"][0], "oof_terms": training[f"oof_terms_{quality}"]}
            legacy = sources.json(legacy_source / "scm" / f"seed_{seed}" / f"calibration_{quality}.json")["model"]
            seed_fit = int(np.random.SeedSequence([TRAIN_SEED, seed, quality_index]).generate_state(1, dtype=np.uint64)[0])
            states, audit, nested = decision.build_scm_training_states(training, quality, seed, seed_fit, device=args.device)
            audit["driver_checks"] = training_audit(states, bank, training["fold_ids"])
            model, diagnostics = decision.fit_decision_calibrators(states)
            fitted_artifacts.update(save_fit(out / "training/scm" / f"seed_{seed}" / quality, model, states, nested, audit, diagnostics, legacy))
            fitted[(seed, quality)] = bank, model, legacy
            training_checks.append({"dataset": "scm", "graph_seed": seed, "quality": quality, **audit["driver_checks"]})
            print(json.dumps({"stage": "fit_locked", "graph_seed": seed, "quality": quality, "states": len(states["source_row"])}), flush=True)
            del states, nested
    sources.verify()
    dump(out / "source_manifest_before_evaluation.json", {"files": list(sources.files.values())})
    fit_lock = {"locked_utc": utc(), "primary": PRIMARY, "training_conditions": 7,
                "all_training_models_finished_before_evaluation": True, "evaluation_arrays_loaded": False,
                "artifact_sha256": {str(Path(p).relative_to(out)).replace("\\", "/"): digest for p, digest in fitted_artifacts.items()},
                "source_sha256": {path: row["sha256"] for path, row in sources.files.items()}}
    dump(out / "fit_lock_before_evaluation.json", fit_lock)
    fit_lock_hash = sha(out / "fit_lock_before_evaluation.json")
    sources.evaluation_allowed = True
    scm_checks = evaluate_scm(out / "scm", scm_source, fitted, sources, args.device)
    tep_checks = evaluate_tep(out / "tep/validation", project / "data/tep/mode1_minimal_v1", legacy_source, fitted["tep"], sources, args.device)
    for path, expected in fitted_artifacts.items():
        if sha(path) != expected:
            raise RuntimeError("Frozen training artifact changed during evaluation")
    if sha(out / "fit_lock_before_evaluation.json") != fit_lock_hash:
        raise RuntimeError("Fit lock changed during evaluation")
    dump(out / "source_manifest_before_final_check.json", {"files": list(sources.files.values())})
    sources.verify()
    dump(out / "source_manifest_after.json", {"source_unchanged": True, "files": list(sources.files.values())})
    if args.device.startswith("cuda"):
        environment["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
        environment["cuda_memory_free_after_bytes"] = torch.cuda.mem_get_info(args.device)[0]
    dump(out / "environment.json", environment)
    dump(out / "checks.json", {"training": training_checks, "scm": scm_checks, "tep": tep_checks,
        "sources_unchanged": True, "fit_lock_unchanged": True, "training_artifacts_unchanged": True,
        "no_test_or_confirmation_evaluation": True})
    dump(out / "completion.json", {"version": VERSION, "status": "completed", "completed_utc": utc(),
        "seconds": time.perf_counter() - started, "primary": PRIMARY, "scm": scm_checks, "tep": tep_checks,
        "fit_lock_sha256": fit_lock_hash, "source_files": len(sources.files)})
    dump(out / "artifact_sha256.json", {path.relative_to(out).as_posix(): sha(path) for path in sorted(out.rglob("*")) if path.is_file()})


if __name__ == "__main__":
    main()
