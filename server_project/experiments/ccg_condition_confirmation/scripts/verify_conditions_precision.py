#!/usr/bin/env python3
"""Independent read-only COND-001 verification with propagated float64 bounds.

Reconstructs Gaussian posteriors, actions, outcomes, all metric aggregates and
the complete saved source/model-seed bootstrap from frozen inputs and outputs.
Numerical execution is restricted to the authorized Linux server.
"""
from __future__ import annotations
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"
import argparse, ast, csv, hashlib, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

MASK_SEED, BOOTSTRAP_SEED, REPEATS = 2026112341, 2026112342, 2000
BUDGETS = [0, 1, 2, 4, 8, 12, 16]
METHODS = ["CCG", "Global_OOF", "kNN", "Plug_in_EIG", "Posterior_separation", "CCG_deploy"] + [f"DGR_seed_{s}" for s in range(2026112311, 2026112316)]
ALL_METHODS = METHODS + ["DGR_seed_mean"]


def require(value, message):
    if not bool(value):
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def close(a, b, message, *, rtol=1e-10, atol=1e-7):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape, message + ": shape mismatch")
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True, err_msg=message)
    take = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[take] - b[take]))) if take.any() else 0.


EPS = np.finfo(np.float64).eps


def gamma(n):
    """Conservative standard floating-point accumulation bound n*eps/(1-n*eps)."""
    return n * EPS / (1. - n * EPS)


def aggregation_bounds(old_raw, new_raw, weights, root_columns, old_points, new_points):
    """Propagate source reconstruction differences plus two rounded dot products.

    The bound is conditional on the independently checked source-level values.
    It is not estimated from the derived statistic's observed discrepancy.
    All weights are nonnegative. Both implementations use the same float64
    weights, so gamma(2*N+4) covers products, reductions and final scaling.
    """
    absolute_old, absolute_new = np.abs(old_raw), np.abs(new_raw)
    source_error = np.einsum("nk,nmk->mk", weights, np.abs(old_raw - new_raw))
    scale = np.einsum("nk,nmk->mk", weights, absolute_old + absolute_new)
    bound = source_error + gamma(2 * len(weights) + 4) * scale
    denominator = np.abs(old_points[:, root_columns]) + np.abs(new_points[:, root_columns])
    original = bound[:, root_columns].copy()
    bound[:, root_columns] = np.divide(original, denominator, out=np.sqrt(original), where=denominator > 0)
    bound[:, root_columns] += EPS * denominator
    return bound


def mean_bound(bounds, old_values, new_values):
    return bounds.mean(axis=0) + gamma(len(bounds) + 2) * (np.abs(old_values).mean(axis=0) + np.abs(new_values).mean(axis=0))


def sd_roundoff_bound(values):
    k = len(values)
    mean = values.mean()
    mean_error = gamma(k + 1) * np.abs(values).mean()
    centered_error = mean_error + EPS * (np.abs(values) + abs(mean))
    return np.linalg.norm(centered_error) / np.sqrt(k - 1) + gamma(2 * k + 4) * np.std(values, ddof=1)


def subtraction_bound(bounds_a, bounds_b, old_a, old_b, new_a, new_b):
    return bounds_a + bounds_b + EPS * (np.abs(old_a) + np.abs(old_b) + np.abs(new_a) + np.abs(new_b))


def quantile_bound(bounds, old_values, new_values):
    # Linear-interpolated order quantiles are 1-Lipschitz in the sup norm.
    return float(np.max(bounds)) + gamma(4) * (float(np.max(np.abs(old_values))) + float(np.max(np.abs(new_values))))


class PrecisionAudit:
    def __init__(self):
        self.records = []

    def check(self, actual, expected, bound, *, metric, scope, statistic, operands_scale, context):
        actual, expected, bound = (np.asarray(a, dtype=np.float64) for a in (actual, expected, bound))
        bound = np.broadcast_to(bound, expected.shape)
        require(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all(), "Invalid derived-statistic comparison")
        require(np.isfinite(bound).all() and (bound >= 0).all(), "Invalid propagated numerical bound")
        strict = 1e-7 + 1e-10 * np.abs(expected)
        # Accuracy/area results retain the original absolute and relative tolerances.
        eligible = metric not in ("BAC", "BAC_AUC")
        tolerance = np.maximum(strict, bound) if eligible else strict
        residual = np.abs(actual - expected)
        require((residual <= tolerance).all(), f"{context}: discrepancy exceeds independently propagated float64 bound")
        record = {"metric": metric, "scope": scope, "statistic": statistic, "context": context,
                  "operand_absolute_scale": float(operands_scale),
                  "observed_absolute_residual": residual.reshape(-1).tolist(),
                  "propagated_numeric_bound": bound.reshape(-1).tolist(),
                  "original_tolerance": strict.reshape(-1).tolist(),
                  "effective_tolerance": tolerance.reshape(-1).tolist(),
                  "extended_tolerance_used": bool((residual > strict).any()),
                  "BAC_tolerance_unchanged": not eligible,
                  "expected_values": expected.reshape(-1).tolist(),
                  "within_numeric_resolution": (np.abs(expected) <= bound).reshape(-1).tolist()}
        self.records.append(record)
        return float(np.max(residual))


def normalize(x):
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def densities(x, mean, variance):
    residual = x[:, None] - mean[None]
    return -.5 * residual * residual / variance[None] - .5 * np.log(variance)[None] - .5 * np.log(2 * np.pi)


class Inputs:
    def __init__(self, allowed_archives=None):
        self.hashes = {}
        self.allowed_archives = allowed_archives or {}
        self.historical_script_mappings = []

    def track(self, path):
        path = Path(path).resolve()
        actual = sha(path)
        if str(path) in self.hashes:
            require(self.hashes[str(path)] == actual, f"File changed between reads: {path}")
        self.hashes[str(path)] = actual
        return path

    def npz(self, path):
        with np.load(self.track(path), allow_pickle=False) as z:
            return {key: z[key] for key in z.files}

    def json(self, path):
        return json.loads(self.track(path).read_text(encoding="utf-8-sig"))

    def csv(self, path):
        with self.track(path).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def assert_hashes(self, mapping):
        for path, expected in mapping.items():
            original = self.track(path)
            actual = sha(original)
            if actual == expected:
                continue
            archived = self.allowed_archives.get(str(original))
            require(archived is not None and Path(archived).is_file(), f"Recorded input hash differs: {path}")
            archived = self.track(archived)
            require(sha(archived) == expected, "Historical smoke script does not match original recorded hash")
            self.historical_script_mappings.append({"original_path": str(original), "recorded_sha256": expected,
                "current_sha256": actual, "verified_archived_path": str(archived),
                "reason": "Explicit training-smoke evaluator snapshot; original manifest remains unchanged"})


def verify_state_artifacts(root, project, cohort, smoke, inputs):
    directory = root / "smoke/training" if smoke else root / "evaluation" / cohort
    manifest = inputs.json(directory / "inputs.json")
    completion = inputs.json(directory / "complete.json")
    require(completion["status"] == "complete", "Evaluation is incomplete")
    require(manifest["input_fingerprint"] == completion["input_fingerprint"], "Completion provenance mismatch")
    inputs.assert_hashes(manifest["files_sha256"])
    bank = inputs.npz(project / "outputs/reliability_v1/reference_bank.npz")
    if smoke:
        data = {"X": bank["X"][:8], "y": bank["y"][:8], "seed": np.arange(8),
                "run_id": np.full(8, -1), "fault_id": bank["y"][:8] + 1}
    else:
        data = inputs.npz(root / "data" / f"cohort_{cohort}.npz")
        boundary = inputs.json(root / "data" / f"boundary_{cohort}.json")
        require(boundary["status"] == "PASS" and boundary["condition"] == cohort, "Condition audit incomplete")
        require(boundary["cohort_sha256"] == sha(root / "data" / f"cohort_{cohort}.npz"), "Cohort was changed after boundary audit")
        require(boundary["frozen_bank_sha256"] == sha(project / "outputs/reliability_v1/reference_bank.npz"), "Bank boundary mismatch")
        require(boundary["protocol_sha256"] == sha(root / "configs/protocol.json"), "Protocol boundary mismatch")
        data["X"] = (data["nativeX"] - bank["scaler_mean"]) / bank["scaler_scale"]
    y, n = data["y"].astype(int), len(data["X"])
    require(len(np.unique(data["seed"])) == n, "Duplicated source IDs")
    likelihood = densities(data["X"], bank["means"], bank["variances"])
    full = normalize(likelihood.sum(axis=2))
    histories, maximum = [], {"trajectory_posterior": 0., "trajectory_gain": 0., "shared_posterior": 0., "shared_gain": 0.}
    for method in METHODS:
        path = directory / "trajectories" / f"{method}.npz"
        z, meta = inputs.npz(path), inputs.json(path.with_suffix(".json"))
        require(meta["status"] == "complete" and meta["npz_sha256"] == sha(path)
                and meta["input_fingerprint"] == manifest["input_fingerprint"], "Trajectory provenance differs")
        require(z["logq"].shape == (n, 17, 28) and z["actions"].shape == (n, 16)
                and z["scores"].shape == (n, 16, 41), "Trajectory shape differs")
        for key in ("y", "seed", "run_id", "fault_id"):
            np.testing.assert_array_equal(z[key], data[key])
        np.testing.assert_array_equal(z["budgets"], np.arange(17))
        mask = np.zeros((n, 41), bool)
        preceding = np.full((n, 28), -np.log(28.))
        close(z["logq"][:, 0], preceding, "Uniform prior")
        for t in range(16):
            score, action = z["scores"][:, t], z["actions"][:, t]
            require(np.isneginf(score[mask]).all() and np.isfinite(score[~mask]).all(), "Illegal/nonfinite trajectory scores")
            np.testing.assert_array_equal(action, np.argmax(score, axis=1))
            require((~mask[np.arange(n), action]).all(), "Trajectory repeats a read")
            close(z["predicted_gains"][:, t], score[np.arange(n), action], "Saved selected scores")
            mask[np.arange(n), action] = True
            following = normalize(np.where(mask[:, None], likelihood, 0.).sum(axis=2))
            maximum["trajectory_posterior"] = max(maximum["trajectory_posterior"], close(z["logq"][:, t + 1], following, "Independent Gaussian trajectory"))
            gain = following[np.arange(n), y] - preceding[np.arange(n), y]
            maximum["trajectory_gain"] = max(maximum["trajectory_gain"], close(z["realized_gains"][:, t], gain, "Independent trajectory gain"))
            preceding = following
        close(z["full_logq"], full, "All-41 diagnostic endpoint")
        histories.append(z["logq"])
    path = directory / "shared_states.npz"
    z, meta = inputs.npz(path), inputs.json(path.with_suffix(".json"))
    require(meta["status"] == "complete" and meta["npz_sha256"] == sha(path)
            and meta["input_fingerprint"] == manifest["input_fingerprint"], "Shared-state provenance differs")
    np.testing.assert_array_equal(z["method_names"].astype(str), METHODS)
    source = np.repeat(np.arange(n), 7)
    budget = np.tile(BUDGETS, n)
    np.testing.assert_array_equal(z["source"], source)
    np.testing.assert_array_equal(z["budget"], budget)
    for key in ("y", "seed", "run_id", "fault_id"):
        np.testing.assert_array_equal(z[key], data[key][source])
    rng = np.random.default_rng(MASK_SEED)
    templates = np.stack([rng.permutation(41) for _ in range(8)])
    ids = np.asarray([int.from_bytes(hashlib.sha256(f"{MASK_SEED}|{int(seed)}".encode()).digest()[:8], "big") % 8 for seed in data["seed"]])
    mask = np.zeros((len(source), 41), bool)
    for i, (row, b) in enumerate(zip(source, budget)):
        mask[i, templates[ids[row], :b]] = True
    np.testing.assert_array_equal(z["mask_templates"], templates)
    np.testing.assert_array_equal(z["mask_template_id"], ids[source])
    np.testing.assert_array_equal(z["mask"], mask)
    np.testing.assert_array_equal(z["candidate_mask"], ~mask)
    close(z["observed_x"], np.where(mask, data["X"][source], np.nan), "Observed-only shared inputs")
    state_likelihood = likelihood[source]
    lq = normalize(np.where(mask[:, None], state_likelihood, 0.).sum(axis=2))
    maximum["shared_posterior"] = close(z["logq"], lq, "Independent shared posterior")
    close(z["q"], np.exp(lq), "Shared probability field")
    delta = state_likelihood[np.arange(len(source)), y[source]] - np.logaddexp.reduce(lq[:, :, None] + state_likelihood, axis=1)
    maximum["shared_gain"] = close(z["Delta"][~mask], delta[~mask], "Independent all-candidate realized gains")
    require(np.isneginf(z["scores"][mask]).all() and np.isfinite(z["scores"][~mask]).all(), "Bad saved shared scores")
    chosen = z["scores"].argmax(axis=1)
    np.testing.assert_array_equal(z["chosen"], chosen)
    np.testing.assert_array_equal(z["selected_channels"], chosen)
    gain = delta[np.arange(len(source))[:, None], chosen]
    close(z["selected_realized_gain"], gain, "Shared selected actual gains")
    residual = np.where((~mask)[:, :, None], z["scores"], 0.) - np.where(~mask, delta, 0.)[:, :, None]
    mse = np.square(residual).sum(axis=1) / (~mask).sum(axis=1)[:, None]
    mse[:, METHODS.index("Posterior_separation")] = np.nan
    close(z["candidate_mse"], mse, "Candidate mean squared errors")
    after_correct = ((lq[:, :, None] + state_likelihood).argmax(axis=1) == y[source, None]).astype(float)
    accuracy_delta = after_correct - (lq.argmax(axis=1) == y[source])[:, None]
    close(z["delta_accuracy"][~mask], accuracy_delta[~mask], "Immediate accuracy changes")
    report = {"sources": n, "methods": len(METHODS), "shared_states": len(source), "checks": maximum,
              "mask_reconstruction": "PASS: seed-only hashes, templates and nested prefixes", "full_endpoint": "PASS",
              "policy_scores_recomputed": False, "new_training": False}
    return data, np.stack(histories, axis=3), full, mse, gain, report


def independently_aggregate(data, history, full, state_mse, state_gain):
    n, m, y = len(data["y"]), len(METHODS), data["y"].astype(int)
    correct = (history.argmax(axis=2) == y[:, None, None]).astype(float) * 100
    nll = -history[np.arange(n)[:, None], np.arange(17)[None], y[:, None], :]
    values, balanced, sqrt = {}, {}, {}
    def add(metric, scope, value, balance, root=False):
        key = metric, scope
        values[key], balanced[key], sqrt[key] = value, balance, root
    for b in range(17):
        add("BAC", f"budget_{b}", correct[:, b], True)
        add("NLL", f"budget_{b}", nll[:, b], False)
    low = correct[:, [0, 1, 2, 4, 8]]
    add("BAC_AUC", "budgets_0_1_2_4_8", np.einsum("nbm,b->nm", low, np.asarray([.5, 1., 1.5, 3., 2.])) / 8, True)
    add("BAC_AUC", "all_budgets_0_to_16", (.5 * correct[:, 0] + correct[:, 1:16].sum(axis=1) + .5 * correct[:, 16]) / 16, True)
    add("NLL_AUC", "all_budgets_0_to_16", (.5 * nll[:, 0] + nll[:, 1:16].sum(axis=1) + .5 * nll[:, 16]) / 16, False)
    add("BAC", "full_41_channels", np.repeat(((full.argmax(axis=1) == y) * 100.)[:, None], m, axis=1), True)
    add("NLL", "full_41_channels", np.repeat((-full[np.arange(n), y])[:, None], m, axis=1), False)
    mse, gain = state_mse.reshape(n, 7, m), state_gain.reshape(n, 7, m)
    scopes = [("decision_t_lt_16", np.arange(6)), ("terminal_t_eq_16", np.asarray([6])), ("all_sampled_budgets", np.arange(7))]
    scopes.extend((f"budget_{b}", np.asarray([i])) for i, b in enumerate(BUDGETS))
    for scope, take in scopes:
        add("candidate_MSE", scope, mse[:, take].mean(axis=1), True)
        add("candidate_RMSE", scope, mse[:, take].mean(axis=1), True, True)
        add("selected_realized_gain", scope, gain[:, take].mean(axis=1), True)
    return values, balanced, sqrt


def verify_statistics(root, cohort, data, values, balanced, square_root, inputs):
    folder = root / "analysis" / cohort
    complete, summary = inputs.json(folder / "completion.json"), inputs.json(folder / "summary.json")
    require(complete["status"] == summary["status"] == "PASS", "Analysis incomplete")
    require(complete["summary_sha256"] == sha(folder / "summary.json"), "Analysis summary changed")
    inputs.assert_hashes(summary["inputs_sha256"])
    boot = inputs.npz(folder / "bootstrap_draws.npz")
    pairs, metrics = inputs.csv(folder / "paired_comparisons.csv"), inputs.csv(folder / "metrics.csv")
    keys = list(zip(boot["metric_names"].astype(str), boot["scopes"].astype(str)))
    require(len(keys) == len(values) and set(keys) == set(values), "Metric inventory differs")
    np.testing.assert_array_equal(boot["method_names"].astype(str), ALL_METHODS)
    y, n = data["y"].astype(int), len(data["y"])
    np.testing.assert_array_equal(boot["source_seeds"], data["seed"])
    np.testing.assert_array_equal(boot["y"], y)
    blocks = [np.flatnonzero(y == c) for c in range(28)]
    require(all(len(block) for block in blocks), "Missing frozen diagnosis class")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = np.concatenate([rng.choice(block, (REPEATS, len(block)), replace=True) for block in blocks], axis=1)
    seed_indices = rng.integers(0, 5, (REPEATS, 5), dtype=np.int32)
    np.testing.assert_array_equal(boot["indices"], indices)
    np.testing.assert_array_equal(boot["model_seed_indices"], seed_indices)
    require(int(boot["seed"]) == BOOTSTRAP_SEED, "Bootstrap seed differs")
    raw = np.stack([values[key] for key in keys], axis=2)
    raw_error = close(boot["original_run_metric_values"], raw, "Independent source-level metric values")
    class_weights = 1. / (28 * np.bincount(y)[y])
    balance_columns = np.asarray([balanced[key] for key in keys])
    root_columns = np.asarray([square_root[key] for key in keys])
    point = np.empty((12, len(keys)))
    precision = PrecisionAudit()
    initial = raw.mean(axis=0)
    initial[:, balance_columns] = np.einsum("n,nmk->mk", class_weights, raw[:, :, balance_columns])
    initial[:, root_columns] = np.sqrt(initial[:, root_columns])
    point[:11] = initial; point[11] = initial[6:11].mean(axis=0)
    point_error = close(boot["point_values"], point, "Independent point aggregation")
    weight_matrix = np.where(balance_columns[None], class_weights[:, None], 1. / n)
    point_bounds = np.empty_like(point)
    point_bounds[:11] = aggregation_bounds(boot["original_run_metric_values"], raw, weight_matrix,
                                           root_columns, boot["point_values"][:11], initial)
    point_bounds[11] = mean_bound(point_bounds[6:11], boot["point_values"][6:11], initial[6:11])
    draws = np.empty((REPEATS, 12, len(keys))); nested = np.empty_like(draws)
    draw_bounds, nested_bounds = np.empty_like(draws), np.empty_like(draws)
    for b, index in enumerate(indices):
        # Direct resampling, independent of the analyzer's count-matrix products.
        np.testing.assert_array_equal(np.bincount(y[index], minlength=28), np.bincount(y, minlength=28))
        resampled = raw[index]
        result = resampled.mean(axis=0)
        result[:, balance_columns] = np.einsum("n,nmk->mk", class_weights[index], resampled[:, :, balance_columns])
        result[:, root_columns] = np.sqrt(result[:, root_columns])
        draws[b, :11] = nested[b, :11] = result
        draws[b, 11] = result[6:11].mean(axis=0)
        nested[b, 11] = result[6:11][seed_indices[b]].mean(axis=0)
        bound = aggregation_bounds(boot["original_run_metric_values"][index], resampled, weight_matrix[index],
                                   root_columns, boot["conditional_source_draws"][b, :11], result)
        draw_bounds[b, :11] = nested_bounds[b, :11] = bound
        draw_bounds[b, 11] = mean_bound(bound[6:11], boot["conditional_source_draws"][b, 6:11], result[6:11])
        selected = seed_indices[b]
        nested_bounds[b, 11] = mean_bound(bound[6:11][selected], boot["conditional_source_draws"][b, 6:11][selected], result[6:11][selected])
    draw_error = close(boot["conditional_source_draws"], draws, "All source bootstrap draws")
    nested_error = close(boot["seed_source_draws"], nested, "All source/model-seed bootstrap draws")
    expected_keys = {(method, *key) for j, method in enumerate(ALL_METHODS) for k, key in enumerate(keys) if np.isfinite(point[j, k])}
    require({(row["method"], row["metric"], row["scope"]) for row in metrics} == expected_keys, "Metric CSV coverage differs")
    table_error = 0.
    for row in metrics:
        j, k = ALL_METHODS.index(row["method"]), keys.index((row["metric"], row["scope"]))
        expected = np.r_[point[j, k], np.percentile(draws[:, j, k], [2.5, 97.5]), np.percentile(nested[:, j, k], [2.5, 97.5])]
        actual = np.asarray([float(row[key]) for key in ("value", "source_ci_low", "source_ci_high", "seed_source_ci_low", "seed_source_ci_high")])
        bounds = np.r_[point_bounds[j, k],
            np.repeat(quantile_bound(draw_bounds[:, j, k], boot["conditional_source_draws"][:, j, k], draws[:, j, k]), 2),
            np.repeat(quantile_bound(nested_bounds[:, j, k], boot["seed_source_draws"][:, j, k], nested[:, j, k]), 2)]
        table_error = max(table_error, precision.check(actual, expected, bounds,
            metric=row["metric"], scope=row["scope"], statistic="point_and_marginal_intervals",
            operands_scale=np.max(np.abs(np.r_[point[j, k], draws[:, j, k], nested[:, j, k]])),
            context=f"{row['method']}: metric CSV value and intervals"))
        require(int(row["n_sources"]) == n and int(row["n_classes"]) == 28, "Metric source counts differ")
        if row["method"] == "DGR_seed_mean":
            old_values, new_values = boot["point_values"][6:11, k], point[6:11, k]
            # sd(v)=||P v||_2/sqrt(K-1), so its perturbation is bounded by
            # ||delta v||_2/sqrt(K-1), plus the two SD evaluations' roundoff.
            sd_bound = (np.linalg.norm(point_bounds[6:11, k]) / np.sqrt(4)
                        + sd_roundoff_bound(old_values) + sd_roundoff_bound(new_values))
            precision.check(float(row["between_seed_sd"]), new_values.std(ddof=1), sd_bound,
                metric=row["metric"], scope=row["scope"], statistic="between_seed_sd",
                operands_scale=np.max(np.abs(np.r_[old_values, new_values])), context="Training-seed spread")
    comparisons = [("CCG", "DGR_seed_mean"), ("CCG", "Global_OOF"), ("CCG", "kNN"), ("CCG", "Plug_in_EIG"),
                   ("CCG", "Posterior_separation"), ("CCG_deploy", "CCG"), ("DGR_seed_mean", "Global_OOF")]
    comparisons.extend(("CCG", f"DGR_seed_{seed}") for seed in range(2026112311, 2026112316))
    expected_pairs = {(left, right, *key) for left, right in comparisons for k, key in enumerate(keys)
                      if np.isfinite(point[ALL_METHODS.index(left), k]) and np.isfinite(point[ALL_METHODS.index(right), k])}
    require({(row["left"], row["right"], row["metric"], row["scope"]) for row in pairs} == expected_pairs, "Paired CSV coverage differs")
    for row in pairs:
        a, b, k = ALL_METHODS.index(row["left"]), ALL_METHODS.index(row["right"]), keys.index((row["metric"], row["scope"]))
        delta = point[a, k] - point[b, k]
        expected = np.r_[delta, np.percentile(draws[:, a, k] - draws[:, b, k], [2.5, 97.5]),
                         np.percentile(nested[:, a, k] - nested[:, b, k], [2.5, 97.5])]
        actual = np.asarray([float(row[key]) for key in ("difference", "source_ci_low", "source_ci_high", "seed_source_ci_low", "seed_source_ci_high")])
        delta_bound = subtraction_bound(point_bounds[a, k], point_bounds[b, k],
            boot["point_values"][a, k], boot["point_values"][b, k], point[a, k], point[b, k])
        conditional_bounds = subtraction_bound(draw_bounds[:, a, k], draw_bounds[:, b, k],
            boot["conditional_source_draws"][:, a, k], boot["conditional_source_draws"][:, b, k], draws[:, a, k], draws[:, b, k])
        nested_pair_bounds = subtraction_bound(nested_bounds[:, a, k], nested_bounds[:, b, k],
            boot["seed_source_draws"][:, a, k], boot["seed_source_draws"][:, b, k], nested[:, a, k], nested[:, b, k])
        bounds = np.r_[delta_bound,
            np.repeat(quantile_bound(conditional_bounds, boot["conditional_source_draws"][:, a, k] - boot["conditional_source_draws"][:, b, k], draws[:, a, k] - draws[:, b, k]), 2),
            np.repeat(quantile_bound(nested_pair_bounds, boot["seed_source_draws"][:, a, k] - boot["seed_source_draws"][:, b, k], nested[:, a, k] - nested[:, b, k]), 2)]
        table_error = max(table_error, precision.check(actual, expected, bounds,
            metric=row["metric"], scope=row["scope"], statistic="paired_difference_and_intervals",
            operands_scale=np.max(np.abs(np.r_[point[a, k], point[b, k], draws[:, [a, b], k].reshape(-1)])),
            context=f"{row['left']} minus {row['right']}: paired CSV values and intervals"))
        if point[b, k] != 0:
            denominator = abs(point[b, k]); denominator_bound = point_bounds[b, k]
            relative = 100 * delta / point[b, k]
            if denominator > denominator_bound:
                ratio_bound = 100 * (delta_bound / (denominator - denominator_bound)
                    + abs(delta) * denominator_bound / (denominator * (denominator - denominator_bound)))
                ratio_bound += gamma(5) * (abs(relative) + abs(float(row["relative_difference_percent"])))
                precision.check(float(row["relative_difference_percent"]), relative, ratio_bound,
                    metric=row["metric"], scope=row["scope"], statistic="relative_difference_percent",
                    operands_scale=denominator, context=f"{row['left']} minus {row['right']}: relative difference")
            else:
                close(float(row["relative_difference_percent"]), relative, "Relative difference with numerically unresolved denominator")
                precision.records.append({"metric": row["metric"], "scope": row["scope"], "statistic": "relative_denominator_warning",
                    "context": f"{row['left']} minus {row['right']}", "denominator": denominator,
                    "denominator_bound": float(denominator_bound), "within_numeric_resolution": [True],
                    "interpretation": "Relative improvement should not be interpreted when denominator is within its numerical bound"})
    return {"status": "PASS", "replicates": REPEATS, "metric_descriptors": len(keys), "metric_rows": len(metrics),
            "paired_rows": len(pairs), "max_raw_metric_error": raw_error, "max_point_error": point_error,
            "max_source_draw_error": draw_error, "max_seed_source_draw_error": nested_error,
            "max_CSV_value_or_interval_error": table_error, "bootstrap_indices_reproduced_from_seed": True,
            "all_metrics_and_all_pair_intervals_reconstructed": True,
            "precision_audit": {"float64_epsilon": EPS,
                "bound_derivation": "Source-level reconstruction differences plus gamma(2*N+4) rounded dot-product bounds; sqrt identity; SD projection norm inequality; subtraction error propagation; percentile sup-norm stability and interpolation roundoff",
                "conditional_scope": "Bounds condition on the independently checked source-level metric arrays; these are numerical reconstruction bounds, not statistical confidence intervals or measurement-error bounds",
                "BAC_and_BAC_AUC_tolerances_changed": False,
                "original_absolute_tolerance": 1e-7, "original_relative_tolerance": 1e-10,
                "maximum_observed_absolute_residual": max(max(r["observed_absolute_residual"]) for r in precision.records if "observed_absolute_residual" in r),
                "maximum_propagated_numeric_bound": max(max(r["propagated_numeric_bound"]) for r in precision.records if "propagated_numeric_bound" in r),
                "extended_tolerance_check_count": sum(r.get("extended_tolerance_used", False) for r in precision.records),
                "extended_checks": [r for r in precision.records if r.get("extended_tolerance_used")],
                "numerically_unresolved_paired_quantities": [r for r in precision.records if r["statistic"] in ("paired_difference_and_intervals", "relative_difference_percent", "relative_denominator_warning") and any(r["within_numeric_resolution"])],
                "interpretation": "Paired estimates or interval endpoints inside their propagated numerical bound must not be presented as numerically resolved improvements; statistical uncertainty remains a separate check",
                "records": precision.records}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--cohort", choices=["mode1_mag50", "mode2_mag100"], required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--evaluation-only", action="store_true", help="Verify state/trajectory outputs before statistical analysis")
    args = p.parse_args(); root, project = args.root.resolve(), args.project_root.resolve()
    require(platform.system() == "Linux" and root.is_relative_to(Path(__file__).resolve().parents[3])
            and project.is_relative_to(Path(__file__).resolve().parents[3]), "Server-only numerical verification")
    label = "training_smoke" if args.smoke else args.cohort + ("_evaluation" if args.evaluation_only else "")
    output = root / "verification" / f"{label}.json"
    require(not output.exists(), "Prior verification report must be preserved")
    started = time.perf_counter()
    # Only this explicitly named preflight source may be resolved to its saved
    # historical script. Formal results and every other input require exact
    # current-path agreement with the original manifest.
    archives = {str((root / "scripts/evaluate_conditions.py").resolve()): root / "smoke/training/evaluate_conditions_smoke.py"} if args.smoke else {}
    inputs = Inputs(archives)
    inputs.track(Path(__file__))
    original_verifier = root / "scripts/verify_conditions.py"
    prior_mode1_report = root / "verification/mode1_mag50.json"
    preserved = {}
    for prior in (original_verifier, prior_mode1_report):
        if prior.is_file():
            preserved[str(prior)] = sha(inputs.track(prior))
    data, history, full, mse, gain, state_report = verify_state_artifacts(root, project, args.cohort, args.smoke, inputs)
    statistical_report = {"status": "not_requested", "reason": "Training smoke or evaluation-only stage"}
    if not args.smoke and not args.evaluation_only:
        values, balanced, square_root = independently_aggregate(data, history, full, mse, gain)
        statistical_report = verify_statistics(root, args.cohort, data, values, balanced, square_root, inputs)
    require(all(sha(path) == value for path, value in inputs.hashes.items()), "An input changed during verification")
    report = {"status": "PASS", "cohort": label, "state_artifacts": state_report, "statistics": statistical_report,
              "runtime_seconds": time.perf_counter() - started, "utc": datetime.now(timezone.utc).isoformat(),
              "independence": "NumPy reconstruction; imports no evaluator/analyzer/policy code; no scoring or model fitting",
              "prior_verifier_and_Mode1_report_preserved": preserved,
              "inputs_sha256": inputs.hashes, "historical_script_mappings": inputs.historical_script_mappings,
              "inputs_unchanged": True, "command": [sys.executable, *sys.argv]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False); f.write("\n")
    print(json.dumps({"status": "PASS", "report": str(output), "seconds": report["runtime_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
