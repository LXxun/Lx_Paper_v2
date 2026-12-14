#!/usr/bin/env python3
"""Shared-state acquisition-gain validation against the actual dynamic SCM.

All graphs, training runs and query runs are newly generated. A fixed member-0
mechanism classifier is evaluated in each clean/perturbed condition. The
oracle integrates the true conditional generator, not a query's known label
or amplitude. This script never changes earlier experiment artifacts.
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
import scm_generate as scm

VERSION = "shared_state_mechanism_gain_v1"
GRAPH_SEEDS = [2026111801, 2026111802, 2026111803]
STATE_NAMESPACE = 306
MASK_NAMESPACE = 307
OOF_NAMESPACE = 308
MC_NAMESPACE = 309
BUDGETS = [0, 1, 2, 4, 8]
METHODS = ["ccg", "oof_global", "insample_contextual", "plugin_eig",
           "knn_empirical_gain", "posterior_mean_separation"]
H = 0.5
KAPPA = 8.0
KNN_K = 40
ORACLE_TOLERANCE = 0.002
NEGATIVE_TOLERANCE = ORACLE_TOLERANCE


def utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def normal_rule(order):
    """Nodes and probability weights for a standard normal variable."""
    from scipy.special import roots_hermitenorm
    nodes, weights = roots_hermitenorm(order)
    return nodes, weights / np.sqrt(2 * np.pi)


def exact_feature_distribution(a):
    """Return finite-horizon amplitude-one means and innovation covariance.

    The state starts at zero before the same 64 burn-in updates used by
    generate_run. The covariance recursion tracks the state and accumulated
    feature-window sum, retaining all temporal and cross-channel covariance.
    """
    d = len(a)
    covariance = np.zeros((d, d))
    cross = np.zeros_like(covariance)  # Cov(current state, accumulated sum)
    sum_covariance = np.zeros_like(covariance)
    window_start = scm.BURN_IN + scm.FEATURE_START
    total_updates = scm.BURN_IN + scm.LENGTH
    for update in range(total_updates):
        covariance = a @ covariance @ a.T + scm.NOISE_SD ** 2 * np.eye(d)
        cross = a @ cross
        if update >= window_start:
            sum_covariance += covariance + cross + cross.T
            cross += covariance
    width = scm.LENGTH - scm.FEATURE_START
    feature_covariance = sum_covariance / width ** 2
    feature_covariance = (feature_covariance + feature_covariance.T) / 2
    means = np.stack([scm.expected_feature(a, np.eye(d)[c]) for c in range(scm.CLASSES)])
    if np.linalg.eigvalsh(feature_covariance).min() <= 0:
        raise RuntimeError("True finite-horizon feature covariance is not positive definite")
    return means, feature_covariance


class ConditionalOracle:
    """True P(c, amplitude, Xj | observed values) with adaptive GH integration."""

    def __init__(self, truth_means, truth_covariance, amplitude_log_sd=scm.AMPLITUDE_LOG_SD):
        self.means = np.asarray(truth_means, dtype=float)
        self.cov = np.asarray(truth_covariance, dtype=float)
        self.c, self.d = self.means.shape
        self.log_sd = float(amplitude_log_sd)
        self.log_mean = -0.5 * self.log_sd ** 2
        self._rule_cache = {}
        self._geometry_cache = {}

    def rule(self, order):
        if order not in self._rule_cache:
            self._rule_cache[order] = normal_rule(order)
        return self._rule_cache[order]

    def geometry(self, mask):
        key = tuple(np.flatnonzero(mask).tolist())
        if key not in self._geometry_cache:
            selected = np.asarray(key, dtype=int)
            if len(selected):
                ss = self.cov[np.ix_(selected, selected)]
                inv_ss = np.linalg.inv(ss)
                slope = self.cov[:, selected] @ inv_ss
                variance = np.diag(self.cov) - np.einsum("ij,ji->i", slope, self.cov[selected, :])
                sign, logdet = np.linalg.slogdet(ss)
                if sign != 1:
                    raise RuntimeError("Observed true covariance is not positive definite")
            else:
                inv_ss = np.empty((0, 0))
                slope = np.empty((self.d, 0))
                variance = np.diag(self.cov).copy()
                logdet = 0.0
            self._geometry_cache[key] = (selected, inv_ss, slope, variance, logdet)
        return self._geometry_cache[key]

    def proposal(self, observed, mask):
        """Class-specific Laplace proposals for log-amplitude integration.

        A proposal changes only numerical integration coordinates. The exact
        prior/proposal density ratio remains in every quadrature/MC weight.
        """
        from scipy.optimize import minimize_scalar
        observed = np.asarray(observed, dtype=float)
        mask = np.asarray(mask)
        if mask.dtype != np.dtype(bool) or observed.shape != (self.d,) or mask.shape != (self.d,):
            raise ValueError("Oracle requires one [D] observation and boolean mask")
        if not np.isfinite(observed[mask]).all() or not np.isnan(observed[~mask]).all():
            raise ValueError("Oracle receives observed values only; unread entries must be NaN")
        selected, inv_ss, slope, variance, logdet = self.geometry(mask)
        x = observed[selected]
        m = self.means[:, selected]
        alpha = np.einsum("ci,ij,cj->c", m, inv_ss, m)
        beta = m @ inv_ss @ x
        constant = -0.5 * (len(selected) * np.log(2 * np.pi) + logdet + x @ inv_ss @ x)
        centers = np.full(self.c, self.log_mean)
        scales = np.full(self.c, self.log_sd)
        if len(selected):
            for cls in range(self.c):
                def objective(z):
                    amplitude = np.exp(z)
                    return (0.5 * ((z - self.log_mean) / self.log_sd) ** 2 +
                            0.5 * alpha[cls] * amplitude ** 2 - beta[cls] * amplitude)
                optimized = minimize_scalar(objective, method="bounded",
                    bounds=(self.log_mean - 12 * self.log_sd, self.log_mean + 12 * self.log_sd),
                    options={"xatol": 1e-11})
                if not optimized.success:
                    raise RuntimeError("Conditional amplitude proposal optimization failed")
                center = optimized.x
                amplitude = np.exp(center)
                curvature = (1 / self.log_sd ** 2 + 2 * alpha[cls] * amplitude ** 2 -
                             beta[cls] * amplitude)
                if curvature <= 0:
                    raise RuntimeError("Conditional amplitude proposal has nonpositive curvature")
                centers[cls], scales[cls] = center, 1 / np.sqrt(curvature)
        return {"selected": selected, "slope": slope, "variance": variance,
                "alpha": alpha, "beta": beta, "constant": constant,
                "centers": centers, "scales": scales, "observed_values": x}

    def log_importance(self, z, proposal):
        """Prior density times evidence likelihood divided by proposal density."""
        amplitude = np.exp(z)
        log_prior = -0.5 * ((z - self.log_mean) / self.log_sd) ** 2 - np.log(self.log_sd)
        log_proposal = (-0.5 * ((z - proposal["centers"][:, None]) /
                               proposal["scales"][:, None]) ** 2 -
                        np.log(proposal["scales"][:, None]))
        log_likelihood = (proposal["constant"] + proposal["beta"][:, None] * amplitude -
                          0.5 * proposal["alpha"][:, None] * amplitude ** 2)
        return log_prior + log_likelihood - log_proposal - np.log(self.c)

    def posterior_components(self, observed, mask, amplitude_nodes=128):
        proposal = self.proposal(observed, mask)
        nodes, weights = self.rule(amplitude_nodes)
        z = proposal["centers"][:, None] + proposal["scales"][:, None] * nodes[None, :]
        with np.errstate(divide="ignore"):
            logweights = self.log_importance(z, proposal) + np.log(weights)[None, :]
        logweights -= core.logsumexp(logweights, axis=(0, 1))
        return np.exp(z), np.exp(logweights), proposal

    @staticmethod
    def diagnostic_gain(points, logq, means, variances, channel):
        """Last input axis before the diagnostic-class axis is arbitrary."""
        ell = -0.5 * (np.log(2 * np.pi * variances[:, channel]) +
                      (points[..., None] - means[:, channel]) ** 2 / variances[:, channel])
        denominator = core.logsumexp(ell + logq, axis=-1)
        return ell, denominator

    def gains(self, logq, observed, mask, diagnostic_means, diagnostic_variances,
              amplitude_nodes=128, noise_nodes=128):
        logq = core.log_softmax(np.asarray(logq, dtype=float)[None, :])[0]
        amplitudes, component_weights, proposal = self.posterior_components(observed, mask, amplitude_nodes)
        noise, noise_weights = self.rule(noise_nodes)
        result = np.full(self.d, np.nan)
        for j in np.flatnonzero(~mask):
            conditional_offset = proposal["slope"][j] @ proposal["observed_values"]
            conditional_scale = (self.means[:, j] -
                                 self.means[:, proposal["selected"]] @ proposal["slope"][j])
            variance = proposal["variance"][j]
            if variance <= 0:
                raise RuntimeError("Unread conditional variance is not positive")
            conditional_mean = conditional_offset + conditional_scale[:, None] * amplitudes
            points = conditional_mean[:, :, None] + np.sqrt(variance) * noise[None, None, :]
            ell, denominator = self.diagnostic_gain(points, logq, diagnostic_means, diagnostic_variances, j)
            true_ell = np.stack([ell[c, :, :, c] for c in range(self.c)])
            result[j] = np.sum(component_weights[:, :, None] * noise_weights[None, None, :] *
                               (true_ell - denominator))
        return result, component_weights.sum(axis=1)

    def monte_carlo_gain(self, logq, observed, mask, diagnostic_means,
                         diagnostic_variances, channels, seed, draws_per_class=16384):
        """Independent random importance integration of the same exact target.

        Samples are continuous log-amplitudes and independent Gaussian noise,
        not samples of the GH nodes. SE uses the stratified ratio-estimator
        influence function, conditional on the proposal computed from x_S.
        """
        proposal = self.proposal(observed, mask)
        rng = np.random.default_rng(seed)
        z = (proposal["centers"][:, None] + proposal["scales"][:, None] *
             rng.normal(size=(self.c, draws_per_class)))
        logweight = self.log_importance(z, proposal)
        weight = np.exp(logweight - np.max(logweight))
        normalized = weight / weight.sum()
        amplitudes = np.exp(z)
        logq = core.log_softmax(np.asarray(logq)[None, :])[0]
        output = []
        for j in channels:
            offset = proposal["slope"][j] @ proposal["observed_values"]
            slope = self.means[:, j] - self.means[:, proposal["selected"]] @ proposal["slope"][j]
            points = (offset + slope[:, None] * amplitudes +
                      np.sqrt(proposal["variance"][j]) * rng.normal(size=amplitudes.shape))
            ell, denominator = self.diagnostic_gain(points, logq, diagnostic_means, diagnostic_variances, j)
            true_ell = np.stack([ell[c, :, c] for c in range(self.c)])
            gain = true_ell - denominator
            estimate = float(np.sum(normalized * gain))
            influence = weight * (gain - estimate)
            standard_error = float(np.sqrt(draws_per_class * influence.var(axis=1, ddof=1).sum()) / weight.sum())
            output.append({"channel": int(j), "estimate": estimate, "standard_error": standard_error})
        return {"seed": int(seed), "draws_per_class": draws_per_class,
                "effective_sample_size": float(1 / np.square(normalized).sum()), "channels": output}


def stratified_folds(labels, n_folds, seed):
    rng = np.random.default_rng(seed)
    fold_ids = np.full(len(labels), -1, dtype=np.int16)
    for cls in np.unique(labels):
        indices = np.flatnonzero(labels == cls)
        rng.shuffle(indices)
        for fold, held in enumerate(np.array_split(indices, n_folds)):
            fold_ids[held] = fold
    return fold_ids


def fit_mechanism_banks(a, graph_seed, train, normal, n_folds=5):
    masks_clean, masks_perturbed, edits = scm.make_masks(a, graph_seed)
    full, full_metadata = scm.fit_ensembles(train["trajectories"], train["y"], normal["trajectories"],
                                          masks_clean, masks_perturbed, graph_seed)
    fold_seed = scm.child_seed(graph_seed, OOF_NAMESPACE)
    fold_ids = stratified_folds(train["y"], n_folds, fold_seed)
    oof = {q: np.empty((len(train["y"]), scm.CLASSES, scm.CHANNELS)) for q in ("clean", "perturbed")}
    fold_models = {q: {k: [] for k in ("A", "b", "mu", "var")} for q in ("clean", "perturbed")}
    folds = []
    for fold in range(n_folds):
        held = np.flatnonzero(fold_ids == fold)
        fitted = np.flatnonzero(fold_ids != fold)
        models, metadata = scm.fit_ensembles(train["trajectories"][fitted], train["y"][fitted],
                                             normal["trajectories"], masks_clean, masks_perturbed, graph_seed)
        for quality in ("clean", "perturbed"):
            mu, var = models[f"mu_{quality}"][0], models[f"var_{quality}"][0]
            oof[quality][held] = core.likelihood_terms(train["x"][held], mu, var)
            for name, key in (("A", "model_A"), ("b", "model_b"), ("mu", "mu"), ("var", "var")):
                fold_models[quality][name].append(models[f"{key}_{quality}"][0])
        folds.append({"fold": fold, "fit_fault_rows": fitted.tolist(), "heldout_fault_rows": held.tolist(),
                      "fit_fault_run_ids": train["run_ids"][fitted].tolist(),
                      "heldout_fault_run_ids": train["run_ids"][held].tolist(),
                      "all_normal_train_rows_shared": len(normal["trajectories"]),
                      "fit_metadata": metadata,
                      "heldout_fault_trajectories_excluded_including_prefault": True})
    banks, arrays = {}, dict(full)
    for quality in ("clean", "perturbed"):
        banks[quality] = {"X": train["x"], "y": train["y"],
                          "means": full[f"mu_{quality}"][0], "variances": full[f"var_{quality}"][0],
                          "oof_terms": oof[quality]}
        arrays[f"oof_terms_{quality}"] = oof[quality]
        for key, values in fold_models[quality].items():
            arrays[f"fold_member0_{key}_{quality}"] = np.stack(values)
    arrays["fold_ids"] = fold_ids
    return banks, arrays, {"fold_seed": fold_seed, "n_folds": n_folds, "folds": folds,
                          "fixed_member": 0, "full_fit_metadata": full_metadata, "graph_edits": edits}


def generate_state_sources(a, graph_seed, runs_per_class):
    records = []
    for cls in range(scm.CLASSES):
        for run in range(runs_per_class):
            seed = scm.child_seed(graph_seed, STATE_NAMESPACE, cls, run)
            trajectory, amplitude = scm.generate_run(a, seed, cls)
            records.append((trajectory[scm.FEATURE_START:].mean(axis=0), cls, seed, amplitude))
    x = np.stack([r[0] for r in records])
    y = np.array([r[1] for r in records], dtype=np.int16)
    run_seeds = np.array([r[2] for r in records], dtype=np.uint64)
    amplitudes = np.array([r[3] for r in records])
    source_rows, masks = [], []
    for row in range(len(x)):
        for slot in (0, 1):
            budget = BUDGETS[(row + 2 * slot) % len(BUDGETS)]
            rng = np.random.default_rng(scm.child_seed(graph_seed, MASK_NAMESPACE, row, slot))
            mask = np.zeros(scm.CHANNELS, dtype=bool)
            mask[rng.choice(scm.CHANNELS, size=budget, replace=False)] = True
            masks.append(mask)
            source_rows.append(row)
    return {"x": x, "y": y, "run_seeds": run_seeds, "amplitudes": amplitudes,
            "source_rows": np.array(source_rows, dtype=np.int32), "masks": np.stack(masks)}


def observed_posteriors(x, masks, means, variances):
    terms = core.likelihood_terms(x, means, variances)
    return core.log_softmax((terms * masks[:, None, :]).sum(axis=2) - np.log(len(means)))


def plugin_scores(logq, masks, means, variances, nodes=128):
    z, weights = normal_rule(nodes)
    result = np.full(masks.shape, -np.inf)
    c, d = means.shape
    for j in range(d):
        active = np.flatnonzero(~masks[:, j])
        if not len(active):
            continue
        points = means[:, j, None] + np.sqrt(variances[:, j, None]) * z[None, :]
        ell = -0.5 * (np.log(2 * np.pi * variances[:, j])[None, None, :] +
                      (points[:, :, None] - means[:, j][None, None, :]) ** 2 /
                      variances[:, j][None, None, :])
        denominator = core.logsumexp(logq[active, None, None, :] + ell[None, :, :, :], axis=3)
        own = np.stack([ell[cls, :, cls] for cls in range(c)])
        result[active, j] = np.sum(np.exp(logq[active])[:, :, None] * weights[None, None, :] *
                                   (own[None, :, :] - denominator), axis=(1, 2))
    return result


def standardized_controls(bank, insample, observed):
    """Train-only coordinates for KNN distances and mean-separation control.

    Likelihood terms remain in their native SCM units. Their class-independent
    density Jacobian cancels in every diagnostic log-score gain.
    """
    center = bank["X"].mean(axis=0)
    scale = bank["X"].std(axis=0, ddof=0)
    scale = np.where(scale > 0, scale, 1.0)
    reference = {k: v for k, v in insample.items() if not k.startswith("_")}
    reference["X"] = (bank["X"] - center) / scale
    return reference, (observed - center) / scale, (bank["means"] - center) / scale, center, scale


def score_methods(logq, observed, masks, bank, device="cpu", plugin_nodes=128):
    from run_reliability_v1 import knn_empirical_scores
    insample = {k: v for k, v in bank.items() if not k.startswith("_")}
    insample["oof_terms"] = core.likelihood_terms(bank["X"], bank["means"], bank["variances"])
    result = {}
    result["ccg"] = core.scores(logq, observed, masks, bank, "contextual", H, KAPPA, device=device)
    result["oof_global"] = core.scores(logq, observed, masks, bank, "global", H, KAPPA, device=device)
    result["insample_contextual"] = core.scores(logq, observed, masks, insample, "contextual", H, KAPPA, device=device)
    result["plugin_eig"] = plugin_scores(logq, masks, bank["means"], bank["variances"], plugin_nodes)
    knn_reference, standardized_observed, standardized_means, _, _ = standardized_controls(bank, insample, observed)
    result["knn_empirical_gain"] = knn_empirical_scores(logq, standardized_observed, masks, knn_reference,
                                                       min(KNN_K, len(bank["X"])), device)
    posterior = np.exp(logq)
    separation = posterior @ standardized_means ** 2 - (posterior @ standardized_means) ** 2
    separation[masks] = -np.inf
    result["posterior_mean_separation"] = separation
    return result


def training_audit_states(bank):
    # Four classes, each at low and high context sizes. No evaluation states.
    rows = np.array([np.flatnonzero(bank["y"] == c)[0] for c in range(scm.CLASSES)])
    source = np.repeat(rows, 3)
    masks = np.zeros((len(source), scm.CHANNELS), dtype=bool)
    for i in range(len(source)):
        count = (0, 2, 8)[i % 3]
        masks[i, np.arange(count)] = True
    x = bank["X"][source]
    obs = np.where(masks, x, np.nan)
    return source, masks, obs, observed_posteriors(x, masks, bank["means"], bank["variances"])


def audit_oracle(oracle, bank, graph_seed, quality):
    source, masks, obs, logq = training_audit_states(bank)
    values = {}
    combinations = [(32, 128), (64, 128), (128, 128), (128, 32), (128, 64)]
    for amp, noise in combinations:
        values[(amp, noise)] = np.stack([oracle.gains(q, x, m, bank["means"], bank["variances"], amp, noise)[0]
                                         for q, x, m in zip(logq, obs, masks)])
    comparison = []
    for axis, lo, hi in (("amplitude", (32, 128), (64, 128)),
                          ("amplitude", (64, 128), (128, 128)),
                          ("noise", (128, 32), (128, 64)),
                          ("noise", (128, 64), (128, 128))):
        comparison.append({"axis": axis, "lower": list(lo), "higher": list(hi),
                           "max_absolute_gain_difference": float(np.nanmax(np.abs(values[lo] - values[hi])))})
    amp_nodes = noise_nodes = 128
    if comparison[1]["max_absolute_gain_difference"] > ORACLE_TOLERANCE:
        values[(256, 128)] = np.stack([oracle.gains(q, x, m, bank["means"], bank["variances"], 256, 128)[0]
                                       for q, x, m in zip(logq, obs, masks)])
        error = float(np.nanmax(np.abs(values[(256, 128)] - values[(128, 128)])))
        comparison.append({"axis": "amplitude", "lower": [128, 128], "higher": [256, 128],
                           "max_absolute_gain_difference": error})
        amp_nodes = 256
    if comparison[3]["max_absolute_gain_difference"] > ORACLE_TOLERANCE:
        values[(128, 256)] = np.stack([oracle.gains(q, x, m, bank["means"], bank["variances"], 128, 256)[0]
                                       for q, x, m in zip(logq, obs, masks)])
        error = float(np.nanmax(np.abs(values[(128, 256)] - values[(128, 128)])))
        comparison.append({"axis": "noise", "lower": [128, 128], "higher": [128, 256],
                           "max_absolute_gain_difference": error})
        noise_nodes = 256
    def evaluated(amplitude_order, noise_order):
        key = (amplitude_order, noise_order)
        if key not in values:
            values[key] = np.stack([oracle.gains(q, x, m, bank["means"], bank["variances"], *key)[0]
                                    for q, x, m in zip(logq, obs, masks)])
        return values[key]
    # Close both coordinate checks at the FINAL opposite-axis order. If one
    # refinement exposes an interaction, the other can increase to 256 too.
    converged = False
    for refinement in range(3):
        final_values = evaluated(amp_nodes, noise_nodes)
        errors = {}
        for axis, lower in (("amplitude", (amp_nodes // 2, noise_nodes)),
                            ("noise", (amp_nodes, noise_nodes // 2))):
            errors[axis] = float(np.nanmax(np.abs(final_values - evaluated(*lower))))
            comparison.append({"axis": axis, "stage": "final_coordinate_check", "refinement": refinement,
                               "lower": list(lower), "higher": [amp_nodes, noise_nodes],
                               "max_absolute_gain_difference": errors[axis]})
        converged = max(errors.values()) <= ORACLE_TOLERANCE
        if converged:
            break
        previous = amp_nodes, noise_nodes
        if errors["amplitude"] > ORACLE_TOLERANCE:
            amp_nodes = 256
        if errors["noise"] > ORACLE_TOLERANCE:
            noise_nodes = 256
        if previous == (amp_nodes, noise_nodes):
            break
    # Plugin integration has its own model target, so audit that independently.
    plugin_previous = plugin_scores(logq, masks, bank["means"], bank["variances"], 64)
    plugin_nodes, plugin_errors = 128, []
    for order in (128, 256, 512, 1024):
        plugin_current = plugin_scores(logq, masks, bank["means"], bank["variances"], order)
        error = float(np.max(np.abs(plugin_current[~masks] - plugin_previous[~masks])))
        plugin_errors.append({"higher_order": order, "max_absolute_gain_difference": error})
        plugin_nodes = order
        if error <= ORACLE_TOLERANCE:
            break
        plugin_previous = plugin_current
    mc_checks = []
    for audit_row in (0, len(source) - 1):
        channels = np.flatnonzero(~masks[audit_row])[:2]
        mc = oracle.monte_carlo_gain(logq[audit_row], obs[audit_row], masks[audit_row],
                 bank["means"], bank["variances"], channels,
                 scm.child_seed(graph_seed, MC_NAMESPACE, 0 if quality == "clean" else 1, audit_row))
        for row in mc["channels"]:
            exact = final_values[audit_row, row["channel"]]
            row.update({"quadrature_gain": exact, "absolute_difference": abs(exact - row["estimate"]),
                        "tolerance": 5 * row["standard_error"] + 0.005,
                        "passed": abs(exact - row["estimate"]) <= 5 * row["standard_error"] + 0.005})
        mc.update({"training_audit_row": audit_row, "source_training_row": int(source[audit_row])})
        mc_checks.append(mc)
    passed = converged and plugin_errors[-1]["max_absolute_gain_difference"] <= ORACLE_TOLERANCE
    passed &= all(r["passed"] for check in mc_checks for r in check["channels"])
    return {"passed": bool(passed), "scope": "training states only, before new-state evaluation",
            "source_training_rows": source, "masks": masks.astype(int), "logq": logq,
            "amplitude_integration": "adaptive proposal GH with exact prior/proposal density ratio",
            "oracle_tolerance_nats": ORACLE_TOLERANCE, "comparisons": comparison,
            "selected_amplitude_nodes": amp_nodes, "selected_noise_nodes": noise_nodes,
            "plugin_audit": plugin_errors, "selected_plugin_nodes": plugin_nodes,
            "independent_random_importance_checks": mc_checks,
            "final_training_oracle_gains": final_values}


def summarize_condition(scores_by_method, oracle_gains, logq, masks, state_y, source_rows):
    from scipy.stats import rankdata
    predicted = np.argmax(logq, axis=1)
    confidence = np.exp(logq).max(axis=1)
    wrong_confident = (confidence >= 0.8) & (predicted != state_y)
    best = np.nanmax(oracle_gains, axis=1)
    rows, per_method = [], {}
    for method, score in scores_by_method.items():
        selected = np.argmax(score, axis=1)
        chosen_gain = oracle_gains[np.arange(len(score)), selected]
        regrets = best - chosen_gain
        state_mae = np.full(len(score), np.nan)
        state_mse = np.full(len(score), np.nan)
        correlations = np.full(len(score), np.nan)
        for state in range(len(score)):
            valid = ~masks[state]
            predicted_rank = rankdata(score[state, valid])
            true_rank = rankdata(oracle_gains[state, valid])
            if np.std(predicted_rank) > 0 and np.std(true_rank) > 0:
                correlations[state] = np.corrcoef(predicted_rank, true_rank)[0, 1]
            if method != "posterior_mean_separation":
                error = score[state, valid] - oracle_gains[state, valid]
                state_mae[state] = np.mean(np.abs(error))
                state_mse[state] = np.mean(error ** 2)
            rows.append({"state": state, "source_run": int(source_rows[state]), "method": method,
                         "budget": int(masks[state].sum()), "true_class": int(state_y[state]),
                         "diagnostic_class": int(predicted[state]), "diagnostic_confidence": confidence[state],
                         "high_confidence_wrong": bool(wrong_confident[state]),
                         "selected_channel": int(selected[state]), "selected_oracle_gain": chosen_gain[state],
                         "best_oracle_gain": best[state], "selection_regret": regrets[state],
                         "selected_negative_gain": bool(chosen_gain[state] < -NEGATIVE_TOLERANCE),
                         "selected_raw_negative_gain": bool(chosen_gain[state] < 0),
                         "selected_near_zero_gain": bool(abs(chosen_gain[state]) <= ORACLE_TOLERANCE),
                         "state_candidate_mae": state_mae[state], "state_candidate_mse": state_mse[state],
                         "state_rank_spearman": correlations[state]})
        per_method[method] = {"chosen_gain": chosen_gain, "regret": regrets, "state_mae": state_mae,
                              "state_mse": state_mse, "spearman": correlations}
    strata = {"all": np.ones(len(logq), dtype=bool), "high_confidence_wrong": wrong_confident,
              "diagnostic_correct": predicted == state_y}
    strata.update({f"budget_{b}": masks.sum(axis=1) == b for b in BUDGETS})
    summaries = {}
    for name, chosen in strata.items():
        summaries[name] = {"states": int(chosen.sum()), "source_runs": int(len(np.unique(source_rows[chosen]))),
                           "methods": {}}
        for method, values in per_method.items():
            summary = {}
            if chosen.any():
                summary.update({"mean_selection_regret": float(values["regret"][chosen].mean()),
                                "mean_selected_oracle_gain": float(values["chosen_gain"][chosen].mean()),
                                "negative_gain_selection_rate": float((values["chosen_gain"][chosen] < -NEGATIVE_TOLERANCE).mean()),
                                "raw_negative_gain_selection_rate": float((values["chosen_gain"][chosen] < 0).mean()),
                                "near_zero_gain_selection_rate": float((np.abs(values["chosen_gain"][chosen]) <= ORACLE_TOLERANCE).mean()),
                                "mean_rank_spearman": float(np.nanmean(values["spearman"][chosen]))})
                if method != "posterior_mean_separation":
                    summary.update({"state_equal_weight_candidate_mae": float(values["state_mae"][chosen].mean()),
                                    "state_equal_weight_candidate_rmse": float(np.sqrt(values["state_mse"][chosen].mean()))})
            summaries[name]["methods"][method] = summary
    return rows, summaries, per_method


def bootstrap_regret(per_method, source_rows, source_y, seed, draws=2000):
    """Each resampled run retains both of its predefined observed states."""
    rng = np.random.default_rng(seed)
    clusters = [np.flatnonzero(source_rows == row) for row in range(len(source_y))]
    ccg = np.array([per_method["ccg"]["regret"][ids].mean() for ids in clusters])
    samples = [rng.choice(np.flatnonzero(source_y == cls),
                         size=(draws, np.sum(source_y == cls)), replace=True)
               for cls in np.unique(source_y)]
    output = {}
    for method in METHODS:
        if method == "ccg":
            continue
        baseline = np.array([per_method[method]["regret"][ids].mean() for ids in clusters])
        improvement = baseline - ccg
        values = np.stack([improvement[ids].mean(axis=1) for ids in samples]).mean(axis=0)
        output[method] = {"mean_regret_reduction_baseline_minus_ccg": float(improvement.mean()),
                          "percentile_95_ci": np.percentile(values, [2.5, 97.5]).tolist()}
    return {"draws": draws, "seed": int(seed), "unit": "source run, retaining both observed states",
            "sampling": "within true fault class; paired methods; condition-specific fixed fitted models",
            "comparisons": output}


def write_csv(path, records):
    if not records:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(json_safe(record) for record in records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-file", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=GRAPH_SEEDS)
    parser.add_argument("--train-per-class", type=int, default=120)
    parser.add_argument("--state-runs-per-class", type=int, default=40)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    started = time.perf_counter()
    project, output = args.project_root.resolve(), args.output_dir.resolve()
    if not output.is_relative_to(project):
        raise ValueError("Output must remain inside the authorized project")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("A new, empty result directory is required")
    if args.train_per_class < 5 or args.state_runs_per_class < 5 or args.state_runs_per_class % 5:
        raise ValueError("At least five training runs/class; state runs/class a positive multiple of five")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.protocol_file, output / "protocol_frozen_before_run.md")
    folder = Path(__file__).resolve().parent
    source_hashes = {name: sha(folder / name) for name in
                     (Path(__file__).name, "scm_generate.py", "reliability_core.py", "run_reliability_v1.py")}
    import scipy
    environment = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                   "device_for_empirical_scores": args.device, "oracle_device": "CPU float64"}
    if args.device not in ("cpu", "numpy"):
        import torch
        torch.set_num_threads(2)
        if args.device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(0.2, args.device)
        environment.update({"torch": torch.__version__, "cuda_runtime": torch.version.cuda})
    configuration = {"version": VERSION, "started_utc": utc(), "graph_seeds": args.seeds,
        "train_per_class": args.train_per_class, "normal_train_runs": scm.NORMAL_TRAIN_RUNS,
        "state_runs_per_class": args.state_runs_per_class, "states_per_source_run": 2,
        "budgets": BUDGETS, "fixed_diagnostic_member": 0, "h": H, "kappa": KAPPA, "knn_k": KNN_K,
        "comparison_coordinates": "KNN distances and posterior mean separation use full-training mean/std; native likelihoods unchanged",
        "folds": 5, "state_namespace": STATE_NAMESPACE, "mask_namespace": MASK_NAMESPACE,
        "oof_namespace": OOF_NAMESPACE, "mc_namespace": MC_NAMESPACE, "methods": METHODS,
        "high_confidence_wrong": "max q>=0.8 and argmax q != known generated label, analysis only",
        "negative_gain_tolerance": NEGATIVE_TOLERANCE, "oracle_tolerance_nats": ORACLE_TOLERANCE,
        "source_sha256": source_hashes, "protocol_sha256": sha(args.protocol_file), "environment": environment}
    dump(output / "configuration_frozen_before_run.json", configuration)
    all_summaries, all_state_metrics, all_candidates, all_checks = [], [], [], []
    for seed in args.seeds:
        condition_dir = output / f"seed_{seed}"
        condition_dir.mkdir()
        a = scm.make_truth(seed)
        train = scm.generate_split(a, seed, "train", args.train_per_class)
        normal = scm.generate_normal_train(a, seed)
        banks, fitted_arrays, folds = fit_mechanism_banks(a, seed, train, normal)
        truth_means, truth_cov = exact_feature_distribution(a)
        oracle = ConditionalOracle(truth_means, truth_cov)
        dump(condition_dir / "fold_manifest.json", folds)
        np.savez_compressed(condition_dir / "training_and_models.npz", truth_A=a,
                            truth_feature_means=truth_means, truth_feature_noise_covariance=truth_cov,
                            comparison_train_mean=train["x"].mean(axis=0),
                            comparison_train_scale=np.where(train["x"].std(axis=0) > 0, train["x"].std(axis=0), 1.0),
                            **{f"train_{k}": v for k, v in train.items()},
                            **{f"normal_train_{k}": v for k, v in normal.items()}, **fitted_arrays)
        # Numerical orders lock using TRAIN states before new query generation.
        audits = {}
        for quality in ("clean", "perturbed"):
            audit = audit_oracle(oracle, banks[quality], seed, quality)
            dump(condition_dir / f"oracle_audit_{quality}.json", audit)
            if not audit["passed"]:
                raise RuntimeError(f"Oracle or plugin numerical audit failed: {seed}/{quality}")
            audits[quality] = audit
        dump(condition_dir / "integration_lock_before_state_generation.json", {
            "locked_utc": utc(), "qualities": {q: {key: audit[key] for key in
                ("selected_amplitude_nodes", "selected_noise_nodes", "selected_plugin_nodes")}
                for q, audit in audits.items()},
            "audit_sha256": {q: sha(condition_dir / f"oracle_audit_{q}.json") for q in audits}})
        sources = generate_state_sources(a, seed, args.state_runs_per_class)
        train_seeds = set(map(int, train["run_seeds"])) | set(map(int, normal["run_seeds"]))
        source_seed_set = set(map(int, sources["run_seeds"]))
        if train_seeds & source_seed_set or len(source_seed_set) != len(sources["run_seeds"]):
            raise RuntimeError("Query-source seed collision")
        np.savez_compressed(condition_dir / "independent_state_sources.npz", **sources)
        rows, masks = sources["source_rows"], sources["masks"]
        x, state_y = sources["x"][rows], sources["y"][rows]
        observed = np.where(masks, x, np.nan)
        for quality in ("clean", "perturbed"):
            bank, audit = banks[quality], audits[quality]
            logq = observed_posteriors(x, masks, bank["means"], bank["variances"])
            estimated = score_methods(logq, observed, masks, bank, args.device, audit["selected_plugin_nodes"])
            gains = np.empty_like(x)
            true_posteriors = np.empty_like(logq)
            empty_cache = None
            for state in range(len(x)):
                if not masks[state].any() and empty_cache is not None:
                    gain, true_posterior = empty_cache
                else:
                    gain, true_posterior = oracle.gains(logq[state], observed[state], masks[state],
                         bank["means"], bank["variances"], audit["selected_amplitude_nodes"], audit["selected_noise_nodes"])
                    if not masks[state].any():
                        empty_cache = gain, true_posterior
                gains[state], true_posteriors[state] = gain, true_posterior
            metrics_rows, summary, per_method = summarize_condition(estimated, gains, logq, masks, state_y, rows)
            bootstrap = bootstrap_regret(per_method, rows, sources["y"], scm.child_seed(seed, 310))
            dump(condition_dir / f"summary_{quality}.json", summary)
            dump(condition_dir / f"paired_run_bootstrap_{quality}.json", bootstrap)
            np.savez_compressed(condition_dir / f"shared_states_{quality}.npz", observed_x=observed, mask=masks,
                logq=logq, true_conditional_class_posterior=true_posteriors, oracle_gain=gains,
                source_rows=rows, source_y=state_y, **{f"score_{name}": value for name, value in estimated.items()})
            for row in metrics_rows:
                all_state_metrics.append({"graph_seed": seed, "quality": quality, **row})
            for state in range(len(x)):
                for channel in np.flatnonzero(~masks[state]):
                    all_candidates.append({"graph_seed": seed, "quality": quality, "state": state,
                        "source_run": int(rows[state]), "budget": int(masks[state].sum()), "channel": int(channel),
                        "oracle_gain": gains[state, channel], **{name: score[state, channel] for name, score in estimated.items()}})
            checks = {"graph_seed": seed, "quality": quality, "source_runs": len(sources["x"]), "states": len(x),
                      "budget_counts": {b: int(np.sum(masks.sum(axis=1) == b)) for b in BUDGETS},
                      "source_seeds_disjoint_from_fault_and_normal_training": True,
                      "unread_observations_are_nan": bool(np.isnan(observed[~masks]).all()),
                      "all_unread_scores_and_oracle_gains_finite": bool(np.isfinite(gains[~masks]).all() and
                           all(np.isfinite(value[~masks]).all() for value in estimated.values())),
                      "true_conditional_class_posteriors_normalized": bool(np.allclose(true_posteriors.sum(axis=1), 1)),
                      "oracle_and_plugin_numerical_audit_passed": audit["passed"]}
            all_checks.append(checks)
            all_summaries.append({"graph_seed": seed, "quality": quality, "summary": summary, "bootstrap": bootstrap})
            print(json.dumps({"completed": f"{seed}/{quality}", "states": len(x),
                              "ccg_regret": summary["all"]["methods"]["ccg"]["mean_selection_regret"],
                              "seconds_total": time.perf_counter() - started}), flush=True)
    dump(output / "summary.json", all_summaries)
    dump(output / "checks.json", all_checks)
    write_csv(output / "state_method_metrics.csv", all_state_metrics)
    write_csv(output / "candidate_gains.csv", all_candidates)
    if any(sha(folder / name) != value for name, value in source_hashes.items()):
        raise RuntimeError("Experiment source changed while running")
    if sha(args.protocol_file) != configuration["protocol_sha256"]:
        raise RuntimeError("Protocol changed while running")
    dump(output / "completion.json", {"status": "completed", "completed_utc": utc(), "version": VERSION,
        "elapsed_seconds": time.perf_counter() - started, "conditions": len(all_summaries),
        "state_condition_count": sum(r["states"] for r in all_checks), "candidate_rows": len(all_candidates)})
    dump(output / "artifact_sha256.json", {str(path.relative_to(output)).replace("\\", "/"): sha(path)
         for path in sorted(output.rglob("*")) if path.is_file()})


if __name__ == "__main__":
    main()
