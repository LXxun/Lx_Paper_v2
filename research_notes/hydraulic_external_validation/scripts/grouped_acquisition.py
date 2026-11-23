"""Grouped physical-channel adaptation of the project's fixed diagnostic model.

Source: outputs/sci_minimal/scripts/reliability_core.py and
outputs/sci_minimal/scripts/run_reliability_v1.py. Their live SHA256 hashes are
recorded by source_provenance() and the standalone verification report.

Each channel is one acquisition unit containing F equally weighted statistics.
The diagonal Gaussian likelihood SUMS its F scalar log likelihoods. Context
distance MEANS over all observed scalars (so equal-sized groups retain the
original normalization). CCG and Global OOF preserve the original class-specific
held-out reference likelihood and current-posterior aggregation. The original
kNN control deliberately uses full-model, in-sample likelihoods and empirical
neighbor class frequencies, without q-based class weighting. Plug-in EIG uses
joint diagonal-Gaussian vector draws, not the sum of scalar EIG scores.

No scorer accepts a query label. All unread query values must be NaN. Float64
is mandatory. Full and OOF model/scaler parameters are fitted from supplied
training rows only; explicit fold IDs support whole-segment cross-fitting.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc

VERSION = "hydraulic_grouped_ccg_v1"
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig",
           "posterior_mean_separation")


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    return x - logsumexp(x, axis=1, keepdims=True)


def source_provenance(project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[3]
    names = ("outputs/sci_minimal/scripts/reliability_core.py",
             "outputs/sci_minimal/scripts/run_reliability_v1.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def _scale_fit(raw):
    mean = raw.mean(axis=0)
    scale = np.sqrt(raw.var(axis=0, ddof=0))
    # StandardScaler's constant-feature handling, including roundoff bound.
    variance = scale ** 2
    eps = np.finfo(np.float64).eps
    constant = variance <= len(raw) * eps * variance + (len(raw) * mean * eps) ** 2
    return mean, np.where(constant, 1.0, scale)


def _fit_gaussian(x, y, c):
    means = np.stack([x[y == k].mean(axis=0) for k in range(c)])
    raw_vars = np.stack([x[y == k].var(axis=0, ddof=0) for k in range(c)])
    floor = np.maximum(0.01 * x.var(axis=0, ddof=0), 1e-8)
    variances = np.maximum(raw_vars, floor[None])
    fisher = means.var(axis=0, ddof=0) / np.maximum(variances.mean(axis=0), 1e-12)
    return means, variances, floor, fisher


def transform(raw, bank):
    """Standardize using only the saved full-training scaler; NaNs stay NaN."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1:] != bank["X"].shape[1:]:
        raise ValueError("raw must have shape [N,G,F] matching the training bank")
    return (raw - bank["scaler_mean"]) / bank["scaler_scale"]


def likelihood_terms(x, means, variances):
    """Return grouped log likelihood [N,C,G], SUM over each channel's F stats."""
    x = np.asarray(x, dtype=np.float64)
    return (-0.5 * (np.log(2 * np.pi * variances)[None] +
                    (x[:, None] - means[None]) ** 2 / variances[None])).sum(axis=-1)


def build_bank(raw, y, fold_ids):
    """Fit TRAIN-only full Gaussian and grouped OOF likelihood reference bank.

    y must cover consecutive classes. fold_ids are supplied, never generated
    here; every fold's complement must contain every class. All return values
    are arrays/scalars serializable by np.savez without pickle.
    """
    raw = np.asarray(raw, dtype=np.float64)
    y = np.asarray(y)
    fold_ids = np.asarray(fold_ids)
    if raw.ndim != 3 or min(raw.shape) < 1 or not np.isfinite(raw).all():
        raise ValueError("raw must be finite nonempty [N,G,F]")
    if (y.shape != (len(raw),) or not np.issubdtype(y.dtype, np.integer) or
            fold_ids.shape != y.shape or not np.issubdtype(fold_ids.dtype, np.integer)):
        raise ValueError("y and fold_ids must be integer arrays of shape [N]")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("y must cover consecutive classes 0..C-1, C>=2")
    folds = np.unique(fold_ids)
    if len(folds) < 2 or (folds < 0).any():
        raise ValueError("at least two nonnegative explicit fold IDs are required")
    c = len(classes)
    scaler_mean, scaler_scale = _scale_fit(raw)
    x = (raw - scaler_mean) / scaler_scale
    means, variances, floor, fisher = _fit_gaussian(x, y, c)
    oof = np.empty((len(raw), c, raw.shape[1]), dtype=np.float64)
    fold_mean, fold_scale, fold_mu, fold_var, fold_counts = [], [], [], [], []
    for fold in folds:
        held = fold_ids == fold
        fit = ~held
        class_counts = np.bincount(y[fit], minlength=c)
        if (class_counts < 2).any():
            raise ValueError(f"Fold {fold} complement must contain >=2 rows of every class")
        mean, scale = _scale_fit(raw[fit])
        mu, var, _, _ = _fit_gaussian((raw[fit] - mean) / scale, y[fit], c)
        oof[held] = likelihood_terms((raw[held] - mean) / scale, mu, var)
        fold_mean.append(mean); fold_scale.append(scale)
        fold_mu.append(mu); fold_var.append(var); fold_counts.append(class_counts)
    if not np.isfinite(oof).all():
        raise RuntimeError("Nonfinite OOF likelihoods")
    return {"version": np.asarray(VERSION), "X": x, "y": y.astype(np.int64),
            "oof_terms": oof, "insample_terms": likelihood_terms(x, means, variances),
            "means": means, "variances": variances, "variance_floor": floor,
            "fisher": fisher, "scaler_mean": scaler_mean, "scaler_scale": scaler_scale,
            "fold_ids": fold_ids.astype(np.int64), "fold_values": folds.astype(np.int64),
            "fold_scaler_mean": np.stack(fold_mean), "fold_scaler_scale": np.stack(fold_scale),
            "fold_means": np.stack(fold_mu), "fold_variances": np.stack(fold_var),
            "fold_fit_class_counts": np.stack(fold_counts), "class_counts": counts,
            "n_folds": np.asarray(len(folds))}


def _validate(logq, observed_x, mask, bank):
    lq = np.asarray(logq, dtype=np.float64)
    obs = np.asarray(observed_x, dtype=np.float64)
    selected = np.asarray(mask)
    g, f = bank["X"].shape[1:]
    c = len(bank["means"])
    if lq.ndim != 2 or lq.shape[1] != c or obs.shape != (len(lq), g, f):
        raise ValueError("query arrays must have logq[B,C], observations[B,G,F]")
    if selected.dtype != np.dtype(bool) or selected.shape != (len(lq), g):
        raise ValueError("mask must be boolean [B,G]")
    if (np.isnan(lq).any() or np.isposinf(lq).any() or
            not np.isfinite(lq).any(axis=1).all()):
        raise ValueError("each posterior needs finite class mass and no NaN/+inf")
    if not np.isfinite(obs[selected]).all() or not np.isnan(obs[~selected]).all():
        raise ValueError("observed groups must be finite; ALL unread statistics must be NaN")
    return log_softmax(lq), obs, selected


def posterior(observed_x, mask, bank):
    """Uniform-prior full-model posterior using observed groups only."""
    n = len(observed_x)
    c = len(bank["means"])
    _, obs, mask = _validate(np.full((n, c), -np.log(c)), observed_x, mask, bank)
    terms = likelihood_terms(np.nan_to_num(obs), bank["means"], bank["variances"])
    return log_softmax(np.where(mask[:, None, :], terms, 0.0).sum(axis=2) - np.log(c))


def update_logq(logq, read_x, chosen, bank):
    """Update one selected physical channel (all F statistics), cost one read."""
    logq = np.asarray(logq, dtype=np.float64)
    read_x = np.asarray(read_x, dtype=np.float64)
    chosen = np.asarray(chosen)
    if (chosen.shape != (len(logq),) or not np.issubdtype(chosen.dtype, np.integer) or
            (chosen < 0).any() or (chosen >= bank["X"].shape[1]).any() or
            read_x.shape != (len(logq), bank["X"].shape[2]) or not np.isfinite(read_x).all()):
        raise ValueError("invalid selected group indices or read vectors")
    mu = bank["means"][:, chosen, :].transpose(1, 0, 2)
    var = bank["variances"][:, chosen, :].transpose(1, 0, 2)
    term = (-0.5 * (np.log(2 * np.pi * var) + (read_x[:, None] - mu) ** 2 / var)).sum(axis=2)
    return log_softmax(logq + term)


def make_plugin_bank(bank, n_samples=1024, seed=20261119):
    """Fixed scrambled Sobol joint normal draws, common across classes/groups.

    n_samples is per class and must be a power of two. Prefix nesting under
    the same seed enables numerical audits with no performance tuning.
    """
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 2 or n_samples & (n_samples - 1):
        raise ValueError("n_samples must be a power of two >=2")
    c, g, f = bank["means"].shape
    u = qmc.Sobol(d=f, scramble=True, seed=seed).random_base2(int(np.log2(n_samples)))
    z = ndtri(np.clip(u, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps))
    x = (bank["means"][:, None] + np.sqrt(bank["variances"])[:, None] * z[None, :, None]).reshape(c * n_samples, g, f)
    y = np.repeat(np.arange(c), n_samples)
    return {"X": x, "y": y, "means": bank["means"], "variances": bank["variances"],
            "oof_terms": likelihood_terms(x, bank["means"], bank["variances"]),
            "n_samples": np.asarray(n_samples), "sobol_seed": np.asarray(seed),
            "sobol_normal_draws": z}


def _empirical_scores(lq, obs, selected, bank, contextual, bandwidth, kappa):
    x, y, ell = bank["X"], bank["y"], bank["oof_terms"]
    b, c = lq.shape
    weights = np.zeros((b, len(x)), dtype=np.float64)
    ess, rho = np.empty((b, c)), np.empty((b, c))
    if contextual:
        diff = np.where(selected[:, None, :, None], np.nan_to_num(obs)[:, None] - x[None], 0.0)
        distance = (diff ** 2 / bank["variances"][y][None]).sum(axis=(2, 3))
        distance /= np.maximum(selected.sum(axis=1) * x.shape[2], 1)[:, None]
    for k in range(c):
        ids = np.flatnonzero(y == k)
        if contextual:
            logits = -distance[:, ids] / (2 * bandwidth ** 2)
            w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            ess[:, k] = 1 / (w ** 2).sum(axis=1)
            rho[:, k] = ess[:, k] / (ess[:, k] + kappa)
            w = rho[:, k, None] * w + (1 - rho[:, k, None]) / len(ids)
        else:
            w = np.full((b, len(ids)), 1 / len(ids))
            ess[:, k] = len(ids); rho[:, k] = 0.0
        weights[:, ids] = np.exp(lq[:, k, None]) * w
    out = np.empty((b, x.shape[1]), dtype=np.float64)
    truth = ell[np.arange(len(y)), y]
    for j in range(x.shape[1]):
        denominator = logsumexp(lq[:, None, :] + ell[None, :, :, j], axis=2)
        out[:, j] = (weights * (truth[None, :, j] - denominator)).sum(axis=1)
    return out, ess, rho


def _knn_scores(lq, obs, selected, bank, k):
    ell = bank["insample_terms"]
    true = ell[np.arange(len(ell)), bank["y"]]
    out = np.empty((len(lq), bank["X"].shape[1]))
    for b in range(len(lq)):
        if selected[b].any():
            diff = obs[b, selected[b]][None] - bank["X"][:, selected[b]]
            distance = (diff ** 2).mean(axis=(1, 2))
            ids = np.argsort(distance, kind="stable")[:k]
        else:
            ids = np.arange(len(ell))
        denominator = logsumexp(lq[b, None, :, None] + ell[ids], axis=1)
        out[b] = (true[ids] - denominator).mean(axis=0)
    return out


def scores(logq, observed_x, mask, bank, method="ccg", bandwidth=0.5,
           kappa=8.0, knn_k=40, plugin=None, batch_size=8,
           return_diagnostics=False):
    """Score unread physical groups only; return [B,G] with read groups -inf."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not np.isfinite(bandwidth) or bandwidth <= 0 or not np.isfinite(kappa) or kappa < 0:
        raise ValueError("positive bandwidth and nonnegative kappa required")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(knn_k, (int, np.integer)) or not 1 <= knn_k <= len(bank["X"]):
        raise ValueError("knn_k must be 1..N_train")
    if method == "plugin_eig" and plugin is None:
        raise ValueError("build and pass the fixed plugin bank explicitly")
    lq, obs, selected = _validate(logq, observed_x, mask, bank)
    out = np.empty(selected.shape, dtype=np.float64)
    all_ess, all_rho = [], []
    for start in range(0, len(lq), batch_size):
        stop = min(start + batch_size, len(lq))
        q, o, m = lq[start:stop], obs[start:stop], selected[start:stop]
        if method in ("ccg", "oof_global", "plugin_eig"):
            ref = plugin if method == "plugin_eig" else bank
            values, ess, rho = _empirical_scores(q, o, m, ref, method == "ccg", bandwidth, kappa)
            all_ess.append(ess); all_rho.append(rho)
        elif method == "knn_empirical_gain":
            values = _knn_scores(q, o, m, bank, knn_k)
        else:
            prob = np.exp(q)
            mu = bank["means"].reshape(len(bank["means"]), -1)
            values = (prob @ mu ** 2 - (prob @ mu) ** 2).reshape(len(q), *bank["X"].shape[1:]).mean(axis=-1)
        out[start:stop] = values
    out[selected] = -np.inf
    if return_diagnostics:
        diagnostics = {"observed_count": selected.sum(axis=1), "method": method,
                       "bandwidth": bandwidth, "kappa": kappa}
        if all_ess:
            diagnostics["class_ess"] = np.concatenate(all_ess)
            diagnostics["class_rho"] = np.concatenate(all_rho)
            diagnostics["posterior_weighted_ess"] = (np.exp(lq) * diagnostics["class_ess"]).sum(axis=1)
        return out, diagnostics
    return out
