"""HYD-003: grouped acquisition using one fitted shared-covariance LDA model.

This adapts HYD-001 grouped_acquisition.py to the R1 temporal representation
selected for investigation in HYD-002.  It does not refit LDA at each mask.
Every posterior marginalizes the same fitted Gaussian model; each candidate
likelihood is the *conditional* group density given the query's observed
groups.  Thus cross-channel correlations enter both diagnosis and acquisition.

CCG/Global OOF use each reference row's held-out model/scaler, evaluated at
the QUERY observed values and the REFERENCE candidate values.  Current q is
always the deployment-model posterior.  CCG's classwise contextual kernel,
ESS shrinkage and q aggregation, and the original kNN in-sample control, are
retained.  Posterior separation uses conditional class means.  Plug-in EIG
integrates the joint conditional multivariate Gaussian with scrambled Sobol
normal draws.  All statistics of a physical channel are acquired together.

Public observation inputs are RAW features, with ALL unread values NaN.
No function receiving a query accepts its label.  All arithmetic is float64.
Source: hydraulic_external_validation/scripts/grouped_acquisition.py and
hydraulic_diagnostic_adaptation/scripts/run_diagnostic.py (hashes are recorded
in the experiment's provenance).  Only supplied training rows are fitted.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

VERSION = "hydraulic_shared_covariance_ccg_v1"
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig",
           "posterior_mean_separation")
MATRIX_CACHE_LIMIT = 128
REFERENCE_CACHE_LIMIT = 32


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    return x - logsumexp(x, axis=1, keepdims=True)


def _scale_fit(raw):
    """Exactly the HYD-001 fit-only standardization rule."""
    mean = raw.mean(axis=0)
    variance = raw.var(axis=0, ddof=0)
    eps = np.finfo(np.float64).eps
    constant = variance <= len(raw) * eps * variance + (len(raw) * mean * eps) ** 2
    return mean, np.where(constant, 1.0, np.sqrt(variance))


def _positive_covariance(covariance):
    """Symmetrize and, ONLY on failed Cholesky, add a roundoff-sized ridge.

    The initial correction is eps * P * max(diag(Sigma)); at most three
    decade increases are permitted.  A larger defect raises an error, rather
    than silently adding a statistical hyperparameter.  Exact added ridge is
    saved; posterior equivalence to sklearn is checked independently.
    """
    covariance = (np.asarray(covariance, dtype=np.float64) +
                  np.asarray(covariance, dtype=np.float64).T) / 2
    try:
        cho_factor(covariance, lower=True, check_finite=True)
        return covariance, 0.0
    except np.linalg.LinAlgError:
        scale = max(float(np.max(np.diag(covariance))), np.finfo(np.float64).tiny)
        ridge = np.finfo(np.float64).eps * len(covariance) * scale
        for _ in range(4):
            adjusted = covariance + ridge * np.eye(len(covariance))
            try:
                cho_factor(adjusted, lower=True, check_finite=True)
                return adjusted, float(ridge)
            except np.linalg.LinAlgError:
                ridge *= 10
        raise np.linalg.LinAlgError("Shared covariance is not positive definite within numerical ridge bound")


def _fit_model(raw, y, c):
    mean, scale = _scale_fit(raw)
    x = (raw - mean) / scale
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                     priors=np.full(c, 1.0 / c))
    clf.fit(x.reshape(len(x), -1), y)
    if not np.array_equal(clf.classes_, np.arange(c)):
        raise ValueError("Fit classes must equal 0..C-1")
    covariance, ridge = _positive_covariance(clf.covariance_)
    # Context scales preserve the original floored class-diagonal variance;
    # they are not substituted for the LDA diagnostic covariance.
    floor = np.maximum(.01 * x.var(axis=0, ddof=0), 1e-8)
    variances = np.maximum(np.stack([x[y == k].var(axis=0, ddof=0)
                                     for k in range(c)]), floor[None])
    return {"scaler_mean": mean, "scaler_scale": scale,
            "means": clf.means_.reshape(c, *raw.shape[1:]),
            "covariance": covariance, "variances": variances,
            "variance_floor": floor, "numerical_ridge": np.asarray(ridge),
            "sklearn_coef": clf.coef_, "sklearn_intercept": clf.intercept_}


def fit_bank(raw, y, fold_ids):
    """Fit full and fold-complement models; return serializable arrays+scalars."""
    raw = np.asarray(raw, dtype=np.float64)
    y, fold_ids = np.asarray(y), np.asarray(fold_ids)
    if raw.ndim != 3 or min(raw.shape) < 1 or not np.isfinite(raw).all():
        raise ValueError("raw must be finite nonempty [N,G,F]")
    if (y.shape != (len(raw),) or fold_ids.shape != y.shape or
            not np.issubdtype(y.dtype, np.integer) or
            not np.issubdtype(fold_ids.dtype, np.integer)):
        raise ValueError("y and fold_ids must be integer arrays [N]")
    classes, counts = np.unique(y, return_counts=True)
    folds = np.unique(fold_ids)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Classes must cover 0..C-1, C>=2")
    if len(folds) < 2 or (folds < 0).any():
        raise ValueError("At least two supplied nonnegative folds required")
    c = len(classes)
    bank = _fit_model(raw, y, c)
    bank.update({"version": np.asarray(VERSION), "raw": raw.copy(),
                 "X": (raw - bank["scaler_mean"]) / bank["scaler_scale"],
                 "y": y.astype(np.int64), "fold_ids": fold_ids.astype(np.int64),
                 "fold_values": folds.astype(np.int64), "class_counts": counts,
                 "prior": np.full(c, 1.0 / c), "n_folds": np.asarray(len(folds))})
    fitted = []
    fold_counts = []
    for fold in folds:
        fit = fold_ids != fold
        class_counts = np.bincount(y[fit], minlength=c)
        if (class_counts < 2).any():
            raise ValueError(f"Fold {fold} complement needs >=2 rows of each class")
        fitted.append(_fit_model(raw[fit], y[fit], c))
        fold_counts.append(class_counts)
    for key in fitted[0]:
        bank["fold_" + key] = np.stack([m[key] for m in fitted])
    bank["fold_fit_class_counts"] = np.stack(fold_counts)
    return bank


build_bank = fit_bank


def save_bank(path, bank):
    """Save fitted values, excluding transient bounded caches; never overwrite."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v for k, v in bank.items() if not k.startswith("_")})


def load_bank(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def transform(raw, bank):
    """Convenience full-fit scaler; PUBLIC posterior/scores still take RAW."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1:] != bank["X"].shape[1:]:
        raise ValueError("raw must have shape [N,G,F]")
    return (raw - bank["scaler_mean"]) / bank["scaler_scale"]


def _validate(logq, rawobs, mask, bank):
    logq, rawobs, mask = (np.asarray(logq, dtype=np.float64),
                           np.asarray(rawobs, dtype=np.float64), np.asarray(mask))
    g, f = bank["X"].shape[1:]
    c = len(bank["means"])
    if logq.ndim != 2 or logq.shape[1] != c or rawobs.shape != (len(logq), g, f):
        raise ValueError("Expected logq[B,C] and RAW observations[B,G,F]")
    if mask.dtype != np.dtype(bool) or mask.shape != (len(logq), g):
        raise ValueError("mask must be boolean [B,G]")
    if (np.isnan(logq).any() or np.isposinf(logq).any() or
            not np.isfinite(logq).any(axis=1).all()):
        raise ValueError("Each posterior needs finite class mass, no NaN/+inf")
    if not np.isfinite(rawobs[mask]).all() or not np.isnan(rawobs[~mask]).all():
        raise ValueError("Observed groups must be finite; ALL unread groups must be NaN")
    return log_softmax(logq), rawobs, mask


def _model(bank, fold_index):
    if fold_index is None:
        return {k: bank[k] for k in ("means", "covariance", "scaler_mean", "scaler_scale")}
    if not isinstance(fold_index, (int, np.integer)) or not 0 <= fold_index < len(bank["fold_values"]):
        raise ValueError("fold_index indexes fold_values, not the original fold label")
    return {k: bank["fold_" + k][fold_index]
            for k in ("means", "covariance", "scaler_mean", "scaler_scale")}


def _mask_cache(bank, mask, fold_index=None):
    mask = np.asarray(mask)
    if mask.dtype != np.dtype(bool) or mask.shape != (bank["X"].shape[1],):
        raise ValueError("One-state mask must be boolean [G]")
    key = (-1 if fold_index is None else int(fold_index), mask.tobytes())
    cache = bank.setdefault("_matrix_cache", OrderedDict())
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    model = _model(bank, fold_index)
    f = bank["X"].shape[2]
    observed = np.flatnonzero(np.repeat(mask, f))
    means = model["means"].reshape(len(bank["means"]), -1)
    value = {"model": model, "observed": observed, "means_flat": means,
             "conditional": {}}
    if len(observed):
        block = model["covariance"][np.ix_(observed, observed)]
        factor = cho_factor(block, lower=True, check_finite=False)
        coefficients = cho_solve(factor, means[:, observed].T, check_finite=False)
        value.update({"factor": factor, "coefficients": coefficients,
                      "intercept": -.5 * (means[:, observed] * coefficients.T).sum(axis=1)})
    cache[key] = value
    if len(cache) > MATRIX_CACHE_LIMIT:
        cache.popitem(last=False)
    return value


def _conditional_cache(bank, mask, j, fold_index=None):
    if not isinstance(j, (int, np.integer)) or not 0 <= j < bank["X"].shape[1]:
        raise ValueError("Invalid candidate group")
    if mask[j]:
        raise ValueError("Conditional candidate must be unread")
    state = _mask_cache(bank, mask, fold_index)
    if j in state["conditional"]:
        return state, state["conditional"][j]
    f = bank["X"].shape[2]
    ids = np.arange(j * f, (j + 1) * f)
    covariance = state["model"]["covariance"]
    obs = state["observed"]
    if len(obs):
        regression = cho_solve(state["factor"], covariance[np.ix_(obs, ids)], check_finite=False)
        conditional_cov = covariance[np.ix_(ids, ids)] - covariance[np.ix_(ids, obs)] @ regression
        # Class offsets independent of the query values; the query supplies
        # only a common translation x_O @ regression.
        offsets = state["means_flat"][:, ids] - state["means_flat"][:, obs] @ regression
    else:
        regression = np.empty((0, f))
        conditional_cov = covariance[np.ix_(ids, ids)]
        offsets = state["means_flat"][:, ids].copy()
    conditional_cov = (conditional_cov + conditional_cov.T) / 2
    # SPD is inherited from the fitted full covariance. Failure here must be
    # investigated, not repaired by a mask-dependent regularization change.
    factor = cho_factor(conditional_cov, lower=True, check_finite=False)
    delta = offsets - offsets[0]
    whitened_delta = solve_triangular(factor[0], delta.T, lower=True, check_finite=False).T
    item = {"regression": regression, "offsets": offsets, "covariance": conditional_cov,
            "factor": factor, "whitened_delta": whitened_delta,
            "precision_delta": cho_solve(factor, delta.T, check_finite=False),
            "log_normalizer": float(f * np.log(2 * np.pi) +
                                     2 * np.log(np.diag(factor[0])).sum())}
    state["conditional"][j] = item
    return state, item


def _observed_standardized(rawobs, state):
    model = state["model"]
    return ((rawobs - model["scaler_mean"]) /
            model["scaler_scale"]).reshape(-1)[state["observed"]]


def conditional_parameters(rawobs, mask, bank, j, fold_index=None):
    """Return conditional means[C,F], shared covariance[F,F] in fit coordinates.

    fold_index=None uses deployment fit; an integer indexes fold_values.
    Candidate observations must be transformed with that same fitted scaler.
    Returned covariance is a copy, so caller edits cannot corrupt the cache.
    """
    rawobs, mask = np.asarray(rawobs, dtype=np.float64), np.asarray(mask)
    c = len(bank["means"])
    _validate(np.full((1, c), -np.log(c)), rawobs[None], mask[None], bank)
    state, item = _conditional_cache(bank, mask, j, fold_index)
    mean = item["offsets"] + _observed_standardized(rawobs, state) @ item["regression"]
    return mean, item["covariance"].copy()


def candidate_loglikelihoods(rawobs, mask, bank, j, candidate_raw, fold_index=None):
    """Exact conditional Gaussian log density [N,C] in fit-standardized units.

    The raw-scale Jacobian is common across classes and cancels in gains and
    posterior updates.  Candidate rows are reference/simulated/read vectors;
    this helper does not obtain hidden query values from any backing array.
    """
    candidate_raw = np.asarray(candidate_raw, dtype=np.float64)
    if candidate_raw.ndim != 2 or candidate_raw.shape[1] != bank["X"].shape[2] or not np.isfinite(candidate_raw).all():
        raise ValueError("Candidate values must be finite [N,F]")
    mean, _ = conditional_parameters(rawobs, mask, bank, j, fold_index)
    state, item = _conditional_cache(bank, mask, j, fold_index)
    model = state["model"]
    x = (candidate_raw - model["scaler_mean"][j]) / model["scaler_scale"][j]
    delta = (x[:, None] - mean[None]).reshape(-1, x.shape[1])
    whitened = solve_triangular(item["factor"][0], delta.T, lower=True, check_finite=False).T
    return (-.5 * (item["log_normalizer"] + (whitened ** 2).sum(axis=1))).reshape(len(x), len(mean))


def _candidate_contrasts(rawobs, mask, bank, j, candidate_raw, fold_index=None):
    """Log density minus class-0 log density, avoiding cancelling large x^2."""
    state, item = _conditional_cache(bank, mask, j, fold_index)
    model = state["model"]
    mean0 = item["offsets"][0] + _observed_standardized(rawobs, state) @ item["regression"]
    x = (candidate_raw - model["scaler_mean"][j]) / model["scaler_scale"][j]
    return ((x - mean0) @ item["precision_delta"] -
            .5 * (item["whitened_delta"] ** 2).sum(axis=1))


def posterior(rawobs, mask, bank):
    """Uniform-prior Gaussian posterior for each observed physical-group set."""
    c = len(bank["means"])
    _, rawobs, mask = _validate(np.full((len(rawobs), c), -np.log(c)), rawobs, mask, bank)
    output = np.empty((len(rawobs), c), dtype=np.float64)
    for i in range(len(rawobs)):
        state = _mask_cache(bank, mask[i])
        if not len(state["observed"]):
            output[i] = np.log(bank["prior"])
        else:
            x = _observed_standardized(rawobs[i], state)
            output[i] = x @ state["coefficients"] + state["intercept"] + np.log(bank["prior"])
    return log_softmax(output)


def update_logq(logq, rawobs, mask, chosen, read_raw, bank):
    """Conditional Bayes update BEFORE caller mutates observations/mask.

    Each read_raw[B,F] contains the just-read channel.  All earlier observations
    enter the conditional density; one update is one physical-channel cost.
    """
    logq, rawobs, mask = _validate(logq, rawobs, mask, bank)
    chosen, read_raw = np.asarray(chosen), np.asarray(read_raw, dtype=np.float64)
    if (chosen.shape != (len(logq),) or not np.issubdtype(chosen.dtype, np.integer) or
            read_raw.shape != (len(logq), bank["X"].shape[2]) or not np.isfinite(read_raw).all()):
        raise ValueError("Expected integer chosen[B] and finite read_raw[B,F]")
    output = np.empty_like(logq)
    for i, j in enumerate(chosen):
        output[i] = logq[i] + _candidate_contrasts(rawobs[i], mask[i], bank, int(j), read_raw[i:i+1])[0]
    return log_softmax(output)


def _reference_contrasts(rawobs, mask, bank):
    """Fold-specific conditional contrasts for the entire OOF reference bank."""
    cache = bank.setdefault("_reference_cache", OrderedDict())
    key = (mask.tobytes(), rawobs[mask].tobytes())
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    n, g, _ = bank["raw"].shape
    out = np.full((n, len(bank["means"]), g), np.nan)
    for fi, fold in enumerate(bank["fold_values"]):
        ids = np.flatnonzero(bank["fold_ids"] == fold)
        for j in np.flatnonzero(~mask):
            out[ids, :, j] = _candidate_contrasts(rawobs, mask, bank, int(j), bank["raw"][ids, j], fi)
    cache[key] = out
    if len(cache) > REFERENCE_CACHE_LIMIT:
        cache.popitem(last=False)
    return out


def _class_weights(logq, rawobs, mask, bank, contextual, bandwidth, kappa):
    y = bank["y"]
    weights = np.empty(len(y), dtype=np.float64)
    ess, rho = np.empty(len(logq)), np.empty(len(logq))
    if contextual and mask.any():
        obs = (rawobs - bank["scaler_mean"]) / bank["scaler_scale"]
        differences = obs[mask][None] - bank["X"][:, mask]
        distance = (differences ** 2 / bank["variances"][y][:, mask]).mean(axis=(1, 2))
    else:
        distance = np.zeros(len(y))
    for k in range(len(logq)):
        ids = np.flatnonzero(y == k)
        if contextual:
            logits = -distance[ids] / (2 * bandwidth ** 2)
            w = np.exp(logits - logsumexp(logits))
            ess[k] = 1 / np.sum(w ** 2)
            rho[k] = ess[k] / (ess[k] + kappa)
            w = rho[k] * w + (1 - rho[k]) / len(ids)
        else:
            w = np.full(len(ids), 1 / len(ids))
            ess[k], rho[k] = len(ids), 0.0
        weights[ids] = np.exp(logq[k]) * w
    return weights, ess, rho


def _normal_draws(bank, n, seed):
    if not isinstance(n, (int, np.integer)) or n < 2 or n & (n - 1):
        raise ValueError("plugin_n must be a power of two >=2")
    cache = bank.setdefault("_sobol_cache", {})
    key = (int(n), int(seed))
    if key not in cache:
        u = qmc.Sobol(d=bank["X"].shape[2], scramble=True, seed=seed).random_base2(int(np.log2(n)))
        cache[key] = ndtri(np.clip(u, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps))
    return cache[key]


def _plugin_score(logq, mask, bank, j, normal_draws):
    # Shared conditional covariance implies that observed values translate all
    # conditional means equally.  Removing this translation preserves EIG;
    # query dependence remains in the observed mask and current posterior q.
    _, item = _conditional_cache(bank, mask, j)
    delta = item["whitened_delta"]
    projection = normal_draws @ delta.T
    shifts = delta @ delta.T - .5 * (delta ** 2).sum(axis=1)[None]
    class_gains = np.empty(len(logq))
    for k in range(len(logq)):
        ell = projection + shifts[k]
        class_gains[k] = np.mean(ell[:, k] - logsumexp(logq[None] + ell, axis=1))
    return float(np.exp(logq) @ class_gains)


def scores(logq, rawobs, mask, bank, method="ccg", bandwidth=.5, kappa=8.,
           knn_k=40, plugin_n=8192, plugin_seed=2026112101,
           return_diagnostics=False):
    """Five frozen policy scores [B,G]; previously read channels receive -inf."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not np.isfinite(bandwidth) or bandwidth <= 0 or not np.isfinite(kappa) or kappa < 0:
        raise ValueError("positive bandwidth and nonnegative kappa required")
    if not isinstance(knn_k, (int, np.integer)) or not 1 <= knn_k <= len(bank["y"]):
        raise ValueError("knn_k must be in 1..N_reference")
    logq, rawobs, mask = _validate(logq, rawobs, mask, bank)
    out = np.full(mask.shape, -np.inf, dtype=np.float64)
    all_ess, all_rho = [], []
    normal_draws = _normal_draws(bank, plugin_n, plugin_seed) if method == "plugin_eig" else None
    for i, (lq, obs, selected) in enumerate(zip(logq, rawobs, mask)):
        unread = np.flatnonzero(~selected)
        if method in ("ccg", "oof_global"):
            weights, ess, rho = _class_weights(lq, obs, selected, bank, method == "ccg", bandwidth, kappa)
            all_ess.append(ess); all_rho.append(rho)
            ell = _reference_contrasts(obs, selected, bank)
            for j in unread:
                contrast = ell[:, :, j]
                gain = contrast[np.arange(len(bank["y"])), bank["y"]] - logsumexp(lq[None] + contrast, axis=1)
                out[i, j] = weights @ gain
        elif method == "knn_empirical_gain":
            if selected.any():
                z = (obs - bank["scaler_mean"]) / bank["scaler_scale"]
                distance = ((bank["X"][:, selected] - z[selected][None]) ** 2).mean(axis=(1, 2))
                ids = np.argsort(distance, kind="stable")[:knn_k]
            else:
                ids = np.arange(len(bank["y"]))
            for j in unread:
                ell = _candidate_contrasts(obs, selected, bank, int(j), bank["raw"][ids, j])
                gain = ell[np.arange(len(ids)), bank["y"][ids]] - logsumexp(lq[None] + ell, axis=1)
                out[i, j] = gain.mean()
        elif method == "plugin_eig":
            for j in unread:
                out[i, j] = _plugin_score(lq, selected, bank, int(j), normal_draws)
        else:
            prob = np.exp(lq)
            for j in unread:
                _, item = _conditional_cache(bank, selected, int(j))
                # Common query-dependent mean translation does not affect
                # variance across class means.  Center at class 0 for stability.
                mu = item["offsets"] - item["offsets"][0]
                out[i, j] = np.mean(prob @ (mu ** 2) - (prob @ mu) ** 2)
    if not np.isfinite(out[~mask]).all():
        raise FloatingPointError("Nonfinite legal candidate score")
    if return_diagnostics:
        diagnostics = {"method": method, "observed_count": mask.sum(axis=1),
                       "bandwidth": bandwidth, "kappa": kappa,
                       "conditional_oof_reference": True,
                       "raw_observation_api": True}
        if all_ess:
            diagnostics["class_ess"] = np.stack(all_ess)
            diagnostics["class_rho"] = np.stack(all_rho)
            diagnostics["posterior_weighted_ess"] = (np.exp(logq) * diagnostics["class_ess"]).sum(axis=1)
        return out, diagnostics
    return out
