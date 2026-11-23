"""Outer class-weight correction, preserving the frozen diagnostic posterior.

H[b,c,j] is the existing CCG within-class expected log-score gain, with the
original q held fixed in every update denominator. Only the outer class mass
r varies. Calibrators fit training-only, whole-fold-excluded observed states.
"""
from __future__ import annotations

import numpy as np

import reliability_core as v1

VERSION = "reliability_outer_weight_v2"
FEATURE_NAMES = ["budget_fraction", "q_entropy_normalized", "neighbor_entropy_normalized",
                 "q_neighbor_total_variation", "max_q", "max_neighbor",
                 "log1p_mean_squared_neighbor_distance"]
STATE_BUDGETS = [0, 1, 2, 4, 8, 12, 16]
K = 40
PSEUDOCOUNT = 1.0
SLOPE_L2 = 0.01


def _class_weights_numpy(observed, mask, bank, h, kappa):
    x, y = bank["X"], bank["y"]
    b, c = len(observed), bank["variances"].shape[0]
    difference = np.where(mask[:, None, :], np.nan_to_num(observed)[:, None, :] - x[None, :, :], 0.0)
    distance = (difference ** 2 / bank["variances"][y][None, :, :]).sum(axis=2)
    distance /= np.maximum(mask.sum(axis=1), 1)[:, None]
    weights = np.zeros((b, len(x)))
    ess, rho = np.empty((b, c)), np.empty((b, c))
    for cls in range(c):
        rows = np.flatnonzero(y == cls)
        logits = -distance[:, rows] / (2 * h ** 2)
        w = np.exp(logits - v1.logsumexp(logits, axis=1, keepdims=True))
        ess[:, cls] = 1 / np.square(w).sum(axis=1)
        rho[:, cls] = ess[:, cls] / (ess[:, cls] + kappa)
        weights[:, rows] = rho[:, cls, None] * w + (1 - rho[:, cls, None]) / len(rows)
    return weights, ess, rho


def _numpy_gains(logq, observed, mask, bank, h, kappa):
    weights, ess, rho = _class_weights_numpy(observed, mask, bank, h, kappa)
    ell, labels = bank["oof_terms"], bank["y"]
    b, c = logq.shape
    d = observed.shape[1]
    result = np.zeros((b, c, d))
    true_terms = ell[np.arange(len(labels)), labels, :]
    for channel in range(d):
        denominator = v1.logsumexp(logq[:, None, :] + ell[None, :, :, channel], axis=2)
        gain = true_terms[None, :, channel] - denominator
        for cls in range(c):
            rows = np.flatnonzero(labels == cls)
            result[:, cls, channel] = (weights[:, rows] * gain[:, rows]).sum(axis=1)
    result = np.where(mask[:, None, :], 0.0, result)
    return result, ess, rho


def _torch_gains(logq, observed, mask, bank, h, kappa, device):
    import torch
    data = v1._torch_cache(bank, device, torch.float64)
    ell, x = data["ell"], data["x"]
    lq = torch.as_tensor(logq, dtype=torch.float64, device=device)
    obs = torch.as_tensor(np.nan_to_num(observed), dtype=torch.float64, device=device)
    selected = torch.as_tensor(mask, dtype=torch.bool, device=device)
    difference = torch.where(selected[:, None, :], obs[:, None, :] - x[None, :, :], 0.0)
    distance = (difference.square() / data["row_variances"][None, :, :]).sum(dim=2)
    distance /= selected.sum(dim=1).clamp(min=1)[:, None]
    denominator = torch.logsumexp(lq[:, None, :, None] + ell[None, :, :, :], dim=2)
    gains = data["true_terms"][None, :, :] - denominator
    b, c, d = len(logq), logq.shape[1], observed.shape[1]
    result = torch.zeros((b, c, d), dtype=torch.float64, device=device)
    ess = torch.empty((b, c), dtype=torch.float64, device=device)
    rho = torch.empty_like(ess)
    for cls, rows in enumerate(data["indices"]):
        w = torch.softmax(-distance[:, rows] / (2 * h ** 2), dim=1)
        ess[:, cls] = 1 / w.square().sum(dim=1)
        rho[:, cls] = ess[:, cls] / (ess[:, cls] + kappa)
        w = rho[:, cls, None] * w + (1 - rho[:, cls, None]) / len(rows)
        result[:, cls, :] = (w[:, :, None] * gains[:, rows, :]).sum(dim=1)
    result = torch.where(selected[:, None, :], 0.0, result)
    return result.cpu().numpy(), ess.cpu().numpy(), rho.cpu().numpy()


def class_conditional_gains(logq, obs, mask, bank, device="cpu", h=0.5, kappa=8.0,
                            batch_size=16, return_diagnostics=False):
    """Return H[B,C,D]; read-channel entries are zero, not minus infinity.

    q is always the original diagnostic state. Never replace q with an outer
    weight r when calling this function. ``weighted_scores`` masks read actions.
    CPU uses NumPy; torch:cpu and CUDA devices use cached float64 Torch arrays.
    """
    logq, obs, mask = v1._validate(logq, obs, mask, bank, "contextual", h, kappa, batch_size)
    result = np.empty((len(logq), logq.shape[1], obs.shape[1]))
    ess, rho = np.empty_like(logq), np.empty_like(logq)
    use_torch = str(device) not in ("cpu", "numpy")
    if use_torch:
        import torch
        target = "cpu" if device == "torch:cpu" else device
    for begin in range(0, len(logq), batch_size):
        end = min(begin + batch_size, len(logq))
        arguments = (logq[begin:end], obs[begin:end], mask[begin:end], bank, h, kappa)
        if use_torch:
            with torch.no_grad():
                values, e, r = _torch_gains(*arguments, target)
        else:
            values, e, r = _numpy_gains(*arguments)
        result[begin:end], ess[begin:end], rho[begin:end] = values, e, r
    if return_diagnostics:
        return result, {"class_ess": ess, "class_rho": rho}
    return result


def weighted_scores(h, outer_probability, mask):
    h, probability, mask = np.asarray(h), np.asarray(outer_probability), np.asarray(mask)
    if h.ndim != 3 or probability.shape != h.shape[:2] or mask.shape != (h.shape[0], h.shape[2]):
        raise ValueError("H, outer probability and mask dimensions disagree")
    if mask.dtype != np.dtype(bool) or not np.isfinite(h).all():
        raise ValueError("H must be finite; observed H entries should be zero")
    if (not np.isfinite(probability).all() or (probability < 0).any() or
            not np.allclose(probability.sum(axis=1), 1, rtol=1e-10, atol=1e-10)):
        raise ValueError("Outer weights must be probability distributions")
    result = np.einsum("bcd,bc->bd", h, probability)
    result[mask] = -np.inf
    return result


def neighbor_posterior(obs, mask, train_X, train_y, k=40, reference_fold_ids=None,
                       query_fold_ids=None, return_diagnostics=False):
    """Observed-only, prior-corrected, smoothed neighbor class distribution.

    For a query with fold f, ALL references from f are excluded and the scaler
    is fitted to the remaining references. Let N_c be eligible training class
    counts and n_c neighbor counts: v_c proportional to n_c/N_c, followed by
    r_c=(k_eff*v_c+1/C)/(k_eff+1). Empty states are exactly uniform and do not
    inspect nearest neighbors. Input X can be native or globally standardized;
    the additional fold-local affine standardization cancels its global units.
    """
    x, y = np.asarray(train_X, dtype=float), np.asarray(train_y)
    obs, mask = np.asarray(obs, dtype=float), np.asarray(mask)
    if x.ndim != 2 or y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Invalid training reference arrays")
    classes = np.unique(y)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Training labels must cover consecutive classes 0..C-1")
    c, d, n = len(classes), x.shape[1], len(obs)
    if obs.ndim != 2 or obs.shape[1] != d or mask.shape != obs.shape or mask.dtype != np.dtype(bool):
        raise ValueError("Invalid observed-value/mask dimensions")
    if (not np.isfinite(x).all() or not np.isfinite(obs[mask]).all() or
            not np.isnan(obs[~mask]).all()):
        raise ValueError("References/observed values must be finite; unread values must be NaN")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    if (reference_fold_ids is None) != (query_fold_ids is None):
        raise ValueError("Provide both reference and query fold IDs, or neither")
    if reference_fold_ids is None:
        reference_folds = np.full(len(x), -2, dtype=int)
        query_folds = np.full(n, -1, dtype=int)
    else:
        reference_folds, query_folds = np.asarray(reference_fold_ids), np.asarray(query_fold_ids)
        if (reference_folds.shape != (len(x),) or query_folds.shape != (n,) or
                not np.issubdtype(reference_folds.dtype, np.integer) or
                not np.issubdtype(query_folds.dtype, np.integer) or
                not np.isin(query_folds, np.unique(reference_folds)).all()):
            raise ValueError("Invalid fold-exclusion metadata")
    probability = np.full((n, c), 1 / c)
    audit = {"neighbor_indices": np.full((n, min(k, len(x))), -1, dtype=np.int64),
             "neighbor_class_counts": np.zeros((n, c), dtype=np.int64),
             "eligible_class_counts": np.empty((n, c), dtype=np.int64),
             "eligible_reference_count": np.empty(n, dtype=np.int64),
             "effective_k": np.zeros(n, dtype=np.int64), "mean_squared_distance": np.zeros(n),
             "reference_mean": np.empty((n, d)), "reference_scale": np.empty((n, d)),
             "excluded_fold": query_folds.astype(np.int64, copy=True)}
    for fold in np.unique(query_folds):
        query_rows = np.flatnonzero(query_folds == fold)
        eligible = np.flatnonzero(reference_folds != fold)
        class_counts = np.bincount(y[eligible], minlength=c)
        if (class_counts == 0).any():
            raise ValueError("Whole-fold exclusion leaves a training class unsupported")
        center = x[eligible].mean(axis=0)
        scale = x[eligible].std(axis=0, ddof=0)
        scale = np.where(scale > 0, scale, 1.0)
        standardized = (x[eligible] - center) / scale
        effective = min(k, len(eligible))
        audit["eligible_class_counts"][query_rows] = class_counts
        audit["eligible_reference_count"][query_rows] = len(eligible)
        audit["reference_mean"][query_rows] = center
        audit["reference_scale"][query_rows] = scale
        for row in query_rows:
            if not mask[row].any():
                continue
            value = (obs[row] - center) / scale
            difference = np.where(mask[row][None, :], np.nan_to_num(value)[None, :] - standardized, 0.0)
            distance = np.square(difference).sum(axis=1) / mask[row].sum()
            nearest_local = np.argsort(distance, kind="stable")[:effective]
            nearest = eligible[nearest_local]
            counts = np.bincount(y[nearest], minlength=c)
            corrected = counts / class_counts
            corrected /= corrected.sum()
            probability[row] = (effective * corrected + PSEUDOCOUNT / c) / (effective + PSEUDOCOUNT)
            audit["neighbor_indices"][row, :effective] = nearest
            audit["neighbor_class_counts"][row] = counts
            audit["effective_k"][row] = effective
            audit["mean_squared_distance"][row] = distance[nearest_local].mean()
    return (probability, audit) if return_diagnostics else probability


def gate_features(q, neighbor, mask, mean_squared_distance):
    q, neighbor = np.asarray(q), np.asarray(neighbor)
    mask = np.asarray(mask)
    if q.shape != neighbor.shape or q.ndim != 2 or len(mask) != len(q):
        raise ValueError("Gate feature dimensions disagree")
    def entropy(p):
        logp = np.zeros_like(p)
        np.log(p, out=logp, where=p > 0)
        return -(p * logp).sum(axis=1) / np.log(p.shape[1])
    return np.column_stack([mask.mean(axis=1), entropy(q), entropy(neighbor),
        0.5 * np.abs(q - neighbor).sum(axis=1), q.max(axis=1), neighbor.max(axis=1),
        np.log1p(mean_squared_distance)])


def _sigmoid(value):
    return np.exp(-np.logaddexp(0, -value))


def gate_objective(theta, standardized_features, logq_y, logr_y, weights, slope_l2=SLOPE_L2):
    """Weighted mixture NLL and analytic gradient; intercept unpenalized."""
    eta = theta[0] + standardized_features @ theta[1:]
    log_alpha = -np.logaddexp(0, -eta)
    log_one_minus_alpha = -np.logaddexp(0, eta)
    log_mix = np.logaddexp(log_one_minus_alpha + logq_y, log_alpha + logr_y)
    alpha = np.exp(log_alpha)
    neighbor_responsibility = np.exp(log_alpha + logr_y - log_mix)
    derivative = weights * (alpha - neighbor_responsibility)
    loss = float(-weights @ log_mix + 0.5 * slope_l2 * np.square(theta[1:]).sum())
    gradient = np.concatenate(([derivative.sum()], standardized_features.T @ derivative + slope_l2 * theta[1:]))
    return loss, gradient


def training_state_pool(bank, fold_ids, seed):
    """Build the prespecified TRAIN-only OOF observed-state pool."""
    x, y, ell = np.asarray(bank["X"]), np.asarray(bank["y"]), np.asarray(bank["oof_terms"])
    folds = np.asarray(fold_ids)
    if folds.shape != y.shape or not np.issubdtype(folds.dtype, np.integer) or len(np.unique(folds)) < 2:
        raise ValueError("At least two complete reference fold IDs are required")
    d, c = x.shape[1], ell.shape[1]
    budgets = [budget for budget in STATE_BUDGETS if budget < d]
    source = np.repeat(np.arange(len(x)), len(budgets))
    budget = np.tile(budgets, len(x))
    mask = np.zeros((len(source), d), dtype=bool)
    for row, (reference, observed_count) in enumerate(zip(source, budget)):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(reference), int(observed_count), 511]))
        mask[row, rng.choice(d, size=int(observed_count), replace=False)] = True
    observed = np.where(mask, x[source], np.nan)
    # Each query posterior uses that reference's held-out likelihood model.
    logq = v1.log_softmax((ell[source] * mask[:, None, :]).sum(axis=2) - np.log(c))
    q = np.exp(logq)
    neighbor, audit = neighbor_posterior(observed, mask, x, y, K, folds, folds[source], True)
    features = gate_features(q, neighbor, mask, audit["mean_squared_distance"])
    class_counts = np.bincount(y, minlength=c)
    run_state_counts = np.bincount(source, minlength=len(x))
    weights = 1 / (c * class_counts[y[source]] * run_state_counts[source])
    if not np.isclose(weights.sum(), 1):
        raise RuntimeError("Class/run-balanced state weights do not sum to one")
    arrays = {"source_row": source, "fold_id": folds[source], "mask": mask, "observed_x": observed,
              "logq": logq, "q": q, "r": neighbor, "labels": y[source], "budget": budget,
              "training_weight": weights, "features_raw": features}
    arrays.update(audit)
    return arrays


def fit_calibrator(bank, fold_ids, seed):
    """Fit temperature/global mix/gate using training-only OOF state labels.

    Returns a JSON-safe model and an all-ndarray state audit dictionary. There
    is one deterministic gate initialization and no validation/test tuning.
    """
    from scipy.optimize import minimize, minimize_scalar
    states = training_state_pool(bank, fold_ids, seed)
    logq, q, neighbor = states["logq"], states["q"], states["r"]
    labels, weights = states["labels"], states["training_weight"]
    rows = np.arange(len(labels))
    logq_y, logr_y = logq[rows, labels], np.log(neighbor[rows, labels])
    features = states["features_raw"]
    feature_mean = np.sum(weights[:, None] * features, axis=0)
    feature_scale = np.sqrt(np.sum(weights[:, None] * (features - feature_mean) ** 2, axis=0))
    feature_scale = np.where(feature_scale > 1e-12, feature_scale, 1.0)
    standardized = (features - feature_mean) / feature_scale
    states["features_standardized"] = standardized
    def temperature_loss(log_t):
        candidate = v1.log_softmax(logq / np.exp(log_t))
        return float(-weights @ candidate[rows, labels])
    temperature_fit = minimize_scalar(temperature_loss, bounds=(np.log(0.25), np.log(8.0)),
                                     method="bounded", options={"xatol": 1e-10})
    temperature_candidates = [np.log(0.25), 0.0, np.log(8.0), float(temperature_fit.x)]
    chosen_log_t = min(temperature_candidates, key=lambda t: (temperature_loss(t), abs(t)))
    def global_loss(alpha):
        if alpha == 0:
            log_mix = logq_y
        elif alpha == 1:
            log_mix = logr_y
        else:
            log_mix = np.logaddexp(np.log1p(-alpha) + logq_y, np.log(alpha) + logr_y)
        return float(-weights @ log_mix)
    global_fit = minimize_scalar(global_loss, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-10})
    alpha_candidates = [0.0, 1.0, 0.5, float(global_fit.x)]
    global_alpha = min(alpha_candidates, key=lambda a: (global_loss(a), a))
    initial_alpha = np.clip(global_alpha, 1e-4, 1 - 1e-4)
    initial = np.zeros(1 + len(FEATURE_NAMES))
    initial[0] = np.log(initial_alpha / (1 - initial_alpha))
    gate_fit = minimize(gate_objective, initial, args=(standardized, logq_y, logr_y, weights),
                        method="L-BFGS-B", jac=True,
                        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8, "maxls": 40})
    if not np.isfinite(gate_fit.fun) or not np.isfinite(gate_fit.x).all():
        raise RuntimeError("Gate optimizer returned nonfinite parameters")
    gate_eta = gate_fit.x[0] + standardized @ gate_fit.x[1:]
    gate_alpha = _sigmoid(gate_eta)
    gate_log_mix = np.logaddexp(-np.logaddexp(0, gate_eta) + logq_y,
                                -np.logaddexp(0, -gate_eta) + logr_y)
    model = {"version": VERSION, "seed": int(seed), "k": K, "total_pseudocount": PSEUDOCOUNT,
        "state_budgets": sorted(map(int, np.unique(states["budget"]))),
        "classes": int(q.shape[1]), "dimensions": int(bank["X"].shape[1]),
        "temperature": float(np.exp(chosen_log_t)), "global_alpha": float(global_alpha),
        "gate_intercept": float(gate_fit.x[0]), "gate_slopes": gate_fit.x[1:].tolist(),
        "feature_names": FEATURE_NAMES, "feature_mean": feature_mean.tolist(), "feature_scale": feature_scale.tolist(),
        "feature_standardization": "class/run-balanced training OOF-state weighted mean/std",
        "slope_l2": SLOPE_L2, "intercept_penalized": False,
        "neighbor_rule": "v_c proportional to neighbor_count_c/eligible_class_count_c; (k_eff*v_c+1/C)/(k_eff+1)",
        "training_scope": "OOF training references only; neighbor pool and scaler exclude the query's entire fold",
        "diagnostic_update": "frozen original q; temperature and gate modify outer class weights only",
        "optimization": {
            "temperature": {"success": bool(temperature_fit.success), "message": str(temperature_fit.message),
                            "bounds": [0.25, 8.0], "training_nll": temperature_loss(chosen_log_t)},
            "global": {"success": bool(global_fit.success), "message": str(global_fit.message),
                       "bounds": [0.0, 1.0], "training_nll": global_loss(global_alpha)},
            "gate": {"success": bool(gate_fit.success), "message": str(gate_fit.message),
                     "iterations": int(gate_fit.nit), "function_evaluations": int(gate_fit.nfev),
                     "max_iterations": 500, "initial_alpha": float(initial_alpha),
                     "initial_objective": float(gate_objective(initial, standardized, logq_y, logr_y, weights)[0]),
                     "final_objective": float(gate_fit.fun), "unpenalized_training_nll": float(-weights @ gate_log_mix),
                     "gradient_inf_norm": float(np.max(np.abs(gate_fit.jac)))},
            "q_training_nll": float(-weights @ logq_y), "neighbor_training_nll": float(-weights @ logr_y)}}
    states["fitted_gate_alpha"] = gate_alpha
    return model, states


def outer_weights(logq, obs, mask, bank, model):
    """Compute all fixed outer-weight variants; no query labels are accepted."""
    logq, obs, mask = v1._validate(logq, obs, mask, bank, "contextual", 0.5, 8.0, 16)
    if model["classes"] != logq.shape[1] or model["dimensions"] != obs.shape[1]:
        raise ValueError("Calibrator/query class or feature dimensions disagree")
    if model["feature_names"] != FEATURE_NAMES or model["k"] != K:
        raise ValueError("Unexpected calibrator feature or neighbor specification")
    q = np.exp(logq)
    neighbor, diagnostic = neighbor_posterior(obs, mask, bank["X"], bank["y"], K, return_diagnostics=True)
    features = gate_features(q, neighbor, mask, diagnostic["mean_squared_distance"])
    standardized = (features - np.asarray(model["feature_mean"])) / np.asarray(model["feature_scale"])
    gate_alpha = _sigmoid(model["gate_intercept"] + standardized @ np.asarray(model["gate_slopes"]))
    global_alpha = np.full(len(q), model["global_alpha"])
    half = np.full(len(q), 0.5)
    mix = lambda alpha: (1 - alpha[:, None]) * q + alpha[:, None] * neighbor
    probabilities = {"q": q, "neighbor": neighbor, "half": mix(half), "global": mix(global_alpha),
                     "temperature": np.exp(v1.log_softmax(logq / model["temperature"])), "gate": mix(gate_alpha)}
    return {"weights": probabilities, "alpha": {"half": half, "global": global_alpha, "gate": gate_alpha},
            "diagnostics": {"features": features, "features_standardized": standardized, "neighbor": diagnostic}}
