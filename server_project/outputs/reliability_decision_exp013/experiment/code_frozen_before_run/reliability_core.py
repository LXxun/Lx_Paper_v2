"""Cross-fitted empirical acquisition gains with observed-context shrinkage.

The online API receives only the current diagnostic posterior, the acquisition
mask and observed values. Unobserved values must be NaN. Training labels are
used to form class-conditional reference distributions; query labels never
enter this module. Full diagnostic parameters follow tep_baselines exactly.
"""
from __future__ import annotations

import numpy as np

VERSION = "crossfit_context_gain_v1"


def logsumexp(x, axis, keepdims=False):
    """Stable NumPy reduction; callers ensure a finite maximum per slice."""
    maximum = np.max(x, axis=axis, keepdims=True)
    value = maximum + np.log(np.exp(x - maximum).sum(axis=axis, keepdims=True))
    return value if keepdims else np.squeeze(value, axis=axis)


def log_softmax(x):
    return x - logsumexp(x, axis=1, keepdims=True)


def likelihood_terms(x, means, variances):
    return -0.5 * (np.log(2 * np.pi * variances)[None, :, :] +
                   (x[:, None, :] - means[None, :, :]) ** 2 /
                   variances[None, :, :])


def _fit_gaussian(x, y, n_classes):
    # Same MLE, floor and Fisher definition as tep_baselines.fit_gaussian.
    # Class count is generalized solely to allow small synthetic unit tests.
    means = np.stack([x[y == c].mean(axis=0) for c in range(n_classes)])
    raw_vars = np.stack([x[y == c].var(axis=0, ddof=0) for c in range(n_classes)])
    floor = np.maximum(0.01 * x.var(axis=0, ddof=0), 1e-8)
    variances = np.maximum(raw_vars, floor[None, :])
    fisher = means.var(axis=0, ddof=0) / np.maximum(variances.mean(axis=0), 1e-12)
    return means, variances, floor, fisher, np.argsort(-fisher, kind="stable")


def build_reference_bank(x_train, y_train, n_folds=5, seed=20261118):
    """Fit full Gaussian and per-row held-out likelihoods from TRAIN only.

    X in the returned bank uses the full-training scaler for context distances.
    Each OOF likelihood uses its own fold-training scaler and Gaussian. Fold
    coordinate Jacobians are class-independent and cancel in the gain ratio.
    Labels must be consecutive integers starting at zero. No reference row is
    discarded, and a held-out row never fits its own likelihood model/scaler.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    raw = np.asarray(x_train, dtype=np.float64)
    y_input = np.asarray(y_train)
    if raw.ndim != 2 or len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError("x_train must be a nonempty finite [N,D] raw-feature array")
    if y_input.shape != (len(raw),) or not np.issubdtype(y_input.dtype, np.integer):
        raise ValueError("y_train must contain one integer class label per row")
    y = y_input.astype(np.int64, copy=True)
    classes, counts = np.unique(y, return_counts=True)
    if not np.array_equal(classes, np.arange(len(classes))) or len(classes) < 2:
        raise ValueError("Classes must be consecutive 0..C-1, with at least two classes")
    if not isinstance(n_folds, (int, np.integer)) or n_folds < 2 or counts.min() < n_folds:
        raise ValueError("Every class needs at least n_folds rows, and n_folds >= 2")
    n, d = raw.shape
    c = len(classes)
    scaler = StandardScaler().fit(raw)
    x = scaler.transform(raw)
    means, variances, floor, fisher, order = _fit_gaussian(x, y, c)
    oof = np.empty((n, c, d), dtype=np.float64)
    fold_ids = np.full(n, -1, dtype=np.int16)
    fold_manifest = []
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (fit_idx, held_idx) in enumerate(splitter.split(raw, y)):
        fold_scaler = StandardScaler().fit(raw[fit_idx])
        fit_x = fold_scaler.transform(raw[fit_idx])
        fold_means, fold_vars, _, _, _ = _fit_gaussian(fit_x, y[fit_idx], c)
        oof[held_idx] = likelihood_terms(fold_scaler.transform(raw[held_idx]), fold_means, fold_vars)
        fold_ids[held_idx] = fold
        fold_manifest.append({
            "fold": fold, "fit_indices": fit_idx.tolist(), "heldout_indices": held_idx.tolist(),
            "fit_class_counts": np.bincount(y[fit_idx], minlength=c).tolist(),
            "heldout_class_counts": np.bincount(y[held_idx], minlength=c).tolist(),
            "scaler_mean": fold_scaler.mean_.tolist(), "scaler_scale": fold_scaler.scale_.tolist(),
        })
    if np.any(fold_ids < 0) or not np.isfinite(oof).all():
        raise RuntimeError("Reference cross-fitting failed coverage or finite-value checks")
    return {
        "version": VERSION, "X": x, "y": y, "oof_terms": oof,
        "means": means, "variances": variances, "variance_floor": floor,
        "fisher": fisher, "fixed_order": order,
        "scaler_mean": scaler.mean_.copy(), "scaler_scale": scaler.scale_.copy(),
        "fold_ids": fold_ids, "fold_manifest": fold_manifest,
        "class_counts": counts, "n_folds": int(n_folds), "seed": int(seed),
    }


def _validate(logq, observed_x, mask, bank, mode, bandwidth, kappa, batch_size):
    logq = np.asarray(logq, dtype=np.float64)
    observed_x = np.asarray(observed_x, dtype=np.float64)
    mask = np.asarray(mask)
    if mode not in ("global", "contextual"):
        raise ValueError("mode must be global or contextual")
    if not np.isfinite(bandwidth) or bandwidth <= 0 or not np.isfinite(kappa) or kappa < 0:
        raise ValueError("bandwidth must be positive; kappa must be nonnegative")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    x = np.asarray(bank["X"])
    y = np.asarray(bank["y"])
    ell = np.asarray(bank["oof_terms"])
    variances = np.asarray(bank["variances"])
    if x.ndim != 2 or ell.ndim != 3 or y.shape != (len(x),):
        raise ValueError("Malformed reference-bank shapes")
    n, c, d = ell.shape
    if x.shape != (n, d) or variances.shape != (c, d):
        raise ValueError("Reference-bank feature/class dimensions disagree")
    if logq.ndim != 2 or logq.shape[1] != c or observed_x.shape != (len(logq), d):
        raise ValueError("Query posterior/observations have invalid shapes")
    if mask.shape != observed_x.shape or mask.dtype != np.dtype(bool):
        raise ValueError("mask must be boolean with the observed_x shape")
    if np.isnan(logq).any() or np.isposinf(logq).any() or not np.isfinite(logq).any(axis=1).all():
        raise ValueError("Each posterior needs a finite class score and no NaN/+inf")
    if not np.isfinite(observed_x[mask]).all() or not np.isnan(observed_x[~mask]).all():
        raise ValueError("Observed entries must be finite and every unread entry must be NaN")
    if (not np.issubdtype(y.dtype, np.integer) or
            not np.array_equal(np.unique(y), np.arange(c))):
        raise ValueError("Reference labels must cover all consecutive class indices")
    if not (np.isfinite(x).all() and np.isfinite(ell).all() and
            np.isfinite(variances).all() and (variances > 0).all()):
        raise ValueError("Reference data/likelihoods must be finite and variances positive")
    return log_softmax(logq), observed_x, mask


def _numpy_batch(logq, observed_x, mask, bank, mode, bandwidth, kappa):
    x, y, ell = bank["X"], bank["y"], bank["oof_terms"]
    b, c = logq.shape
    n, _, d = ell.shape
    q = np.exp(logq)
    weights = np.zeros((b, n), dtype=np.float64)
    ess = np.empty((b, c), dtype=np.float64)
    rho = np.empty((b, c), dtype=np.float64)
    if mode == "contextual":
        diff = np.where(mask[:, None, :], np.nan_to_num(observed_x)[:, None, :] - x[None, :, :], 0.0)
        distance = (diff * diff / bank["variances"][y][None, :, :]).sum(axis=2)
        distance /= np.maximum(mask.sum(axis=1), 1)[:, None]
    for cls in range(c):
        indices = np.flatnonzero(y == cls)
        if mode == "global":
            w = np.full((b, len(indices)), 1.0 / len(indices))
            ess[:, cls] = len(indices)
            rho[:, cls] = 0.0
        else:
            logits = -distance[:, indices] / (2 * bandwidth * bandwidth)
            w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            ess[:, cls] = 1.0 / np.square(w).sum(axis=1)
            rho[:, cls] = ess[:, cls] / (ess[:, cls] + kappa)
            w = rho[:, cls, None] * w + (1 - rho[:, cls, None]) / len(indices)
        weights[:, indices] = q[:, cls, None] * w
    # Work feature-wise to keep CPU memory bounded. GPU version batches all D.
    result = np.empty((b, d), dtype=np.float64)
    true_terms = ell[np.arange(n), y, :]
    for j in range(d):
        denominator = logsumexp(logq[:, None, :] + ell[None, :, :, j], axis=2)
        result[:, j] = np.sum(weights * (true_terms[None, :, j] - denominator), axis=1)
    result[mask] = -np.inf
    return result, ess, rho


def _torch_cache(bank, device, dtype):
    import torch
    # Pointer/shape/strides prevent shallow-copy ablations from reusing OOF data
    # after replacing the likelihood array with in-sample likelihoods.
    signature = tuple((key, id(bank[key]), np.asarray(bank[key]).shape,
                       np.asarray(bank[key]).strides)
                      for key in ("X", "y", "oof_terms", "variances"))
    key = (str(torch.device(device)), str(dtype), signature)
    cache = bank.setdefault("_device_cache", {})
    if key not in cache:
        y = torch.as_tensor(bank["y"], dtype=torch.long, device=device)
        ell = torch.as_tensor(bank["oof_terms"], dtype=dtype, device=device)
        x = torch.as_tensor(bank["X"], dtype=dtype, device=device)
        variances = torch.as_tensor(bank["variances"], dtype=dtype, device=device)
        indices = [torch.nonzero(y == cls, as_tuple=True)[0] for cls in range(ell.shape[1])]
        cache[key] = {"x": x, "y": y, "ell": ell, "indices": indices,
                      "row_variances": variances[y],
                      "true_terms": ell[torch.arange(len(y), device=device), y, :]}
    return cache[key]


def _torch_batch(logq, observed_x, mask, bank, mode, bandwidth, kappa, device, dtype):
    import torch
    data = _torch_cache(bank, device, dtype)
    x, y, ell = data["x"], data["y"], data["ell"]
    lq = torch.as_tensor(logq, dtype=dtype, device=device)
    obs = torch.as_tensor(np.nan_to_num(observed_x), dtype=dtype, device=device)
    selected = torch.as_tensor(mask, dtype=torch.bool, device=device)
    q = torch.exp(lq)
    b, c = lq.shape
    n, _, d = ell.shape
    weights = torch.zeros((b, n), dtype=dtype, device=device)
    ess = torch.empty((b, c), dtype=dtype, device=device)
    rho = torch.empty_like(ess)
    if mode == "contextual":
        diff = torch.where(selected[:, None, :], obs[:, None, :] - x[None, :, :], 0.0)
        distance = (diff.square() / data["row_variances"][None, :, :]).sum(dim=2)
        distance /= selected.sum(dim=1).clamp(min=1)[:, None]
    for cls, indices in enumerate(data["indices"]):
        if mode == "global":
            w = torch.full((b, len(indices)), 1.0 / len(indices), dtype=dtype, device=device)
            ess[:, cls] = len(indices)
            rho[:, cls] = 0.0
        else:
            w = torch.softmax(-distance[:, indices] / (2 * bandwidth * bandwidth), dim=1)
            ess[:, cls] = 1.0 / w.square().sum(dim=1)
            rho[:, cls] = ess[:, cls] / (ess[:, cls] + kappa)
            w = rho[:, cls, None] * w + (1 - rho[:, cls, None]) / len(indices)
        weights[:, indices] = q[:, cls, None] * w
    denominator = torch.logsumexp(lq[:, None, :, None] + ell[None, :, :, :], dim=2)
    result = (weights[:, :, None] * (data["true_terms"][None, :, :] - denominator)).sum(dim=1)
    result[selected] = -torch.inf
    return result.cpu().numpy(), ess.cpu().numpy(), rho.cpu().numpy()


def scores(logq, observed_x, mask, bank, mode="contextual", bandwidth=1.0,
           kappa=8.0, device="cpu", return_diagnostics=False, batch_size=16,
           dtype="float64"):
    """Return expected log-score improvement for every unread feature [B,D].

    Context observations use bank's full-training standardized units. ``cpu``
    or ``numpy`` use the transparent NumPy implementation. ``torch:cpu`` and
    CUDA device strings use PyTorch, with float64 default. GPU reference
    tensors are cached under bank['_device_cache']; omit this transient key
    when serializing a bank. Replace, rather than mutate, bank arrays when
    making an ablation, or clear '_device_cache' after an in-place change.

    Returned scores may be negative. Read channels receive -inf, including
    every channel at the full-acquisition endpoint. The optional diagnostics
    dictionary contains per-class ESS, shrinkage rho, and posterior-weighted
    ESS; no actual query label or unread value is consumed.
    """
    logq, observed_x, mask = _validate(logq, observed_x, mask, bank, mode,
                                      bandwidth, kappa, batch_size)
    if dtype not in ("float64", "float32"):
        raise ValueError("dtype must be float64 or float32")
    use_torch = str(device) not in ("cpu", "numpy")
    if use_torch:
        import torch
        torch_device = "cpu" if device == "torch:cpu" else device
        torch_dtype = torch.float64 if dtype == "float64" else torch.float32
    result = np.empty_like(observed_x)
    ess = np.empty_like(logq)
    rho = np.empty_like(logq)
    for start in range(0, len(logq), batch_size):
        stop = min(start + batch_size, len(logq))
        args = (logq[start:stop], observed_x[start:stop], mask[start:stop],
                bank, mode, bandwidth, kappa)
        if use_torch:
            with torch.no_grad():
                values, batch_ess, batch_rho = _torch_batch(*args, torch_device, torch_dtype)
        else:
            values, batch_ess, batch_rho = _numpy_batch(*args)
        result[start:stop], ess[start:stop], rho[start:stop] = values, batch_ess, batch_rho
    if return_diagnostics:
        return result, {"class_ess": ess, "class_rho": rho,
                        "posterior_weighted_ess": (np.exp(logq) * ess).sum(axis=1),
                        "observed_count": mask.sum(axis=1), "mode": mode,
                        "bandwidth": bandwidth, "kappa": kappa}
    return result


def numpy_reference(logq, observed_x, mask, bank, mode="contextual", bandwidth=1.0, kappa=8.0):
    """Literal scalar-loop reference for small synthetic verification only."""
    logq, observed_x, mask = _validate(logq, observed_x, mask, bank, mode, bandwidth, kappa, 1)
    x, y, ell = bank["X"], bank["y"], bank["oof_terms"]
    result = np.full_like(observed_x, -np.inf)
    for b in range(len(logq)):
        for j in np.flatnonzero(~mask[b]):
            total = 0.0
            for c in range(logq.shape[1]):
                indices = np.flatnonzero(y == c)
                if mode == "global" or not mask[b].any():
                    weights = np.full(len(indices), 1 / len(indices))
                else:
                    distances = np.asarray([
                        np.mean((observed_x[b, mask[b]] - x[i, mask[b]]) ** 2 /
                                bank["variances"][c, mask[b]]) for i in indices])
                    logits = -distances / (2 * bandwidth ** 2)
                    weights = np.exp(logits - logsumexp(logits, axis=0))
                    ess = 1 / np.sum(weights ** 2)
                    rho = ess / (ess + kappa)
                    weights = rho * weights + (1 - rho) / len(indices)
                for i, weight in zip(indices, weights):
                    gain = ell[i, c, j] - logsumexp(logq[b] + ell[i, :, j], axis=0)
                    total += np.exp(logq[b, c]) * weight * gain
            result[b, j] = total
    return result
