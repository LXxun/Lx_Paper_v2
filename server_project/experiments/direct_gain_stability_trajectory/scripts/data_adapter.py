"""Observed-only inputs and frozen EXP-012 comparison adapters.

This module never fits a diagnostic, scaler or reference model. Network inputs
use the already fitted full-training scaler. Diagnostic states, gain targets,
and training-reference comparisons retain the original outer-fold coordinates.
"""
from __future__ import annotations

import numpy as np


def network_features(network_x, mask, q, *, validate_observed=True):
    """Return [observed values with zero fill, observed mask, posterior].

    Public inference receives only observed values, a mask and posterior. The
    opt-out is reserved for the unread-value mutation test; even then unread
    values are discarded before constructing network inputs.
    """
    x = np.asarray(network_x, dtype=np.float64)
    m = np.asarray(mask)
    probability = np.asarray(q, dtype=np.float64)
    if x.ndim != 2 or m.shape != x.shape or m.dtype != np.dtype(bool):
        raise ValueError("Observed matrix and boolean mask must have equal shapes")
    if probability.ndim != 2 or len(probability) != len(x):
        raise ValueError("One posterior vector is required per observed state")
    if not np.isfinite(x[m]).all():
        raise ValueError("Observed entries must be finite")
    if validate_observed and not np.isnan(x[~m]).all():
        raise ValueError("Unread entries must be NaN at the inference boundary")
    if (not np.isfinite(probability).all() or (probability < 0).any()
            or not np.allclose(probability.sum(axis=1), 1., rtol=1e-10, atol=1e-12)):
        raise ValueError("Posterior must be finite, nonnegative and normalized")
    return np.concatenate((np.where(m, x, 0.), m.astype(np.float64), probability), axis=1)


def masked_state_mse(prediction, target, candidate_mask):
    """Mean signed-gain squared error over each state's legal candidates."""
    pred, truth = np.asarray(prediction), np.asarray(target)
    candidate = np.asarray(candidate_mask)
    if (pred.shape != truth.shape or candidate.shape != truth.shape
            or candidate.dtype != np.dtype(bool) or pred.ndim != 2):
        raise ValueError("Predictions, targets and boolean candidate mask must match")
    if not candidate.any(axis=1).all():
        raise ValueError("Every evaluated state needs an unread candidate")
    if not np.isfinite(pred[candidate]).all() or not np.isfinite(truth[candidate]).all():
        raise ValueError("Legal predictions and targets must be finite")
    error = np.where(candidate, pred - truth, 0.)
    return np.square(error).sum(axis=1) / candidate.sum(axis=1)


def common_network_coordinates(observed_x, mask, fold_id, nested, deployment_bank):
    """Re-express only observed values using the frozen deployment scaler."""
    observed = np.asarray(observed_x, dtype=np.float64)
    m, folds = np.asarray(mask), np.asarray(fold_id)
    if m.dtype != np.dtype(bool) or m.shape != observed.shape or folds.shape != (len(m),):
        raise ValueError("Bad observed coordinate inputs")
    if not np.isnan(observed[~m]).all() or not np.isfinite(observed[m]).all():
        raise ValueError("Unexpected unread or observed values")
    raw = (observed * nested["outer_scaler_scale"][folds]
           + nested["outer_scaler_mean"][folds])
    result = (raw - deployment_bank["scaler_mean"]) / deployment_bank["scaler_scale"]
    return np.where(m, result, np.nan)


def outer_reference_bank(fold, nested, core):
    """Forward reconstruction of EXP-012's saved nested reference bank.

    Query fold f is absent from references and their diagnosis. Reference fold
    g is also absent from its own likelihood model through saved pair(f,g).
    No fitting routines are called.
    """
    fold = int(fold)
    raw, y, folds = (np.asarray(nested[key]) for key in
                     ("source_X_native", "source_y", "source_fold_ids"))
    references = np.flatnonzero(folds != fold)
    np.testing.assert_array_equal(nested["outer_fit_mask"][fold], folds != fold)
    xref = ((raw[references] - nested["outer_scaler_mean"][fold])
            / nested["outer_scaler_scale"][fold])
    pairs = {tuple(map(int, pair)): i for i, pair in enumerate(nested["pair_folds"])}
    ell = np.empty((len(references), nested["outer_means"].shape[1], raw.shape[1]))
    pair_audit = []
    for inner in np.unique(folds[references]):
        local = np.flatnonzero(folds[references] == inner)
        pair = pairs[tuple(sorted((fold, int(inner))))]
        fit = (folds != fold) & (folds != inner)
        np.testing.assert_array_equal(nested["pair_fit_mask"][pair], fit)
        xx = ((raw[references[local]] - nested["pair_scaler_mean"][pair])
              / nested["pair_scaler_scale"][pair])
        ell[local] = core.likelihood_terms(xx, nested["pair_means"][pair],
                                         nested["pair_variances"][pair])
        pair_audit.append({"inner_fold": int(inner), "pair_index": pair,
                           "reference_rows": int(len(local)), "fit_rows": int(fit.sum())})
    return {"X": xref, "y": y[references], "oof_terms": ell,
            "means": nested["outer_means"][fold],
            "variances": nested["outer_variances"][fold]}, {
        "outer_fold": fold, "reference_count": int(len(references)),
        "query_fold_excluded": True, "reference_own_fold_excluded": True,
        "pairs": pair_audit, "diagnostic_models_fitted": 0}
