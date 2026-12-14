"""EXP-014 winner-specific, state-dependent calibration for stopping only.

Ranking, diagnostic posteriors and Gaussian models stay frozen. Calibration
targets the realized gain of the already selected winner, never max true gain.
Only the old development runs may be passed to fit_calibrator.
"""
from __future__ import annotations

import numpy as np

import reliability_core as core
import reliability_weight_core as weight

VERSION = "winner_state_stopping_exp014_v1"
FEATURE_NAMES = ["raw_max_gain", "winner_runner_up_gap", "posterior_entropy_normalized",
                 "posterior_neighbor_tv", "observed_fraction"]
LAMBDA_GRID = (.001, .01, .1, 1.)
N_FOLDS = 5
GAIN_SCALE_FLOOR = 1e-4
TRAINING_BUDGETS = np.arange(1, 16)


def winner_features(logq, observed_x, mask, bank, scores):
    """Read only observed values; return five features without modifying scores.

    Input scores must already be frozen acquisition scores. This function does
    not rank using labels or inspect hidden values. Ties follow NumPy argmax's
    first-index rule, exactly as the frozen evidence-acquisition drivers.
    """
    logq, observed, mask = core._validate(logq, observed_x, mask, bank, "contextual", .5, 8., 16)
    values = np.asarray(scores, dtype=float)
    if (values.shape != mask.shape or not np.isfinite(values[~mask]).all()
            or not np.isneginf(values[mask]).all() or (mask.all(axis=1)).any()):
        raise ValueError("Scores must be finite for candidates and -inf for observed channels")
    normalized = core.log_softmax(logq)
    q = np.exp(normalized)
    neighbor, neighbor_audit = weight.neighbor_posterior(observed, mask, bank["X"], bank["y"],
                                                        k=40, return_diagnostics=True)
    if neighbor.shape != q.shape:
        raise ValueError("Diagnostic and neighbor class dimensions differ")
    winner = np.argmax(values, axis=1)
    raw = values[np.arange(len(values)), winner]
    second = values.copy()
    second[np.arange(len(values)), winner] = -np.inf
    runner = second.max(axis=1)
    gap = np.where(np.isfinite(runner), raw - runner, 0.)
    entropy = -(q * normalized).sum(axis=1) / np.log(q.shape[1])
    features = np.column_stack([raw, gap, entropy, .5 * np.abs(q - neighbor).sum(axis=1), mask.mean(axis=1)])
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite stopping features")
    return {"features": features, "raw_max": raw, "winner": winner,
            "runner_up_gap": gap, "neighbor": neighbor, "neighbor_diagnostics": neighbor_audit}


def balanced_run_weights(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        raise ValueError("Expected one integer label for each development source run")
    classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Need at least two classes")
    return 1. / (len(classes) * counts[inverse])


def grouped_folds(labels, source_ids, seed=2026111814):
    labels, sources = np.asarray(labels), np.asarray(source_ids)
    if sources.shape != labels.shape or sources.ndim != 1 or len(np.unique(sources)) != len(sources):
        raise ValueError("Source IDs must identify unique development runs")
    rng = np.random.default_rng(seed)
    folds = np.full(len(labels), -1, dtype=np.int16)
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        if len(rows) < N_FOLDS:
            raise ValueError("Each development class needs at least five source runs")
        # Stable with respect to input row order; no signal values affect folds.
        rows = rows[np.argsort(sources[rows], kind="stable")]
        rng.shuffle(rows)
        for fold, held in enumerate(np.array_split(rows, N_FOLDS)):
            folds[held] = fold
    return folds


def _validate_development(features, raw_max, delta, labels, source_ids):
    features, raw, actual = np.asarray(features, float), np.asarray(raw_max, float), np.asarray(delta, float)
    labels, sources = np.asarray(labels), np.asarray(source_ids)
    if (features.ndim != 3 or features.shape[1:] != (15, len(FEATURE_NAMES))
            or raw.shape != features.shape[:2] or actual.shape != raw.shape
            or labels.shape != (len(raw),) or sources.shape != labels.shape):
        raise ValueError("Expected N independent runs x 15 states (budgets 1..15) x 5 features")
    if not all(np.isfinite(value).all() for value in (features, raw, actual)):
        raise ValueError("Development features, winner scores and realized gains must be finite")
    if not np.array_equal(features[:, :, 0], raw):
        raise ValueError("Feature zero must equal the frozen winner's raw maximum")
    expected_budget = np.broadcast_to(TRAINING_BUDGETS / 41., raw.shape)
    if not np.allclose(features[:, :, 4], expected_budget, atol=1e-12, rtol=0):
        raise ValueError("EXP-014 TEP development states must be budgets 1..15 of 41 channels")
    if (features[:, :, 1] < 0).any() or (features[:, :, 2:4] < -1e-12).any() or (features[:, :, 2:4] > 1 + 1e-12).any():
        raise ValueError("Invalid winner gap, entropy or neighbor TV")
    balanced_run_weights(labels)
    if len(np.unique(sources)) != len(sources):
        raise ValueError("Duplicate development source IDs")
    return features, raw, actual, labels, sources


def _fit_ridge(features, raw, actual, labels, regularization, indices):
    run_weight = balanced_run_weights(labels)
    state_weight = np.repeat(run_weight / raw.shape[1], raw.shape[1])
    x = features[:, :, indices].reshape(-1, len(indices))
    mean = (state_weight[:, None] * x).sum(axis=0)
    centered = x - mean
    scale = np.sqrt((state_weight[:, None] * centered ** 2).sum(axis=0))
    scale = np.where(scale > 1e-12, scale, 1.)
    standardized = centered / scale
    design = np.column_stack([np.ones(len(x)), standardized])
    gain_scale = max(float(np.sqrt(np.sum(state_weight * actual.ravel() ** 2))), GAIN_SCALE_FLOOR)
    # Bias target is predicted winner gain minus realized gain, not max Delta.
    target = (raw.ravel() - actual.ravel()) / gain_scale
    penalty = np.diag(np.r_[0., np.full(len(indices), regularization)])
    gram = (design.T * state_weight) @ design + penalty
    rhs = design.T @ (state_weight * target)
    coefficients = np.linalg.solve(gram, rhs)
    gradient = 2 * (gram @ coefficients - rhs)
    residual = design @ coefficients - target
    return {"feature_indices": list(map(int, indices)), "feature_mean": mean.tolist(), "feature_scale": scale.tolist(),
            "gain_scale": gain_scale, "intercept": float(coefficients[0]), "slopes": coefficients[1:].tolist(),
            "lambda": float(regularization), "fit_runs": len(labels), "fit_states": len(x),
            "ridge_objective": float(np.sum(state_weight * residual ** 2) + regularization * np.sum(coefficients[1:] ** 2)),
            "normal_equation_max_abs_residual": float(np.max(np.abs(gradient))),
            "finite_solution": bool(np.isfinite(coefficients).all())}


def predict_calibrated(raw_max, features, model):
    raw, features = np.asarray(raw_max, float), np.asarray(features, float)
    if features.shape != raw.shape + (len(FEATURE_NAMES),) or not np.isfinite(features).all() or not np.isfinite(raw).all():
        raise ValueError("Prediction feature and raw-score dimensions disagree or contain nonfinite values")
    if not np.array_equal(features[..., 0], raw):
        raise ValueError("Prediction raw maximum differs from feature zero")
    indices = np.asarray(model["feature_indices"], dtype=int)
    standardized = (features[..., indices] - np.asarray(model["feature_mean"])) / np.asarray(model["feature_scale"])
    bias = model["gain_scale"] * (model["intercept"] + standardized @ np.asarray(model["slopes"]))
    result = raw - bias
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite calibrated selected gain")
    return result


def fit_calibrator(features, raw_max, delta, labels, source_ids, seed=2026111814, mode="state"):
    """Fit only old development runs; return JSON model/diagnostics plus arrays.

    All states of a source run share one fold. Fold feature scales and RMS gain
    use only that fold's training runs. Lambda selection uses class/run/state
    balanced out-of-fold MSE; exact numerical ties choose the larger lambda.
    """
    features, raw, actual, labels, sources = _validate_development(features, raw_max, delta, labels, source_ids)
    if mode not in ("state", "affine"):
        raise ValueError("Calibration mode must be state or affine")
    indices = list(range(len(FEATURE_NAMES))) if mode == "state" else [0]
    folds = grouped_folds(labels, sources, seed)
    predictions = np.empty((len(LAMBDA_GRID),) + raw.shape)
    fold_models = []
    for grid_index, regularization in enumerate(LAMBDA_GRID):
        for fold in range(N_FOLDS):
            fit, held = folds != fold, folds == fold
            model = _fit_ridge(features[fit], raw[fit], actual[fit], labels[fit], regularization, indices)
            predictions[grid_index, held] = predict_calibrated(raw[held], features[held], model)
            fold_models.append({"grid_index": grid_index, "fold": fold, "model": model,
                "fit_source_rows": np.flatnonzero(fit).tolist(), "heldout_source_rows": np.flatnonzero(held).tolist()})
    run_weight = balanced_run_weights(labels)
    mse = (np.mean((predictions - actual[None]) ** 2, axis=2) * run_weight[None]).sum(axis=1)
    minimum = mse.min()
    tied = np.flatnonzero(mse == minimum)
    selected = int(tied[-1])  # Ascending grid: stronger regularization wins exact ties.
    model = _fit_ridge(features, raw, actual, labels, LAMBDA_GRID[selected], indices)
    model.update({"version": VERSION, "mode": mode, "feature_names": FEATURE_NAMES,
                  "lambda_grid": list(LAMBDA_GRID), "selected_grid_index": selected,
                  "fold_seed": int(seed), "folds": N_FOLDS, "training_budgets": TRAINING_BUDGETS.tolist(),
                  "dimension": 41, "selection": "minimum class/run/state-balanced OOF winner MSE; exact ties stronger lambda",
                  "target": "raw maximum minus realized log-score gain of the frozen selected winner",
                  "prediction": "raw maximum minus gain_scale times fitted standardized bias; negatives retained",
                  "online_label_or_unread_input": False})
    full = predict_calibrated(raw, features, model)
    diagnostics = {"development_runs": len(raw), "development_states": int(raw.size),
                   "class_counts": {str(int(c)): int(np.sum(labels == c)) for c in np.unique(labels)},
                   "mode": mode, "lambda_grid": list(LAMBDA_GRID), "oof_weighted_mse": mse.tolist(),
                   "selected_lambda": float(LAMBDA_GRID[selected]), "selected_grid_index": selected,
                   "raw_weighted_mse": float(np.sum(run_weight * np.mean((raw - actual) ** 2, axis=1))),
                   "selected_oof_weighted_mse": float(mse[selected]),
                   "full_fit_weighted_mse": float(np.sum(run_weight * np.mean((full - actual) ** 2, axis=1))),
                   "all_ridge_solutions_finite": all(item["model"]["finite_solution"] for item in fold_models) and model["finite_solution"],
                   "no_source_run_crosses_fold": True, "fold_models": fold_models,
                   "fold_scale_and_gain_scale_fitted_without_heldout_rows": True,
                   "no_confirmation_data_used": True}
    arrays = {"source_ids": sources.copy(), "labels": labels.copy(), "fold_ids": folds,
              "features": features.copy(), "raw_max": raw.copy(), "realized_winner_gain": actual.copy(),
              "cv_predictions": predictions, "oof_scores": predictions[selected].copy(),
              "full_fit_scores": full, "run_weight": run_weight, "lambda_grid": np.array(LAMBDA_GRID),
              "training_budgets": TRAINING_BUDGETS.copy()}
    return model, diagnostics, arrays


def _score_paths(scores):
    scores = np.asarray(scores, float)
    if scores.ndim != 2 or scores.shape[1] != 15 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected finite continuation scores for N runs and budgets 1..15")
    return scores


def threshold_counts(scores, specification):
    """Number read for one fixed threshold; first read forced, cap at 16."""
    scores = _score_paths(scores)
    rule = specification["rule"]
    if rule == "always_continue":
        return np.full(len(scores), 16, dtype=np.int16)
    if rule == "always_stop":
        return np.ones(len(scores), dtype=np.int16)
    if rule != "score_leq" or not np.isfinite(specification["threshold"]):
        raise ValueError("Invalid fixed-threshold policy")
    stop = scores <= float(specification["threshold"])
    return np.where(stop.any(axis=1), stop.argmax(axis=1) + 1, 16).astype(np.int16)


def threshold_frontier(scores):
    """Exact expected costs for all distinct development stopping policies.

    Prefix minima suffice: T=16 minus the number of prefixes whose minimum is
    at most the threshold. Runs have equal weight; no label enters this step.
    """
    scores = _score_paths(scores)
    prefix = np.minimum.accumulate(scores, axis=1)
    thresholds, counts = np.unique(prefix, return_counts=True)
    costs = 16. - np.cumsum(counts) / len(scores)
    return {"thresholds": np.r_[-np.inf, thresholds], "expected_reads": np.r_[16., costs]}


def fit_budget_policy(oof_scores, budget):
    """Lock adjacent threshold-policy mixture using OOF scores and cost only.

    One Bernoulli draw at the beginning of a run chooses low or high threshold.
    The analytic expected outcomes of that run-level mixture are reported.
    Signed thresholds are budget controls, not claims of negative physical cost.
    """
    scores = _score_paths(oof_scores)
    budget = float(budget)
    if not np.isfinite(budget) or not 1 <= budget <= 16:
        raise ValueError("Target expected reading budget must be in [1,16]")
    if budget == 1:
        low = high = {"rule": "always_stop", "threshold": None}
        low_cost = high_cost = 1.
        probability_high = 0.
    elif budget == 16:
        low = high = {"rule": "always_continue", "threshold": None}
        low_cost = high_cost = 16.
        probability_high = 0.
    else:
        frontier = threshold_frontier(scores)
        costs, values = frontier["expected_reads"], frontier["thresholds"]
        high_index = int(np.flatnonzero(costs <= budget)[0])
        def specification(index):
            return ({"rule": "always_continue", "threshold": None} if index == 0 else
                    {"rule": "score_leq", "threshold": float(values[index])})
        if abs(costs[high_index] - budget) <= 1e-12:
            low = high = specification(high_index)
            low_cost = high_cost = float(costs[high_index])
            probability_high = 0.
        else:
            low = specification(high_index - 1)
            high = specification(high_index)
            low_cost, high_cost = float(costs[high_index - 1]), float(costs[high_index])
            probability_high = (low_cost - budget) / (low_cost - high_cost)
    policy = {"version": VERSION, "target_budget": budget, "low": low, "high": high,
              "probability_high": float(probability_high), "development_low_cost": low_cost,
              "development_high_cost": high_cost, "development_runs": len(scores),
              "calibrated_from": "selected-lambda OOF score paths, without labels",
              "randomization": "one threshold choice per run; not independent choices at each state",
              "threshold_interpretation": "signed budget-control cutoff in the supplied score units"}
    applied = apply_budget_policy(scores, policy)
    achieved = float(applied["expected_reads"].mean())
    if not np.isclose(achieved, budget, atol=1e-12, rtol=0):
        raise RuntimeError("Threshold mixture failed exact development expected-cost matching")
    policy["development_expected_cost"] = achieved
    return policy


def apply_budget_policy(scores, policy):
    scores = _score_paths(scores)
    probability = float(policy["probability_high"])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid run-level policy mixture probability")
    low, high = threshold_counts(scores, policy["low"]), threshold_counts(scores, policy["high"])
    if (low < high).any():
        raise ValueError("Low-threshold policy must never stop before the high-threshold policy")
    return {"read_count_low": low, "read_count_high": high, "probability_high": probability,
            "expected_reads": (1 - probability) * low + probability * high}


def expected_policy_outcomes(logp, labels, applied):
    """Expected correctness, NLL and reads under a locked run-level mixture."""
    logp, labels = np.asarray(logp, float), np.asarray(labels)
    if logp.ndim != 3 or logp.shape[1] != 17 or labels.shape != (len(logp),):
        raise ValueError("Expected posteriors at all integer budgets 0..16")
    rows = np.arange(len(labels))
    low, high = np.asarray(applied["read_count_low"]), np.asarray(applied["read_count_high"])
    p = float(applied["probability_high"])
    posterior_low, posterior_high = logp[rows, low], logp[rows, high]
    correct_low, correct_high = (posterior_low.argmax(axis=1) == labels), (posterior_high.argmax(axis=1) == labels)
    nll_low, nll_high = -posterior_low[rows, labels], -posterior_high[rows, labels]
    return {"expected_reads": np.asarray(applied["expected_reads"]),
            "expected_correct": (1 - p) * correct_low + p * correct_high,
            "expected_nll": (1 - p) * nll_low + p * nll_high,
            "correct_low": correct_low, "correct_high": correct_high, "nll_low": nll_low, "nll_high": nll_high}
