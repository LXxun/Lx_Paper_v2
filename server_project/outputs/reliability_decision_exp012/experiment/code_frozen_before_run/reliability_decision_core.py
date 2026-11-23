"""EXP-012: nested-training decision supervision, frozen deployment diagnosis.

An outer query fold is absent from its diagnostic, reference library and
neighbor pool. A reference's own fold is also absent from its inner likelihood
fit. The gate changes only the outer class weights of the existing CCG H.
"""
from __future__ import annotations

import numpy as np

import reliability_core as core
import reliability_weight_core as weight

VERSION = "decision_supervised_outer_weight_exp012"
METHODS = ["joint_gate", "rank_gate", "level_gate", "nll_gate", "joint_global", "q", "neighbor"]
GATES = METHODS[:4]
SLOPE_L2 = .01
SCALE_FLOOR = 1e-8


def _folds(labels, fold_ids):
    y, folds = np.asarray(labels), np.asarray(fold_ids)
    unique = np.unique(folds)
    if (folds.shape != y.shape or len(unique) < 3 or
            not np.array_equal(unique, np.arange(len(unique))) or
            not np.array_equal(np.unique(y), np.arange(len(np.unique(y))))):
        raise ValueError("Consecutive classes and at least three existing folds required")
    pairs = np.array([(f, g) for f in unique for g in unique if f < g], dtype=int)
    for f, g in pairs:
        if len(np.unique(y[(folds != f) & (folds != g)])) != len(np.unique(y)):
            raise ValueError("Nested pair exclusion removes a class")
    return y, folds, unique, pairs


def _layout(x, y, folds, seed):
    budgets = [b for b in weight.STATE_BUDGETS if b < x.shape[1]]
    source = np.repeat(np.arange(len(y)), len(budgets))
    budget = np.tile(budgets, len(y))
    masks = np.zeros((len(source), x.shape[1]), dtype=bool)
    for row, (run, count) in enumerate(zip(source, budget)):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(run), int(count), 511]))
        masks[row, rng.choice(x.shape[1], size=int(count), replace=False)] = True
    counts = np.bincount(y)
    training_weight = 1 / (len(counts) * counts[y[source]] * len(budgets))
    return {"source_row": source, "fold_id": folds[source], "mask": masks,
            "candidate_mask": ~masks, "labels": y[source], "budget": budget,
            "training_weight": training_weight}


def _build_pool(native_x, y, folds, nested, seed, device):
    states = _layout(native_x, y, folds, seed)
    source, mask = states["source_row"], states["mask"]
    m, d = mask.shape
    c = len(np.unique(y))
    for key in ["observed_x", "Gq", "GNN", "Delta"]:
        states[key] = np.full((m, d), np.nan)
    for key in ["logq", "q", "r"]:
        states[key] = np.empty((m, c))
    states["features_raw"] = np.empty((m, len(weight.FEATURE_NAMES)))
    states["neighbor_indices"] = np.full((m, min(weight.K, len(y))), -1, dtype=int)
    for key in ["neighbor_class_counts", "eligible_class_counts"]:
        states[key] = np.empty((m, c), dtype=int)
    for key in ["effective_k", "eligible_reference_count"]:
        states[key] = np.empty(m, dtype=int)
    states["mean_squared_distance"] = np.empty(m)
    states["reference_mean"] = np.empty((m, d))
    states["reference_scale"] = np.empty((m, d))
    pair_lookup = {tuple(pair): j for j, pair in enumerate(nested["pair_folds"])}
    for fold in np.unique(folds):
        selected = np.flatnonzero(states["fold_id"] == fold)
        references = np.flatnonzero(folds != fold)
        center, scale = nested["outer_scaler_mean"][fold], nested["outer_scaler_scale"][fold]
        xref = (native_x[references] - center) / scale
        xquery = (native_x[source[selected]] - center) / scale
        ell_ref = np.empty((len(references), c, d))
        for inner in np.unique(folds[references]):
            local = np.flatnonzero(folds[references] == inner)
            pair = pair_lookup[tuple(sorted((int(fold), int(inner))))]
            raw_ref = native_x[references[local]]
            pair_x = (raw_ref - nested["pair_scaler_mean"][pair]) / nested["pair_scaler_scale"][pair]
            ell_ref[local] = core.likelihood_terms(pair_x, nested["pair_means"][pair], nested["pair_variances"][pair])
        bank = {"X": xref, "y": y[references], "oof_terms": ell_ref,
                "means": nested["outer_means"][fold], "variances": nested["outer_variances"][fold]}
        ell_query = core.likelihood_terms(xquery, bank["means"], bank["variances"])
        lq = core.log_softmax((ell_query * mask[selected, None, :]).sum(axis=2) - np.log(c))
        observed = np.where(mask[selected], xquery, np.nan)
        neighbor, audit = weight.neighbor_posterior(observed, mask[selected], xref, y[references],
                                                   k=weight.K, return_diagnostics=True)
        h = weight.class_conditional_gains(lq, observed, mask[selected], bank, device=device, h=.5, kappa=8)
        q = np.exp(lq)
        gq = weight.weighted_scores(h, q, mask[selected])
        gn = weight.weighted_scores(h, neighbor, mask[selected])
        # Offline labels/unread values form targets only after H/q/NN are made.
        denominator = core.logsumexp(lq[:, :, None] + ell_query, axis=1)
        actual = ell_query[np.arange(len(selected)), states["labels"][selected], :] - denominator
        for name, values in [("observed_x", observed), ("logq", lq), ("q", q), ("r", neighbor)]:
            states[name][selected] = values
        for name, values in [("Gq", gq), ("GNN", gn), ("Delta", actual)]:
            states[name][selected] = np.where(mask[selected], np.nan, values)
        states["features_raw"][selected] = weight.gate_features(q, neighbor, mask[selected], audit["mean_squared_distance"])
        local_neighbors = audit["neighbor_indices"]
        global_neighbors = np.full_like(local_neighbors, -1)
        valid_neighbors = local_neighbors >= 0
        global_neighbors[valid_neighbors] = references[local_neighbors[valid_neighbors]]
        states["neighbor_indices"][selected, :global_neighbors.shape[1]] = global_neighbors
        for name in ["neighbor_class_counts", "eligible_class_counts", "effective_k", "eligible_reference_count",
                     "mean_squared_distance", "reference_mean", "reference_scale"]:
            states[name][selected] = audit[name]
        # Drop the CUDA cache when moving to the next independent outer bank.
        bank.pop("_device_cache", None)
    return states


def _audit_and_arrays(kind, x, y, folds, pairs):
    outer_fit = np.stack([folds != f for f in np.unique(folds)])
    pair_fit = np.stack([(folds != f) & (folds != g) for f, g in pairs])
    arrays = {"source_X_native": x.copy(), "source_y": y.copy(), "source_fold_ids": folds.copy(),
              "outer_fit_mask": outer_fit, "pair_fit_mask": pair_fit, "pair_folds": pairs.copy()}
    audit = {"kind": kind, "outer_folds": len(outer_fit), "unique_inner_pair_fits": len(pairs),
        "inner_rule": "Remaining old folds; likelihood for reference fold g excludes entire outer f and inner g",
        "outer": [{"fold": int(f), "query_rows": np.flatnonzero(folds == f).tolist(),
                   "fit_rows": np.flatnonzero(outer_fit[f]).tolist()} for f in np.unique(folds)],
        "pairs": [{"pair_index": int(p), "excluded_folds": [int(f), int(g)],
                   "fit_rows": np.flatnonzero(pair_fit[p]).tolist(),
                   "class_counts": np.bincount(y[pair_fit[p]], minlength=len(np.unique(y))).tolist()}
                  for p, (f, g) in enumerate(pairs)],
        "outer_query_entire_fold_excluded_from_H_q_NN_and_scalers": True,
        "reference_own_fold_excluded_from_its_likelihood_fit": True,
        "final_deployment_bank_not_modified": True}
    return audit, arrays


def build_tep_training_states(bank, seed, device="cpu"):
    """Reconstruct raw training coordinates; refit identical fold-local GNB."""
    from sklearn.preprocessing import StandardScaler
    y, folds, unique, pairs = _folds(bank["y"], bank["fold_ids"])
    raw = np.asarray(bank["X"]) * bank["scaler_scale"] + bank["scaler_mean"]
    audit, nested = _audit_and_arrays("tep_gaussian", raw, y, folds, pairs)
    outer, pair_models = [], []
    for fit_masks, models in [(nested["outer_fit_mask"], outer), (nested["pair_fit_mask"], pair_models)]:
        for fit in fit_masks:
            scaler = StandardScaler().fit(raw[fit])
            means, variances, floor, _, _ = core._fit_gaussian(scaler.transform(raw[fit]), y[fit], len(np.unique(y)))
            models.append((scaler.mean_, scaler.scale_, means, variances, floor))
    for prefix, models in [("outer", outer), ("pair", pair_models)]:
        for index, key in enumerate(["scaler_mean", "scaler_scale", "means", "variances", "variance_floor"]):
            nested[prefix + "_" + key] = np.stack([model[index] for model in models])
    errors = []
    for fold in unique:
        held = folds == fold
        x = (raw[held] - nested["outer_scaler_mean"][fold]) / nested["outer_scaler_scale"][fold]
        ell = core.likelihood_terms(x, nested["outer_means"][fold], nested["outer_variances"][fold])
        # A class-independent density-coordinate constant cancels in all gains.
        contrast = ell - ell[:, :1]
        saved = bank["oof_terms"][held] - bank["oof_terms"][held, :1]
        np.testing.assert_allclose(contrast, saved, rtol=1e-8, atol=1e-8,
                                   err_msg="Outer Gaussian must reproduce frozen OOF class contrasts")
        errors.append(float(np.max(np.abs(contrast - saved))))
    audit.update({"seed": int(seed), "raw_coordinate_source": "Frozen X * full-training scaler_scale + scaler_mean",
                  "fold_gaussian": "Original StandardScaler and reliability_core._fit_gaussian including variance floor",
                  "outer_oof_class_contrast_max_absolute_error": errors})
    return _build_pool(raw, y, folds, nested, seed, device), audit, nested


def build_scm_training_states(training_arrays, quality, graph_seed, seed, device="cpu"):
    """Reuse saved outer member0; inner fits use original fixed prior masks."""
    import scm_generate as scm
    if quality not in ["clean", "perturbed"]:
        raise ValueError("Unknown mechanism quality")
    t = training_arrays
    x = np.asarray(t["train_x"])
    y, folds, unique, pairs = _folds(t["train_y"], t["fold_ids"])
    trajectories = np.asarray(t["train_trajectories"])
    normal = np.asarray(t["normal_train_trajectories"])
    np.testing.assert_array_equal(x, trajectories[:, scm.FEATURE_START:].mean(axis=1))
    audit, nested = _audit_and_arrays("scm_mechanism_" + quality, x, y, folds, pairs)
    for name, source in [("means", "mu"), ("variances", "var"), ("model_A", "A"), ("model_b", "b")]:
        nested["outer_" + name] = np.asarray(t[f"fold_member0_{source}_{quality}"]).copy()
    nested["outer_scaler_mean"] = np.zeros((len(unique), x.shape[1]))
    nested["outer_scaler_scale"] = np.ones_like(nested["outer_scaler_mean"])
    nested["pair_scaler_mean"] = np.zeros((len(pairs), x.shape[1]))
    nested["pair_scaler_scale"] = np.ones_like(nested["pair_scaler_mean"])
    for name in ["means", "variances", "model_A", "model_b"]:
        nested["pair_" + name] = np.empty((len(pairs),) + nested["outer_" + name].shape[1:])
    nested["fixed_prior_masks"] = np.asarray(t[f"model_mask_{quality}"]).copy()
    nested["pair_bootstrap_prefault_global_rows"] = np.full((len(pairs), len(y)), -1, dtype=int)
    nested["pair_bootstrap_fault_global_rows"] = np.full((len(pairs), len(np.unique(y)), int(np.bincount(y).max())), -1, dtype=int)
    nested["pair_bootstrap_normal_rows"] = np.empty((len(pairs), len(normal)), dtype=int)
    errors = []
    for fold in unique:
        held = folds == fold
        ell = core.likelihood_terms(x[held], nested["outer_means"][fold], nested["outer_variances"][fold])
        np.testing.assert_array_equal(ell, t[f"oof_terms_{quality}"][held])
        errors.append(float(np.max(np.abs(ell - t[f"oof_terms_{quality}"][held]))))
    for pair, fit in enumerate(nested["pair_fit_mask"]):
        rows = np.flatnonzero(fit)
        fitted, metadata = scm.fit_ensembles(trajectories[rows], y[rows], normal,
            t["model_mask_clean"], t["model_mask_perturbed"], int(graph_seed))
        for name, source in [("means", "mu"), ("variances", "var"), ("model_A", "model_A"), ("model_b", "model_b")]:
            nested["pair_" + name][pair] = fitted[f"{source}_{quality}"][0]
        prefault = rows[fitted["model_bootstrap_prefault_train_indices"][0]]
        fault = rows[fitted["model_bootstrap_fault_train_indices"][0]]
        nested["pair_bootstrap_prefault_global_rows"][pair, :len(prefault)] = prefault
        nested["pair_bootstrap_fault_global_rows"][pair, :, :fault.shape[1]] = fault
        nested["pair_bootstrap_normal_rows"][pair] = fitted["model_bootstrap_normal_train_indices"][0]
        audit["pairs"][pair]["member0_fit_metadata"] = metadata[quality][0]
    audit.update({"quality": quality, "graph_seed": int(graph_seed), "seed": int(seed),
        "outer_models": "Saved fold member0; exact frozen OOF likelihood equality checked",
        "inner_models": "Original scm_generate.fit_ensembles, member0, saved prior masks, original graph seed",
        "normal_training_runs_shared": len(normal), "held_fault_prefault_trajectories_also_excluded": True,
        "truth_parameters_accessed": False, "outer_oof_likelihood_max_absolute_error": errors})
    return _build_pool(x, y, folds, nested, seed, device), audit, nested


def loss_components(states):
    """Per-state quadratic coefficients in alpha, with candidate equal weights."""
    valid = np.asarray(states["candidate_mask"])
    count = valid.sum(axis=1)
    if valid.dtype != np.dtype(bool) or (count == 0).any():
        raise ValueError("Each state requires at least one unread candidate")
    for name in ["Gq", "GNN", "Delta"]:
        if not np.isfinite(states[name][valid]).all() or not np.isnan(states[name][~valid]).all():
            raise ValueError("Gains must be finite on candidates and NaN on observed channels")
    base = np.where(valid, states["Gq"] - states["Delta"], 0.)
    slope = np.where(valid, states["GNN"] - states["Gq"], 0.)
    base_mean = base.sum(axis=1) / count
    slope_mean = slope.sum(axis=1) / count
    base_centered = np.where(valid, base - base_mean[:, None], 0.)
    slope_centered = np.where(valid, slope - slope_mean[:, None], 0.)
    rank = np.column_stack([(slope_centered ** 2).sum(axis=1) / count,
                           (slope_centered * base_centered).sum(axis=1) / count,
                           (base_centered ** 2).sum(axis=1) / count])
    level = np.column_stack([slope_mean ** 2, slope_mean * base_mean, base_mean ** 2])
    target_energy = np.where(valid, states["Delta"] ** 2, 0.).sum(axis=1) / count
    training_weight = np.asarray(states["training_weight"])
    if (training_weight <= 0).any() or not np.isclose(training_weight.sum(), 1):
        raise ValueError("Positive normalized training weights required")
    s2 = max(float(training_weight @ target_energy), SCALE_FLOOR)
    return {"rank": rank, "level": level, "joint": rank + level, "s2": s2,
            "target_energy_by_state": target_energy}


def decision_objective(theta, features, coefficients, training_weight, s2, slope_l2=SLOPE_L2):
    """Quadratic decision loss through a sigmoid gate and exact gradient."""
    alpha = weight._sigmoid(theta[0] + features @ theta[1:])
    a, b, c = coefficients.T
    data_loss = float(training_weight @ (a * alpha ** 2 + 2 * b * alpha + c) / s2)
    derivative = training_weight * 2 * (a * alpha + b) / s2 * alpha * (1 - alpha)
    loss = data_loss + .5 * slope_l2 * np.square(theta[1:]).sum()
    gradient = np.r_[derivative.sum(), features.T @ derivative + slope_l2 * theta[1:]]
    return float(loss), gradient


def _quadratic_mean(coefficients, alpha, weights):
    return float(weights @ (coefficients[:, 0] * alpha ** 2 + 2 * coefficients[:, 1] * alpha + coefficients[:, 2]))


def fit_decision_calibrators(states):
    """Fit four gates on one nested pool; global joint alpha has closed form."""
    from scipy.optimize import minimize
    components = loss_components(states)
    weights = np.asarray(states["training_weight"])
    features = np.asarray(states["features_raw"])
    mean = (weights[:, None] * features).sum(axis=0)
    scale = np.sqrt((weights[:, None] * (features - mean) ** 2).sum(axis=0))
    scale = np.where(scale > 1e-12, scale, 1.)
    standardized = (features - mean) / scale
    labels, logq, neighbor = states["labels"], states["logq"], states["r"]
    rows = np.arange(len(labels))
    logq_y, logr_y = logq[rows, labels], np.log(neighbor[rows, labels])
    model = {"version": VERSION, "classes": int(logq.shape[1]), "dimensions": int(states["mask"].shape[1]),
             "k": weight.K, "total_pseudocount": weight.PSEUDOCOUNT, "feature_names": weight.FEATURE_NAMES,
             "feature_mean": mean.tolist(), "feature_scale": scale.tolist(), "s2": components["s2"],
             "s2_floor": SCALE_FLOOR, "slope_l2": SLOPE_L2, "intercept_penalized": False,
             "initial_alpha_all_gates": .5, "initial_slopes_all_gates": 0.,
             "objectives": {"joint_gate": "(R+Z)/s2", "rank_gate": "R/s2", "level_gate": "Z/s2",
                            "nll_gate": "Class/run-balanced mixture NLL", "joint_global": "(R+Z)/s2"},
             "R": "mean_J[(e-mean_J(e))^2]", "Z": "mean_J(e)^2", "e": "G_alpha-Delta",
             "s2_definition": "max(weighted mean_state mean_candidate Delta^2, 1e-8)",
             "state_budgets": sorted(map(int, np.unique(states["budget"]))),
             "deployment": "Frozen original q and H; only outer q/NN mixture changes", "gates": {}, "optimization": {}}
    diagnostics = {"states": len(labels), "runs": len(np.unique(states["source_row"])),
                   "s2": components["s2"], "methods": {}}
    initial = np.zeros(1 + features.shape[1])
    options = {"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8, "maxls": 40}
    for method in GATES:
        if method == "nll_gate":
            objective = weight.gate_objective
            arguments = (standardized, logq_y, logr_y, weights, SLOPE_L2)
        else:
            objective = decision_objective
            arguments = (standardized, components[method.replace("_gate", "")], weights, components["s2"], SLOPE_L2)
        result = minimize(objective, initial, args=arguments, method="L-BFGS-B", jac=True, options=options)
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise RuntimeError("Nonfinite optimization: " + method)
        model["gates"][method] = {"intercept": float(result.x[0]), "slopes": result.x[1:].tolist()}
        model["optimization"][method] = {"success": bool(result.success), "message": str(result.message),
            "iterations": int(result.nit), "function_evaluations": int(result.nfev),
            "initial_objective": float(objective(initial, *arguments)[0]), "final_objective": float(result.fun),
            "gradient_inf_norm": float(np.max(np.abs(result.jac))), "settings": options}
    denominator = float(weights @ components["joint"][:, 0])
    numerator = float(weights @ components["joint"][:, 1])
    global_alpha = float(np.clip(-numerator / denominator, 0, 1)) if denominator > 0 else .5
    model["joint_global_alpha"] = global_alpha
    model["optimization"]["joint_global"] = {"success": True, "method": "closed_form_clipped_quadratic",
        "alpha": global_alpha, "quadratic_coefficient": denominator, "linear_half_coefficient": numerator,
        "flat_objective": denominator == 0,
        "final_objective": _quadratic_mean(components["joint"], global_alpha, weights) / components["s2"]}
    for method in METHODS:
        if method in GATES:
            parameters = model["gates"][method]
            alpha = weight._sigmoid(parameters["intercept"] + standardized @ np.asarray(parameters["slopes"]))
        else:
            alpha = np.full(len(labels), {"joint_global": global_alpha, "q": 0., "neighbor": 1.}[method])
        with np.errstate(divide="ignore"):
            mixture_log_y = np.logaddexp(np.log1p(-alpha) + logq_y, np.log(alpha) + logr_y)
        rank = _quadratic_mean(components["rank"], alpha, weights)
        level = _quadratic_mean(components["level"], alpha, weights)
        diagnostics["methods"][method] = {"R": rank, "Z": level, "candidate_mse": rank + level,
            "normalized_joint": (rank + level) / components["s2"], "nll": float(-weights @ mixture_log_y),
            "weighted_alpha_mean": float(weights @ alpha)}
    diagnostics["all_optimizers_success"] = all(entry["success"] for entry in model["optimization"].values())
    return model, diagnostics


def predict_outer(logq, obs, mask, bank, model):
    """Observed-only deployment interface; no labels, targets or unread x."""
    logq, obs, mask = core._validate(logq, obs, mask, bank, "contextual", .5, 8., 16)
    if (model["classes"] != logq.shape[1] or model["dimensions"] != obs.shape[1] or
            model["feature_names"] != weight.FEATURE_NAMES or model["k"] != weight.K):
        raise ValueError("Decision calibrator/query schema mismatch")
    q = np.exp(logq)
    neighbor, audit = weight.neighbor_posterior(obs, mask, bank["X"], bank["y"], weight.K, return_diagnostics=True)
    features = weight.gate_features(q, neighbor, mask, audit["mean_squared_distance"])
    standardized = (features - np.asarray(model["feature_mean"])) / np.asarray(model["feature_scale"])
    alphas = {method: weight._sigmoid(parameters["intercept"] + standardized @ np.asarray(parameters["slopes"]))
              for method, parameters in model["gates"].items()}
    alphas["joint_global"] = np.full(len(q), model["joint_global_alpha"])
    probabilities = {"q": q, "neighbor": neighbor}
    probabilities.update({method: (1 - alpha[:, None]) * q + alpha[:, None] * neighbor
                          for method, alpha in alphas.items()})
    return {"weights": probabilities, "alpha": alphas,
            "diagnostics": {"features": features, "features_standardized": standardized, "neighbor": audit}}
