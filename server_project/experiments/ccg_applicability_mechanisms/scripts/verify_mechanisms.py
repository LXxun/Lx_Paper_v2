#!/usr/bin/env python3
"""Independent read-only verification of MECH-001 state artifacts.

No runner functions are imported. The original hydraulic backend is used only
for six dispersed-state reference comparisons; outcome calculations and the
mixture/support reconstructions are independently implemented with NumPy.
"""
from __future__ import annotations
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"
import argparse, ast, hashlib, importlib.util, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

TASKS = ("cooler", "valve", "pump", "accumulator")
SEEDS = tuple(range(2026112321, 2026112326))
METHODS = ("ccg", "global", "knn", "eig", "separation", "ccg_deploy", "global_deploy",
           "ccg_outer_r", "ccg_deploy_outer_r", "ccg_k0")


def require(value, message):
    if not value:
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def compare(actual, expected, message, *, rtol=3e-8, atol=3e-7):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=message)
    a, b = np.asarray(actual), np.asarray(expected)
    return float(np.max(np.abs(a - b))) if a.size else 0.


def read_metadata(path, upstream):
    meta = json.loads(path.read_text(encoding="utf-8"))
    require(meta["status"] == "PASS", f"State generation not complete: {path}")
    hashes = meta.get("inputs_sha256", meta.get("input_sha256"))
    require(isinstance(hashes, dict) and hashes, "Missing input fingerprints")
    for source, expected in hashes.items():
        if source not in upstream:
            require(Path(source).is_file(), f"Frozen input missing: {source}")
            upstream[source] = sha(source)
        require(upstream[source] == expected, f"Frozen input changed: {source}")
    require(sha(path.with_suffix(".npz")) == meta["output_sha256"], "State output fingerprint mismatch")
    return meta


def interface_audit(root):
    """Check the actual scoring ABI and call order, not a claim of full taint analysis."""
    hydpath = root / "scripts/run_hydraulic.py"
    teppath = root / "scripts/run_tep_scm.py"
    hyd = ast.parse(hydpath.read_text(encoding="utf-8"))
    tep = ast.parse(teppath.read_text(encoding="utf-8"))
    cls = next(n for n in hyd.body if isinstance(n, ast.ClassDef) and n.name == "FrozenScorer")
    score = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "score")
    args = [a.arg for a in score.args.args]
    require(args == ["self", "lq", "obs", "mask"], "Hydraulic scorer gained a query-label/unread-value argument")
    main = next(n for n in hyd.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = list(n for n in ast.walk(main) if isinstance(n, ast.Call))
    score_line = min(n.lineno for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "score")
    outcome_line = min(n.lineno for n in calls if isinstance(n.func, ast.Name) and n.func.id == "evaluate_outcomes")
    require(score_line < outcome_line, "Outcome evaluation precedes scores")
    f = next(n for n in tep.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate_cached")
    tepargs = [a.arg for a in f.args.args]
    require(tepargs == ["logq", "observed", "mask", "bank", "knn_center", "knn_scale", "true_outer"], "Unexpected TEP/SCM scoring boundary")
    return {"hydraulic_score_arguments": args, "score_line": score_line, "outcome_line": outcome_line,
            "tep_scm_score_arguments": tepargs,
            "scope": "Static scoring interface and call order; reference training labels are legitimate scorer inputs. SCM true_outer is an explicitly retrospective probe, not a deployable feature.",
            "code_sha256": {str(hydpath): sha(hydpath), str(teppath): sha(teppath)}}


def validate_schema(z, meta):
    required = {"source", "source_id", "cluster", "y", "budget", "mask", "logq", "Delta", "candidate_mask",
                "delta_accuracy", "methods", "scores", "class_ess", "class_rho", "mahal_ratio", "mahal_tail",
                "q_tv_knn", "support_scores", "support_methods"}
    require(required.issubset(z), f"Missing fields: {required - set(z)}")
    s, d = z["mask"].shape
    require(z["mask"].dtype == bool and z["candidate_mask"].dtype == bool, "Nonboolean channel masks")
    np.testing.assert_array_equal(z["candidate_mask"], ~z["mask"])
    np.testing.assert_array_equal(z["budget"], z["mask"].sum(axis=1))
    require((z["candidate_mask"].sum(axis=1) > 0).all(), "No legal candidate")
    require(s == meta["states"], "State count disagrees with metadata")
    for name in ("source", "source_id", "cluster", "y", "budget", "q_tv_knn"):
        require(z[name].shape == (s,), f"Bad state vector {name}")
    names = z["methods"].astype(str).tolist()
    support_names = z["support_methods"].astype(str).tolist()
    require(names[:10] == list(METHODS) and len(names) == len(set(names)), "Main method schema changed")
    expected_support = [f"{m}_f{pct}_s{seed}" for seed in SEEDS for pct in (25, 50) for m in ("ccg", "global", "knn")]
    require(support_names == expected_support, "Subset method schema or order changed")
    require(z["scores"].shape == (s, d, len(names)), "Bad main score shape")
    require(z["support_scores"].shape == (s, d, 30), "Bad support score shape")
    require(np.isneginf(z["scores"][z["mask"]]).all() and np.isneginf(z["support_scores"][z["mask"]]).all(), "Read channels have scores")
    require(np.isfinite(z["scores"][z["candidate_mask"]]).all() and np.isfinite(z["support_scores"][z["candidate_mask"]]).all(), "Nonfinite legal scores")
    for key in ("Delta", "delta_accuracy", "mahal_ratio"):
        require(z[key].shape == (s, d) and np.isfinite(z[key][z["candidate_mask"]]).all(), f"Bad candidate outcomes: {key}")
    require(set(np.unique(z["delta_accuracy"][z["candidate_mask"]])).issubset({-1., 0., 1.}), "Invalid immediate accuracy changes")
    require((z["mahal_ratio"][z["candidate_mask"]] >= -1e-10).all(), "Negative squared residual")
    require(np.isfinite(z["logq"]).all() and z["logq"].shape[0] == s, "Bad posterior")
    compare(logsumexp(z["logq"], axis=1), np.zeros(s), "Posterior normalization", atol=1e-9, rtol=0)
    require((z["y"] >= 0).all() and (z["y"] < z["logq"].shape[1]).all(), "Invalid outcome classes")
    require(z["class_ess"].shape == z["logq"].shape and (z["class_ess"] >= 1 - 1e-8).all(), "Bad class ESS")
    compare(z["class_rho"], z["class_ess"] / (z["class_ess"] + 8), "Fixed shrinkage rule", atol=1e-10, rtol=1e-10)
    require((z["q_tv_knn"] >= -1e-12).all() and (z["q_tv_knn"] <= 1 + 1e-12).all(), "Invalid q/r total variation")
    r = z.get("knn_r", z.get("knn_class_probability"))
    require(r is not None and r.shape == z["logq"].shape, "Missing empirical class weights")
    compare(r.sum(axis=1), np.ones(s), "Empirical class probability normalization", atol=1e-10, rtol=0)
    compare(z["q_tv_knn"], .5 * np.abs(np.exp(z["logq"]) - r).sum(axis=1), "q/r distance", atol=1e-10, rtol=1e-10)
    t0 = z["budget"] == 0
    require(t0.any(), "No empty-observation states")
    errors = {}
    for left, right in (("ccg", "global"), ("ccg", "ccg_k0"), ("ccg_deploy_outer_r", "knn")):
        errors[f"{left}={right}"] = compare(z["scores"][t0, :, names.index(left)], z["scores"][t0, :, names.index(right)], "Full-library empty-state identity")
    gain_ids = [i for i, name in enumerate(names) if name != "separation"]
    predictions = np.concatenate((z["scores"][:, :, gain_ids], z["support_scores"]), axis=2)
    candidate = z["candidate_mask"][:, :, None]
    error = np.zeros_like(predictions)
    np.subtract(predictions, np.where(z["candidate_mask"], z["Delta"], 0.)[:, :, None], out=error, where=candidate)
    count = candidate.sum(axis=1)
    mean = error.sum(axis=1) / count
    mse = np.square(error).sum(axis=1) / count
    centered = np.where(candidate, error - mean[:, None], 0.)
    decomposition = mean ** 2 + np.square(centered).sum(axis=1) / count
    decomp_error = compare(mse, decomposition, "Candidate MSE equals level error squared plus centered error", atol=1e-9, rtol=5e-12)
    for i in np.unique(z["source"]):
        at = z["source"] == i
        require(len(np.unique(z["source_id"][at])) == 1 and len(np.unique(z["cluster"][at])) == 1
                and len(np.unique(z["y"][at])) == 1, "Source identity changes across budgets")
    return {"states": s, "channels": d, "classes": z["logq"].shape[1], "sources": len(np.unique(z["source"])),
            "budgets": np.unique(z["budget"]).tolist(), "empty_state_maximum_errors": errors,
            "MSE_decomposition_max_abs_error": decomp_error,
            "MSE_decomposition_max_normalized_error": float(np.max(np.abs(mse - decomposition) / np.maximum(1., mse))),
            "MSE_methods_exclude_separation": True}


def weights_and_scores(logq, reference_y, distance, euclidean, goof, gdeploy, empty, subsets, true_outer=None):
    """Independent direct H(q) reconstruction, with denominator fixed at q."""
    c, n = len(logq), len(reference_y)
    q = np.exp(logq)
    def conditional(rows, kappa):
        w, uniform, ess = np.zeros(n), np.zeros(n), np.empty(c)
        for cls in range(c):
            ids = rows[reference_y[rows] == cls]
            a = np.exp(-distance[ids] / .5 - logsumexp(-distance[ids] / .5))
            ess[cls] = 1 / (a @ a)
            rho = ess[cls] / (ess[cls] + kappa)
            w[ids] = rho * a + (1 - rho) / len(ids)
            uniform[ids] = 1 / len(ids)
        return w, uniform, ess
    rows = np.arange(n)
    neighbors = rows if empty else np.argsort(euclidean, kind="stable")[:40]
    r = np.bincount(reference_y[neighbors], minlength=c) / len(neighbors)
    w, uniform, ess = conditional(rows, 8.)
    w0, _, _ = conditional(rows, 0.)
    result = {"ccg": (q[reference_y] * w) @ goof, "global": (q[reference_y] * uniform) @ goof,
              "knn": gdeploy[neighbors].mean(axis=0), "ccg_deploy": (q[reference_y] * w) @ gdeploy,
              "global_deploy": (q[reference_y] * uniform) @ gdeploy,
              "ccg_outer_r": (r[reference_y] * w) @ goof,
              "ccg_deploy_outer_r": (r[reference_y] * w) @ gdeploy,
              "ccg_k0": (q[reference_y] * w0) @ goof}
    if true_outer is not None:
        result["ccg_true_outer"] = (true_outer[reference_y] * w) @ goof
        result["ccg_deploy_true_outer"] = (true_outer[reference_y] * w) @ gdeploy
    sup = []
    for ids in subsets:
        wc, wg, _ = conditional(ids, 8.)
        near = ids if empty else ids[np.argsort(euclidean[ids], kind="stable")[:min(40, len(ids))]]
        sup.extend(((wc * q[reference_y]) @ goof, (wg * q[reference_y]) @ goof,
                    gdeploy[near].mean(axis=0)))
    return result, np.stack(sup, axis=1), ess, r


def class_subsets(labels, meta):
    expected = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = {c: rng.permutation(np.flatnonzero(labels == c)) for c in np.unique(labels)}
        for percent in (25, 50):
            ids = np.sort(np.concatenate([order[c][:max(1, int(np.ceil(len(order[c]) * percent / 100)))] for c in order]))
            expected.append(ids)
    require(len(meta["subsets"]) == 10, "Missing reference subsets")
    for ids, item in zip(expected, meta["subsets"]):
        np.testing.assert_array_equal(ids, item["rows"])
        np.testing.assert_array_equal(np.bincount(labels[ids], minlength=int(labels.max()) + 1), item["class_counts"])
    require(len(labels) == meta["full_reference_count"], "Full reference population changed")
    np.testing.assert_array_equal(np.bincount(labels), meta["full_reference_class_counts"])
    return expected


def group_subsets(train, meta):
    groups = np.unique(train["group_ids"])
    all_labels = {(t, int(c)) for t in range(4) for c in np.unique(train["y"][:, t])}
    supplied = meta["support_subsets"]
    expected = []
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(groups)
        previous = set()
        for fraction in (.25, .5):
            chosen = set(map(int, order[:int(np.ceil(fraction * len(groups)))])) | previous
            def coverage(selected):
                use = np.isin(train["group_ids"], list(selected))
                return {(t, int(c)) for t in range(4) for c in np.unique(train["y"][use, t])}
            covered = coverage(chosen)
            additions = []
            while covered != all_labels:
                for g in order:
                    g = int(g)
                    if g not in chosen and coverage({g}) & (all_labels - covered):
                        chosen.add(g); additions.append(g); covered = coverage(chosen); break
                else:
                    raise AssertionError("Cannot reproduce class coverage")
            ids = np.flatnonzero(np.isin(train["group_ids"], list(chosen)))
            item = supplied[len(expected)]
            np.testing.assert_array_equal(item["group_permutation"], order)
            np.testing.assert_array_equal(item["source_cycle_ids"], train["cycle_ids"][ids])
            require(item["actual_group_count"] == len(chosen) and item["actual_reference_count"] == len(ids), "Support counts changed")
            require(item["coverage_added_group_ids"] == additions and previous.issubset(chosen), "Coverage/nesting rule changed")
            for t, task in enumerate(TASKS):
                np.testing.assert_array_equal(item["class_counts_all_tasks"][task], np.bincount(train["y"][ids, t]))
            previous = chosen
            expected.append(ids)
    require(len(groups) == 78 and len(expected) == 10, "Original proxy-group population changed")
    return expected


def probes(z):
    budgets = np.unique(z["budget"])
    selected, used = [], set()
    for i, budget in enumerate(budgets):
        # SCM preserves two original random masks per source and does not form
        # a Cartesian source-by-budget grid. Select only among source/state
        # pairs that actually exist, without looking at labels or outcomes.
        eligible = np.flatnonzero(z["budget"] == budget)
        sources = np.unique(z["source"][eligible])
        position = int(i * (len(sources) - 1) / max(1, len(budgets) - 1))
        ordering = sorted(range(len(sources)), key=lambda j: (abs(j - position), j))
        chosen = next((int(sources[j]) for j in ordering if int(sources[j]) not in used), int(sources[position]))
        selected.append(int(eligible[np.flatnonzero(z["source"][eligible] == chosen)[0]]))
        used.add(chosen)
    return selected


def independent_logq(raw, mask, bank):
    ids = np.flatnonzero(np.repeat(mask, raw.shape[1]))
    if not len(ids):
        return np.full(len(bank["means"]), -np.log(len(bank["means"])))
    x = ((raw - bank["scaler_mean"]) / bank["scaler_scale"]).reshape(-1)[ids]
    means = bank["means"].reshape(len(bank["means"]), -1)[:, ids]
    covariance = bank["covariance"][np.ix_(ids, ids)]
    differences = means - means[0]
    precision_delta = np.linalg.solve(covariance, differences.T)
    values = (x - means[0]) @ precision_delta - .5 * (differences * precision_delta.T).sum(axis=1)
    return values - np.logaddexp.reduce(values)


def verify_hydraulic(z, meta, project, core):
    ti = TASKS.index(meta["task"])
    backend = project / "experiments/hydraulic_partial_observation"
    bank = load(backend / "models" / f"full_train_{meta['task']}.npz")
    train = load(project / "experiments/hydraulic_diagnostic_adaptation/data/train_temporal.npz")
    data = load(project / ("experiments/hydraulic_development_validation/data/validation_temporal.npz" if meta["cohort"] == "development"
                           else "experiments/hydraulic_final_test/data/test_temporal.npz"))
    np.testing.assert_array_equal(bank["raw"], train["X"])
    np.testing.assert_array_equal(bank["y"], train["y"][:, ti])
    for bkey, dkey in (("source_cycle_ids", "cycle_ids"), ("source_group_ids", "group_ids"), ("fold_ids", "fold_ids")):
        np.testing.assert_array_equal(bank[bkey], train[dkey])
    require(meta["model_fits"] == meta["new_rollouts"] == 0, "Unexpected fitting or policy rollout")
    require(not set(data["cycle_ids"]) & set(train["cycle_ids"]) and not set(data["group_ids"]) & set(train["group_ids"]), "Source/reference overlap")
    np.testing.assert_array_equal(z["source_id"], data["cycle_ids"][z["source"]])
    np.testing.assert_array_equal(z["cluster"], data["group_ids"][z["source"]])
    np.testing.assert_array_equal(z["y"], data["y"][z["source"], ti])
    subsets = group_subsets(train, meta)
    rng = np.random.default_rng(2026112320)
    templates = np.stack([rng.permutation(14) for _ in range(8)])
    np.testing.assert_array_equal(z["mask_templates"], templates)
    for s in range(len(z["mask"])):
        k = int.from_bytes(hashlib.sha256(f"2026112320|{int(z['source_id'][s])}".encode()).digest()[:8], "big") % 8
        expected = np.zeros(14, bool); expected[templates[k, :z["budget"][s]]] = True
        np.testing.assert_array_equal(z["mask"][s], expected)
    methods = z["methods"].astype(str).tolist()
    core_names = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig", "posterior_mean_separation")
    maximum = {key: 0. for key in ("frozen_five_scores", "q_denominator_bridges", "support_scores", "posterior", "actual_gain", "mahal_ratio")}
    selected = probes(z)
    for s in selected:
        row, mask, lq = int(z["source"][s]), z["mask"][s], z["logq"][s]
        unread = np.flatnonzero(~mask)
        observed = np.where(mask[:, None], data["X"][row], np.nan)
        q = np.exp(lq)
        for mi, method in enumerate(core_names):
            scores = core.scores(lq[None], observed[None], mask[None], bank, method=method,
                                 bandwidth=.5, kappa=8., knn_k=40, plugin_n=8192, plugin_seed=2026112101)[0]
            maximum["frozen_five_scores"] = max(maximum["frozen_five_scores"], compare(z["scores"][s, unread, mi], scores[unread], "Dispersed original-core comparison"))
        # H(q) always uses lq; changing the outer q/r/true-p weights cannot alter it.
        ell_oof = core._reference_contrasts(observed, mask, bank)[:, :, unread]
        goof = ell_oof[np.arange(len(bank["y"])), bank["y"]] - logsumexp(lq[None, :, None] + ell_oof, axis=1)
        gd = []
        for j in unread:
            ell = core._candidate_contrasts(observed, mask, bank, int(j), bank["raw"][:, j])
            gd.append(ell[np.arange(len(bank["y"])), bank["y"]] - logsumexp(lq[None] + ell, axis=1))
        gdeploy = np.stack(gd, axis=1)
        if mask.any():
            obs = (observed - bank["scaler_mean"]) / bank["scaler_scale"]
            diff = np.square(obs[mask][None] - bank["X"][:, mask])
            distance = (diff / bank["variances"][bank["y"]][:, mask]).mean(axis=(1, 2))
            euclidean = diff.mean(axis=(1, 2))
        else:
            distance = euclidean = np.zeros(len(bank["y"]))
        expected, support, ess, r = weights_and_scores(lq, bank["y"], distance, euclidean, goof, gdeploy, not mask.any(), subsets)
        for method, values in expected.items():
            maximum["q_denominator_bridges"] = max(maximum["q_denominator_bridges"], compare(z["scores"][s, unread, methods.index(method)], values, "Fixed-q denominator bridge"))
        maximum["support_scores"] = max(maximum["support_scores"], compare(z["support_scores"][s, unread], support, "Subset scores with original full-fit models"))
        compare(z["class_ess"][s], ess, "Original class ESS")
        raw = data["X"][row]
        label = int(z["y"][s])
        independent = independent_logq(raw, mask, bank)
        maximum["posterior"] = max(maximum["posterior"], compare(lq, independent, "Independent marginal Gaussian posterior"))
        fitted_x = ((raw - bank["scaler_mean"]) / bank["scaler_scale"]).reshape(-1)
        means = bank["means"].reshape(len(bank["means"]), -1)
        obsids = np.flatnonzero(np.repeat(mask, 16))
        for j in unread:
            m = mask.copy(); m[j] = True
            after = independent_logq(raw, m, bank)
            delta = after[label] - independent[label]
            maximum["actual_gain"] = max(maximum["actual_gain"], compare(z["Delta"][s, j], delta, "Independent actual log-score gain"))
            require(z["delta_accuracy"][s, j] == int(after.argmax() == label) - int(independent.argmax() == label), "Immediate accuracy change differs")
            ids = np.arange(j * 16, (j + 1) * 16)
            conditional_mean = means[label, ids].copy()
            cov = bank["covariance"][np.ix_(ids, ids)].copy()
            if len(obsids):
                regression = np.linalg.solve(bank["covariance"][np.ix_(obsids, obsids)], bank["covariance"][np.ix_(obsids, ids)])
                conditional_mean += (fitted_x[obsids] - means[label, obsids]) @ regression
                cov -= bank["covariance"][np.ix_(ids, obsids)] @ regression
            residual = fitted_x[ids] - conditional_mean
            ratio = float(residual @ np.linalg.solve(cov, residual) / 16)
            maximum["mahal_ratio"] = max(maximum["mahal_ratio"], compare(z["mahal_ratio"][s, j], ratio, "Independent conditional Mahalanobis residual", rtol=1e-7, atol=1e-8))
            require(bool(z["mahal_tail"][s, j]) == bool(ratio * 16 > chi2.ppf(.95, 16)), "Conditional residual tail flag differs")
    return {"dispersed_probe_state_indices": selected, "probe_source_ids": z["source_id"][selected].tolist(),
            "probe_budgets": z["budget"][selected].tolist(), "maximum_absolute_errors": maximum,
            "fixed_q_denominator_reconstructed": True, "all_30_support_methods_reconstructed_on_probes": True,
            "full_reference_sources": len(train["X"]), "reference_groups": len(np.unique(train["group_ids"])),
            "subset_source_identities_and_nesting": "PASS"}


def verify_scalar(z, meta, project, dataset):
    if dataset == "tep":
        bank = load(project / "outputs/reliability_v1/reference_bank.npz")
        previous = project / "experiments/direct_gain_stability_trajectory"
        old = load(previous / "evaluation" / meta["cohort"] / "shared_states.npz")
        data = load(previous / "data" / f"cohort_{meta['cohort']}.npz")
        keep = old["budget"] < 16
        np.testing.assert_array_equal(z["source"], old["source"][keep])
        np.testing.assert_array_equal(z["mask"], old["mask"][keep])
        np.testing.assert_array_equal(z["source_id"], data["seed"][z["source"]])
        np.testing.assert_array_equal(z["y"], old["y"][keep])
        center, scale = np.zeros(bank["X"].shape[1]), np.ones(bank["X"].shape[1])
        raw = data["X"]
        comparisons = {"ccg": old["scores"][keep, :, old["method_names"].astype(str).tolist().index("CCG")],
                       "global": old["scores"][keep, :, old["method_names"].astype(str).tolist().index("Global_OOF")]}
        compare(z["Delta"][z["candidate_mask"]], old["Delta"][keep][z["candidate_mask"]], "Old TEP actual candidate target")
    else:
        base = project / "outputs/reliability_confirmation_v1/scm" / f"seed_{meta['graph_seed']}"
        train = load(base / "training_and_models.npz")
        data = load(base / "independent_state_sources.npz")
        old = load(base / f"shared_states_{meta['quality']}.npz")
        bank = {"X": train["train_x"], "y": train["train_y"], "means": train[f"mu_{meta['quality']}"][0],
                "variances": train[f"var_{meta['quality']}"][0], "oof_terms": train[f"oof_terms_{meta['quality']}"]}
        center, scale = train["comparison_train_mean"], train["comparison_train_scale"]
        raw = data["x"]
        np.testing.assert_array_equal(z["source"], old["source_rows"])
        np.testing.assert_array_equal(z["mask"], old["mask"])
        compare(z["Delta"][z["candidate_mask"]], old["oracle_gain"][z["candidate_mask"]], "Saved conditional oracle target")
        compare(z["true_p"], old["true_conditional_class_posterior"], "Retrospective SCM true outer weights")
        require(meta["target_kind"] == "conditional_oracle_log_score_gain" and "realized_Delta" in z, "Oracle/realized meanings collapsed")
        require(meta["oracle_precision"]["small_effect_flag_threshold_nats"] == 1e-7, "Oracle precision flag changed")
        require("not a uniform" in meta["oracle_precision"]["scope"], "Missing oracle accuracy scope")
        name_map = {"ccg": "ccg", "global": "oof_global", "knn": "knn_empirical_gain", "eig": "plugin_eig",
                    "separation": "posterior_mean_separation", "ccg_deploy": "insample_contextual"}
        comparisons = {key: old[f"score_{name}"] for key, name in name_map.items()}
    require(meta["validations"]["frozen_core_ccg_and_ess"] == "PASS", "Missing frozen-core generation check")
    subsets = class_subsets(bank["y"], meta)
    names = z["methods"].astype(str).tolist()
    maximum = {"old_scores": 0., "q_denominator_bridges": 0., "support_scores": 0., "actual_gain": 0., "posterior": 0., "mahal_ratio": 0.}
    for method, oldvalues in comparisons.items():
        maximum["old_scores"] = max(maximum["old_scores"], compare(z["scores"][:, :, names.index(method)][z["candidate_mask"]], oldvalues[z["candidate_mask"]], "Saved original full-score comparison", rtol=1e-8, atol=1e-9))
    mu, variance, ry = bank["means"], bank["variances"], bank["y"].astype(int)
    ref_deployment = -.5 * (np.log(2 * np.pi * variance)[None] + np.square(bank["X"][:, None] - mu[None]) / variance[None])
    selected = probes(z)
    for s in selected:
        lq, mask = z["logq"][s], z["mask"][s]
        unread = np.flatnonzero(~mask)
        obs = z["observed_x"][s]
        require(np.isnan(obs[~mask]).all(), "Unread scalar input exposure")
        if mask.any():
            diff = np.square(obs[None, mask] - bank["X"][:, mask])
            distance = (diff / variance[ry][:, mask]).mean(axis=1)
            euclidean = (diff / np.square(scale[mask])).mean(axis=1)
        else:
            distance = euclidean = np.zeros(len(ry))
        gains = []
        for likelihoods in (bank["oof_terms"], ref_deployment):
            ell = likelihoods[:, :, unread]
            gains.append(ell[np.arange(len(ry)), ry] - logsumexp(lq[None, :, None] + ell, axis=1))
        expected, support, ess, r = weights_and_scores(lq, ry, distance, euclidean, *gains, not mask.any(), subsets,
                                                       true_outer=z["true_p"][s] if dataset == "scm" else None)
        for method, values in expected.items():
            maximum["q_denominator_bridges"] = max(maximum["q_denominator_bridges"], compare(z["scores"][s, unread, names.index(method)], values, "Scalar fixed-q denominator reconstruction"))
        maximum["support_scores"] = max(maximum["support_scores"], compare(z["support_scores"][s, unread], support, "Scalar support reconstruction"))
        compare(z["class_ess"][s], ess, "Original scalar class ESS")
        x, label = raw[int(z["source"][s])], int(z["y"][s])
        likelihoods = -.5 * (np.log(2 * np.pi * variance) + np.square(x[None] - mu) / variance)
        posterior = np.where(mask[None], likelihoods, 0.).sum(axis=1)
        posterior -= np.logaddexp.reduce(posterior)
        maximum["posterior"] = max(maximum["posterior"], compare(lq, posterior, "Scalar Gaussian posterior"))
        realized = likelihoods[label] - logsumexp(lq[:, None] + likelihoods, axis=0)
        outcome = z["Delta"] if dataset == "tep" else z["realized_Delta"]
        maximum["actual_gain"] = max(maximum["actual_gain"], compare(outcome[s, unread], realized[unread], "Scalar actual gain"))
        ratio = np.square(x - mu[label]) / variance[label]
        maximum["mahal_ratio"] = max(maximum["mahal_ratio"], compare(z["mahal_ratio"][s, unread], ratio[unread], "Scalar true-class residual"))
    report = {"dispersed_probe_state_indices": selected, "maximum_absolute_errors": maximum,
              "fixed_q_denominator_reconstructed": True, "all_30_support_methods_reconstructed_on_probes": True,
              "reference_count": len(ry), "subset_source_identities_and_nesting": "PASS"}
    if dataset == "scm":
        report["oracle_precision_boundary"] = {"threshold_nats": 1e-7,
            "scope": "Original oracle audit used training states and is not a uniform held-out bound; effects near 1e-7 need a targeted precision check. This verification does not strengthen that bound.",
            "oracle_and_realized_targets_separate": True}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["tep", "scm", "hydraulic"])
    args = p.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    require(platform.system() == "Linux" and root.is_relative_to(Path(__file__).resolve().parents[3]), "Server-only numerical verification")
    datasets = list(dict.fromkeys(part for value in args.datasets for part in value.split(",")))
    require(set(datasets).issubset({"tep", "scm", "hydraulic"}) and datasets, "Unknown dataset")
    full = set(datasets) == {"tep", "scm", "hydraulic"}
    name = "states.json" if full else "states_partial_" + "_".join(datasets) + ".json"
    output = root / "verification" / name
    require(not output.exists(), "Existing verification report must be preserved")
    paths = []
    if "tep" in datasets:
        paths.extend(("tep", root / "states" / f"tep_{cohort}.npz") for cohort in ("development", "fresh"))
    if "scm" in datasets:
        paths.extend(("scm", root / "states" / f"scm_{seed}_{quality}.npz") for seed in (2026111801, 2026111802, 2026111803) for quality in ("clean", "perturbed"))
    if "hydraulic" in datasets:
        paths.extend(("hydraulic", root / "states" / f"hydraulic_{task}_{cohort}.npz") for task in TASKS for cohort in ("development", "test"))
    require(all(path.is_file() and path.with_suffix(".json").is_file() for _, path in paths), "Requested datasets are not all complete")
    input_hashes = {str(path): sha(path) for _, path in paths}
    input_hashes.update({str(path.with_suffix(".json")): sha(path.with_suffix(".json")) for _, path in paths})
    input_hashes[str(root / "configs/protocol.json")] = sha(root / "configs/protocol.json")
    input_hashes[str(Path(__file__).resolve())] = sha(__file__)
    interface = interface_audit(root)
    core = None
    if "hydraulic" in datasets:
        corepath = project / "experiments/hydraulic_partial_observation/scripts/lda_acquisition.py"
        spec = importlib.util.spec_from_file_location("verification_original_hydraulic", corepath)
        core = importlib.util.module_from_spec(spec); sys.modules[spec.name] = core; spec.loader.exec_module(core)
    start = time.perf_counter()
    upstream, reports = {}, []
    with threadpool_limits(limits=2):
        for dataset, path in paths:
            meta = read_metadata(path.with_suffix(".json"), upstream)
            z = load(path)
            record = {"file": str(path), "dataset": dataset, "schema": validate_schema(z, meta)}
            record["independent_checks"] = verify_hydraulic(z, meta, project, core) if dataset == "hydraulic" else verify_scalar(z, meta, project, dataset)
            reports.append(record)
            print(json.dumps({"status": "PASS", "file": path.name, "completed": len(reports), "total": len(paths)}), flush=True)
    require(input_hashes == {path: sha(path) for path in input_hashes}, "State/config/code inputs changed during verification")
    require(upstream == {path: sha(path) for path in upstream}, "Original upstream inputs changed during verification")
    report = {"status": "PASS", "utc": datetime.now(timezone.utc).isoformat(), "datasets": datasets,
              "full_16_artifact_check": full, "artifacts": len(paths), "interface_audit": interface,
              "state_reports": reports, "input_sha256": input_hashes, "original_upstream_sha256": upstream,
              "original_upstream_files_checked": len(upstream), "runtime_seconds": time.perf_counter() - start,
              "no_training_or_new_evaluation_rollouts": True, "original_state_arrays_unchanged": True,
              "command": [sys.executable, *sys.argv]}
    output.parent.mkdir(exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False); f.write("\n")
    print(json.dumps({"status": "PASS", "report": str(output), "artifacts": len(paths)}), flush=True)


if __name__ == "__main__":
    main()
