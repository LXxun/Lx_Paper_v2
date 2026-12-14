"""HYD-003 independent arithmetic and numerical-precision checks.

Run only on the authorized Linux server after run_train_pilot --prepare-only.
No validation/test array is opened. Synthetic fixtures test algebra; saved
training-only models and states test the actual 224-feature implementation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

TASKS = ("cooler", "valve", "pump", "accumulator")
DEPTHS = (0, 2, 8, 13)
MASK_SEED = 2026112003
PLUGIN_SEED = 2026112101
TOL_PLUGIN = .01


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def clone(bank):
    return {k: np.array(v, copy=True) for k, v in bank.items()
            if not k.startswith("_")}


def lsm(a):
    return a - logsumexp(a, axis=-1, keepdims=True)


class Checks:
    def __init__(self):
        self.rows = []

    def close(self, name, actual, expected, atol=1e-8, rtol=1e-9):
        a, b = np.asarray(actual), np.asarray(expected)
        difference = float(np.max(np.abs(a - b))) if a.size else 0.0
        passed = bool(a.shape == b.shape and np.allclose(a, b, atol=atol,
                                                        rtol=rtol, equal_nan=False))
        self.rows.append({"name": name, "passed": passed,
                          "max_abs_difference": difference,
                          "atol": atol, "rtol": rtol})
        assert passed, self.rows[-1]

    def require(self, name, value, **details):
        self.rows.append({"name": name, "passed": bool(value), **details})
        assert bool(value), self.rows[-1]


def direct_parameters(raw_observed, mask, bank, j, fold_index=None):
    """Independent block-matrix formula, using NumPy solve rather than core."""
    g, f = bank["raw"].shape[1:]
    if fold_index is None:
        mu, cov = bank["means"], bank["covariance"]
        mean, scale = bank["scaler_mean"], bank["scaler_scale"]
    else:
        mu, cov = bank["fold_means"][fold_index], bank["fold_covariance"][fold_index]
        mean, scale = bank["fold_scaler_mean"][fold_index], bank["fold_scaler_scale"][fold_index]
    flat_mu = mu.reshape(len(mu), -1)
    wanted = np.arange(j * f, (j + 1) * f)
    seen = np.flatnonzero(np.repeat(mask, f))
    conditional_mu = flat_mu[:, wanted].copy()
    conditional_cov = cov[np.ix_(wanted, wanted)].copy()
    if len(seen):
        z = ((raw_observed - mean) / scale).ravel()[seen]
        beta = np.linalg.solve(cov[np.ix_(seen, seen)],
                               cov[np.ix_(seen, wanted)]).T
        conditional_mu += (z[None] - flat_mu[:, seen]) @ beta.T
        conditional_cov -= beta @ cov[np.ix_(seen, wanted)]
    return conditional_mu, (conditional_cov + conditional_cov.T) / 2


def direct_ll(raw_observed, mask, bank, j, candidates, fold_index=None):
    mu, cov = direct_parameters(raw_observed, mask, bank, j, fold_index)
    if fold_index is None:
        mean, scale = bank["scaler_mean"], bank["scaler_scale"]
    else:
        mean, scale = bank["fold_scaler_mean"][fold_index], bank["fold_scaler_scale"][fold_index]
    z = (candidates - mean[j]) / scale[j]
    return np.stack([np.atleast_1d(multivariate_normal.logpdf(z, mean=m, cov=cov))
                     for m in mu], axis=1)


def direct_posterior(raw_observed, mask, bank):
    out = []
    for raw, selected in zip(raw_observed, mask):
        seen = np.flatnonzero(np.repeat(selected, bank["raw"].shape[2]))
        if not len(seen):
            out.append(np.log(bank["prior"]))
            continue
        z = ((raw - bank["scaler_mean"]) / bank["scaler_scale"]).ravel()[seen]
        cov = bank["covariance"][np.ix_(seen, seen)]
        mu = bank["means"].reshape(len(bank["means"]), -1)[:, seen]
        scores = np.array([multivariate_normal.logpdf(z, mean=m, cov=cov) for m in mu])
        out.append(lsm(scores + np.log(bank["prior"])))
    return np.stack(out)


def independently_fit(raw, y, n_classes):
    scaler = StandardScaler().fit(raw.reshape(len(raw), -1))
    z = scaler.transform(raw.reshape(len(raw), -1))
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                      priors=np.full(n_classes, 1 / n_classes)).fit(z, y)
    return scaler, model


def check_fit_bank(check, bank, name):
    raw, y = bank["raw"], bank["y"]
    c = len(bank["means"])
    sc, clf = independently_fit(raw, y, c)
    check.close(name + ": full scaler mean", bank["scaler_mean"].ravel(), sc.mean_)
    check.close(name + ": full scaler scale", bank["scaler_scale"].ravel(), sc.scale_)
    check.close(name + ": full means", bank["means"].reshape(c, -1), clf.means_)
    ridge = float(np.asarray(bank.get("numerical_ridge", 0)))
    check.close(name + ": full covariance", bank["covariance"],
                clf.covariance_ + ridge * np.eye(len(clf.covariance_)))
    for fi, fold in enumerate(bank["fold_values"]):
        fit = bank["fold_ids"] != fold
        sf, mf = independently_fit(raw[fit], y[fit], c)
        check.close(f"{name}: fold{int(fold)} scaler mean", bank["fold_scaler_mean"][fi].ravel(), sf.mean_)
        check.close(f"{name}: fold{int(fold)} scaler scale", bank["fold_scaler_scale"][fi].ravel(), sf.scale_)
        check.close(f"{name}: fold{int(fold)} means", bank["fold_means"][fi].reshape(c, -1), mf.means_)
        fr = float(np.asarray(bank.get("fold_numerical_ridge", np.zeros(len(bank["fold_values"]))))[fi])
        check.close(f"{name}: fold{int(fold)} covariance", bank["fold_covariance"][fi],
                    mf.covariance_ + fr * np.eye(len(mf.covariance_)))
    return sc, clf


def synthetic_checks(core, old, check):
    rng = np.random.default_rng(2026112109)
    y = np.repeat(np.arange(3), 30)
    folds = np.tile(np.arange(3), 30)
    raw = rng.normal(size=(90, 3, 2)) + y[:, None, None] * .6
    raw[:, 1, 0] += .7 * raw[:, 0, 1]
    bank = core.build_bank(raw, y, folds)
    check_fit_bank(check, bank, "synthetic")
    query = raw[[2, 37, 75]].copy()
    mask = np.array([[False, False, False], [True, False, False], [True, False, True]])
    obs = np.where(mask[:, :, None], query, np.nan)
    logq = core.posterior(obs, mask, bank)
    check.close("marginal posterior versus direct joint Gaussian", logq,
                direct_posterior(obs, mask, bank))
    for row in range(3):
        for j in np.flatnonzero(~mask[row]):
            for fi in (None, 0, 1, 2):
                mu, cov = core.conditional_parameters(obs[row], mask[row], bank, j,
                                                       fold_index=fi)
                dmu, dcov = direct_parameters(obs[row], mask[row], bank, j, fi)
                check.close(f"conditional mean row{row} channel{j} fold{fi}", mu, dmu)
                check.close(f"conditional covariance row{row} channel{j} fold{fi}", cov, dcov)
                actual = core.candidate_loglikelihoods(obs[row], mask[row], bank, j,
                                                       raw[:7, j], fold_index=fi)
                expected = direct_ll(obs[row], mask[row], bank, j, raw[:7, j], fi)
                check.close(f"conditional likelihood row{row} channel{j} fold{fi}", actual, expected)
                contrasts = core._candidate_contrasts(obs[row], mask[row], bank, j, raw[:7, j], fi)
                check.close(f"stable class contrasts row{row} channel{j} fold{fi}", contrasts,
                            expected - expected[:, :1])
    chosen = np.array([1, 2, 1])
    newq = core.update_logq(logq, obs, mask, chosen, query[np.arange(3), chosen], bank)
    newmask = mask.copy(); newmask[np.arange(3), chosen] = True
    newobs = np.where(newmask[:, :, None], query, np.nan)
    check.close("conditional update equals recomputed marginal posterior", newq,
                core.posterior(newobs, newmask, bank))
    for row in range(3):
        ell = direct_ll(obs[row], mask[row], bank, chosen[row],
                        query[row, chosen[row]][None])[0]
        gain = ell[y[[2, 37, 75]][row]] - logsumexp(logq[row] + ell)
        check.close(f"actual selected gain identity row{row}",
                    newq[row, y[[2, 37, 75]][row]] - logq[row, y[[2, 37, 75]][row]], gain)
    changed = query.copy(); changed[~mask] = 1e12
    unchanged_obs = np.where(mask[:, :, None], changed, np.nan)
    check.close("unread raw values never enter posterior", core.posterior(unchanged_obs, mask, bank), logq)
    try:
        core.posterior(query, mask, bank)
    except ValueError:
        rejected = True
    else:
        rejected = False
    check.require("unmasked finite unread values rejected", rejected)

    # Independently reconstruct empirical gains, context weights, and kNN.
    for method in core.METHODS:
        actual = core.scores(logq, obs, mask, bank, method=method, plugin_n=8192,
                             plugin_seed=PLUGIN_SEED)
        check.require(method + ": read channels excluded", np.isneginf(actual[mask]).all())
        check.require(method + ": legal candidates finite", np.isfinite(actual[~mask]).all())
        same = core.scores(logq, unchanged_obs, mask, bank, method=method,
                           plugin_n=8192, plugin_seed=PLUGIN_SEED)
        check.close(method + ": unread invariance", same[~mask], actual[~mask])
        if method == "plugin_eig":
            continue
        for row in range(3):
            zquery = (obs[row] - bank["scaler_mean"]) / bank["scaler_scale"]
            selected = mask[row]
            for j in np.flatnonzero(~selected):
                if method in ("ccg", "oof_global"):
                    ell = np.empty((len(raw), 3))
                    for fi, fold in enumerate(bank["fold_values"]):
                        take = bank["fold_ids"] == fold
                        ell[take] = direct_ll(obs[row], selected, bank, j, raw[take, j], fi)
                    gains = ell[np.arange(len(raw)), y] - logsumexp(logq[row][None] + ell, axis=1)
                    total = 0.0
                    for c in range(3):
                        ids = np.flatnonzero(y == c)
                        if method == "ccg":
                            diff = zquery[selected][None] - bank["X"][ids][:, selected]
                            if selected.any():
                                distance = (diff ** 2 / bank["variances"][c, selected][None]).mean(axis=(1, 2))
                            else:
                                distance = np.zeros(len(ids))
                            weights = np.exp(lsm(-distance / (2 * .5 ** 2)))
                            ess = 1 / np.sum(weights ** 2)
                            rho = ess / (ess + 8)
                            weights = rho * weights + (1 - rho) / len(ids)
                        else:
                            weights = np.full(len(ids), 1 / len(ids))
                        total += np.exp(logq[row, c]) * np.dot(weights, gains[ids])
                elif method == "knn_empirical_gain":
                    if selected.any():
                        distance = ((zquery[selected][None] - bank["X"][:, selected]) ** 2).mean(axis=(1, 2))
                        ids = np.argsort(distance, kind="stable")[:40]
                    else:
                        ids = np.arange(len(raw))
                    ell = direct_ll(obs[row], selected, bank, j, raw[ids, j])
                    total = np.mean(ell[np.arange(len(ids)), y[ids]] - logsumexp(logq[row][None] + ell, axis=1))
                else:
                    mu, _ = direct_parameters(obs[row], selected, bank, j)
                    q = np.exp(logq[row])
                    total = np.mean(q @ (mu ** 2) - (q @ mu) ** 2)
                check.close(f"independent {method} row{row} channel{j}", actual[row, j], total)

    # A diagonal shared covariance must reduce exactly to the old additive core.
    diag = clone(bank)
    diag["covariance"] = np.diag(np.diag(diag["covariance"]))
    diag["fold_covariance"] = np.stack([np.diag(np.diag(v)) for v in diag["fold_covariance"]])
    diag["variances"] = np.broadcast_to(np.diag(diag["covariance"]).reshape(3, 2), (3, 3, 2)).copy()
    old_bank = clone(diag)
    old_bank["oof_terms"] = np.empty((len(raw), 3, 3))
    for fi, fold in enumerate(diag["fold_values"]):
        take = folds == fold
        vz = np.broadcast_to(np.diag(diag["fold_covariance"][fi]).reshape(3, 2), (3, 3, 2))
        z = (raw[take] - diag["fold_scaler_mean"][fi]) / diag["fold_scaler_scale"][fi]
        old_bank["oof_terms"][take] = old.likelihood_terms(z, diag["fold_means"][fi], vz)
    old_bank["insample_terms"] = old.likelihood_terms(diag["X"], diag["means"], diag["variances"])
    zobs = (obs - diag["scaler_mean"]) / diag["scaler_scale"]
    qdiag = core.posterior(obs, mask, diag)
    check.close("diagonal reduction posterior", qdiag, old.posterior(zobs, mask, old_bank))
    for method in ("ccg", "oof_global", "knn_empirical_gain", "posterior_mean_separation"):
        a = core.scores(qdiag, obs, mask, diag, method=method)
        b = old.scores(qdiag, zobs, mask, old_bank, method=method)
        check.close("diagonal reduction " + method, a[~mask], b[~mask])

    # Two-dimensional analytical Gaussian conditional and 1D quadrature EIG.
    raw2 = rng.normal(size=(90, 2, 1))
    b2 = core.build_bank(raw2, y, folds)
    b2 = clone(b2)
    b2["means"] = np.array([[-.7, -.3], [.2, .8], [1.2, 1.7]])[:, :, None]
    b2["covariance"] = np.array([[1.7, .55], [.55, .9]])
    b2["scaler_mean"] = np.zeros((2, 1)); b2["scaler_scale"] = np.ones((2, 1))
    x2 = np.array([[[.4], [np.nan]]]); m2 = np.array([[True, False]])
    q2 = core.posterior(x2, m2, b2)
    mu2, cv2 = core.conditional_parameters(x2[0], m2[0], b2, 1)
    expected_mu = b2["means"][:, 1, :] + .55 / 1.7 * (.4 - b2["means"][:, 0, :])
    expected_cov = np.array([[.9 - .55 ** 2 / 1.7]])
    check.close("2D analytical conditional mean", mu2, expected_mu)
    check.close("2D analytical conditional covariance", cv2, expected_cov)
    nodes, weights = hermgauss(96)
    eig = 0.0
    for c in range(3):
        candidates = mu2[c][None] + np.sqrt(2 * cv2[0, 0]) * nodes[:, None]
        ell = direct_ll(x2[0], m2[0], b2, 1, candidates)
        gains = ell[:, c] - logsumexp(q2[0][None] + ell, axis=1)
        eig += np.exp(q2[0, c]) * np.dot(weights / np.sqrt(np.pi), gains)
    numerical = core.scores(q2, x2, m2, b2, method="plugin_eig", plugin_n=16384,
                             plugin_seed=PLUGIN_SEED)[0, 1]
    check.close("joint conditional Sobol EIG versus 96-node Gauss-Hermite", numerical,
                eig, atol=.001, rtol=0)


def real_checks(core, check, root, source, diagnostic):
    temporal = load_npz(diagnostic / "data/train_temporal.npz")
    query_manifest = json.loads((source / "results/train_pilot_v1/pilot_query_manifest.json").read_text(encoding="utf-8-sig"))
    task_states, endpoints = [], {}
    for ti, task in enumerate(TASKS):
        bank = load_npz(root / f"models/pilot_excluding_fold0_{task}.npz")
        fit = temporal["fold_ids"] != 0
        check.close(task + ": bank raw uses train fold0 complement", bank["raw"], temporal["X"][fit])
        check.require(task + ": bank labels match", np.array_equal(bank["y"], temporal["y"][fit, ti]))
        check.require(task + ": pilot fit/group separation", not set(temporal["group_ids"][fit]) & set(temporal["group_ids"][~fit]))
        scaler, clf = check_fit_bank(check, bank, task)
        ids = np.asarray(query_manifest[task]["training_row_indices"])
        raw = temporal["X"][ids]
        fullmask = np.ones(raw.shape[:2], dtype=bool)
        actual = core.posterior(raw, fullmask, bank)
        expected = lsm(clf.decision_function(scaler.transform(raw.reshape(len(raw), -1))))
        check.close(task + ": full endpoint sklearn LDA", actual, expected, atol=1e-6, rtol=1e-9)
        previous = load_npz(diagnostic / f"results/diagnostic_v1/R1_lda_{task}.npz")
        check.close(task + ": full endpoint saved HYD002 fold0", actual, previous["oof_logp"][ids],
                    atol=1e-6, rtol=1e-9)
        full_bank = load_npz(root / f"models/full_train_{task}.npz")
        check.close(task + ": full training bank raw alignment", full_bank["raw"], temporal["X"])
        check.require(task + ": full training bank label alignment", np.array_equal(full_bank["y"], temporal["y"][:, ti]))
        full_scaler, full_clf = independently_fit(temporal["X"], temporal["y"][:, ti], len(bank["means"]))
        full_arithmetic_rows = temporal["X"][:24]
        full_actual = core.posterior(full_arithmetic_rows, np.ones(full_arithmetic_rows.shape[:2], dtype=bool), full_bank)
        full_expected = lsm(full_clf.decision_function(full_scaler.transform(full_arithmetic_rows.reshape(len(full_arithmetic_rows), -1))))
        check.close(task + ": full-training endpoint sklearn LDA", full_actual, full_expected,
                    atol=1e-6, rtol=1e-9)
        endpoints[task] = {"n": len(ids), "max_abs_logp_difference_sklearn": float(np.max(np.abs(actual - expected))),
                           "full_training_bank_max_abs_logp_difference_sklearn": float(np.max(np.abs(full_actual - full_expected))),
                           "numerical_ridge": float(np.asarray(bank.get("numerical_ridge", 0))),
                           "minimum_covariance_eigenvalue": float(np.linalg.eigvalsh(bank["covariance"])[0]),
                           "max_fold_numerical_ridge": float(np.max(bank.get("fold_numerical_ridge", np.zeros(1))))}
        permutation = np.random.default_rng(MASK_SEED).permutation(14)
        for qi in range(2):
            for depth in DEPTHS:
                mask = np.zeros((1, 14), dtype=bool)
                mask[0, permutation[:depth]] = True
                obs = np.where(mask[:, :, None], raw[qi:qi + 1], np.nan)
                logq = core.posterior(obs, mask, bank)
                check.close(f"{task} real posterior query{qi} t{depth}", logq,
                            direct_posterior(obs, mask, bank), atol=1e-6, rtol=1e-9)
                j = int(np.flatnonzero(~mask[0])[0])
                updated = core.update_logq(logq, obs, mask, np.array([j]), raw[qi:qi + 1, j], bank)
                aftermask = mask.copy(); aftermask[0, j] = True
                afterobs = np.where(aftermask[:, :, None], raw[qi:qi + 1], np.nan)
                check.close(f"{task} real chain query{qi} t{depth}", updated,
                            core.posterior(afterobs, aftermask, bank), atol=1e-6, rtol=1e-9)
                task_states.append({"task": task, "qi": qi, "cycle_id": int(temporal["cycle_ids"][ids[qi]]),
                                    "depth": depth, "bank": bank, "obs": obs, "mask": mask, "logq": logq})
    return task_states, endpoints


def precision_check(core, states, output):
    attempts = []
    for n in (8192, 16384, 32768, 65536):
        start = time.perf_counter()
        rows = []
        for state in states:
            kw = {k: state[k] for k in ("bank",)}
            kwargs = dict(method="plugin_eig", plugin_n=n, plugin_seed=PLUGIN_SEED, **kw)
            a = core.scores(state["logq"], state["obs"], state["mask"], **kwargs)[0]
            kwargs["plugin_n"] = 2 * n
            b = core.scores(state["logq"], state["obs"], state["mask"], **kwargs)[0]
            kwargs["plugin_n"] = n; kwargs["plugin_seed"] = PLUGIN_SEED + 1
            c = core.scores(state["logq"], state["obs"], state["mask"], **kwargs)[0]
            legal = ~state["mask"][0]
            rows.append({k: state[k] for k in ("task", "qi", "cycle_id", "depth")} | {
                "observed_channels": np.flatnonzero(state["mask"][0]).tolist(),
                "legal_candidates": np.flatnonzero(legal).tolist(),
                "scores_Q": a[legal].tolist(), "scores_2Q": b[legal].tolist(),
                "scores_independent_Q": c[legal].tolist(),
                "max_abs_doubling_difference_nats": float(np.max(np.abs(a[legal] - b[legal]))),
                "max_abs_scramble_difference_nats": float(np.max(np.abs(a[legal] - c[legal])))})
        maximum = max(max(r["max_abs_doubling_difference_nats"], r["max_abs_scramble_difference_nats"]) for r in rows)
        attempt = {"Q_per_class": n, "n_states": len(states), "max_abs_difference_nats": maximum,
                   "tolerance_nats": TOL_PLUGIN, "passed": maximum <= TOL_PLUGIN,
                   "seconds": time.perf_counter() - start, "rows": rows}
        attempts.append(attempt)
        dump(output, {"attempts": attempts, "selected_n": n if attempt["passed"] else None,
                      "criterion": "maximum absolute candidate score change under Q doubling and independent scramble <=0.01 nats",
                      "selection_uses": "training-only numerical precision; no labels, BAC or policy outcomes",
                      "base_seed": PLUGIN_SEED, "independent_seed": PLUGIN_SEED + 1,
                      "mask_seed": MASK_SEED, "state_subset": "first two fixed pilot queries per task; depths 0,2,8,13; one global fixed permutation",
                      "validation_test_loaded": False})
        print(json.dumps({"plugin_precision_Q": n, "max_difference": maximum,
                          "passed": attempt["passed"], "seconds": attempt["seconds"]}), flush=True)
        if attempt["passed"]:
            return n, attempts
    raise AssertionError("Plug-in numerical precision failed through Q=65536; do not run policy comparison.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--diagnostic-root", type=Path, required=True)
    args = parser.parse_args()
    root, source, diagnostic = args.root.resolve(), args.source_root.resolve(), args.diagnostic_root.resolve()
    assert platform.system() == "Linux", "Numerical checks must execute on the authorized server."
    assert all(p.is_relative_to(Path(__file__).resolve().parents[3]) for p in (root, source, diagnostic))
    result = root / "results"; result.mkdir(exist_ok=True)
    assert not (result / "core_checks.json").exists(), "Preserve existing check output; use a new named output for reruns."
    check = Checks()
    start = time.perf_counter()
    report = {"experiment": "HYD-003", "scope": "training-only exploratory integration arithmetic and numerical audit",
              "status": "RUNNING", "started_utc": datetime.now(timezone.utc).isoformat(),
              "argv": sys.argv, "validation_test_arrays_loaded": False,
              "source_hashes": {str(p): sha(p) for p in (Path(__file__), root / "scripts/lda_acquisition.py",
                  source / "scripts/grouped_acquisition.py", diagnostic / "data/train_temporal.npz")}}
    try:
        with threadpool_limits(limits=2):
            core = load_module("hyd003_lda", root / "scripts/lda_acquisition.py")
            old = load_module("hyd001_grouped", source / "scripts/grouped_acquisition.py")
            synthetic_checks(core, old, check)
            states, endpoints = real_checks(core, check, root, source, diagnostic)
            selected, attempts = precision_check(core, states, result / "plugin_precision.json")
        report.update({"status": "PASS", "pluginprecisionselected_n": selected,
                       "plugin_precision": {"selected_n": selected,
                                            "max_abs_difference_nats": attempts[-1]["max_abs_difference_nats"],
                                            "tolerance_nats": TOL_PLUGIN},
                       "plugin_precision_max_abs_difference_nats": attempts[-1]["max_abs_difference_nats"],
                       "real_full_endpoint_checks": endpoints})
    except Exception:
        report.update({"status": "FAIL", "traceback": traceback.format_exc()})
        raise
    finally:
        report.update({"checks": check.rows, "n_checks": len(check.rows),
                       "elapsed_seconds": time.perf_counter() - start,
                       "finished_utc": datetime.now(timezone.utc).isoformat()})
        dump(result / "core_checks.json", report)
        print(json.dumps({"status": report["status"], "n_checks": len(check.rows),
                          "seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
