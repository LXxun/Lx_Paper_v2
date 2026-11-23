"""HYD-002: fixed TRAIN-only OOF full-information diagnostic comparisons.

Execute on the authorized Linux server. No validation/test array is opened.
All six representation/classifier combinations and all four targets use the
same original train cycles and original group folds. This is an exploratory
diagnostic of representations and classifiers, not an acquisition benchmark.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings

import numpy as np
import scipy
from scipy.special import logsumexp
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

TASKS = ("cooler", "valve", "pump", "accumulator")
MODELS = ("gaussian", "lda", "rf")
REPRESENTATIONS = ("R0", "R1")
RF_SEED = 2026112001
BOOTSTRAP_SEED = 2026112002
N_BOOTSTRAP = 2000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")


def logsoftmax(scores):
    return scores - logsumexp(scores, axis=1, keepdims=True)


def metrics(y, logp, n_classes):
    assert logp.shape == (len(y), n_classes)
    assert np.isfinite(logp).all()
    assert np.max(np.abs(logsumexp(logp, axis=1))) < 1e-8
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (y, np.argmax(logp, axis=1)), 1)
    support = confusion.sum(axis=1)
    present = support > 0
    recalls = np.divide(np.diag(confusion), support, out=np.zeros(n_classes),
                        where=present)
    return {"n": len(y), "bac": float(recalls.mean()) if present.all() else None,
            "bac_present_classes": float(recalls[present].mean()),
            "complete_class_coverage": bool(present.all()),
            "class_support": support.tolist(), "confusion_matrix": confusion.tolist(),
            "nll_nats": float(-logp[np.arange(len(y)), y].mean()),
            "accuracy": float(np.trace(confusion) / len(y))}


def interval(values):
    return {"lower": float(np.quantile(values, .025)),
            "upper": float(np.quantile(values, .975)),
            "method": "paired proxy-group percentile bootstrap, 2000 draws"}


def load_core(source):
    path = source / "scripts/grouped_acquisition.py"
    spec = importlib.util.spec_from_file_location("hyd001_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_predict(core, raw, y, fit, held, n_classes, model):
    start = time.perf_counter()
    mean, scale = core._scale_fit(raw[fit])
    z_fit = (raw[fit] - mean) / scale
    z_held = (raw[held] - mean) / scale
    caught = []
    details = {}
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter("always")
        if model == "gaussian":
            mu, var, floor, _ = core._fit_gaussian(z_fit, y[fit], n_classes)
            fitted = time.perf_counter()
            train_lp = logsoftmax(core.likelihood_terms(z_fit, mu, var).sum(axis=2)
                                 - np.log(n_classes))
            held_lp = logsoftmax(core.likelihood_terms(z_held, mu, var).sum(axis=2)
                                - np.log(n_classes))
            details = {"variance_floor_min": float(floor.min()),
                       "variance_floor_max": float(floor.max()),
                       "uniform_class_prior": True}
        elif model == "lda":
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                             priors=np.full(n_classes, 1 / n_classes))
            clf.fit(z_fit.reshape(len(z_fit), -1), y[fit])
            assert np.array_equal(clf.classes_, np.arange(n_classes))
            fitted = time.perf_counter()
            train_lp = logsoftmax(clf.decision_function(z_fit.reshape(len(z_fit), -1)))
            held_lp = logsoftmax(clf.decision_function(z_held.reshape(len(z_held), -1)))
            details = {"solver": "lsqr", "shrinkage": "auto", "uniform_class_prior": True}
        elif model == "rf":
            clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                         class_weight="balanced", n_jobs=2,
                                         random_state=RF_SEED)
            clf.fit(z_fit.reshape(len(z_fit), -1), y[fit])
            assert np.array_equal(clf.classes_, np.arange(n_classes))
            fitted = time.perf_counter()
            lp = []
            clipped_entries = []
            for z in (z_fit, z_held):
                p = clf.predict_proba(z.reshape(len(z), -1))
                clipped_entries.append(int((p < 1e-12).sum()))
                p = np.maximum(p, 1e-12)
                p /= p.sum(axis=1, keepdims=True)
                lp.append(np.log(p))
            train_lp, held_lp = lp
            details = {"parameters": clf.get_params(),
                       "probability_floor": 1e-12,
                       "probability_floor_applied_then_rows_renormalized": True,
                       "clipped_entries_train_held": clipped_entries}
        else:
            raise ValueError(model)
        caught = [str(w.message) for w in logs]
    finished = time.perf_counter()
    details.update({"fit_seconds_including_scaler": fitted - start,
                    "prediction_seconds_train_and_held": finished - fitted,
                    "total_seconds": finished - start,
                    "warnings": caught})
    return train_lp, held_lp, details, mean, scale


def bootstrap_counts(groups, y):
    unique, inverse = np.unique(groups, return_inverse=True)
    n_groups = len(unique)
    supports = []
    for ti in range(len(TASKS)):
        c = int(y[:, ti].max()) + 1
        support = np.zeros((n_groups, c), dtype=np.int64)
        np.add.at(support, (inverse, y[:, ti]), 1)
        supports.append(support)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    accepted = []
    rejected = 0
    while len(accepted) < N_BOOTSTRAP:
        multiplicities = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        if any(np.any(multiplicities @ support == 0) for support in supports):
            rejected += 1
            continue
        accepted.append(multiplicities)
    return unique, inverse, np.stack(accepted), supports, rejected


def bootstrap_metrics(y, logp, inverse, multiplicities, support):
    n_groups, c = support.shape
    correct = np.zeros((n_groups, c), dtype=np.int64)
    np.add.at(correct, (inverse, y), np.argmax(logp, axis=1) == y)
    losses = np.zeros(n_groups)
    np.add.at(losses, inverse, -logp[np.arange(len(y)), y])
    n = support.sum(axis=1)
    bac = (multiplicities @ correct / (multiplicities @ support)).mean(axis=1)
    nll = (multiplicities @ losses) / (multiplicities @ n)
    return bac, nll


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    root, source = args.root.resolve(), args.source_root.resolve()
    assert platform.system() == "Linux", "Numerical execution is server-only."
    allowed = Path("/home/ubuntu/lx_project").resolve()
    assert root.is_relative_to(allowed) and source.is_relative_to(allowed)
    assert root != source
    protocol_path = root / "configs/protocol.json"
    assert protocol_path.is_file(), "Freeze the written diagnostic protocol before execution."
    result = root / "results/diagnostic_v1"
    result.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    core = load_core(source)
    train_path = source / "data/processed/train.npz"
    temporal_path = root / "data/train_temporal.npz"
    with np.load(train_path, allow_pickle=False) as z:
        train = {k: z[k].copy() for k in z.files}
    with np.load(temporal_path, allow_pickle=False) as z:
        temporal = {k: z[k].copy() for k in z.files}
    X, y = train["X"], train["y"]
    ids, groups, folds = [train[k] for k in ("cycle_ids", "group_ids", "fold_ids")]
    assert X.shape == (1360, 14, 4) and y.shape == (1360, 4)
    assert np.array_equal(np.unique(folds), np.arange(5))
    assert temporal["X"].shape == (1360, 14, 16)
    for key in ("cycle_ids", "group_ids", "fold_ids", "y"):
        assert np.array_equal(temporal[key], train[key]), key
    assert np.allclose(temporal["X"][:, :, :4], X, rtol=1e-12, atol=1e-12)
    assert np.isfinite(X).all() and np.isfinite(temporal["X"]).all()
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 1
    source_hashes = {
        str(train_path): sha(train_path), str(temporal_path): sha(temporal_path),
        str(protocol_path): sha(protocol_path),
        str(source / "scripts/grouped_acquisition.py"): sha(source / "scripts/grouped_acquisition.py"),
        str(Path(__file__).resolve()): sha(Path(__file__).resolve())}
    dump(result / "started.json", {
        "started_utc": started, "scope": "exploratory TRAIN-only grouped OOF diagnostic",
        "source_hashes": source_hashes, "validation_test_predictions": False,
        "argv": sys.argv, "python": sys.version, "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "platform": platform.platform(), "host": platform.node(),
        "compute_backend": "CPU NumPy/SciPy/sklearn on authorized 4090 server",
        "gpu_availability_inference": "Not checked by this CPU-specific runner.",
        "thread_limit": 2, "thread_environment": {k: os.environ.get(k) for k in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "rf_seed": RF_SEED, "bootstrap_seed": BOOTSTRAP_SEED})
    predictions = {}
    rows = []
    reproduce = {}
    with threadpool_limits(limits=2):
        for representation, raw in (("R0", X), ("R1", temporal["X"])):
            for model in MODELS:
                for ti, task in enumerate(TASKS):
                    begin = time.perf_counter()
                    target = y[:, ti]
                    c = int(target.max()) + 1
                    oof = np.full((len(y), c), np.nan)
                    train_logp = np.full((5, len(y), c), np.nan)
                    fold_rows, scalers_mean, scalers_scale = [], [], []
                    for fold in range(5):
                        held = folds == fold
                        fit = ~held
                        assert not set(groups[fit]) & set(groups[held])
                        assert np.all(np.bincount(target[fit], minlength=c) >= 2)
                        train_lp, held_lp, detail, mean, scale = fit_predict(
                            core, raw, target, fit, held, c, model)
                        oof[held] = held_lp
                        train_logp[fold, fit] = train_lp
                        fold_rows.append({"fold": fold, "n_fit": int(fit.sum()),
                                          "n_held": int(held.sum()),
                                          "fit_group_count": len(np.unique(groups[fit])),
                                          "held_group_count": len(np.unique(groups[held])),
                                          "train_resubstitution": metrics(target[fit], train_lp, c),
                                          "oof_held": metrics(target[held], held_lp, c), **detail})
                        scalers_mean.append(mean)
                        scalers_scale.append(scale)
                    assert np.isfinite(oof).all()
                    stem = f"{representation}_{model}_{task}"
                    predictions[(representation, model, task)] = oof
                    np.savez_compressed(result / f"{stem}.npz", cycle_ids=ids,
                                        group_ids=groups, fold_ids=folds, y=target,
                                        oof_logp=oof, train_resubstitution_logp=train_logp,
                                        scaler_mean=np.stack(scalers_mean),
                                        scaler_scale=np.stack(scalers_scale),
                                        stable_flag=train["profile"][:, 4])
                    row = {"representation": representation, "model": model, "task": task,
                           "feature_shape": list(raw.shape[1:]), "oof": metrics(target, oof, c),
                           "mean_fold_train_bac": float(np.mean([
                               f["train_resubstitution"]["bac"] for f in fold_rows])),
                           "mean_fold_train_nll_nats": float(np.mean([
                               f["train_resubstitution"]["nll_nats"] for f in fold_rows])),
                           "folds": fold_rows, "stable_flag_strata": {},
                           "elapsed_seconds": time.perf_counter() - begin}
                    for stable in (0, 1):
                        take = train["profile"][:, 4] == stable
                        row["stable_flag_strata"][str(stable)] = metrics(target[take], oof[take], c)
                    if representation == "R0" and model == "gaussian":
                        bank_path = source / "models" / f"full_train_{task}.npz"
                        with np.load(bank_path, allow_pickle=False) as saved:
                            assert np.array_equal(saved["source_cycle_ids"], ids)
                            old_oof = logsoftmax(saved["oof_terms"].sum(axis=2) - np.log(c))
                        error = float(np.max(np.abs(old_oof - oof)))
                        assert error < 1e-9, (task, error)
                        reproduce[task] = {"max_abs_logp_difference_from_saved_OOF": error,
                                           "saved_full_bank_sha256": sha(bank_path)}
                    rows.append(row)
                    dump(result / f"{stem}.json", row)
                    print(json.dumps({"finished": stem, "bac": row["oof"]["bac"],
                                      "nll": row["oof"]["nll_nats"],
                                      "seconds": row["elapsed_seconds"]}), flush=True)
        unique, inverse, multiplicities, supports, rejected = bootstrap_counts(groups, y)
        np.savez_compressed(result / "bootstrap_draws.npz", group_values=unique,
                            group_multiplicities=multiplicities,
                            seed=np.asarray(BOOTSTRAP_SEED))
        boot, point = {}, {}
        for row in rows:
            key = row["representation"], row["model"], row["task"]
            ti = TASKS.index(row["task"])
            boot[key] = bootstrap_metrics(y[:, ti], predictions[key], inverse,
                                          multiplicities, supports[ti])
            point[key] = (row["oof"]["bac"], row["oof"]["nll_nats"])
        comparisons = []
        pairs = [(("R1", model), ("R0", model)) for model in MODELS]
        pairs += [((rep, model), (rep, "gaussian")) for rep in REPRESENTATIONS
                  for model in ("lda", "rf")]
        for a, b in pairs:
            entry = {"comparison": f"{a[0]}_{a[1]} minus {b[0]}_{b[1]}", "tasks": {}}
            aggregate = [[], []]
            aggregate_point = [[], []]
            for task in TASKS:
                ka, kb = (*a, task), (*b, task)
                task_result = {}
                for mi, metric in enumerate(("bac", "nll_nats")):
                    diff = boot[ka][mi] - boot[kb][mi]
                    pdiff = point[ka][mi] - point[kb][mi]
                    task_result[metric] = {"difference": pdiff, "ci95": interval(diff)}
                    aggregate[mi].append(diff)
                    aggregate_point[mi].append(pdiff)
                entry["tasks"][task] = task_result
            entry["equal_task_mean"] = {metric: {
                "difference": float(np.mean(aggregate_point[mi])),
                "ci95": interval(np.mean(aggregate[mi], axis=0))}
                for mi, metric in enumerate(("bac", "nll_nats"))}
            comparisons.append(entry)
        aggregates = []
        for rep in REPRESENTATIONS:
            for model in MODELS:
                selected = [r for r in rows if r["representation"] == rep and r["model"] == model]
                aggregates.append({"representation": rep, "model": model,
                    "mean_oof_bac": float(np.mean([r["oof"]["bac"] for r in selected])),
                    "mean_oof_nll_nats": float(np.mean([r["oof"]["nll_nats"] for r in selected])),
                    "mean_fold_train_bac": float(np.mean([r["mean_fold_train_bac"] for r in selected])),
                    "mean_fold_train_nll_nats": float(np.mean([r["mean_fold_train_nll_nats"] for r in selected])),
                    "elapsed_seconds": float(sum(r["elapsed_seconds"] for r in selected))})
    assert all(sha(Path(path)) == value for path, value in source_hashes.items())
    summary = {"experiment": "HYD-002", "status": "complete",
               "scope": "exploratory TRAIN-only 5-fold grouped OOF full-information endpoint",
               "budget": 14, "n_train_cycles": len(y), "n_train_proxy_groups": len(unique),
               "n_fits": 2 * 3 * 4 * 5, "validation_test_predictions": False,
               "acquisition_policies_retrained_or_evaluated": False,
               "formal_external_protocol_changed": False,
               "source_hashes": source_hashes, "started_utc": started,
               "finished_utc": datetime.now(timezone.utc).isoformat(),
               "elapsed_seconds": time.perf_counter() - start,
               "rows": rows, "equal_task_aggregates": aggregates,
               "paired_comparisons": comparisons,
               "saved_gaussian_oof_reproduction": reproduce,
               "bootstrap": {"n": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED,
                             "unit": "original contiguous four-setpoint proxy group",
                             "common_resamples_all_tasks_and_models": True,
                             "class_stratified": False,
                             "redraw_rule": "reject if any target class absent in any of four tasks",
                             "rejected_draws": rejected,
                             "refit_models_in_bootstrap": False,
                             "interpretation": "conditional exploratory uncertainty for these fixed OOF predictions"},
               "interpretation_notes": [
                   "LDA/RF full-information performance does not itself validate sequential CCG integration.",
                   "Train resubstitution is mean over five fitted models; OOF metrics pool held rows exactly once.",
                   "RF zero probabilities are floored at 1e-12 then normalized; Gaussian/LDA logp is unclipped.",
                   "Stable-flag subset BAC is null when any target class is absent; present-class BAC is separately named.",
                   "All fixed combinations are reported; no validation/test result or hyperparameter search was used."]}
    dump(result / "summary.json", summary)
    dump(result / "artifact_hashes.json", {
        str(p.relative_to(result)): sha(p) for p in sorted(result.iterdir()) if p.is_file()})
    print(json.dumps({"status": "complete", "seconds": summary["elapsed_seconds"],
                      "results": str(result), "equal_task_aggregates": aggregates}), flush=True)


if __name__ == "__main__":
    main()
