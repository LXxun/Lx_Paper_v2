#!/usr/bin/env python3
"""Independent read-only verification of the saved direct-gain training pilot.

Recompute statistics from saved raw predictions without importing the trainer's
metric or loss routines. Only the frozen reference-bank forward adapter is
reused for five additional nonuniform-posterior CPU/CUDA comparison checks.
No fitting or development/test numerical reads are performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np
from data_adapter import outer_reference_bank


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def run(root, project, checks):
    start = time.perf_counter()
    out = root / "provenance"
    results = root / "results/training_pilot_v1"
    prepared = root / "data"
    before = load_json(prepared / "provenance_before.json")
    inputs = [prepared / "pilot.npz", prepared / "pilot_manifest.json",
              prepared / "provenance_before.json", prepared / "provenance_after.json",
              prepared / "preparation_checks.json", results / "summary.json",
              results / "shared_state_comparison.npz", results / "shared_state_metrics.json",
              results / "configuration.json", results / "training_curve.json",
              results / "artifact_hashes.json", Path(__file__).resolve(),
              Path(__file__).with_name("data_adapter.py").resolve()]
    inputs += [Path(row["path"]) for row in before.values()]
    inputs = sorted(set(inputs))
    hashes_before = {str(path): digest(path) for path in inputs}
    def check(name, passed, **details):
        checks.append({"name": name, "passed": bool(passed), **details})
        if not passed: raise AssertionError(name)
    def close(name, actual, expected, atol=1e-11, rtol=1e-10):
        a, b = np.asarray(actual), np.asarray(expected)
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True, err_msg=name)
        finite = np.isfinite(a) & np.isfinite(b)
        error = float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else 0.
        check(name, True, max_absolute_error=error, atol=atol, rtol=rtol)
        return error
    def same(name, actual, expected):
        np.testing.assert_array_equal(actual, expected, err_msg=name)
        check(name, True)
    for role, row in before.items():
        check("protected original unchanged: " + role, digest(row["path"]) == row["sha256"], path=row["path"])
    for row in load_json(results / "artifact_hashes.json"):
        path = (results / row["path"]).resolve()
        check("safe result manifest entry: " + row["path"], path.is_relative_to(results.resolve()))
        check("saved result hash: " + row["path"], digest(path) == row["sha256"] and path.stat().st_size == row["bytes"])
    data = load_npz(prepared / "pilot.npz")
    saved = load_npz(results / "shared_state_comparison.npz")
    summary = load_json(results / "summary.json")
    metrics = load_json(results / "shared_state_metrics.json")
    config = load_json(results / "configuration.json")
    manifest = load_json(prepared / "pilot_manifest.json")
    states = load_npz(before["states"]["path"])
    nested = load_npz(before["nested"]["path"])
    original_model = load_json(before["original_model"]["path"])
    check("completed pilot and preparation", summary["status"] == "PASS"
          and load_json(prepared / "preparation_checks.json")["status"] == "PASS")
    check("no development or final test evaluated", summary["development_evaluated"] is False
          and summary["final_test_evaluated"] is False and manifest["development_numeric_reads"] is False
          and manifest["test_numeric_reads"] is False)
    check("pilot hash bound by both configuration and manifest", digest(prepared / "pilot.npz")
          == config["data_sha256"] == manifest["pilot_sha256"])
    source, y, budget, state_id = (data[key] for key in ("source_row", "y", "budget", "state_id"))
    check("784 states and 112 source runs", len(source) == 784 and len(np.unique(source)) == 112)
    same("all 28 classes", np.unique(y), np.arange(28))
    counts = [len(np.unique(source[y == c])) for c in range(28)]
    check("four source runs in every class", counts == [4] * 28, counts=counts)
    for src in np.unique(source):
        same("all seven budgets source " + str(int(src)), budget[source == src], [0, 1, 2, 4, 8, 12, 16])
    same("selected state indices match manifest", state_id, manifest["selected_state_ids"])
    same("selected source indices match manifest", np.unique(source), manifest["selected_source_rows"])
    for key, original_key in (("source_row", "source_row"), ("y", "labels"), ("budget", "budget"),
                              ("fold_id", "fold_id"), ("mask", "mask"), ("candidate_mask", "candidate_mask"),
                              ("q", "q"), ("logq", "logq"), ("Delta", "Delta"), ("G_ccg", "Gq"),
                              ("original_weight", "training_weight")):
        same("same EXP012 origin: " + key, data[key], states[original_key][state_id])
    for key in ("source_row", "state_id", "y", "budget", "fold_id", "candidate_mask"):
        same("saved comparison same pilot " + key, saved[key], data[key])
    same("saved target unchanged", saved["target"], data["Delta"])
    same("saved CCG unchanged", saved["prediction_ccg"], data["G_ccg"])
    same("saved Global OOF unchanged", saved["prediction_global_oof"], data["G_global"])
    close("original s2 unchanged", data["s2"], original_model["s2"], atol=0., rtol=0.)
    original_weight = states["training_weight"][state_id]
    normalized = original_weight / original_weight.sum()
    close("conditional original weights", data["weight"], normalized, atol=1e-15)
    close("common preserved weight ratio", data["weight"] / original_weight,
          np.full(len(source), 1. / original_weight.sum()), atol=1e-12)
    close("saved metric weights", saved["weight"], normalized, atol=1e-15)
    weight = saved["weight"]
    candidate, target = data["candidate_mask"], data["Delta"]
    same("candidate complement", candidate, ~data["mask"])
    same("candidate count", candidate.sum(axis=1), 41-budget)
    methods = ["direct_gain_regression", "ccg", "global_oof"]
    scopes = {"all_states": np.ones(len(source), bool), "decision_t_lt_16": budget < 16,
              "terminal_t_eq_16": budget == 16}
    scopes.update({f"budget_{int(t)}": budget == t for t in np.unique(budget)})
    records = {(r["method"], r["scope"]): r for r in metrics}
    summary_records = {(r["method"], r["scope"]): r for r in summary["metrics"]}
    check("all fixed method scope combinations present", set(records) == set(summary_records)
          == {(m, s) for m in methods for s in scopes})
    recomputed = []
    statewise_by_method = {}
    for method in methods:
        prediction = saved["prediction_" + method]
        # Literal state-wise indexing avoids sharing any trainer loss implementation.
        mse = np.asarray([np.mean(np.square(prediction[i, candidate[i]]-target[i, candidate[i]]))
                          for i in range(len(source))])
        selected = np.asarray([np.flatnonzero(candidate[i])[np.argmax(prediction[i, candidate[i]])]
                               for i in range(len(source))])
        gain = target[np.arange(len(source)), selected]
        statewise_by_method[method] = mse
        close(method + " state MSE", mse, saved["state_mse_" + method])
        same(method + " legal deterministic selection", selected, saved["selected_" + method])
        close(method + " selected realized gain", gain, saved["selected_realized_gain_" + method])
        for scope, take in scopes.items():
            w = weight[take] / weight[take].sum()
            values = {"candidate_mse_nats2": float(np.sum(w*mse[take])),
                      "candidate_rmse_nats": float(np.sqrt(np.sum(w*mse[take]))),
                      "mean_selected_realized_gain_nats": float(np.sum(w*gain[take])),
                      "unweighted_candidate_mse_nats2": float(mse[take].mean()),
                      "unweighted_mean_selected_realized_gain_nats": float(gain[take].mean()),
                      "original_subset_weight_fraction": float(weight[take].sum())}
            for key, value in values.items():
                close(f"{method}/{scope}/{key} metric", value, records[method, scope][key])
                close(f"{method}/{scope}/{key} summary", value, summary_records[method, scope][key])
            check(f"{method}/{scope} counts", records[method, scope]["n_states"] == int(take.sum())
                  and records[method, scope]["n_sources"] == len(np.unique(source[take])))
            if scope in ("all_states", "decision_t_lt_16", "terminal_t_eq_16"):
                recomputed.append({"method": method, "scope": scope, **values})
    # Independent checks of training endpoint selection; no model optimization.
    curve = load_json(results / "training_curve.json")
    values = np.array([r["weighted_normalized_mse"] for r in curve])
    check("51 saved epochs including initialization", len(curve) == 51 and [r["epoch"] for r in curve] == list(range(51)))
    check("best epoch selected only by training objective", int(values.argmin()) == summary["best_epoch"])
    close("best training objective", values.min(), summary["best_weighted_normalized_mse"])
    close("best prediction objective", np.sum(weight*statewise_by_method["direct_gain_regression"])/float(data["s2"]),
          summary["best_weighted_normalized_mse"])
    for suffix, label in (("initial", "initial"), ("final", "final")):
        pred = saved["prediction_" + suffix]
        mse = np.asarray([np.mean((pred[i,candidate[i]]-target[i,candidate[i]])**2) for i in range(len(source))])
        close(label + " saved prediction MSE", np.sum(weight*mse), summary[label+"_weighted_mse_nats2"])
    # CPU/CUDA Global OOF at nonuniform, nonempty observations for all five folds.
    import torch
    from threadpoolctl import threadpool_limits
    limiter = threadpool_limits(limits=2)
    torch.set_num_threads(2)
    if not torch.cuda.is_available(): raise RuntimeError("GPU unavailable for fixed CPU/CUDA verification")
    torch.cuda.set_per_process_memory_fraction(.3, 0)
    spec = importlib.util.spec_from_file_location("verification_frozen_exp012_core", before["core"]["path"])
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    forward_records = []
    for fold in range(5):
        eligible = np.flatnonzero((data["fold_id"] == fold) & (budget >= 4)
                                 & (data["q"].max(axis=1) > 1/28+1e-6))
        check(f"fold {fold} nonuniform posterior state available", len(eligible) > 0)
        i = int(eligible[0]); old_id = int(state_id[i])
        bank, audit = outer_reference_bank(fold, nested, core)
        lq = states["logq"][[old_id]]; obs = states["observed_x"][[old_id]]; mask = states["mask"][[old_id]]
        cpu = core.scores(lq, obs, mask, bank, mode="global", bandwidth=.5, kappa=8., device="numpy")
        gpu = core.scores(lq, obs, mask, bank, mode="global", bandwidth=.5, kappa=8., device="cuda:0")
        legal = ~mask
        err = close(f"fold {fold} nonuniform Global CPU CUDA", cpu[legal], gpu[legal], atol=1e-9)
        stored_err = close(f"fold {fold} nonuniform Global saved CPU", data["G_global"][[i]][legal], cpu[legal], atol=1e-9)
        terms = core.likelihood_terms(np.nan_to_num(obs), bank["means"], bank["variances"])
        q_recomputed = core.log_softmax(np.where(mask[:,None,:], terms, 0.).sum(axis=2)-np.log(28))
        close(f"fold {fold} nonuniform saved q", q_recomputed, lq, atol=1e-9)
        raw = nested["source_X_native"][[int(source[i])]]
        standardized = (raw-nested["outer_scaler_mean"][fold])/nested["outer_scaler_scale"][fold]
        ell = core.likelihood_terms(standardized, bank["means"], bank["variances"])
        actual = ell[:,int(y[i]),:] - core.logsumexp(lq[:,:,None]+ell, axis=1)
        close(f"fold {fold} nonuniform signed target", actual[legal], target[[i]][legal], atol=1e-9)
        forward_records.append({"fold": fold, "pilot_state_index": i, "original_state_id": old_id,
            "source_row": int(source[i]), "budget": int(budget[i]), "max_q": float(data["q"][i].max()),
            "cpu_cuda_max_abs": err, "saved_cpu_max_abs": stored_err,
            "query_fold_excluded": audit["query_fold_excluded"],
            "reference_own_fold_excluded": audit["reference_own_fold_excluded"]})
        bank.pop("_device_cache", None)
    hashes_after = {str(path): digest(path) for path in inputs}
    check("all verification inputs unchanged", hashes_before == hashes_after)
    _ = limiter
    return {"status": "PASS", "scope": "Independent training-pilot artifact verification only",
        "check_count": len(checks), "checks": checks, "recomputed_primary_scope_metrics": recomputed,
        "nonuniform_global_forward_checks": forward_records,
        "input_hashes_before": hashes_before, "input_hashes_after": hashes_after,
        "original_sources_unchanged": True, "models_trained": 0,
        "development_numeric_reads": False, "test_numeric_reads": False,
        "device": "cuda:0", "threads": 2, "gpu_memory_fraction": .3,
        "seconds": time.perf_counter()-start, "finished_utc": utc(), "command": sys.argv}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    if os.name == "nt" or not Path(project).resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise RuntimeError("All numerical verification is restricted to the authorized server")
    if root == project or not root.is_relative_to(project): raise ValueError("Independent project subdirectory required")
    output = root / "provenance/independent_verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists(): raise FileExistsError("Verification artifact already exists; preserve it")
    checks = []
    try:
        result = run(root, project, checks)
    except Exception:
        dump(output, {"status": "FAIL", "checks": checks, "check_count": len(checks),
                      "exception": traceback.format_exc(), "utc": utc(), "models_trained": 0,
                      "development_numeric_reads": False, "test_numeric_reads": False})
        raise
    dump(output, result)
    print(json.dumps({key: result[key] for key in ("status", "check_count", "seconds", "original_sources_unchanged")}), flush=True)


if __name__ == "__main__":
    main()
