#!/usr/bin/env python3
"""HYD-003 fixed training-source partial-observation integration pilot.

This file executes only on the authorized Linux server under the project directory.
Preparation fits eight closed-form banks and saves the unchanged HYD-001 pilot
IDs. After the independent numerical audit passes, the run phase evaluates five
policies on those TRAIN fold-0 queries. No validation/test arrays are opened.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.special import logsumexp
import sklearn
from threadpoolctl import threadpool_limits

import lda_acquisition as core


TASKS = ("cooler", "valve", "pump", "accumulator")
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig",
           "posterior_mean_separation")
BANDWIDTH, KAPPA, KNN_K = .5, 8., 40
MASK_SEED = 2026112003
PLUGIN_SEED = 2026112101
SHARED_DEPTHS = (0, 1, 2, 4, 8, 13)
SHARED_QUERIES = 12
MAX_READS = 14


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def save_npz(path, **arrays):
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **arrays)


def save_csv(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def emit(event, **values):
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def numerical_environment():
    return {"hostname": "anonymous", "platform": platform.platform(),
            "python": sys.version, "python_executable": sys.executable,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "cpu_count": os.cpu_count(),
            "compute": "CPU NumPy/SciPy/sklearn, two threads, on 4090 server",
            "threads": {k: os.environ.get(k) for k in
                        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                         "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


def load_training(source, adaptation):
    train_path = source / "data/processed/train.npz"
    temporal_path = adaptation / "data/train_temporal.npz"
    source_lock = read_json(source / "configs/data_split_lock.json")
    feature_lock = read_json(adaptation / "provenance/train_feature_audit.json")
    assert sha(train_path) == source_lock["inputs_sha256"]["data/processed/train.npz"]
    assert sha(temporal_path) == feature_lock["output_sha256"]
    with np.load(train_path, allow_pickle=False) as z:
        train = {k: z[k].copy() for k in
                 ("X", "y", "cycle_ids", "group_ids", "fold_ids")}
    with np.load(temporal_path, allow_pickle=False) as z:
        temporal = {k: z[k].copy() for k in
                    ("X", "y", "cycle_ids", "group_ids", "fold_ids")}
    assert train["X"].shape == (1360, 14, 4)
    assert temporal["X"].shape == (1360, 14, 16)
    assert np.isfinite(temporal["X"]).all()
    for key in ("y", "cycle_ids", "group_ids", "fold_ids"):
        assert np.array_equal(train[key], temporal[key]), key
    np.testing.assert_allclose(temporal["X"][:, :, :4], train["X"],
                               atol=1e-12, rtol=1e-12)
    assert np.array_equal(np.unique(temporal["fold_ids"]), np.arange(5))
    assert len(np.unique(temporal["cycle_ids"])) == 1360
    for g in np.unique(temporal["group_ids"]):
        assert len(np.unique(temporal["fold_ids"][temporal["group_ids"] == g])) == 1
    original_queries = read_json(source / "results/train_pilot_v1/pilot_query_manifest.json")
    for ti, task in enumerate(TASKS):
        record = original_queries[task]
        ids = np.asarray(record["training_row_indices"], dtype=np.int64)
        assert len(ids) == 24 and len(np.unique(ids)) == 24
        assert np.all(temporal["fold_ids"][ids] == 0)
        assert temporal["cycle_ids"][ids].tolist() == record["cycle_ids"]
        assert temporal["group_ids"][ids].tolist() == record["group_ids"]
        assert np.bincount(temporal["y"][ids, ti]).tolist() == record["class_counts"]
    hashes = {str(train_path): sha(train_path), str(temporal_path): sha(temporal_path),
              str(source / "configs/data_split_lock.json"): sha(source / "configs/data_split_lock.json"),
              str(adaptation / "provenance/train_feature_audit.json"): sha(adaptation / "provenance/train_feature_audit.json"),
              str(source / "results/train_pilot_v1/pilot_query_manifest.json"):
                  sha(source / "results/train_pilot_v1/pilot_query_manifest.json")}
    return temporal, original_queries, hashes


def isolated_inputs(raw, mask, bank):
    """The backend never receives unread values, even in its transform stage."""
    observed = np.where(np.asarray(mask, bool)[:, :, None], raw, np.nan)
    assert np.isnan(observed[~mask]).all()
    lq = core.posterior(observed, mask, bank)
    assert np.isfinite(lq).all()
    np.testing.assert_allclose(logsumexp(lq, axis=1), 0., atol=1e-10, rtol=0)
    return lq, observed


def score(lq, observed, mask, bank, method, q_samples):
    values = core.scores(lq, observed, mask, bank, method=method,
                         bandwidth=BANDWIDTH, kappa=KAPPA, knn_k=KNN_K,
                         plugin_n=q_samples, plugin_seed=PLUGIN_SEED)
    assert values.shape == mask.shape
    assert np.isfinite(values[~mask]).all(), method
    assert np.isneginf(values[mask]).all(), method
    return values


def metrics(y, lq):
    prediction = lq.argmax(axis=1)
    classes = np.arange(lq.shape[1])
    support = np.bincount(y, minlength=len(classes))
    assert np.all(support > 0)
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (y, prediction), 1)
    bac = float(np.mean(np.diag(confusion) / support))
    return {"bac": bac, "bac_percent": 100 * bac,
            "nll_nats": float(-lq[np.arange(len(y)), y].mean()),
            "n_cycles": len(y), "class_counts": support.tolist(),
            "confusion_matrix": confusion.tolist()}


def cache_snapshot(bank):
    """Count backend caches without serializing private cached matrices."""
    caches = {}
    for key, value in bank.items():
        if str(key).startswith("_"):
            record = {"type": type(value).__name__}
            if isinstance(value, (dict, list, tuple)):
                record["entries"] = len(value)
            if isinstance(value, np.ndarray):
                record.update({"shape": list(value.shape), "nbytes": value.nbytes})
            caches[key] = record
    return caches


def prepare(root, source, adaptation):
    begin = time.perf_counter()
    output = root / "results/preparation"
    models = root / "models"
    paths = [models / f"{prefix}_{task}.npz" for prefix in
             ("full_train", "pilot_excluding_fold0") for task in TASKS]
    if output.exists() or any(p.exists() for p in paths) or (models / "bank_manifest.json").exists():
        raise SystemExit("Preparation artifacts exist; refusing to overwrite.")
    data, queries, hashes = load_training(source, adaptation)
    protocol = root / "configs/protocol.json"
    assert protocol.is_file(), "Freeze protocol before fitting."
    output.mkdir(parents=True)
    models.mkdir(parents=True, exist_ok=True)
    save_json(output / "started.json", {
        "started_utc": stamp(), "command": [sys.executable, *sys.argv],
        "environment": numerical_environment(), "source_hashes": hashes,
        "protocol_sha256": sha(protocol),
        "script_hashes": {p.name: sha(p) for p in sorted((root / "scripts").glob("*.py"))},
        "validation_test_numeric_arrays_opened": False})
    raw, target = data["X"], data["y"]
    cycles, groups, folds = (data[k] for k in ("cycle_ids", "group_ids", "fold_ids"))
    fit = folds != 0
    assert int(fit.sum()) == 1030
    assert not set(groups[fit]) & set(groups[~fit])
    manifest = {}
    for prefix, ids in (("full_train", np.arange(len(raw))),
                        ("pilot_excluding_fold0", np.flatnonzero(fit))):
        for ti, task in enumerate(TASKS):
            start = time.perf_counter()
            bank = core.build_bank(raw[ids], target[ids, ti], folds[ids])
            bank["source_cycle_ids"] = cycles[ids]
            bank["source_group_ids"] = groups[ids]
            bank["source_fold_ids"] = folds[ids]
            bank["task_name"] = np.asarray(task)
            bank["representation"] = np.asarray("R1_complete_cycle_plus_6_bins_14x16")
            name = f"{prefix}_{task}"
            path = models / f"{name}.npz"
            core.save_bank(path, bank)
            manifest[name] = {
                "path": str(path), "sha256": sha(path), "n_train": len(ids),
                "source_folds": np.unique(folds[ids]).tolist(),
                "n_groups": len(np.unique(groups[ids])),
                "class_counts": np.bincount(target[ids, ti]).tolist(),
                "source_cycle_ids": cycles[ids].tolist(),
                "source_group_ids": groups[ids].tolist(),
                "seconds": time.perf_counter() - start}
            emit("bank_built", bank=name, n_train=len(ids), seconds=manifest[name]["seconds"])
            del bank
    save_json(models / "bank_manifest.json", manifest)
    save_json(output / "pilot_query_manifest.json", queries)
    order = np.random.default_rng(MASK_SEED).permutation(raw.shape[1])
    save_json(output / "fixed_masks.json", {
        "seed": MASK_SEED, "channel_prefix_order": order.tolist(),
        "shared_depths": list(SHARED_DEPTHS),
        "precision_depths": [0, 2, 8, 13],
        "same_channel_order_for_all_queries_and_tasks": True,
        "depends_on_labels_or_unread_values": False,
        "shared_cycle_ids": {task: queries[task]["cycle_ids"][:SHARED_QUERIES]
                             for task in TASKS},
        "precision_cycle_ids": {task: queries[task]["cycle_ids"][:2] for task in TASKS}})
    save_json(output / "summary.json", {
        "status": "PASS", "completed_utc": stamp(),
        "scope": "training-only closed-form deployment and OOF reference fitting",
        "n_training_cycles": len(raw), "source_hashes": hashes,
        "models": manifest, "total_seconds": time.perf_counter() - begin,
        "validation_test_numeric_arrays_opened": False})
    emit("preparation_complete", seconds=time.perf_counter() - begin, output=str(output))


def rollout(raw, y, cycles, groups, bank, method, q_samples):
    begin = time.perf_counter()
    n, g, _ = raw.shape
    mask = np.zeros((n, g), dtype=bool)
    lq, observed = isolated_inputs(raw, mask, bank)
    logp = np.empty((n, MAX_READS + 1, lq.shape[1]))
    logp[:, 0] = lq
    choices = np.empty((n, MAX_READS), dtype=np.int64)
    selected_scores = np.empty((n, MAX_READS))
    candidate_scores = np.empty((n, MAX_READS, g))
    realized = np.empty((n, MAX_READS))
    scorer_seconds = 0.
    update_error = 0.
    rows = []
    for t in range(MAX_READS):
        start = time.perf_counter()
        values = score(lq, observed, mask, bank, method, q_samples)
        scorer_seconds += time.perf_counter() - start
        chosen = values.argmax(axis=1)
        assert not mask[np.arange(n), chosen].any()
        choices[:, t] = chosen
        selected_scores[:, t] = values[np.arange(n), chosen]
        candidate_scores[:, t] = values
        # Access the raw channel only after its action has been selected.
        read_raw = raw[np.arange(n), chosen].copy()
        updated = core.update_logq(lq, observed, mask, chosen, read_raw, bank)
        # Labels enter only post-hoc evaluation, never the policy scorer.
        realized[:, t] = updated[np.arange(n), y] - lq[np.arange(n), y]
        observed[np.arange(n), chosen] = read_raw
        mask[np.arange(n), chosen] = True
        full = core.posterior(observed, mask, bank)
        error = float(np.max(np.abs(full - updated)))
        update_error = max(update_error, error)
        np.testing.assert_allclose(updated, full, atol=2e-7, rtol=2e-9)
        assert np.isnan(observed[~mask]).all()
        assert np.all(mask.sum(axis=1) == t + 1)
        logp[:, t + 1] = updated
        lq = updated
    assert mask.all()
    assert all(len(np.unique(row)) == MAX_READS for row in choices)
    telescope = realized.sum(axis=1) - (logp[np.arange(n), -1, y] - logp[np.arange(n), 0, y])
    np.testing.assert_allclose(telescope, 0., atol=1e-10, rtol=0)
    for t in range(MAX_READS + 1):
        metric = metrics(y, logp[:, t])
        rows.append({"budget": t, **{k: v for k, v in metric.items()
                                    if k not in ("confusion_matrix", "class_counts")}})
    bacs = np.asarray([r["bac"] for r in rows])
    auc = float((bacs[:4] + bacs[1:5]).sum() / 8.)
    arrays = {"cycle_ids": cycles, "group_ids": groups, "y": y, "logp": logp,
              "selected_channels": choices, "selected_scores": selected_scores,
              "candidate_scores": candidate_scores,
              "selected_realized_log_score_gain": realized}
    metadata = {"method": method, "n_queries": n, "max_reads": MAX_READS,
                "bac_auc_0_4": auc, "bac_auc_0_4_percent": 100 * auc,
                "budget4": metrics(y, logp[:, 4]),
                "full14": metrics(y, logp[:, 14]),
                "total_seconds": time.perf_counter() - begin,
                "scorer_seconds": scorer_seconds,
                "max_sequential_vs_recomputed_posterior_error": update_error,
                "max_gain_telescope_error": float(np.max(np.abs(telescope))),
                "cache_snapshot": cache_snapshot(bank)}
    return arrays, rows, metadata


def shared_states(raw, y, cycles, groups, bank, q_samples):
    begin = time.perf_counter()
    n, g, _ = raw.shape
    order = np.random.default_rng(MASK_SEED).permutation(g)
    records = {k: [] for k in ("scores", "logq", "observed_masks", "observed_values",
                               "realized_candidate_log_score_gain")}
    invariance_checks = 0
    recomputation_error = 0.
    for depth in SHARED_DEPTHS:
        mask = np.zeros((n, g), dtype=bool)
        mask[:, order[:depth]] = True
        lq, observed = isolated_inputs(raw, mask, bank)
        altered = raw.copy()
        altered[~mask] = -1e12
        altq, altobs = isolated_inputs(altered, mask, bank)
        assert np.array_equal(observed, altobs, equal_nan=True)
        np.testing.assert_allclose(lq, altq, rtol=0, atol=0)
        values = np.stack([score(lq, observed, mask, bank, method, q_samples)
                           for method in METHODS])
        for mi, method in enumerate(METHODS):
            duplicate = score(altq[:1], altobs[:1], mask[:1], bank, method, q_samples)
            np.testing.assert_allclose(values[mi, :1], duplicate,
                                       atol=2e-9, rtol=2e-9)
            invariance_checks += 1
        actual = np.full((n, g), np.nan)
        for j in order[depth:]:
            # All candidate outcomes are calculated AFTER scoring for analysis.
            chosen = np.full(n, j, dtype=np.int64)
            updated = core.update_logq(lq, observed, mask, chosen, raw[:, j], bank)
            after = observed.copy()
            after[:, j] = raw[:, j]
            after_mask = mask.copy()
            after_mask[:, j] = True
            direct = core.posterior(after, after_mask, bank)
            error = float(np.max(np.abs(updated - direct)))
            recomputation_error = max(recomputation_error, error)
            np.testing.assert_allclose(updated, direct, atol=2e-7, rtol=2e-9)
            actual[:, j] = updated[np.arange(n), y] - lq[np.arange(n), y]
        assert np.isfinite(actual[~mask]).all() and np.isnan(actual[mask]).all()
        for key, value in (("scores", values), ("logq", lq), ("observed_masks", mask),
                           ("observed_values", observed),
                           ("realized_candidate_log_score_gain", actual)):
            records[key].append(value)
    arrays = {key: np.stack(value) for key, value in records.items()}
    arrays.update({"cycle_ids": cycles, "group_ids": groups, "y": y,
                   "channel_prefix_order": order, "budgets": np.asarray(SHARED_DEPTHS),
                   "methods": np.asarray(METHODS)})
    return arrays, {"n_queries": n, "n_states": n * len(SHARED_DEPTHS),
                    "budgets": list(SHARED_DEPTHS), "mask_seed": MASK_SEED,
                    "channel_prefix_order": order.tolist(),
                    "unread_invariance_checks": invariance_checks,
                    "max_candidate_update_recomputation_error": recomputation_error,
                    "seconds": time.perf_counter() - begin,
                    "state_masks_depend_on_labels_or_unread_values": False,
                    "interpretation": "Realized log-score improvements, not conditional-oracle gains or oracle regret."}


def run(root, source, adaptation):
    begin = time.perf_counter()
    output = root / "results/train_pilot_v1"
    if output.exists():
        raise SystemExit("Pilot output exists; refusing to overwrite.")
    check_path = root / "results/core_checks.json"
    checks = read_json(check_path)
    assert checks["status"] == "PASS", "Numerical audit must pass before rollouts."
    q_samples = int(checks["plugin_precision"]["selected_n"])
    assert q_samples >= 8192 and q_samples <= 65536
    assert q_samples & (q_samples - 1) == 0
    data, queries, hashes = load_training(source, adaptation)
    manifest_path = root / "models/bank_manifest.json"
    manifest = read_json(manifest_path)
    prep = read_json(root / "results/preparation/summary.json")
    assert prep["status"] == "PASS" and prep["source_hashes"] == hashes
    for item in manifest.values():
        assert sha(Path(item["path"])) == item["sha256"]
    assert queries == read_json(root / "results/preparation/pilot_query_manifest.json")
    output.mkdir(parents=True)
    save_json(output / "started.json", {
        "started_utc": stamp(), "command": [sys.executable, *sys.argv],
        "environment": numerical_environment(), "source_hashes": hashes,
        "protocol_sha256": sha(root / "configs/protocol.json"),
        "bank_manifest_sha256": sha(manifest_path), "core_checks_sha256": sha(check_path),
        "script_hashes": {p.name: sha(p) for p in sorted((root / "scripts").glob("*.py"))},
        "plugin_q_per_class": q_samples, "validation_test_numeric_arrays_opened": False})
    metric_rows, method_rows, shared_results, endpoints = [], [], {}, {}
    raw, target = data["X"], data["y"]
    cycles, groups, folds = (data[k] for k in ("cycle_ids", "group_ids", "fold_ids"))
    for ti, task in enumerate(TASKS):
        path = root / "models" / f"pilot_excluding_fold0_{task}.npz"
        bank = core.load_bank(path)
        ids = np.asarray(queries[task]["training_row_indices"], dtype=np.int64)
        assert not set(cycles[ids]) & set(bank["source_cycle_ids"])
        assert not set(groups[ids]) & set(bank["source_group_ids"])
        assert set(bank["source_fold_ids"].tolist()) == {1, 2, 3, 4}
        # Exactly the unchanged 24 HYD-001 query IDs, with fit fold 0 excluded.
        shared_ids = ids[:SHARED_QUERIES]
        arrays, detail = shared_states(raw[shared_ids], target[shared_ids, ti],
                                       cycles[shared_ids], groups[shared_ids], bank, q_samples)
        save_npz(output / f"shared_state_{task}.npz", **arrays)
        shared_results[task] = detail
        emit("shared_states_complete", task=task, seconds=detail["seconds"])
        full_mask = np.ones((len(ids), raw.shape[1]), dtype=bool)
        endpoint_logp, _ = isolated_inputs(raw[ids], full_mask, bank)
        endpoints[task] = metrics(target[ids, ti], endpoint_logp)
        save_npz(output / f"full_endpoint_{task}.npz", cycle_ids=cycles[ids],
                 group_ids=groups[ids], y=target[ids, ti], logp=endpoint_logp)
        for method in METHODS:
            arrays, rows, meta = rollout(raw[ids], target[ids, ti], cycles[ids], groups[ids],
                                         bank, method, q_samples)
            np.testing.assert_allclose(arrays["logp"][:, -1], endpoint_logp,
                                       atol=2e-7, rtol=2e-9)
            save_npz(output / f"rollout_{task}_{method}.npz", **arrays)
            metric_rows.extend({"task": task, "method": method, **row} for row in rows)
            method_rows.append({"task": task, **meta})
            emit("pilot_rollout", task=task, method=method,
                 bac_auc_0_4=meta["bac_auc_0_4"], seconds=meta["total_seconds"])
        del bank
    save_csv(output / "budget_metrics.csv", metric_rows)
    save_json(output / "method_summary.json", method_rows)
    save_json(output / "pilot_query_manifest.json", queries)
    macro = {method: float(np.mean([row["bac_auc_0_4"] for row in method_rows
                                   if row["method"] == method])) for method in METHODS}
    summary = {
        "status": "PASS", "completed_utc": stamp(),
        "scope": "TRAIN-fold integration pilot; exploratory, not external validation",
        "training_rows": len(raw), "pilot_fit_rows": int((folds != 0).sum()),
        "feature_shape": list(raw.shape[1:]), "max_reads": MAX_READS,
        "n_queries_per_task": 24, "query_manifest": queries,
        "four_task_equal_weight_bac_auc_0_4": macro,
        "method_results": method_rows, "shared_state_checks": shared_results,
        "full14_endpoints": endpoints, "source_hashes": hashes,
        "fixed_settings": {"bandwidth": BANDWIDTH, "kappa": KAPPA, "knn_k": KNN_K,
                           "plugin_q_per_class": q_samples, "plugin_seed": PLUGIN_SEED,
                           "mask_seed": MASK_SEED, "uniform_class_prior": True,
                           "group_cost": 1, "primary_auc_integration": "trapezoid over integer budgets0..4, divided by4"},
        "total_seconds": time.perf_counter() - begin,
        "validation_test_numeric_arrays_opened": False,
        "interpretation": "Same 24 train-fold queries as HYD-001, fit/reference exclude their fold. No superiority or generalization inference from this balanced integration subset."}
    save_json(output / "pilot_summary.json", summary)
    cost = {"basis": "Observed all-14-channel rollout wall time on 24 queries/task, 1030-row reference",
            "full_training_reference_rows": 1360, "measured_reference_rows": 1030,
            "projected_counts": {"validation": 422, "test": 423},
            "seconds_per_query_all_14_reads": {}, "projected_seconds": {},
            "assumptions": ["Empirical scorer cost approximately proportional to reference row count.",
                            "Same numerical Q and CPU thread limit; warm-cache pilot and future cache coverage may differ.",
                            "New observed-mask diversity and posterior concentration can change actual costs.",
                            "No validation or test prediction was used to produce this projection."]}
    for row in method_rows:
        multiplier = 1360 / 1030 if row["method"] in ("ccg", "oof_global", "knn_empirical_gain") else 1.
        cost["seconds_per_query_all_14_reads"][f"{row['task']}/{row['method']}"] = (
            row["total_seconds"] / row["n_queries"] * multiplier)
    for split, count in cost["projected_counts"].items():
        cost["projected_seconds"][split] = float(count * sum(cost["seconds_per_query_all_14_reads"].values()))
    save_json(output / "cost_projection.json", cost)
    save_json(output / "artifact_hashes.json", {
        p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()})
    emit("complete", output=str(output), seconds=summary["total_seconds"], macro_bac_auc=macro)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--adaptation-root", type=Path, required=True)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--train-only", action="store_true", required=True)
    args = ap.parse_args()
    roots = [args.root.resolve(), args.source_root.resolve(), args.adaptation_root.resolve()]
    if platform.system() != "Linux" or any(not p.is_relative_to(Path(__file__).resolve().parents[3]) for p in roots):
        raise SystemExit("Numerical execution is restricted to the authorized Linux server under the project directory.")
    if len(set(roots)) != 3:
        raise SystemExit("New outputs and frozen source directories must be distinct.")
    with threadpool_limits(limits=2):
        (prepare if args.prepare_only else run)(*roots)


if __name__ == "__main__":
    main()
