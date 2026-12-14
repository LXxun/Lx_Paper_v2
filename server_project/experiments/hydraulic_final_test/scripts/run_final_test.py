"""HYD-005 one-shot final-test comparison using frozen HYD-003 banks.

Only the 423-cycle original test split is evaluated after explicit authorization.
HYD-004 settings and training-only numerical precision are reused unchanged.
No model fitting, parameter search or stopping-rule adaptation occurs. All
numerical work is restricted to the authorized server.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

TASKS = ("cooler", "valve", "pump", "accumulator")
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig",
           "posterior_mean_separation")
BANDWIDTH, KAPPA, KNN_K = .5, 8., 40
PLUGIN_SEED = 2026112101
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 2026111904, 2000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def save_npz(path, **arrays):
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **arrays)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def emit(event, **data):
    print(json.dumps({"event": event, **data}, allow_nan=False), flush=True)


def import_core(backend):
    path = backend / "scripts/lda_acquisition.py"
    spec = importlib.util.spec_from_file_location("hyd003_frozen_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(y, logp):
    c = logp.shape[1]
    support = np.bincount(y, minlength=c)
    assert np.all(support > 0)
    confusion = np.zeros((c, c), dtype=np.int64)
    np.add.at(confusion, (y, np.argmax(logp, axis=1)), 1)
    return {"bac": float(np.mean(np.diag(confusion) / support)),
            "nll_nats": float(-logp[np.arange(len(y)), y].mean()),
            "n_cycles": len(y), "class_counts": support.tolist(),
            "confusion_matrix": confusion.tolist()}


def low_budget_auc(curve):
    """Last axis is budget; normalized trapezoid at integer budgets 0..4."""
    return np.sum(curve[..., :4] + curve[..., 1:5], axis=-1) / 8.


def isolated(core, raw, mask, bank):
    obs = np.where(mask[:, :, None], raw, np.nan)
    assert np.isnan(obs[~mask]).all()
    q = core.posterior(obs, mask, bank)
    assert np.isfinite(q).all()
    np.testing.assert_allclose(logsumexp(q, axis=1), 0., atol=1e-10, rtol=0)
    return q, obs


def rollout(core, raw, y, cycle_ids, group_ids, bank, task, method, samples):
    start = time.perf_counter()
    n, g, _ = raw.shape
    assert g == 14
    mask = np.zeros((n, g), bool)
    q, observed = isolated(core, raw, mask, bank)
    logp = np.empty((n, g + 1, q.shape[1]), dtype=np.float64)
    logp[:, 0] = q
    choices = np.empty((n, g), dtype=np.int64)
    scores = np.empty((n, g, g), dtype=np.float64)
    chosen_scores, actual = np.empty((n, g)), np.empty((n, g))
    scorer_seconds = 0.
    max_update_error = 0.
    for t in range(g):
        before = time.perf_counter()
        # Neither y nor an unread query value is passed into the policy.
        values = core.scores(q, observed, mask, bank, method=method,
                             bandwidth=BANDWIDTH, kappa=KAPPA, knn_k=KNN_K,
                             plugin_n=samples, plugin_seed=PLUGIN_SEED)
        scorer_seconds += time.perf_counter() - before
        assert values.shape == mask.shape and np.isfinite(values[~mask]).all()
        assert np.isneginf(values[mask]).all()
        chosen = values.argmax(axis=1)
        assert not mask[np.arange(n), chosen].any()
        scores[:, t], choices[:, t] = values, chosen
        chosen_scores[:, t] = values[np.arange(n), chosen]
        read_raw = raw[np.arange(n), chosen].copy()
        updated = core.update_logq(q, observed, mask, chosen, read_raw, bank)
        # Actual label-dependent gain is evaluated only after the action.
        actual[:, t] = updated[np.arange(n), y] - q[np.arange(n), y]
        observed[np.arange(n), chosen] = read_raw
        mask[np.arange(n), chosen] = True
        direct = core.posterior(observed, mask, bank)
        max_update_error = max(max_update_error, float(np.max(np.abs(updated - direct))))
        np.testing.assert_allclose(updated, direct, atol=2e-7, rtol=2e-9)
        assert np.isnan(observed[~mask]).all()
        np.testing.assert_allclose(logsumexp(updated, axis=1), 0., atol=1e-10, rtol=0)
        q, logp[:, t + 1] = updated, updated
        emit("budget_complete", task=task, method=method, budget=t + 1,
             seconds=time.perf_counter() - start)
    assert mask.all()
    telescope = actual.sum(axis=1) - (logp[np.arange(n), -1, y] - logp[np.arange(n), 0, y])
    np.testing.assert_allclose(telescope, 0., atol=2e-10, rtol=0)
    rows = [{"budget": t, **metrics(y, logp[:, t])} for t in range(g + 1)]
    auc = float(low_budget_auc(np.asarray([r["bac"] for r in rows])))
    arrays = {"cycle_ids": cycle_ids, "group_ids": group_ids, "y": y, "logp": logp,
              "selected_channels": choices, "candidate_scores": scores,
              "selected_scores": chosen_scores, "selected_realized_log_score_gain": actual}
    metadata = {"task": task, "method": method, "n_queries": n, "max_reads": g,
                "bac_auc_0_4": auc, "bac_auc_0_4_percent": 100 * auc,
                "budget_metrics": rows, "total_seconds": time.perf_counter() - start,
                "scorer_seconds": scorer_seconds,
                "mean_realized_gain_per_read_0_4": float(actual[:, :4].mean()),
                "mean_realized_gain_per_read_0_14": float(actual.mean()),
                "max_sequential_vs_recomputed_error": max_update_error,
                "max_gain_telescope_error": float(np.max(np.abs(telescope)))}
    return arrays, metadata


def make_bootstrap_group_counts(group_ids, y, n_draws=BOOTSTRAP_DRAWS,
                                seed=BOOTSTRAP_SEED):
    """Common proxy-group resampling for every task, method and endpoint.

    Redraw only if any task loses any class, before looking at predictions.
    Return counts over sorted unique groups and preserve every accepted draw.
    """
    groups, inverse = np.unique(group_ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    accepted = np.empty((n_draws, len(groups)), dtype=np.int64)
    class_group_counts = []
    for ti in range(y.shape[1]):
        for cls in np.unique(y[:, ti]):
            class_group_counts.append(np.bincount(inverse[y[:, ti] == cls], minlength=len(groups)))
    class_group_counts = np.asarray(class_group_counts)
    redraws = 0
    for bi in range(n_draws):
        while True:
            draw = rng.integers(0, len(groups), size=len(groups))
            counts = np.bincount(draw, minlength=len(groups))
            if np.all(class_group_counts @ counts > 0):
                accepted[bi] = counts
                break
            redraws += 1
    return groups, inverse, accepted, redraws


def paired_bootstrap(logp_by_method_task, y, group_ids, output):
    """Recompute curves/contrasts under one saved set of 2000 group draws."""
    begin = time.perf_counter()
    groups, inverse, group_counts, redraws = make_bootstrap_group_counts(group_ids, y)
    weights = group_counts[:, inverse].astype(np.float64)
    total_weight = weights.sum(axis=1)
    b = len(weights)
    bac = np.zeros((b, len(METHODS), len(TASKS), 15), dtype=np.float64)
    nll = np.empty_like(bac)
    realized4 = np.empty((b, len(METHODS), len(TASKS)))
    point_bac = np.zeros((len(METHODS), len(TASKS), 15))
    point_nll = np.empty_like(point_bac)
    point_gain = np.empty((len(METHODS), len(TASKS)))
    for mi, method in enumerate(METHODS):
        for ti, task in enumerate(TASKS):
            logp = logp_by_method_task[(method, task)]
            target = y[:, ti]
            correct = (logp.argmax(axis=2) == target[:, None]).astype(float)
            true_nll = -logp[np.arange(len(target)), :, target]
            for cls in np.unique(target):
                mask = target == cls
                denom = weights[:, mask].sum(axis=1)
                bac[:, mi, ti] += (weights[:, mask] @ correct[mask]) / denom[:, None] / logp.shape[2]
                point_bac[mi, ti] += correct[mask].mean(axis=0) / logp.shape[2]
            nll[:, mi, ti] = weights @ true_nll / total_weight[:, None]
            point_nll[mi, ti] = true_nll.mean(axis=0)
            gain4 = (true_nll[:, 0] - true_nll[:, 4]) / 4.
            realized4[:, mi, ti] = weights @ gain4 / total_weight
            point_gain[mi, ti] = gain4.mean()
    auc, point_auc = low_budget_auc(bac), low_budget_auc(point_bac)
    save_npz(output / "bootstrap_draws_and_statistics.npz", group_values=groups,
             row_group_index=inverse, group_draw_counts=group_counts,
             bac_curves=bac, nll_curves=nll, bac_auc_0_4=auc,
             mean_realized_gain_per_read_0_4=realized4,
             methods=np.asarray(METHODS), tasks=np.asarray(TASKS),
             seed=np.asarray(BOOTSTRAP_SEED), missing_class_redraws=np.asarray(redraws))
    def interval(samples):
        return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]
    contrasts = []
    for base_index, baseline in enumerate(METHODS[1:], start=1):
        for ti, task in enumerate((*TASKS, "four_task_equal_mean")):
            if ti < len(TASKS):
                samples_auc = auc[:, 0, ti] - auc[:, base_index, ti]
                delta_auc = point_auc[0, ti] - point_auc[base_index, ti]
                bac_delta = bac[:, 0, ti] - bac[:, base_index, ti]
                nll_delta = nll[:, 0, ti] - nll[:, base_index, ti]
                point_bac_delta = point_bac[0, ti] - point_bac[base_index, ti]
                point_nll_delta = point_nll[0, ti] - point_nll[base_index, ti]
                gain_delta = realized4[:, 0, ti] - realized4[:, base_index, ti]
                point_gain_delta = point_gain[0, ti] - point_gain[base_index, ti]
            else:
                samples_auc = (auc[:, 0] - auc[:, base_index]).mean(axis=1)
                delta_auc = float((point_auc[0] - point_auc[base_index]).mean())
                bac_delta = (bac[:, 0] - bac[:, base_index]).mean(axis=1)
                nll_delta = (nll[:, 0] - nll[:, base_index]).mean(axis=1)
                point_bac_delta = (point_bac[0] - point_bac[base_index]).mean(axis=0)
                point_nll_delta = (point_nll[0] - point_nll[base_index]).mean(axis=0)
                gain_delta = (realized4[:, 0] - realized4[:, base_index]).mean(axis=1)
                point_gain_delta = float((point_gain[0] - point_gain[base_index]).mean())
            contrasts.append({"comparison": f"ccg_minus_{baseline}", "task": task,
                              "primary": baseline == "oof_global" and ti == len(TASKS),
                              "bac_auc_0_4_difference": float(delta_auc),
                              "bac_auc_0_4_95ci": interval(samples_auc),
                              "bac_auc_0_4_difference_percentage_points": 100 * float(delta_auc),
                              "bac_auc_0_4_95ci_percentage_points": [100 * v for v in interval(samples_auc)],
                              "mean_realized_gain_per_read_0_4_difference_nats": float(point_gain_delta),
                              "mean_realized_gain_per_read_0_4_95ci_nats": interval(gain_delta),
                              "budget_differences": [{"budget": t,
                                  "bac_difference": float(point_bac_delta[t]),
                                  "bac_95ci": interval(bac_delta[:, t]),
                                  "nll_difference_nats": float(point_nll_delta[t]),
                                  "nll_95ci_nats": interval(nll_delta[:, t])} for t in range(15)]})
    result = {"method": "paired proxy-group percentile bootstrap; same accepted draws for all tasks/methods",
              "n_draws": b, "seed": BOOTSTRAP_SEED, "n_groups": len(groups),
              "missing_class_redraws": redraws,
              "sampling_unit": "frozen contiguous four-component-setpoint segment; proxy group, not independent experimental run",
              "uncertainty_scope": "fixed training-fitted models and observed final-test groups; not model-refit uncertainty",
              "interval_level": .95, "contrasts": contrasts,
              "method_points": {method: {
                  "per_task_bac_auc_0_4": {task: float(point_auc[mi, ti]) for ti, task in enumerate(TASKS)},
                  "four_task_equal_weight_bac_auc_0_4": float(point_auc[mi].mean()),
                  "four_task_equal_weight_bac_auc_0_4_95ci": interval(auc[:, mi].mean(axis=1))}
                  for mi, method in enumerate(METHODS)},
              "seconds": time.perf_counter() - begin}
    save(output / "paired_bootstrap.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source-root", "adaptation-root", "backend-root", "development-root"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--final-test", action="store_true", required=True)
    a = p.parse_args()
    root, source, adaptation, backend, development = [v.resolve() for v in
        (a.root, a.source_root, a.adaptation_root, a.backend_root, a.development_root)]
    assert platform.system() == "Linux"
    assert all(v.is_relative_to(Path(__file__).resolve().parents[3]) for v in
               (root, source, adaptation, backend, development))
    assert len({root, source, adaptation, backend, development}) == 5
    output = root / "results/final_test_v1"
    assert not output.exists(), "Never overwrite existing final-test evaluation."
    precision_path = development / "results/full_bank_precision.json"
    precision = read(precision_path)
    assert precision["status"] == "PASS"
    assert precision["model_fits"] == 0
    assert precision["validation_test_feature_arrays_loaded"] is False
    assert precision["model_selection_from_development_outcomes"] is False
    samples = int(precision["selected_n"])
    assert samples == 8192, "Reuse the previously frozen training-audited quadrature."
    protocol_path = root / "configs/protocol.json"
    assert protocol_path.is_file(), "Freeze protocol before evaluation."
    protocol = read(protocol_path)
    assert protocol["experiment_id"] == "HYD-005"
    assert protocol["methods"] == list(METHODS)
    assert protocol["ccg_bandwidth"] == BANDWIDTH and protocol["ccg_kappa"] == KAPPA
    assert protocol["knn_k"] == KNN_K and protocol["budgets"] == list(range(15))
    assert protocol["plugin_integration"]["seed"] == PLUGIN_SEED
    assert protocol["training_or_parameter_search"] is False
    assert protocol["test_set_numeric_read"] is True
    development_protocol_path = development / "configs/protocol.json"
    development_protocol = read(development_protocol_path)
    # Only frozen metadata are read from HYD-004; no development predictions.
    for key in ("methods", "ccg_bandwidth", "ccg_kappa", "knn_k", "budgets",
                "primary_endpoint", "primary_contrast", "statistical_intervals"):
        assert protocol[key] == development_protocol[key], key
    assert protocol["plugin_integration"]["seed"] == development_protocol["plugin_integration"]["seed"]
    temporal_path = root / "data/test_temporal.npz"
    original_path = source / "data/processed/test.npz"
    lock_path = source / "configs/data_split_lock.json"
    lock = read(lock_path)
    # Its historical test_evaluation_authorized=False is preserved. This round's
    # protocol and mandatory --final-test flag record the later user authorization.
    assert sha(original_path) == lock["inputs_sha256"]["data/processed/test.npz"]
    data, original = load_npz(temporal_path), load_npz(original_path)
    assert data["X"].shape == (423, 14, 16) and original["X"].shape == (423, 14, 4)
    assert data["y"].shape == (423, 4) and np.isfinite(data["X"]).all()
    for key in ("cycle_ids", "group_ids", "y", "profile"):
        assert np.array_equal(data[key], original[key]), key
    np.testing.assert_allclose(data["X"][:, :, :4], original["X"], rtol=1e-12, atol=1e-12)
    assert len(np.unique(data["cycle_ids"])) == 423 and len(np.unique(data["group_ids"])) == 63
    train_path = adaptation / "data/train_temporal.npz"
    train = load_npz(train_path)
    assert train["X"].shape == (1360, 14, 16)
    assert not set(data["cycle_ids"]) & set(train["cycle_ids"])
    assert not set(data["group_ids"]) & set(train["group_ids"])
    manifest_path = backend / "models/bank_manifest.json"
    manifest = read(manifest_path)
    for prior_path in (train_path, manifest_path, lock_path, development_protocol_path,
                       backend / "scripts/lda_acquisition.py"):
        assert sha(prior_path) == precision["source_hashes"][str(prior_path)]
    core = import_core(backend)
    hashes = {str(v): sha(v) for v in
              (original_path, temporal_path, manifest_path, protocol_path, precision_path,
               train_path, lock_path, development_protocol_path,
               backend / "scripts/lda_acquisition.py", Path(__file__))}
    output.mkdir(parents=True)
    start = time.perf_counter()
    save(output / "started.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv], "source_hashes": hashes,
        "scope": "Original423 final-test cycles; frozen HYD-004 settings; explicit user authorization",
        "models_fitted_this_round": 0, "final_test_arrays_opened": True,
        "development_prediction_arrays_opened": False,
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "hostname": "anonymous",
        "compute": "CPU NumPy/SciPy with two threads on authorized4090 server",
        "thread_environment": {k: os.environ.get(k) for k in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "frozen_settings": {"bandwidth": BANDWIDTH, "kappa": KAPPA, "knn_k": KNN_K,
                            "plugin_n": samples, "plugin_seed": PLUGIN_SEED,
                            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS}})
    metadata, predictions, full_endpoints = [], {}, {}
    with threadpool_limits(limits=2):
        for ti, task in enumerate(TASKS):
            name = f"full_train_{task}"
            path = backend / "models" / f"{name}.npz"
            assert sha(path) == manifest[name]["sha256"]
            bank = core.load_bank(path)
            assert len(bank["raw"]) == 1360
            assert sha(path) == precision["banks"][task]["sha256"]
            for bank_key, train_key in (("source_cycle_ids", "cycle_ids"),
                                        ("source_group_ids", "group_ids"),
                                        ("source_fold_ids", "fold_ids")):
                assert np.array_equal(bank[bank_key], train[train_key]), bank_key
            assert np.array_equal(bank["raw"], train["X"])
            assert np.array_equal(bank["y"], train["y"][:, ti])
            assert np.array_equal(bank["fold_ids"], train["fold_ids"])
            assert not set(data["cycle_ids"]) & set(bank["source_cycle_ids"])
            assert not set(data["group_ids"]) & set(bank["source_group_ids"])
            assert set(bank["source_fold_ids"].tolist()) == {0, 1, 2, 3, 4}
            target = data["y"][:, ti]
            full, _ = isolated(core, data["X"], np.ones((423, 14), bool), bank)
            full_endpoints[task] = metrics(target, full)
            save_npz(output / f"full_endpoint_{task}.npz", cycle_ids=data["cycle_ids"],
                     group_ids=data["group_ids"], y=target, logp=full)
            for method in METHODS:
                arrays, record = rollout(core, data["X"], target, data["cycle_ids"],
                                         data["group_ids"], bank, task, method, samples)
                np.testing.assert_allclose(arrays["logp"][:, -1], full, atol=2e-7, rtol=2e-9)
                save_npz(output / f"rollout_{task}_{method}.npz", **arrays)
                record["model_sha256"] = sha(path)
                save(output / f"rollout_{task}_{method}.json", record)
                metadata.append(record)
                predictions[(method, task)] = arrays["logp"]
                emit("method_complete", task=task, method=method,
                     bac_auc_0_4=record["bac_auc_0_4"], seconds=record["total_seconds"])
            assert sha(path) == manifest[name]["sha256"]
            del bank
        bootstrap = paired_bootstrap(predictions, data["y"], data["group_ids"], output)
    summary = {"status": "PASS", "completed_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "One-shot original423-cycle final-test comparison; HYD-004 settings and fitted models unchanged",
               "n_cycles": 423, "n_proxy_groups": 63, "n_tasks": 4, "n_methods": 5,
               "representation": "R1, 14 physical groups x16 statistics; unit cost per physical channel",
               "method_results": metadata, "full14_endpoints": full_endpoints,
               "method_points": bootstrap["method_points"],
               "primary_comparison": next(r for r in bootstrap["contrasts"] if r["primary"]),
               "source_hashes": hashes, "plugin_n_per_class": samples,
               "total_seconds": time.perf_counter() - start,
               "models_fitted_this_round": 0, "final_test_arrays_opened": True,
               "development_prediction_arrays_opened": False,
               "interpretation": "Final external test under the protocol frozen before test feature access. Proxy-group intervals share the same resamples across four tasks and five methods; fixed-model uncertainty on held-out segments of one rig."}
    save(output / "summary.json", summary)
    flat_rows = []
    for record in metadata:
        for row in record["budget_metrics"]:
            flat_rows.append({"task": record["task"], "method": record["method"],
                              "budget": row["budget"], "bac": row["bac"],
                              "nll_nats": row["nll_nats"], "n_cycles": row["n_cycles"]})
    with (output / "budget_metrics.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    save(output / "artifact_hashes.json", {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()})
    emit("complete", seconds=summary["total_seconds"], primary=summary["primary_comparison"],
         output=str(output))


if __name__ == "__main__":
    main()
