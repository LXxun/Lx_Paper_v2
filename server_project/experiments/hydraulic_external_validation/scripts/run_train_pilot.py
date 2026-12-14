#!/usr/bin/env python3
"""Train-only hydraulic integration pilot; never opens validation/test arrays.

Run on the designated Linux server, inside the project directory. Four diagnostic/OOF
reference banks are fitted from the frozen training split. An additional bank
per task excludes train fold 0; balanced queries from that fold check the five
acquisition methods without evaluating validation or test data. This is a
pipeline pilot, not external-validation evidence.

All numerical integration refinement is based on label-independent training
states and absolute quadrature differences, never task performance. Existing
artifacts are never overwritten. Only this runner's output directory is created.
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
import subprocess
import sys
import time

import numpy as np
import scipy

import grouped_acquisition as core


TASKS = ("cooler", "valve", "pump", "accumulator")
SEED = 2026111903
PLUGIN_SEED = 2026111904
PLUGIN_CHECK_SEED = 2026111905
BANDWIDTH, KAPPA, KNN_K = 0.5, 8.0, 40
PILOT_LIMIT, PILOT_MAX_READS = 24, 4
INTEGRATION_Q = (4096, 8192, 16384, 32768, 65536)
INTEGRATION_TOL = 0.01
METHOD_NAMES = {
    "ccg": "CCG", "oof_global": "Global OOF",
    "knn_empirical_gain": "kNN empirical gain", "plugin_eig": "Plug-in EIG",
    "posterior_mean_separation": "Posterior separation",
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def dump_npz(path, **arrays):
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **arrays)


def dump_csv(path, rows):
    if not rows:
        return
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment():
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        gpu_info = {"returncode": gpu.returncode, "stdout": gpu.stdout.strip(),
                    "stderr": gpu.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        gpu_info = {"error": str(exc)}
    return {"hostname": "anonymous", "platform": platform.platform(),
            "python": sys.version, "python_executable": sys.executable,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "cpu_count": os.cpu_count(), "gpu_inventory": gpu_info,
            "actual_compute": "CPU NumPy/SciPy on the 4090 server; no GPU training",
            "thread_environment": {k: os.environ.get(k) for k in
                                   ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


def observed_inputs(raw, mask, bank):
    """Isolate unread raw values BEFORE standardization or likelihood calls."""
    raw = np.asarray(raw, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    isolated = np.where(mask[:, :, None], raw, np.nan)
    obs = core.transform(isolated, bank)
    assert np.isnan(obs[~mask]).all()
    return core.posterior(obs, mask, bank), obs


def score(logq, obs, mask, bank, method, plugin=None):
    values = core.scores(logq, obs, mask, bank, method=method,
                         bandwidth=BANDWIDTH, kappa=KAPPA, knn_k=KNN_K,
                         plugin=plugin, batch_size=1 if method == "plugin_eig" else 8)
    if not np.isfinite(values[~mask]).all() or not np.isneginf(values[mask]).all():
        raise AssertionError(f"Invalid legal-candidate mask or nonfinite score: {method}")
    return values


def audit_states(raw, bank):
    """First six fitting rows; predetermined prefixes independent of labels/values."""
    ids = np.arange(min(6, len(raw)))
    selected_raw = np.concatenate([raw[ids]] * 3, axis=0)
    mask = np.zeros((len(selected_raw), raw.shape[1]), dtype=bool)
    order = np.random.default_rng(SEED + 7).permutation(raw.shape[1])
    for part, depth in enumerate((0, 1, 4)):
        mask[part * len(ids):(part + 1) * len(ids), order[:depth]] = True
    logq, obs = observed_inputs(selected_raw, mask, bank)
    return logq, obs, mask, {
        "fit_row_indices": ids.tolist(), "depths": [0, 1, 4],
        "channel_prefix_order": order.tolist(), "n_states": len(mask),
        "depends_on_labels_or_unread_values": False,
    }


def integration_audit(raw, bank, name, output):
    begin = time.perf_counter()
    lq, obs, mask, definition = audit_states(raw, bank)
    trials = []
    previous = None
    chosen = None
    previous_q = None
    last_values = None
    for q in INTEGRATION_Q:
        mark = time.perf_counter()
        plugin = core.make_plugin_bank(bank, n_samples=q, seed=PLUGIN_SEED)
        values = score(lq, obs, mask, bank, "plugin_eig", plugin)
        difference = (float(np.max(np.abs(values[~mask] - previous[~mask])))
                      if previous is not None else None)
        record = {"n_samples_per_class": q, "previous_n_samples": previous_q,
                  "max_abs_prefix_difference_nats": difference,
                  "minimum_score_nats": float(values[~mask].min()),
                  "prefix_seconds": time.perf_counter() - mark,
                  "max_abs_independent_seed_difference_nats": None,
                  "independent_seed_seconds": None, "passed": False}
        if difference is not None and difference <= INTEGRATION_TOL:
            mark = time.perf_counter()
            independent = core.make_plugin_bank(bank, n_samples=q, seed=PLUGIN_CHECK_SEED)
            alternate = score(lq, obs, mask, bank, "plugin_eig", independent)
            seed_diff = float(np.max(np.abs(values[~mask] - alternate[~mask])))
            record["max_abs_independent_seed_difference_nats"] = seed_diff
            record["independent_seed_seconds"] = time.perf_counter() - mark
            record["passed"] = bool(seed_diff <= INTEGRATION_TOL and
                                      min(values[~mask].min(), alternate[~mask].min()) >= -INTEGRATION_TOL)
            del independent
            if record["passed"]:
                chosen = q
        trials.append(record)
        last_values = values
        del plugin
        if chosen is not None:
            break
        previous, previous_q = values, q
    result = {"bank": name, "state_definition": definition,
              "tolerance_nats": INTEGRATION_TOL,
              "seed": PLUGIN_SEED, "independent_seed": PLUGIN_CHECK_SEED,
              "trials": trials, "passing_n_samples_per_class": chosen,
              "pilot_n_samples_if_pending": None if chosen else INTEGRATION_Q[-1],
              "status": "passed" if chosen else "precision_pending",
              "seconds": time.perf_counter() - begin}
    dump_npz(output / f"integration_{name}.npz", logq=lq, observed_x=obs,
             observed_mask=mask, last_scores=last_values)
    dump_json(output / f"integration_{name}.json", result)
    print(json.dumps({"event": "integration_audit", "bank": name,
                      "status": result["status"], "q": chosen,
                      "seconds": result["seconds"]}), flush=True)
    return result


def choose_queries(y, fold_ids, task_index):
    rng = np.random.default_rng(SEED + task_index)
    c = int(y.max()) + 1
    available = [np.flatnonzero((fold_ids == 0) & (y == k)) for k in range(c)]
    per_class = min(PILOT_LIMIT // c, *(len(ids) for ids in available))
    if per_class < 1:
        raise ValueError("Pilot fold 0 must contain every class")
    chosen = np.concatenate([rng.choice(ids, per_class, replace=False) for ids in available])
    return np.sort(chosen)


def calculate_metrics(logp, y):
    pred = np.argmax(logp, axis=1)
    classes = np.unique(y)
    bac = float(np.mean([np.mean(pred[y == c] == c) for c in classes]))
    nll = float(-logp[np.arange(len(y)), y].mean())
    return bac, nll


def rollout(raw, y, cycle_ids, group_ids, bank, method, plugin):
    begin = time.perf_counter()
    n, g, _ = raw.shape
    c = len(bank["means"])
    mask = np.zeros((n, g), dtype=bool)
    lq, obs = observed_inputs(raw, mask, bank)
    logp_path = np.empty((n, PILOT_MAX_READS + 1, c))
    logp_path[:, 0] = lq
    chosen_path = np.empty((n, PILOT_MAX_READS), dtype=np.int64)
    score_path = np.empty((n, PILOT_MAX_READS))
    gains = np.empty_like(score_path)
    candidate_score_path = np.empty((n, PILOT_MAX_READS, g))
    scorer_seconds = 0.0
    target_error = 0.0
    for t in range(PILOT_MAX_READS):
        mark = time.perf_counter()
        values = score(lq, obs, mask, bank, method, plugin)
        scorer_seconds += time.perf_counter() - mark
        chosen = np.argmax(values, axis=1)
        assert not mask[np.arange(n), chosen].any()
        chosen_path[:, t] = chosen
        score_path[:, t] = values[np.arange(n), chosen]
        candidate_score_path[:, t] = values
        # A raw value becomes accessible only after the action is selected.
        read_x = ((raw[np.arange(n), chosen] - bank["scaler_mean"][chosen]) /
                  bank["scaler_scale"][chosen])
        updated = core.update_logq(lq, read_x, chosen, bank)
        gains[:, t] = updated[np.arange(n), y] - lq[np.arange(n), y]
        mu = bank["means"][:, chosen].transpose(1, 0, 2)
        var = bank["variances"][:, chosen].transpose(1, 0, 2)
        ell = -0.5 * (np.log(2 * np.pi * var) + (read_x[:, None] - mu) ** 2 / var).sum(axis=2)
        direct = ell[np.arange(n), y] - scipy.special.logsumexp(lq + ell, axis=1)
        target_error = max(target_error, float(np.max(np.abs(gains[:, t] - direct))))
        if not np.allclose(gains[:, t], direct, rtol=1e-11, atol=1e-8):
            raise AssertionError("True-class log-score target mismatch")
        mask[np.arange(n), chosen] = True
        obs[np.arange(n), chosen] = read_x
        recomputed = core.posterior(obs, mask, bank)
        if not np.allclose(updated, recomputed, rtol=1e-10, atol=1e-7):
            raise AssertionError("Sequential and recomputed grouped posteriors differ")
        lq = updated
        logp_path[:, t + 1] = lq
    assert np.all(mask.sum(axis=1) == PILOT_MAX_READS)
    assert all(len(np.unique(row)) == PILOT_MAX_READS for row in chosen_path)
    rows = []
    for t in range(PILOT_MAX_READS + 1):
        bac, nll = calculate_metrics(logp_path[:, t], y)
        rows.append({"budget": t, "bac": bac, "bac_percent": 100 * bac,
                     "nll_nats": nll, "n_cycles": n})
    bacs = np.array([row["bac"] for row in rows])
    auc = float((bacs[:-1] + bacs[1:]).sum() / (2 * PILOT_MAX_READS))
    arrays = {"cycle_ids": cycle_ids, "group_ids": group_ids, "y": y,
              "logp": logp_path, "selected_channels": chosen_path,
              "selected_scores": score_path, "selected_realized_log_score_gain": gains,
              "candidate_scores": candidate_score_path}
    meta = {"method": method, "n_queries": n, "max_reads": PILOT_MAX_READS,
            "bac_auc_0_4": auc, "bac_auc_0_4_percent": 100 * auc,
            "total_seconds": time.perf_counter() - begin,
            "scorer_seconds": scorer_seconds,
            "max_gain_identity_abs_error": target_error,
            "same_candidate_pool": True,
            "score_semantics": "posterior separation is a heuristic, not a gain in nats"
                               if method == "posterior_mean_separation" else "estimated gain in nats"}
    return arrays, rows, meta


def shared_state_check(raw, y, bank, plugin):
    """Same fixed-prefix states for all methods; labels enter only after scoring."""
    begin = time.perf_counter()
    n, g, _ = raw.shape
    order = np.random.default_rng(SEED + 9).permutation(g)
    all_scores, all_logq, masks, realized = [], [], [], []
    hidden_invariance_checks = 0
    for t in range(PILOT_MAX_READS):
        mask = np.zeros((n, g), dtype=bool)
        mask[:, order[:t]] = True
        logq, obs = observed_inputs(raw, mask, bank)
        # Changing every unread raw value must leave exactly the same scorer input.
        altered = raw.copy()
        altered[~mask] = 1e12
        altq, altobs = observed_inputs(altered, mask, bank)
        if not np.array_equal(obs, altobs, equal_nan=True) or not np.array_equal(logq, altq):
            raise AssertionError("Unread input isolation failed")
        values = np.stack([score(logq, obs, mask, bank, method, plugin)
                           for method in core.METHODS])
        # Numerically check the complete wrapper on one state for every method.
        for mi, method in enumerate(core.METHODS):
            repeated = score(altq[:1], altobs[:1], mask[:1], bank, method, plugin)
            # BLAS may round a matrix row differently when checked as batch size 1.
            if not np.allclose(values[mi, :1], repeated, rtol=1e-12, atol=1e-12):
                raise AssertionError(f"Unread-value score invariance failed: {method}")
            hidden_invariance_checks += 1
        true_gains = np.full((n, g), np.nan)
        for j in order[t:]:
            # This is post-hoc outcome recording, never provided to any scorer.
            read = (raw[:, j] - bank["scaler_mean"][j]) / bank["scaler_scale"][j]
            updated = core.update_logq(logq, read, np.full(n, j, dtype=np.int64), bank)
            true_gains[:, j] = updated[np.arange(n), y] - logq[np.arange(n), y]
        all_scores.append(values); all_logq.append(logq)
        masks.append(mask); realized.append(true_gains)
    return {"scores": np.stack(all_scores), "logq": np.stack(all_logq),
            "observed_masks": np.stack(masks), "channel_prefix_order": order,
            "realized_candidate_log_score_gain": np.stack(realized),
            "methods": np.asarray(core.METHODS)}, {
                "seconds": time.perf_counter() - begin,
                "unread_value_invariance_method_state_checks": hidden_invariance_checks,
                "all_legal_candidates_finite": True,
                "observed_candidates_minus_infinity": True,
                "states_depend_on_labels_or_unread_values": False,
                "interpretation": "training-only pipeline checks; no oracle regret or generalization claim"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--train-only", action="store_true", required=True)
    ap.add_argument("--projection-validation-count", type=int)
    ap.add_argument("--projection-test-count", type=int)
    args = ap.parse_args()
    root = args.project_root.resolve()
    server_root = Path(__file__).resolve().parents[3]
    if platform.system() != "Linux" or not root.is_relative_to(server_root):
        raise SystemExit("Numerical execution is restricted to the Linux server under the project directory")
    train_path = root / "data/processed/train.npz"
    protocol_path = root / "configs/protocol.json"
    split_lock_path = root / "configs/data_split_lock.json"
    core_checks_path = root / "results/core_checks.json"
    # Mandatory preflight locks, checked before creating any model/pilot output.
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    split_lock = json.loads(split_lock_path.read_text(encoding="utf-8-sig"))
    core_checks = json.loads(core_checks_path.read_text(encoding="utf-8-sig"))
    train_sha256 = digest(train_path)
    expected_train_sha256 = split_lock["inputs_sha256"]["data/processed/train.npz"]
    if train_sha256 != expected_train_sha256:
        raise SystemExit("Training array SHA256 differs from configs/data_split_lock.json")
    expected_settings = {"ccg_bandwidth": BANDWIDTH, "ccg_kappa": KAPPA,
                         "knn_k": KNN_K, "pilot_seed": SEED,
                         "pilot_n_per_task": PILOT_LIMIT, "pilot_max_budget": PILOT_MAX_READS}
    for key, expected in expected_settings.items():
        if protocol.get(key) != expected:
            raise SystemExit(f"Protocol mismatch for {key}: expected {expected!r}")
    for key in ("validation_evaluation_authorized_this_round",
                "test_evaluation_authorized_this_round"):
        if protocol.get(key) is not False:
            raise SystemExit(f"Training-only pilot requires {key}=false")
    if core_checks.get("status") != "passed":
        raise SystemExit("results/core_checks.json must have status passed")
    results = root / "results/train_pilot_v1"
    models = root / "models"
    model_paths = [models / f"{prefix}_{task}.npz" for task in TASKS
                   for prefix in ("full_train", "pilot_excluding_fold0")]
    if results.exists() or any(path.exists() for path in model_paths):
        raise SystemExit("Pilot outputs or target models already exist; refusing to overwrite")
    results.mkdir(parents=True)
    models.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    script_dir = Path(__file__).resolve().parent
    provenance = {"start_utc": stamp(), "command": [sys.executable, *sys.argv],
                  "input_train_path": str(train_path), "train_sha256": train_sha256,
                  "scripts_sha256": {p.name: digest(p) for p in sorted(script_dir.glob("*.py"))},
                  "protocol_sha256": digest(protocol_path),
                  "split_lock_sha256": digest(split_lock_path),
                  "core_checks_sha256": digest(core_checks_path),
                  "preflight_locks_passed": True,
                  "environment": environment(), "validation_or_test_arrays_opened": False}
    dump_json(results / "run_provenance.json", provenance)
    # Intentionally the only dataset array opened by this runner.
    with np.load(train_path, allow_pickle=False) as data:
        needed = ("X", "y", "cycle_ids", "group_ids", "fold_ids")
        if any(key not in data.files for key in needed):
            raise ValueError(f"Training array must include {needed}")
        arrays = {key: data[key].copy() for key in needed}
    raw, y = arrays["X"], arrays["y"]
    cycles, groups, folds = (arrays[k] for k in ("cycle_ids", "group_ids", "fold_ids"))
    if (raw.ndim != 3 or raw.shape[1:] != (14, 4) or y.shape != (len(raw), 4)
            or not np.isfinite(raw).all() or len(np.unique(cycles)) != len(cycles)):
        raise ValueError("Unexpected training schema, nonfinite features, or repeated cycles")
    if not np.array_equal(np.unique(folds), np.arange(5)):
        raise ValueError("Expected frozen five-fold training IDs 0..4")
    for group in np.unique(groups):
        if len(np.unique(folds[groups == group])) != 1:
            raise ValueError("A training segment crosses cross-fitting folds")
    fit = folds != 0
    if set(groups[fit].tolist()) & set(groups[~fit].tolist()):
        raise ValueError("Pilot query and fitting groups overlap")
    banks, bank_times, queries = {}, {}, {}
    for prefix, ids in (("full_train", np.arange(len(raw))),
                        ("pilot_excluding_fold0", np.flatnonzero(fit))):
        for ti, task in enumerate(TASKS):
            name = f"{prefix}_{task}"
            mark = time.perf_counter()
            bank = core.build_bank(raw[ids], y[ids, ti], folds[ids])
            bank["source_cycle_ids"] = cycles[ids]
            bank["source_group_ids"] = groups[ids]
            bank["task_name"] = np.asarray(task)
            path = models / f"{name}.npz"
            dump_npz(path, **bank)
            banks[name] = bank
            bank_times[name] = {"seconds": time.perf_counter() - mark,
                                "n_train": len(ids), "n_folds": int(bank["n_folds"]),
                                "class_counts": bank["class_counts"].tolist(),
                                "model_path": str(path), "model_sha256": digest(path)}
            print(json.dumps({"event": "bank_built", "bank": name, **bank_times[name]}), flush=True)
    dump_json(results / "bank_builds.json", bank_times)
    integration = []
    for name, bank in banks.items():
        fit_raw = raw if name.startswith("full_train_") else raw[fit]
        integration.append(integration_audit(fit_raw, bank, name, results))
    chosen_q = max(item["passing_n_samples_per_class"] or INTEGRATION_Q[-1]
                   for item in integration)
    integration_lock = {"global_n_samples_per_class": chosen_q,
                        "seed": PLUGIN_SEED, "independent_check_seed": PLUGIN_CHECK_SEED,
                        "tolerance_nats": INTEGRATION_TOL,
                        "status": "passed" if all(i["status"] == "passed" for i in integration)
                                  else "precision_pending",
                        "selection_basis": "training-only numerical integration differences; no label/performance tuning",
                        "per_bank_passing_q": {i["bank"]: i["passing_n_samples_per_class"] for i in integration}}
    # Recheck each bank at the global Q, since convergence need not be monotone.
    global_checks = []
    for name, bank in banks.items():
        mark = time.perf_counter()
        fit_raw = raw if name.startswith("full_train_") else raw[fit]
        lq, obs, mask, _ = audit_states(fit_raw, bank)
        p = core.make_plugin_bank(bank, chosen_q, PLUGIN_SEED)
        values = score(lq, obs, mask, bank, "plugin_eig", p)
        del p
        p = core.make_plugin_bank(bank, chosen_q // 2, PLUGIN_SEED)
        previous = score(lq, obs, mask, bank, "plugin_eig", p)
        del p
        p = core.make_plugin_bank(bank, chosen_q, PLUGIN_CHECK_SEED)
        alternate = score(lq, obs, mask, bank, "plugin_eig", p)
        del p
        delta = float(np.max(np.abs(values[~mask] - previous[~mask])))
        seed_delta = float(np.max(np.abs(values[~mask] - alternate[~mask])))
        passed = bool(max(delta, seed_delta) <= INTEGRATION_TOL and
                      min(values[~mask].min(), alternate[~mask].min()) >= -INTEGRATION_TOL)
        global_checks.append({"bank": name, "prefix_max_abs_nats": delta,
                              "independent_seed_max_abs_nats": seed_delta,
                              "minimum_score_nats": float(values[~mask].min()),
                              "passed": passed, "seconds": time.perf_counter() - mark})
    if not all(c["passed"] for c in global_checks):
        integration_lock["status"] = "precision_pending"
    integration_lock["global_checks"] = global_checks
    dump_json(results / "plugin_numerical_lock.json", integration_lock)
    metric_rows, method_summary, check_summary, plugin_times = [], [], {}, {}
    for ti, task in enumerate(TASKS):
        bank = banks[f"pilot_excluding_fold0_{task}"]
        ids = choose_queries(y[:, ti], folds, ti)
        queries[task] = {"training_row_indices": ids.tolist(),
                         "cycle_ids": cycles[ids].tolist(), "group_ids": groups[ids].tolist(),
                         "class_counts": np.bincount(y[ids, ti]).tolist(),
                         "n_queries": len(ids), "source_fold": 0,
                         "fit_folds": np.unique(folds[fit]).tolist()}
        mark = time.perf_counter()
        plugin = core.make_plugin_bank(bank, chosen_q, PLUGIN_SEED)
        plugin_times[task] = time.perf_counter() - mark
        shared_arrays, check_meta = shared_state_check(raw[ids], y[ids, ti], bank, plugin)
        shared_arrays.update({"cycle_ids": cycles[ids], "group_ids": groups[ids],
                              "y": y[ids, ti]})
        dump_npz(results / f"shared_state_{task}.npz", **shared_arrays)
        check_summary[task] = check_meta
        for method in core.METHODS:
            rollout_arrays, rows, meta = rollout(raw[ids], y[ids, ti], cycles[ids],
                                                groups[ids], bank, method, plugin)
            dump_npz(results / f"rollout_{task}_{method}.npz", **rollout_arrays)
            metric_rows.extend({"task": task, "method": method, **row} for row in rows)
            method_summary.append({"task": task, **meta})
            print(json.dumps({"event": "pilot_rollout", "task": task, **meta}), flush=True)
        del plugin
    dump_json(results / "pilot_query_manifest.json", queries)
    dump_csv(results / "pilot_metrics.csv", metric_rows)
    dump_csv(results / "pilot_method_summary.csv", method_summary)
    macro = {method: float(np.mean([r["bac_auc_0_4"] for r in method_summary if r["method"] == method]))
             for method in core.METHODS}
    summary = {"completed_utc": stamp(), "scope": "training-data integration pilot only",
               "training_rows": len(raw), "feature_shape": list(raw.shape[1:]),
               "training_fold_counts": np.bincount(folds).tolist(),
               "query_manifest": queries, "method_results": method_summary,
               "four_task_equal_weight_bac_auc_0_4": macro,
               "checks": check_summary, "plugin_numerical_lock": integration_lock,
               "full_and_reduced_bank_fits": bank_times,
               "plugin_bank_build_seconds": plugin_times,
               "total_seconds": time.perf_counter() - started,
               "validation_or_test_arrays_opened": False,
               "interpretation": "Balanced train-fold queries validate code paths only. No final test, validation, confidence intervals, or method-superiority claim.",
               "fixed_settings": {"bandwidth": BANDWIDTH, "kappa": KAPPA,
                                  "knn_k": KNN_K, "pilot_max_reads": PILOT_MAX_READS,
                                  "uniform_class_prior": True, "group_cost": 1,
                                  "plugin_q_per_class": chosen_q}}
    dump_json(results / "pilot_summary.json", summary)
    cost = {"basis": "observed CPU wall time on reduced training banks; extrapolation is approximate",
            "assumptions": ["Full curves have 14 decisions versus 4 in the pilot.",
                            "Empirical-reference scorer time scales approximately with reference size.",
                            "Plug-in sample count stays fixed at its numerical lock.",
                            "No extra fit is needed: full-training diagnostic/OOF banks are saved.",
                            "Actual posterior concentration and candidate pruning may alter runtime.",
                            "No final evaluation was run to produce this estimate."],
            "n_validation": args.projection_validation_count,
            "n_test": args.projection_test_count,
            "seconds_per_query_14_reads": {},
            "projected_seconds": {},
            "model_and_oof_fit_total_seconds": sum(v["seconds"] for v in bank_times.values()),
            "numeric_audit_total_seconds": sum(i["seconds"] for i in integration) +
                                           sum(i["seconds"] for i in global_checks)}
    for result in method_summary:
        ratio = len(raw) / int(fit.sum()) if result["method"] in ("ccg", "oof_global", "knn_empirical_gain") else 1.0
        per_query = result["total_seconds"] / result["n_queries"] * (14 / PILOT_MAX_READS) * ratio
        key = f"{result['task']}/{result['method']}"
        cost["seconds_per_query_14_reads"][key] = per_query
    for split, count in (("validation", args.projection_validation_count),
                         ("test", args.projection_test_count)):
        cost["projected_seconds"][split] = (
            count * sum(cost["seconds_per_query_14_reads"].values()) if count is not None else None)
    dump_json(results / "cost_projection.json", cost)
    files = sorted(p for p in results.iterdir() if p.is_file())
    dump_json(results / "artifact_hashes.json", {p.name: digest(p) for p in files})
    print(json.dumps({"event": "complete", "seconds": summary["total_seconds"],
                      "output": str(results), "plugin_status": integration_lock["status"]}), flush=True)


if __name__ == "__main__":
    main()
