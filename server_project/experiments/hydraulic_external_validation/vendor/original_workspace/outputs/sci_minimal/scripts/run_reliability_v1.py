#!/usr/bin/env python3
"""Frozen, two-phase TEP reliability-rule experiment; training data build all banks.

Validation creates the selection lock. Test must consume that lock unchanged.
No unread query value or query label is passed to either acquisition scorer.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import scipy
from scipy.special import ndtri
import sklearn
import reliability_core as core
from tep_baselines import load_and_check, fit_gaussian, metrics, likelihood_terms, log_softmax

VERSION = "reliability_v1"
SEED = 20261118
BUDGETS = [0, 1, 2, 4, 8, 16, 41]
H_GRID = [0.5, 1.0, 2.0]
KNN_GRID = [10, 20, 40]
KAPPA = 8.0
BASELINES = ["posterior_mean_separation", "mean_separation_fixed", "posterior_fisher",
             "plugin_eig", "oof_global", "oof_fixed", "insample_contextual", "knn_empirical_gain"]
BAC = "balanced_accuracy_observed_classes"
NLL = "nll_all_28_classes"


def utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 ** 2), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def provenance_json_safe(value):
    """Represent missing numeric SOURCE METADATA as JSON null; metrics stay strict."""
    if isinstance(value, dict):
        return {k: provenance_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [provenance_json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def code_hashes():
    folder = Path(__file__).resolve().parent
    return {n: sha(folder / n) for n in [Path(__file__).name, "reliability_core.py", "tep_baselines.py"]}


def save_bank(path, bank):
    np.savez_compressed(path, **{k: v for k, v in bank.items() if isinstance(v, np.ndarray)})


def load_bank(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def plugin_bank(bank, q):
    c, d = bank["means"].shape
    quantiles = ndtri((np.arange(q, dtype=float) + 0.5) / q)
    x = (bank["means"][:, None, :] + np.sqrt(bank["variances"])[:, None, :] *
         quantiles[None, :, None]).reshape(c * q, d)
    return {"X": x, "y": np.repeat(np.arange(c), q), "means": bank["means"],
            "variances": bank["variances"], "oof_terms": likelihood_terms(x, bank["means"], bank["variances"])}


def core_score(logq, obs, mask, bank, mode, h, device, batch_size=16):
    return core.scores(logq, obs, mask, bank, mode=mode, bandwidth=h, kappa=KAPPA,
                       device=device, dtype="float64", batch_size=batch_size)


def insample_bank(bank):
    """Reuse full-Gaussian reference likelihoods across all in-sample controls."""
    if "_insample_bank" not in bank:
        reference = {k: v for k, v in bank.items() if not k.startswith("_")}
        reference["oof_terms"] = likelihood_terms(bank["X"], bank["means"], bank["variances"])
        bank["_insample_bank"] = reference
    return bank["_insample_bank"]


def knn_empirical_scores(logq, observed, mask, reference, k=20, device="cpu"):
    """AACO-inspired one-step empirical gain, not a full AACO reproduction.

    Neighbors use only observed standardized values. Uniform neighbor weights
    retain empirical class frequencies, with no posterior or class reweighting.
    Empty states average over all training rows. Stable distance sorting breaks
    exact nearest-neighbor ties by original training row index.
    """
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(reference["X"]):
        raise ValueError("Invalid nearest-neighbor count")
    logq = log_softmax(np.asarray(logq, dtype=np.float64))
    if mask.dtype != np.dtype(bool) or mask.shape != observed.shape:
        raise ValueError("Invalid observation mask")
    if not np.isfinite(observed[mask]).all() or not np.isnan(observed[~mask]).all():
        raise ValueError("Nearest-neighbor scorer must not receive unread values")
    if observed.shape[0] != len(logq) or observed.shape[1] != reference["X"].shape[1]:
        raise ValueError("Nearest-neighbor query dimensions disagree")
    n, d = observed.shape
    values = np.empty((n, d), dtype=np.float64)
    use_torch = device not in ("cpu", "numpy")
    if use_torch:
        import torch
        torch_device = "cpu" if device == "torch:cpu" else device
        cache = reference.setdefault("_knn_device_cache", {})
        if str(torch_device) not in cache:
            ell = torch.as_tensor(reference["oof_terms"], dtype=torch.float64, device=torch_device)
            labels = torch.as_tensor(reference["y"], dtype=torch.long, device=torch_device)
            cache[str(torch_device)] = (ell, ell[torch.arange(len(labels), device=torch_device), labels])
        tensor_ell, tensor_true = cache[str(torch_device)]
    else:
        ell = reference["oof_terms"]
        true = ell[np.arange(len(ell)), reference["y"]]
    empty = mask.sum(axis=1) == 0
    for is_empty, batch_size in ((True, 4), (False, 16)):
        group = np.flatnonzero(empty == is_empty)
        for start in range(0, len(group), batch_size):
            rows = group[start:start + batch_size]
            if is_empty:
                neighbors = np.broadcast_to(np.arange(len(reference["X"])), (len(rows), len(reference["X"])))
            else:
                difference = np.where(mask[rows, None, :], np.nan_to_num(observed[rows])[:, None, :] -
                                      reference["X"][None, :, :], 0.0)
                distance = np.square(difference).sum(axis=2) / mask[rows].sum(axis=1)[:, None]
                neighbors = np.argsort(distance, axis=1, kind="stable")[:, :k]
            if use_torch:
                with torch.no_grad():
                    indices = torch.tensor(neighbors, dtype=torch.long, device=torch_device)
                    lq = torch.as_tensor(logq[rows], dtype=torch.float64, device=torch_device)
                    denominator = torch.logsumexp(lq[:, None, :, None] + tensor_ell[indices], dim=2)
                    values[rows] = (tensor_true[indices] - denominator).mean(dim=1).cpu().numpy()
            else:
                denominator = core.logsumexp(logq[rows, None, :, None] + ell[neighbors], axis=2)
                values[rows] = (true[neighbors] - denominator).mean(axis=1)
    values[mask] = -np.inf
    return values


def audit_quadrature(bank, device):
    # This audit uses train-only states and numerical differences, never validation performance.
    x = bank["X"][:8]
    rng = np.random.default_rng(SEED)
    logqs, masks, observations = [], [], []
    for observed in (0, 1, 4):
        mask = np.zeros_like(x, dtype=bool)
        if observed:
            for row in range(len(x)):
                mask[row, rng.choice(x.shape[1], size=observed, replace=False)] = True
        partial = np.full((len(x), len(bank["means"])), -np.log(len(bank["means"])))
        for row in range(len(x)):
            js = np.flatnonzero(mask[row])
            if len(js):
                partial[row] += likelihood_terms(x[row:row + 1, js], bank["means"][:, js],
                                                  bank["variances"][:, js])[0].sum(axis=1)
        logqs.append(log_softmax(partial)); masks.append(mask)
        observations.append(np.where(mask, x, np.nan))
    logq, mask, obs = np.concatenate(logqs), np.concatenate(masks), np.concatenate(observations)
    previous, previous_q = None, None
    comparisons = []
    for q in (64, 128, 256, 512):
        reference = plugin_bank(bank, q)
        value = core_score(logq, obs, mask, reference, "global", 1.0, device, 4)
        if previous is not None:
            difference = float(np.max(np.abs(value[~mask] - previous[~mask])))
            comparisons.append({"lower_q": previous_q, "higher_q": q,
                                "max_absolute_unread_score_difference_nats": difference})
            if difference <= 0.01:
                return reference, {"passed": True, "selected_q": q, "tolerance_nats": 0.01,
                                   "state_source": "first 8 TRAIN rows at 0, 1, 4 random observed channels",
                                   "seed": SEED, "comparisons": comparisons,
                                   "state_masks": mask.astype(int).tolist(), "state_logq": logq.tolist()}
        previous, previous_q = value, q
        reference.pop("_device_cache", None)
    return reference, {"passed": False, "selected_q": 512, "tolerance_nats": 0.01,
                       "fallback": "prespecified Q512 continuation; numerical discrepancy retained",
                       "state_source": "first 8 TRAIN rows at 0, 1, 4 random observed channels",
                       "seed": SEED, "comparisons": comparisons,
                       "state_masks": mask.astype(int).tolist(), "state_logq": logq.tolist()}


def rollout(x, y, original_rows, bank, plugin, method, h, device, knn_k=20):
    start = time.perf_counter()
    n, d = x.shape
    c = len(bank["means"])
    selected = np.zeros((n, d), dtype=bool)
    observed = np.full_like(x, np.nan)
    state = np.full((n, c), -np.log(c))
    logps = np.empty((n, 17, c))
    logps[:, 0] = log_softmax(state)
    paths = np.full((n, d), -1, dtype=np.int16)
    gains, realized, maxgain = (np.empty((n, 16)) for _ in range(3))
    row_idx = np.arange(n)
    active_bank = bank
    if method in ("insample_contextual", "knn_empirical_gain"):
        active_bank = insample_bank(bank)
    fixed = None
    if method == "mean_separation_fixed":
        uniform = np.full((1, c), 1 / c)
        fixed = (uniform @ bank["means"] ** 2 - (uniform @ bank["means"]) ** 2)[0]
    elif method == "oof_fixed":
        fixed = core_score(np.full((1, c), -np.log(c)), np.full((1, d), np.nan),
                           np.zeros((1, d), dtype=bool), bank, "global", h, device)[0]
    for step in range(16):
        logq = logps[:, step]
        if method in ("posterior_mean_separation", "posterior_fisher"):
            posterior = np.exp(logq)
            value = posterior @ bank["means"] ** 2 - (posterior @ bank["means"]) ** 2
            if method == "posterior_fisher":
                value /= np.maximum(posterior @ bank["variances"], 1e-12)
            unit = "squared_standardized_signal" if method == "posterior_mean_separation" else "dimensionless"
        elif fixed is not None:
            value = np.broadcast_to(fixed, (n, d)).copy()
            unit = "squared_standardized_signal" if method == "mean_separation_fixed" else "nats"
        elif method == "knn_empirical_gain":
            value = knn_empirical_scores(logq, observed, selected, active_bank, knn_k, device)
            unit = "nats"
        else:
            mode = "global" if method in ("oof_global", "plugin_eig") else "contextual"
            reference = plugin if method == "plugin_eig" else active_bank
            value = core_score(logq, observed, selected, reference, mode, h, device,
                               4 if method == "plugin_eig" else 16)
            unit = "nats"
        value[selected] = -np.inf
        chosen = np.argmax(value, axis=1)
        if selected[row_idx, chosen].any() or not np.isfinite(value[row_idx, chosen]).all():
            raise RuntimeError("Invalid acquisition action")
        gains[:, step] = value[row_idx, chosen]
        maxgain[:, step] = value.max(axis=1)
        # Read each chosen value only AFTER acquisition scores and actions exist.
        read_x = x[row_idx, chosen]
        mu, var = bank["means"][:, chosen].T, bank["variances"][:, chosen].T
        state += -0.5 * (np.log(2 * np.pi * var) + (read_x[:, None] - mu) ** 2 / var)
        observed[row_idx, chosen] = read_x
        selected[row_idx, chosen] = True
        paths[:, step] = chosen
        logps[:, step + 1] = log_softmax(state)
        realized[:, step] = logps[row_idx, step + 1, y] - logq[row_idx, y]
    for row in range(n):
        paths[row, 16:] = np.flatnonzero(~selected[row])
    for step in range(16, d):
        chosen = paths[:, step]
        read_x = x[row_idx, chosen]
        mu, var = bank["means"][:, chosen].T, bank["variances"][:, chosen].T
        state += -0.5 * (np.log(2 * np.pi * var) + (read_x[:, None] - mu) ** 2 / var)
    full = log_softmax(state)
    full_reference = log_softmax(likelihood_terms(x, bank["means"], bank["variances"]).sum(axis=2) - np.log(c))
    np.testing.assert_allclose(full, full_reference, rtol=1e-10, atol=1e-9,
                               err_msg="Sequential full acquisition differs from direct Gaussian endpoint")
    if not np.all(np.sort(paths, axis=1) == np.arange(d)):
        raise RuntimeError("Acquisition path is not a complete permutation")
    result = {"logp_states_0_to_16": logps, "logp_full41": full, "paths": paths,
              "predicted_selected_gains": gains, "realized_selected_gains": realized,
              "maxgain": maxgain, "ys": y, "original_rows": original_rows,
              "gain_unit": np.asarray(unit), "elapsed_seconds": np.asarray(time.perf_counter() - start)}
    if method == "knn_empirical_gain":
        result["knn_k"] = np.asarray(knn_k)
    return result


def result_rows(roll, split, method):
    result = []
    for budget in BUDGETS:
        logp = roll["logp_full41"] if budget == 41 else roll["logp_states_0_to_16"][:, budget]
        result.append({"split": split, "method": method, "budget": budget,
                       **metrics(roll["ys"], logp)})
    return result


def auc_summary(rows):
    matched = {r["budget"]: r for r in rows}
    bs = np.array([0, 1, 2, 4, 8])
    return {"normalized_bac_auc_0_8": float(np.trapezoid([matched[b][BAC] for b in bs], bs) / 8),
            "nll_at_8": matched[8][NLL], "bac_at_8": matched[8][BAC]}


def write_metrics(out, rows):
    dump(out / "metrics_full.json", rows)
    keys = ["split", "method", "budget", "n", "accuracy", BAC, "macro_f1_observed_classes", NLL]
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader()
        writer.writerows({k: r[k] for k in keys} for r in rows)


def stop_probe(roll):
    n = len(roll["ys"])
    stop = np.full(n, 16, dtype=np.int16)
    for row in range(n):
        possible = np.flatnonzero(roll["maxgain"][row, 1:16] <= 0)
        if len(possible):
            stop[row] = possible[0] + 1
    logp = roll["logp_states_0_to_16"][np.arange(n), stop]
    return {"rule": "first state t>=1 with max G<=0; otherwise stop at 16",
            "budget_mean": float(stop.mean()), "budget_median": float(np.median(stop)),
            "budget_p10": float(np.percentile(stop, 10)), "budget_p90": float(np.percentile(stop, 90)),
            "budget_counts": {str(i): int(np.sum(stop == i)) for i in np.unique(stop)},
            "metrics": metrics(roll["ys"], logp), "stop_budgets": stop.tolist()}


def paired_bootstrap(ours, others):
    y, bs = ours["ys"], np.array([0, 1, 2, 4, 8])
    classes = np.unique(y)
    rng = np.random.default_rng(SEED)
    indices = [np.flatnonzero(y == c) for c in classes]
    # Shared, class-stratified run resamples for every comparison and metric.
    samples = [rng.choice(ids, size=(2000, len(ids)), replace=True) for ids in indices]
    def row_values(roll):
        correct = np.argmax(roll["logp_states_0_to_16"][:, bs], axis=2) == y[:, None]
        auc = np.trapezoid(correct.astype(float), bs, axis=1) / 8
        nll = -roll["logp_states_0_to_16"][np.arange(len(y)), 8, y]
        return auc, nll
    ours_auc, ours_nll = row_values(ours)
    output = {}
    for name, baseline in others.items():
        other_auc, other_nll = row_values(baseline)
        da, dn = ours_auc - other_auc, ours_nll - other_nll
        auc_draws = np.stack([da[s].mean(axis=1) for s in samples]).mean(axis=0)
        nll_draws = sum(dn[s].sum(axis=1) for s in samples) / len(y)
        output[name] = {"bac_auc_difference": float(np.mean([da[i].mean() for i in indices])),
                        "bac_auc_95_percentile_ci": np.percentile(auc_draws, [2.5, 97.5]).tolist(),
                        "nll8_difference": float(dn.mean()),
                        "nll8_95_percentile_ci": np.percentile(nll_draws, [2.5, 97.5]).tolist()}
    return {"seed": SEED, "resamples": 2000, "unit": "paired run, within-class resampling",
            "scope": "conditional on frozen train/validation split and fitted models", "comparisons": output}


def verify_baseline(project, rows, frozen_reference_hash):
    path = project / "outputs/pilot_v1/tep/summary.json"
    if sha(path) != frozen_reference_hash:
        raise RuntimeError("Prior baseline reference changed after validation lock")
    reference = {r["budget"]: r for r in read(path)["test_results"]
                 if r["method"] == "posterior_mean_separation"}
    checks = []
    for row in rows:
        if row["method"] != "posterior_mean_separation":
            continue
        for metric in (BAC, "macro_f1_observed_classes", NLL):
            delta = abs(row[metric] - reference[row["budget"]][metric])
            checks.append({"budget": row["budget"], "metric": metric, "absolute_difference": delta})
            if delta > 1e-10:
                raise RuntimeError("Existing posterior baseline failed reproduction: " + str(checks[-1]))
    return {"passed": True, "tolerance": 1e-10, "checks": checks, "reference_sha256": frozen_reference_hash}


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project-root", "data-dir", "output-dir", "protocol-file"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--phase", choices=["validate", "test"], required=True)
    args = parser.parse_args()
    project, data, out, protocol = (Path(getattr(args, k)).resolve() for k in
                                   ("project_root", "data_dir", "output_dir", "protocol_file"))
    if not out.is_relative_to(project):
        raise ValueError("Output directory must be inside the authorized project root")
    if args.phase == "validate" and out.exists() and any(out.iterdir()):
        raise FileExistsError("Validation requires a fresh output directory")
    if args.phase == "test" and (not (out / "selection_lock_before_test.json").exists() or (out / "test").exists()):
        raise FileExistsError("Test requires an existing validation lock and a fresh test subdirectory")
    out.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(2)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable; no silent CPU fallback")
    memory_before = None
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.3, args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
        free, total = torch.cuda.mem_get_info(args.device)
        memory_before = {"free_bytes": int(free), "total_bytes": int(total)}
    environment = {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
                   "scipy": scipy.__version__,
                   "torch": torch.__version__, "device": args.device, "dtype": "float64", "torch_threads": 2,
                   "cuda_memory_before": memory_before, "cuda_memory_fraction_limit": 0.3,
                   "cuda_runtime": torch.version.cuda, "device_name": torch.cuda.get_device_name(args.device)
                   if args.device.startswith("cuda") else args.device}
    fingerprints = {name: sha(data / name) for name in ["baseline_arrays.npz", "run_manifest.jsonl",
                     "extraction_summary.json", "protocol_frozen_before_extraction.json"]}
    initial_code = code_hashes()
    initial_protocol = sha(protocol)
    lock = None
    if args.phase == "test":
        lock = read(out / "selection_lock_before_test.json")
        if (lock["code_sha256"] != initial_code or lock["input_sha256"] != fingerprints or
                lock["protocol_sha256"] != initial_protocol):
            raise RuntimeError("Code, data, or protocol differs from validation selection lock")
        for relative, expected in lock["artifact_sha256"].items():
            if sha(out / relative) != expected:
                raise RuntimeError("Locked artifact changed: " + relative)
    x, y, partition, records, audit = load_and_check(data)
    if {s: int(np.sum(partition == s)) for s in ("train", "validation", "test")} != {
            "train": 1157, "validation": 278, "test": 245}:
        raise RuntimeError("Frozen split sizes changed")
    split = "validation" if args.phase == "validate" else "test"
    folder = out / split; folder.mkdir()
    dump(folder / "input_audit.json", audit)
    dump(folder / "environment.json", environment)
    dump(folder / "start_receipt.json", {"started_utc": utc(), "phase": args.phase,
         "selection_lock_sha256": sha(out / "selection_lock_before_test.json") if lock else None})
    train_ids, ids = np.flatnonzero(partition == "train"), np.flatnonzero(partition == split)
    if args.phase == "validate":
        shutil.copyfile(protocol, out / "protocol_frozen_before_validation.md")
        dump(out / "configuration_frozen_before_validation.json", {"version": VERSION, "frozen_utc": utc(),
             "code_sha256": initial_code, "protocol_sha256": initial_protocol, "input_sha256": fingerprints,
             "h_grid": H_GRID, "knn_grid": KNN_GRID, "kappa": KAPPA, "n_folds": 5, "seed": SEED, "budgets": BUDGETS,
             "device": args.device, "dtype": "float64", "batch_size": 16, "plugin_batch_size": 4,
             "baselines": BASELINES, "rollout_steps": 16, "tail": "ascending unread indices, sequentially accumulated and checked against direct full endpoint",
             "knn_empirical_gain": {"provenance": "AACO-inspired; not official AACO reproduction",
                  "reference_likelihood": "full-training Gaussian, in-sample",
                  "distance": "mean squared L2 over observed full-training standardized features",
                  "weights": "uniform over all-class nearest neighbors; no posterior class weighting",
                  "empty_state": "all training rows, uniform", "tie_break": "stable training-row index"}})
        bank = core.build_reference_bank(x[train_ids], y[train_ids], n_folds=5, seed=SEED)
        expected = fit_gaussian(bank["X"], y[train_ids])
        for key, value in zip(("means", "variances", "variance_floor", "fisher", "fixed_order"), expected):
            np.testing.assert_array_equal(bank[key], value)
        save_bank(out / "reference_bank.npz", bank)
        dump(out / "fold_manifest.json", {"seed": SEED, "train_original_rows": train_ids.tolist(),
                                         "folds": bank["fold_manifest"]})
        plugin, quadrature_audit = audit_quadrature(bank, args.device)
        save_bank(out / "plugin_reference_bank.npz", plugin)
        dump(out / "quadrature_audit.json", quadrature_audit)
    else:
        bank = load_bank(out / "reference_bank.npz")
        plugin = load_bank(out / "plugin_reference_bank.npz")
    eval_x = (x[ids] - bank["scaler_mean"]) / bank["scaler_scale"]
    dump(folder / "source_rows.json", provenance_json_safe(
        [{"array_row": int(i), **records[int(i)]} for i in ids]))
    results, timings, rollouts, candidates, knn_candidates = [], {}, {}, [], []
    if args.phase == "validate":
        for h in H_GRID:
            name = "ccg_h" + str(h).replace(".", "p")
            roll = rollout(eval_x, y[ids], ids, bank, plugin, "ccg", h, args.device)
            np.savez_compressed(folder / (name + ".npz"), **roll)
            rows = result_rows(roll, split, name); results.extend(rows)
            candidates.append({"bandwidth": h, "method": name, **auc_summary(rows)})
            rollouts[name] = roll; timings[name] = float(roll["elapsed_seconds"])
            print(json.dumps({"completed": name, **candidates[-1]}, ensure_ascii=False), flush=True)
        chosen = sorted(candidates, key=lambda r: (-r["normalized_bac_auc_0_8"], r["nll_at_8"], -r["bandwidth"]))[0]
        h = chosen["bandwidth"]
        rollouts["ccg"] = rollouts[chosen["method"]]
        for k in KNN_GRID:
            name = "knn_empirical_gain_k" + str(k)
            roll = rollout(eval_x, y[ids], ids, bank, plugin, "knn_empirical_gain", h, args.device, knn_k=k)
            np.savez_compressed(folder / (name + ".npz"), **roll)
            rows = result_rows(roll, split, name); results.extend(rows)
            knn_candidates.append({"k": k, "method": name, **auc_summary(rows)})
            rollouts[name] = roll; timings[name] = float(roll["elapsed_seconds"])
            print(json.dumps({"completed": name, **knn_candidates[-1]}, ensure_ascii=False), flush=True)
        knn_chosen = sorted(knn_candidates, key=lambda r: (-r["normalized_bac_auc_0_8"], r["nll_at_8"], -r["k"]))[0]
        knn_k = knn_chosen["k"]
        rollouts["knn_empirical_gain"] = rollouts[knn_chosen["method"]]
        dump(out / "validation_candidates.json", {"all_candidates": candidates, "selected": chosen,
             "selection_rule": "maximize normalized BAC AUC0-8; exact ties minimize NLL8; exact ties prefer larger h",
             "knn_all_candidates": knn_candidates, "knn_selected": knn_chosen,
             "knn_selection_rule": "maximize normalized BAC AUC0-8; exact ties minimize NLL8; exact ties prefer larger k"})
    else:
        h = lock["selected_bandwidth"]
        knn_k = lock["selected_knn_k"]
        rollouts["ccg"] = rollout(eval_x, y[ids], ids, bank, plugin, "ccg", h, args.device)
        results.extend(result_rows(rollouts["ccg"], split, "ccg"))
    np.savez_compressed(folder / "ccg.npz", **rollouts["ccg"])
    timings["ccg"] = float(rollouts["ccg"]["elapsed_seconds"])
    for name in BASELINES:
        if name == "knn_empirical_gain" and args.phase == "validate":
            roll = rollouts[name]  # Reuse the selected validation candidate, without a second run.
        else:
            roll = rollout(eval_x, y[ids], ids, bank, plugin, name, h, args.device, knn_k=knn_k)
        rollouts[name] = roll; results.extend(result_rows(roll, split, name))
        timings[name] = float(roll["elapsed_seconds"])
        np.savez_compressed(folder / (name + ".npz"), **roll)
        print(json.dumps({"completed": name, "split": split, "seconds": timings[name]}), flush=True)
    full = rollouts["ccg"]["logp_full41"]
    for name, roll in rollouts.items():
        np.testing.assert_allclose(full, roll["logp_full41"], rtol=1e-10, atol=1e-9)
    write_metrics(folder, results)
    summaries = {name: auc_summary(result_rows(r, split, name)) for name, r in rollouts.items()}
    dump(folder / "auc_summary.json", summaries)
    dump(folder / "summary.json", {"split": split, "selected_bandwidth": h, "selected_knn_k": knn_k,
         "knn_baseline_identity": "AACO-inspired nearest-neighbor empirical gain; not an official AACO reproduction",
         "method_summaries": summaries})
    dump(folder / "stopping_probe.json", stop_probe(rollouts["ccg"]))
    dump(folder / "timing.json", timings)
    checks = {"all_full_feature_endpoints_equal_within_tolerance": True,
              "full_endpoint_tolerance": {"rtol": 1e-10, "atol": 1e-9}, "all_paths_permutations": True,
              "unread_query_values_masked_with_nan": True, "all_1157_oof_references_retained": len(bank["X"]) == 1157,
              "completed_utc": utc()}
    if args.phase == "test":
        checks["prior_baseline_reproduction"] = verify_baseline(project, results, lock["prior_baseline_sha256"])
        dump(folder / "paired_bootstrap.json", paired_bootstrap(rollouts["ccg"],
             {k: rollouts[k] for k in ("posterior_mean_separation", "plugin_eig", "oof_global", "knn_empirical_gain")}))
    dump(folder / "checks.json", checks)
    environment["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(args.device)) if args.device.startswith("cuda") else None
    dump(folder / "environment.json", environment)
    if code_hashes() != initial_code or sha(protocol) != initial_protocol:
        raise RuntimeError("Code or protocol was edited during this run")
    dump(folder / "completion.json", {"status": "completed", "phase": args.phase, "version": VERSION,
         "selected_bandwidth": h, "selected_knn_k": knn_k,
         "elapsed_seconds": time.perf_counter() - started, "completed_utc": utc()})
    dump(folder / "checksums_sha256.json", {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()})
    if args.phase == "validate":
        locked = ["reference_bank.npz", "plugin_reference_bank.npz", "fold_manifest.json", "quadrature_audit.json",
                  "configuration_frozen_before_validation.json",
                  "validation_candidates.json", "protocol_frozen_before_validation.md"]
        locked += [str(p.relative_to(out)).replace("\\", "/") for p in sorted(folder.iterdir()) if p.is_file()]
        dump(out / "selection_lock_before_test.json", {"version": VERSION, "locked_utc": utc(),
             "selected_bandwidth": h, "selected_knn_k": knn_k,
             "kappa": KAPPA, "n_folds": 5, "seed": SEED, "budgets": BUDGETS,
             "code_sha256": initial_code, "input_sha256": fingerprints, "protocol_sha256": initial_protocol,
             "prior_baseline_sha256": sha(project / "outputs/pilot_v1/tep/summary.json"),
             "artifact_sha256": {name: sha(out / name) for name in locked}})
    print(json.dumps({"status": "completed", "phase": args.phase, "output": str(folder),
                      "elapsed_seconds": time.perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
