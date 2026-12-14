"""HYD-002: independent, training-only audit of the frozen HYD-001 inputs.

Execute on the authorized server. This never opens validation/test arrays,
changes a split, or trains an alternative diagnostic model. Closed-form
parameters are recomputed solely to check the saved original fit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.special import logsumexp


TASKS = ["cooler", "valve", "pump", "accumulator"]
LEVELS = [[3, 20, 100], [73, 80, 90, 100], [0, 1, 2], [90, 100, 115, 130]]
PHYSICAL = [f"PS{i}" for i in range(1, 7)] + ["EPS1", "FS1", "FS2"] + [f"TS{i}" for i in range(1, 5)] + ["VS1"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def selected_raw_rows(path, cycle_ids, width, dtype=np.float64):
    """Parse only the requested original training rows, preserving their order."""
    slots = {int(c): i for i, c in enumerate(cycle_ids)}
    answer = np.empty((len(cycle_ids), width), dtype=dtype)
    found = set()
    with Path(path).open("r", encoding="utf-8") as f:
        for cycle, line in enumerate(f, 1):
            if cycle in slots:
                row = np.fromstring(line, dtype=dtype, sep=" ")
                if row.shape != (width,):
                    raise ValueError(f"Unexpected shape in {path.name} training cycle {cycle}: {row.shape}")
                answer[slots[cycle]] = row
                found.add(cycle)
    if found != set(slots):
        raise ValueError(f"Missing requested training rows in {path}")
    return answer


def independent_fit(raw, target, n_classes):
    """Reproduce the specified MLE/floor using flattened, independent code."""
    flat = raw.reshape(len(raw), -1)
    mean = np.mean(flat, axis=0)
    variance = np.var(flat, axis=0, ddof=0)
    eps = np.finfo(np.float64).eps
    constant = variance <= len(raw) * eps * variance + (len(raw) * mean * eps) ** 2
    scale = np.where(constant, 1.0, np.sqrt(variance))
    z = (flat - mean) / scale
    class_mean = np.array([np.mean(z[target == c], axis=0) for c in range(n_classes)])
    class_var = np.array([np.var(z[target == c], axis=0, ddof=0) for c in range(n_classes)])
    floor = np.maximum(0.01 * np.var(z, axis=0, ddof=0), 1e-8)
    return mean, scale, class_mean, np.maximum(class_var, floor), floor


def direct_raw_logp(raw, bank):
    """Compute posterior in original physical units; do not call core math."""
    flat = raw.reshape(len(raw), -1)
    location = bank["scaler_mean"].reshape(-1)
    scale = bank["scaler_scale"].reshape(-1)
    c = len(bank["means"])
    mu_raw = bank["means"].reshape(c, -1) * scale + location
    variance_raw = bank["variances"].reshape(c, -1) * scale ** 2
    log_likelihood = (-0.5 * (np.log(2 * np.pi * variance_raw)[None, :, :]
                             + np.square(flat[:, None, :] - mu_raw[None, :, :])
                             / variance_raw[None, :, :])).sum(axis=2)
    logits = log_likelihood - np.log(c)
    return logits - logsumexp(logits, axis=1, keepdims=True)


def metrics(logp, target, c):
    pred = logp.argmax(axis=1)
    confusion = np.zeros((c, c), dtype=np.int64)
    np.add.at(confusion, (target, pred), 1)
    return {"bac": float(np.mean(np.diag(confusion) / confusion.sum(axis=1))),
            "nll_nats": float(-logp[np.arange(len(target)), target].mean()),
            "confusion_matrix": confusion.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True)
    args = ap.parse_args()
    root, source = args.root.resolve(), args.source_root.resolve()
    if platform.system() != "Linux" or not all(Path(p).resolve().is_relative_to(Path(__file__).resolve().parents[3]) for p in [root, source]):
        raise RuntimeError("Run this numerical audit only on the authorized Linux server under project.")
    dest = root / "results/input_audit.json"
    if dest.exists():
        raise FileExistsError(dest)
    start = time.perf_counter()
    checked = []

    def check(name, passed, **details):
        checked.append({"check": name, "passed": bool(passed), **details})

    train_path = source / "data/processed/train.npz"
    d = load_npz(train_path)
    x, y, ids, groups, folds = [d[k] for k in ["X", "y", "cycle_ids", "group_ids", "fold_ids"]]
    check("training_dimensions", x.shape == (1360, 14, 4) and y.shape == (1360, 4), X_shape=list(x.shape), y_shape=list(y.shape))
    check("channel_order", d["physical_channels"].tolist() == PHYSICAL)
    check("task_order", d["task_names"].tolist() == TASKS)
    check("unique_ordered_training_cycles", len(np.unique(ids)) == len(ids) and np.all(np.diff(ids) > 0))
    raw_root = source / "data/raw/uci_original"
    profile = selected_raw_rows(raw_root / "profile.txt", ids, 5, np.int64)
    check("raw_profile_train_alignment", np.array_equal(profile, d["profile"]))
    expected_y = np.column_stack([np.searchsorted(level, profile[:, ti]) for ti, level in enumerate(LEVELS)])
    check("all_four_label_mappings", np.array_equal(y, expected_y), levels=LEVELS)
    feature_errors = {}
    source_hashes = {"train.npz": sha(train_path), "profile.txt": sha(raw_root / "profile.txt")}
    for j, channel in enumerate(PHYSICAL):
        hz = 100 if channel.startswith("PS") or channel == "EPS1" else 10 if channel.startswith("FS") else 1
        raw = selected_raw_rows(raw_root / f"{channel}.txt", ids, 60 * hz)
        statistics = np.column_stack([np.mean(raw, axis=1), np.std(raw, axis=1, ddof=0),
                                      np.min(raw, axis=1), np.max(raw, axis=1)])
        error = float(np.max(np.abs(statistics - x[:, j, :])))
        feature_errors[channel] = error
        check(f"raw_training_features_{channel}", np.isfinite(raw).all() and np.allclose(statistics, x[:, j], atol=1e-10, rtol=1e-12),
              max_abs_error=error, raw_training_rows=len(raw), samples_per_cycle=60 * hz)
        source_hashes[f"raw/{channel}.txt"] = sha(raw_root / f"{channel}.txt")
        print(json.dumps({"event": "raw_training_channel_audited", "channel": channel, "max_abs_error": error}), flush=True)

    with (source / "splits/cycle_manifest.csv").open(newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    train_rows = [r for r in manifest if r["split"] == "train"]
    check("train_manifest_cycle_order", np.array_equal(ids, [int(r["cycle_id"]) for r in train_rows]))
    check("train_manifest_group_fold", np.array_equal(groups, [int(r["group_id"]) for r in train_rows])
          and np.array_equal(folds, [int(r["train_oof_fold"]) for r in train_rows]))
    group_splits = {}
    for row in manifest:
        group_splits.setdefault(row["group_id"], set()).add(row["split"])
    check("split_proxy_groups_never_cross", all(len(v) == 1 for v in group_splits.values()))
    check("training_group_fold_isolation", all(len(np.unique(folds[groups == g])) == 1 for g in np.unique(groups)))
    fold_summary = []
    for fold in np.unique(folds):
        held = folds == fold
        summary = {"fold": int(fold), "held_cycles": int(held.sum()), "held_groups": int(len(np.unique(groups[held]))),
                   "held_stable_flag_counts": {str(k): int(np.sum(profile[held, 4] == k)) for k in [0, 1]},
                   "fit_stable_flag_counts": {str(k): int(np.sum(profile[~held, 4] == k)) for k in [0, 1]},
                   "held_class_counts": {}, "fit_class_counts": {}}
        for ti, task in enumerate(TASKS):
            c = len(LEVELS[ti])
            summary["held_class_counts"][task] = np.bincount(y[held, ti], minlength=c).tolist()
            summary["fit_class_counts"][task] = np.bincount(y[~held, ti], minlength=c).tolist()
        fold_summary.append(summary)

    spec = importlib.util.spec_from_file_location("hyd001_frozen_core", source / "scripts/grouped_acquisition.py")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    queries = json.loads((source / "results/train_pilot_v1/pilot_query_manifest.json").read_text())
    endpoint = json.loads((source / "results/pilot_full_endpoint_diagnostic.json").read_text())
    tasks = {}
    for ti, task in enumerate(TASKS):
        model_path = source / "models" / f"pilot_excluding_fold0_{task}.npz"
        bank = load_npz(model_path)
        full = load_npz(source / "models" / f"full_train_{task}.npz")
        query = np.asarray(queries[task]["training_row_indices"], dtype=np.int64)
        fit = folds != 0
        check(f"pilot_{task}_source_ids", np.array_equal(bank["source_cycle_ids"], ids[fit])
              and np.array_equal(bank["source_group_ids"], groups[fit]))
        check(f"pilot_{task}_source_labels", np.array_equal(bank["y"], y[fit, ti]))
        check(f"pilot_{task}_query_ids", np.array_equal(ids[query], queries[task]["cycle_ids"])
              and np.all(folds[query] == 0))
        check(f"pilot_{task}_query_fit_groups_disjoint", not set(groups[query]) & set(bank["source_group_ids"]))
        c = len(LEVELS[ti])
        mean, scale, mu, var, floor = independent_fit(x[fit], y[fit, ti], c)
        comparisons = {"scaler_mean": mean.reshape(14, 4), "scaler_scale": scale.reshape(14, 4),
                       "means": mu.reshape(c, 14, 4), "variances": var.reshape(c, 14, 4), "variance_floor": floor.reshape(14, 4)}
        errors = {}
        for key, expected in comparisons.items():
            errors[key] = float(np.max(np.abs(bank[key] - expected)))
            check(f"pilot_{task}_independent_fit_{key}", np.allclose(bank[key], expected, atol=1e-11, rtol=1e-10), max_abs_error=errors[key])
        full_fold0 = int(np.flatnonzero(full["fold_values"] == 0)[0])
        for single, multi in [("scaler_mean", "fold_scaler_mean"), ("scaler_scale", "fold_scaler_scale"),
                              ("means", "fold_means"), ("variances", "fold_variances")]:
            check(f"pilot_{task}_equals_full_bank_fold0_{single}", np.allclose(bank[single], full[multi][full_fold0], atol=1e-12, rtol=1e-12))
        direct = direct_raw_logp(x[query], bank)
        original = core.posterior(core.transform(x[query], bank), np.ones((len(query), 14), dtype=bool), bank)
        posterior_error = float(np.max(np.abs(direct - original)))
        check(f"pilot_{task}_independent_posterior", np.allclose(direct, original, atol=1e-8, rtol=1e-10), max_abs_error=posterior_error)
        result = metrics(direct, y[query, ti], c)
        saved = endpoint["results"][task]
        check(f"pilot_{task}_saved_endpoint_reproduction", abs(result["bac"] - saved["bac"]) < 1e-12
              and abs(result["nll_nats"] - saved["nll_nats"]) < 1e-8
              and result["confusion_matrix"] == saved["confusion_matrix"])
        ug, counts = np.unique(groups[query], return_counts=True)
        tasks[task] = {"independent_endpoint": result, "original_endpoint": saved,
                       "independent_fit_max_abs_errors": errors, "independent_posterior_max_abs_error": posterior_error,
                       "query_group_counts": {str(int(g)): int(n) for g, n in zip(ug, counts)},
                       "query_stable_flag_counts": {str(k): int(np.sum(profile[query, 4] == k)) for k in [0, 1]},
                       "query_fraction_in_largest_group": float(counts.max() / len(query)),
                       "model_sha256": sha(model_path)}
        print(json.dumps({"event": "pilot_endpoint_reproduced", "task": task, **result}), flush=True)

    report = {"experiment_id": "HYD-002", "scope": "exploratory training-only independent input and saved-model audit",
              "source_root": str(source), "root": str(root), "training_numeric_rows_only": True,
              "validation_test_arrays_opened": False, "source_artifacts_modified": False,
              "metadata_manifest_scope": "All split IDs and labels read only as CSV metadata to audit group disjointness; no held-out feature arrays loaded.",
              "checks": checked, "all_passed": all(c["passed"] for c in checked),
              "raw_feature_max_abs_errors": feature_errors, "training_fold_summary": fold_summary,
              "pilot_tasks": tasks, "source_hashes": source_hashes, "script_sha256": sha(Path(__file__)),
              "python_executable": sys.executable, "hostname": "anonymous", "elapsed_seconds": time.perf_counter() - start,
              "interpretation": "Passing rules out the checked label/row/feature/posterior implementation mismatches; it does not establish the cause of low generalization performance."}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"event": "input_audit_complete", "passed": report["all_passed"], "n_checks": len(checked),
                      "seconds": report["elapsed_seconds"], "path": str(dest)}), flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
