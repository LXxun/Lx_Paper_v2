"""HYD-004 no-refit provenance/precision preflight for frozen full-train banks.

Execute only on the authorized 4090 server. Validation metadata is read from
the already frozen split CSV solely to verify disjointness. No validation or
test feature array, outcome prediction, model fitting, or parameter search
is performed here. The numerical integration rule is inherited from HYD-003.
"""
from __future__ import annotations

import argparse
import csv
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
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

TASKS = ("cooler", "valve", "pump", "accumulator")
DEPTHS = (0, 2, 8, 13)
MASK_SEED = 2026112003


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--backend-root", type=Path, required=True)
    parser.add_argument("--adaptation-root", type=Path, required=True)
    args = parser.parse_args()
    root, source, backend, adaptation = [getattr(args, key).resolve() for key in
        ("root", "source_root", "backend_root", "adaptation_root")]
    assert platform.system() == "Linux", "Numerical execution is server-only."
    assert all(p.is_relative_to(Path(__file__).resolve().parents[3]) for p in
               (root, source, backend, adaptation))
    assert len({root, source, backend, adaptation}) == 4
    protocol = root / "configs/protocol.json"
    assert protocol.is_file(), "Freeze HYD-004 protocol before precision checks."
    output = root / "results"
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "full_bank_precision.json"
    detail_path = output / "full_bank_precision_details.json"
    assert not report_path.exists() and not detail_path.exists(), "Preserve previous preflight outputs."
    audit_path = backend / "scripts/check_lda_core.py"
    core_path = backend / "scripts/lda_acquisition.py"
    audit = load_module("hyd003_independent_audit", audit_path)
    core = load_module("hyd003_frozen_backend", core_path)
    checks = audit.Checks()
    start = time.perf_counter()
    report = {"experiment": "HYD-004", "status": "RUNNING",
              "scope": "no-refit training-state full-bank provenance and numerical precision preflight",
              "started_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
              "model_fits": 0, "validation_test_feature_arrays_loaded": False,
              "validation_metadata_used_only_for_split_disjointness": True,
              "model_selection_from_development_outcomes": False}
    try:
        with threadpool_limits(limits=2):
            old_checks = read_json(backend / "results/core_checks.json")
            checks.require("HYD-003 independent core audit passed", old_checks["status"] == "PASS")
            checks.require("frozen backend exactly matches audited code",
                           sha(core_path) == old_checks["source_hashes"][str(core_path)])
            manifest_path = backend / "models/bank_manifest.json"
            manifest = read_json(manifest_path)
            split_path = source / "splits/cycle_manifest.csv"
            split_lock = read_json(source / "configs/data_split_lock.json")
            checks.require("original split CSV hash unchanged",
                           sha(split_path) == split_lock["inputs_sha256"]["splits/cycle_manifest.csv"])
            with split_path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            split_rows = {split: [r for r in rows if r["split"] == split]
                          for split in ("train", "validation", "test")}
            expected_ids = np.array([int(r["cycle_id"]) for r in split_rows["train"]])
            expected_groups = np.array([int(r["group_id"]) for r in split_rows["train"]])
            expected_folds = np.array([int(r["train_oof_fold"]) for r in split_rows["train"]])
            checks.require("frozen split sizes", [len(split_rows[s]) for s in
                           ("train", "validation", "test")] == [1360, 422, 423])
            val_ids = {int(r["cycle_id"]) for r in split_rows["validation"]}
            val_groups = {int(r["group_id"]) for r in split_rows["validation"]}
            checks.require("train and development cycles disjoint", not set(expected_ids) & val_ids)
            checks.require("train and development proxy groups disjoint", not set(expected_groups) & val_groups)
            temporal_path = adaptation / "data/train_temporal.npz"
            feature_lock = read_json(adaptation / "provenance/train_feature_audit.json")
            checks.require("frozen temporal training feature hash", sha(temporal_path) == feature_lock["output_sha256"])
            temporal = load_npz(temporal_path)
            for name, expected in (("cycle_ids", expected_ids), ("group_ids", expected_groups),
                                    ("fold_ids", expected_folds)):
                checks.require("temporal source alignment " + name, np.array_equal(temporal[name], expected))
            query_path = source / "results/train_pilot_v1/pilot_query_manifest.json"
            queries = read_json(query_path)
            fixed_masks = read_json(backend / "results/preparation/fixed_masks.json")
            permutation = np.random.default_rng(MASK_SEED).permutation(14)
            checks.require("frozen label-independent channel permutation",
                           permutation.tolist() == fixed_masks["channel_prefix_order"])
            checks.require("frozen precision audit depths", fixed_masks["precision_depths"] == list(DEPTHS))
            source_files = [protocol, Path(__file__).resolve(), audit_path, core_path,
                            backend / "results/core_checks.json", manifest_path, split_path,
                            source / "configs/data_split_lock.json", temporal_path, query_path,
                            backend / "results/preparation/fixed_masks.json"]
            states, bank_info = [], {}
            for ti, task in enumerate(TASKS):
                key = f"full_train_{task}"
                path = backend / f"models/{key}.npz"
                source_files.append(path)
                saved_hash = sha(path)
                checks.require(task + ": bank hash matches frozen manifest", saved_hash == manifest[key]["sha256"])
                bank = core.load_bank(path)
                for name, expected in (("source_cycle_ids", expected_ids), ("source_group_ids", expected_groups),
                                        ("source_fold_ids", expected_folds), ("fold_ids", expected_folds)):
                    checks.require(task + ": exact source " + name, np.array_equal(bank[name], expected))
                checks.require(task + ": all and only 1360 training rows", len(bank["raw"]) == 1360)
                checks.require(task + ": saved manifest cycles agree", manifest[key]["source_cycle_ids"] == expected_ids.tolist())
                checks.require(task + ": saved manifest groups agree", manifest[key]["source_group_ids"] == expected_groups.tolist())
                checks.require(task + ": training features exactly preserved", np.array_equal(bank["raw"], temporal["X"]))
                checks.require(task + ": training labels exactly preserved", np.array_equal(bank["y"], temporal["y"][:, ti]))
                checks.require(task + ": zero development cycle overlap", not set(bank["source_cycle_ids"]) & val_ids)
                checks.require(task + ": zero development group overlap", not set(bank["source_group_ids"]) & val_groups)
                for fi, fold in enumerate(bank["fold_values"]):
                    fit = bank["fold_ids"] != fold
                    held = ~fit
                    checks.require(f"{task}: fold{int(fold)} reference fit groups disjoint",
                                   not set(expected_groups[fit]) & set(expected_groups[held]))
                    counts = np.bincount(bank["y"][fit], minlength=len(bank["means"]))
                    checks.require(f"{task}: fold{int(fold)} saved fit class counts",
                                   np.array_equal(counts, bank["fold_fit_class_counts"][fi]))
                indices = np.asarray(queries[task]["training_row_indices"][:2], dtype=int)
                checks.require(task + ": audit cycle IDs unchanged", expected_ids[indices].tolist() == queries[task]["cycle_ids"][:2])
                # Two-step independent marginal/conditional identity; no fit.
                raw = temporal["X"][indices]
                mask = np.zeros((len(raw), 14), dtype=bool)
                obs = np.where(mask[:, :, None], raw, np.nan)
                lq = core.posterior(obs, mask, bank)
                checks.close(task + ": empty posterior uniform", lq, np.full_like(lq, -np.log(lq.shape[1])))
                for step in range(2):
                    j = int(permutation[step])
                    updated = core.update_logq(lq, obs, mask, np.full(len(raw), j, dtype=int), raw[:, j], bank)
                    mask[:, j] = True
                    obs = np.where(mask[:, :, None], raw, np.nan)
                    recomputed = core.posterior(obs, mask, bank)
                    checks.close(f"{task}: first-two-read chain {step + 1}", updated, recomputed, atol=1e-6, rtol=1e-9)
                    checks.close(f"{task}: first-two-read independent marginal {step + 1}",
                                 recomputed, audit.direct_posterior(obs, mask, bank), atol=1e-6, rtol=1e-9)
                    checks.close(f"{task}: posterior normalization {step + 1}", logsumexp(updated, axis=1), np.zeros(len(raw)), atol=1e-10, rtol=0)
                    lq = updated
                for qi, index in enumerate(indices):
                    for depth in DEPTHS:
                        mask = np.zeros((1, 14), dtype=bool)
                        mask[0, permutation[:depth]] = True
                        obs = np.where(mask[:, :, None], temporal["X"][index:index + 1], np.nan)
                        lq = core.posterior(obs, mask, bank)
                        checks.close(f"{task}: precision state qnorm query{qi} t{depth}",
                                     logsumexp(lq, axis=1), np.zeros(1), atol=1e-10, rtol=0)
                        states.append({"task": task, "qi": qi, "cycle_id": int(expected_ids[index]),
                                       "depth": depth, "bank": bank, "obs": obs, "mask": mask, "logq": lq})
                bank_info[task] = {"path": str(path), "sha256": saved_hash, "n_train": 1360,
                                   "n_train_proxy_groups": len(set(expected_groups)),
                                   "development_cycle_overlap": 0, "development_group_overlap": 0,
                                   "precision_cycle_ids": expected_ids[indices].tolist(),
                                   "numerical_ridge": float(bank["numerical_ridge"])}
            source_hashes = {str(path): sha(path) for path in source_files}
            report.update({"source_hashes": source_hashes, "banks": bank_info,
                           "precision_state_count": len(states), "mask_order": permutation.tolist(),
                           "precision_depths": list(DEPTHS), "n_train_cycles": 1360,
                           "n_development_cycles_metadata_only": 422})
            selected, attempts = audit.precision_check(core, states, detail_path)
            checks.require("all frozen inputs unchanged during preflight",
                           all(sha(Path(path)) == digest for path, digest in source_hashes.items()))
            report.update({"status": "PASS", "selected_n": selected,
                           "plugin_precision": {"selected_n": selected,
                                                "max_abs_difference_nats": attempts[-1]["max_abs_difference_nats"],
                                                "tolerance_nats": .01,
                                                "details": str(detail_path)},
                           "selection_basis": "training-state numerical integration precision only; no development labels/outcomes"})
    except Exception:
        report.update({"status": "FAIL", "traceback": traceback.format_exc()})
        raise
    finally:
        report.update({"checks": checks.rows, "n_checks": len(checks.rows),
                       "elapsed_seconds": time.perf_counter() - start,
                       "finished_utc": datetime.now(timezone.utc).isoformat()})
        dump(report_path, report)
        print(json.dumps({"status": report["status"], "checks": len(checks.rows),
                          "seconds": report["elapsed_seconds"], "selected_n": report.get("selected_n")}), flush=True)


if __name__ == "__main__":
    main()
