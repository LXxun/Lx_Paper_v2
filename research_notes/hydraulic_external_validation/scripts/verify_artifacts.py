#!/usr/bin/env python3
"""Server-only verification of saved HYD-001 artifacts, with no model fitting.

Only train.npz, saved model banks, and saved training-pilot outputs are opened
as arrays. Validation/test files may be read as byte streams for frozen hashes;
their arrays are never decoded. All metrics are recomputed from saved outputs.
The verifier creates one new JSON report and never overwrites existing files.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np


TASKS = ("cooler", "valve", "pump", "accumulator")
LEVELS = ((3, 20, 100), (73, 80, 90, 100), (0, 1, 2), (90, 100, 115, 130))
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig",
           "posterior_mean_separation")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def close(actual, expected, name, atol=1e-9, rtol=1e-11):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol,
                               equal_nan=False, err_msg=name)


def normalization_error(logp):
    require(np.isfinite(logp).all(), "Nonfinite saved log posterior")
    maximum = np.max(logp, axis=-1, keepdims=True)
    normalizer = maximum[..., 0] + np.log(np.exp(logp - maximum).sum(axis=-1))
    error = float(np.max(np.abs(normalizer)))
    require(error < 1e-8, f"Saved log posterior not normalized: {error}")
    return error


def verify(root, report):
    results = root / "results/train_pilot_v1"
    protocol = read_json(root / "configs/protocol.json")
    lock = read_json(root / "configs/data_split_lock.json")
    provenance = read_json(results / "run_provenance.json")
    summary = read_json(results / "pilot_summary.json")
    build_records = read_json(results / "bank_builds.json")
    query_manifest = read_json(results / "pilot_query_manifest.json")
    core_checks = read_json(root / "results/core_checks.json")
    checks = report["checks"]
    decoded = report["decoded_array_files"]

    def arrays(path):
        resolved = Path(path).resolve()
        require(resolved.is_relative_to(root), "Array path escapes experiment directory")
        require(resolved.name not in ("validation.npz", "test.npz"),
                "Validation/test array decoding is prohibited")
        decoded.append(str(resolved.relative_to(root)))
        with np.load(resolved, allow_pickle=False) as handle:
            return {key: handle[key].copy() for key in handle.files}

    # Frozen provenance and configuration. Extra scripts added after the run
    # (such as this verifier) are listed, rather than mistaken for run inputs.
    hashes = {}
    for relative, expected in lock["inputs_sha256"].items():
        path = (root / relative).resolve()
        require(path.is_relative_to(root), "Frozen input path escapes root")
        actual = digest(path)
        require(actual == expected, f"Frozen input hash mismatch: {relative}")
        hashes[relative] = actual
    for name, expected in provenance["scripts_sha256"].items():
        require(digest(root / "scripts" / name) == expected, f"Run script changed: {name}")
    for key, relative in (("protocol_sha256", "configs/protocol.json"),
                          ("split_lock_sha256", "configs/data_split_lock.json"),
                          ("core_checks_sha256", "results/core_checks.json")):
        require(provenance[key] == digest(root / relative), f"Provenance mismatch: {relative}")
    require(provenance["train_sha256"] == hashes["data/processed/train.npz"], "Train hash mismatch")
    require(lock["performance_not_used"] is True, "Split was not declared metadata-only")
    require(lock["test_evaluation_authorized"] is False, "Unexpected test authorization")
    require(provenance["preflight_locks_passed"] is True, "Pilot preflight did not pass")
    for key in ("validation_evaluation_authorized_this_round", "test_evaluation_authorized_this_round",
                "paper_v5_modified", "dime_adaptation_run"):
        require(protocol[key] is False, f"Unexpected scope setting: {key}")
    require(provenance["validation_or_test_arrays_opened"] is False and
            summary["validation_or_test_arrays_opened"] is False, "Pilot scope flag mismatch")
    require(protocol["tasks"] == list(TASKS) and protocol["methods"] == list(METHODS),
            "Task/method protocol differs from verifier")
    fixed = summary["fixed_settings"]
    for actual_key, protocol_key in (("bandwidth", "ccg_bandwidth"), ("kappa", "ccg_kappa"),
                                     ("knn_k", "knn_k"), ("pilot_max_reads", "pilot_max_budget")):
        require(fixed[actual_key] == protocol[protocol_key], f"Fixed setting mismatch: {actual_key}")
    require(fixed["group_cost"] == 1 and fixed["uniform_class_prior"] is True, "Cost/prior mismatch")
    require(core_checks["status"] == "passed", "Original-core equivalence checks did not pass")
    require(core_checks["implementation_sha256"] == digest(root / "scripts/grouped_acquisition.py"),
            "Grouped core changed after numerical tests")
    require(core_checks["test_sha256"] == digest(root / "scripts/check_grouped_core.py"),
            "Core check script changed after tests")
    original_project = root / "vendor/original_workspace"
    for relative, expected in core_checks["source_sha256"].items():
        require(digest(original_project / relative) == expected, f"Original source changed: {relative}")
    start = datetime.fromisoformat(provenance["start_utc"])
    end = datetime.fromisoformat(summary["completed_utc"])
    require(start.tzinfo is not None and end.tzinfo is not None and end >= start, "Invalid UTC run clock")
    require(float(summary["total_seconds"]) > 0, "Nonpositive pilot duration")
    checks["frozen_inputs_and_provenance"] = {
        "passed": True, "frozen_file_count": len(hashes),
        "run_script_count": len(provenance["scripts_sha256"]),
        "scripts_added_after_run": sorted(p.name for p in (root / "scripts").glob("*.py")
                                          if p.name not in provenance["scripts_sha256"]),
        "start_utc": provenance["start_utc"], "completed_utc": summary["completed_utc"],
        "wall_clock_interval_seconds": (end - start).total_seconds(),
        "reported_monotonic_seconds": summary["total_seconds"],
        "validation_test_access": "byte-stream hashes only; arrays never decoded"}

    # Check all partitions from the frozen metadata CSV, without loading any
    # validation/test measurements. Class completeness is a metadata property.
    manifest = read_csv(root / "splits/cycle_manifest.csv")
    require(len(manifest) == 2205, "Unexpected number of manifest cycles")
    cycle_ids = [int(row["cycle_id"]) for row in manifest]
    require(cycle_ids == list(range(1, 2206)), "Original cycle ordering/IDs changed")
    by_group = {}
    by_segment = {}
    for row in manifest:
        require(int(row["row_index_0based"]) == int(row["cycle_id"]) - 1, "Cycle row index mismatch")
        by_group.setdefault(int(row["group_id"]), []).append(row)
        by_segment.setdefault(int(row["segment_id"]), []).append(row)
    for rows in by_group.values():
        require(len({r["split"] for r in rows}) == 1, "Group crosses dataset partitions")
        if rows[0]["split"] == "train":
            require(len({r["train_oof_fold"] for r in rows}) == 1, "Training group crosses OOF folds")
    for rows in by_segment.values():
        require(len({(r["split"], r["group_id"], r["train_oof_fold"]) for r in rows}) == 1,
                "Setting segment crosses split/group/fold")
        require(len({tuple(r[task] for task in TASKS) for r in rows}) == 1,
                "Segment contains different four-component setpoints")
    split_counts = {}
    for split in ("train", "validation", "test"):
        rows = [r for r in manifest if r["split"] == split]
        require(rows, f"Empty split: {split}")
        for task, levels in zip(TASKS, LEVELS):
            require(sorted({int(r[task]) for r in rows}) == list(levels), f"Missing {task} class in {split}")
        if split != "train":
            require(all(int(r["train_oof_fold"]) == -1 for r in rows), "Nontraining row has OOF fold")
        split_counts[split] = {"cycles": len(rows), "groups": len({r["group_id"] for r in rows}),
                              "class_counts": {task: {str(level): sum(int(r[task]) == level for r in rows)
                                                        for level in levels}
                                               for task, levels in zip(TASKS, LEVELS)}}
    train = arrays(root / "data/processed/train.npz")
    train_rows = [row for row in manifest if row["split"] == "train"]
    np.testing.assert_array_equal(train["cycle_ids"], [int(r["cycle_id"]) for r in train_rows])
    np.testing.assert_array_equal(train["group_ids"], [int(r["group_id"]) for r in train_rows])
    np.testing.assert_array_equal(train["fold_ids"], [int(r["train_oof_fold"]) for r in train_rows])
    for ti, (task, levels) in enumerate(zip(TASKS, LEVELS)):
        encoded = [levels.index(int(r[task])) for r in train_rows]
        np.testing.assert_array_equal(train["y"][:, ti], encoded)
    require(train["X"].shape == (len(train_rows), 14, 4) and np.isfinite(train["X"]).all(),
            "Training array shape/nonfinite failure")
    require(np.array_equal(np.unique(train["fold_ids"]), np.arange(5)), "Unexpected OOF folds")
    for fold in range(5):
        take = train["fold_ids"] == fold
        for ti, levels in enumerate(LEVELS):
            require(np.array_equal(np.unique(train["y"][take, ti]), np.arange(len(levels))),
                    f"Fold {fold} lacks a task class")
    checks["split_and_training_manifest"] = {"passed": True, "splits": split_counts,
                                             "training_fold_counts": np.bincount(train["fold_ids"]).tolist()}

    # Exact saved bank provenance, without refitting or computing new scores.
    reduced = train["fold_ids"] != 0
    bank_names = []
    for prefix, take in (("full_train", np.ones(len(train_rows), dtype=bool)),
                         ("pilot_excluding_fold0", reduced)):
        for ti, task in enumerate(TASKS):
            name = f"{prefix}_{task}"
            bank_names.append(name)
            path = root / "models" / f"{name}.npz"
            require(digest(path) == build_records[name]["model_sha256"], f"Saved model hash mismatch: {name}")
            bank = arrays(path)
            for bank_key, train_key in (("source_cycle_ids", "cycle_ids"), ("source_group_ids", "group_ids"),
                                        ("fold_ids", "fold_ids")):
                np.testing.assert_array_equal(bank[bank_key], train[train_key][take])
            np.testing.assert_array_equal(bank["y"], train["y"][take, ti])
            require(str(bank["task_name"]) == task, "Saved bank task label mismatch")
            require(np.isfinite(bank["oof_terms"]).all(), "Nonfinite OOF reference likelihood")
            require(bank["X"].shape == (int(take.sum()), 14, 4), "Saved bank shape mismatch")
            require(int(bank["n_folds"]) == (5 if prefix == "full_train" else 4), "Saved OOF count mismatch")
            require(int(build_records[name]["n_train"]) == int(take.sum()), "Bank row count mismatch")
    require(set(bank_names) == set(build_records), "Unexpected saved bank record")
    checks["saved_model_source_isolation"] = {"passed": True, "banks_checked": len(bank_names),
                                              "full_rows_per_task": len(train_rows),
                                              "pilot_fit_rows_per_task": int(reduced.sum())}

    # Verify integration records describe the preset numerical tolerance, not
    # a performance-selected quadrature size. A documented precision_pending
    # outcome is retained as a blocker, rather than concealed as a test pass.
    numerical = read_json(results / "plugin_numerical_lock.json")
    tolerance = float(protocol["plugin_integration"]["audit_tolerance_nats"])
    close(tolerance, 0.01, "Prespecified integration tolerance", atol=0, rtol=0)
    require(numerical["tolerance_nats"] == tolerance, "Integration tolerance changed")
    q = int(numerical["global_n_samples_per_class"])
    require(q > 0 and not (q & (q - 1)) and q <= protocol["plugin_integration"]["doubling_limit"],
            "Invalid saved quadrature size")
    require(q == fixed["plugin_q_per_class"], "Rollout quadrature setting differs from saved lock")
    require({r["bank"] for r in numerical["global_checks"]} == set(bank_names), "Missing global bank precision check")
    for row in numerical["global_checks"]:
        expected = (max(row["prefix_max_abs_nats"], row["independent_seed_max_abs_nats"]) <= tolerance and
                    row["minimum_score_nats"] >= -tolerance)
        require(row["passed"] is expected, "Saved precision pass flag inconsistent with numerical values")
    individual_passed = []
    for name in bank_names:
        record = read_json(results / f"integration_{name}.json")
        require(record["tolerance_nats"] == tolerance, "Per-bank precision tolerance mismatch")
        for trial in record["trials"]:
            if trial["passed"]:
                require(trial["max_abs_prefix_difference_nats"] is not None and
                        trial["max_abs_independent_seed_difference_nats"] is not None and
                        max(trial["max_abs_prefix_difference_nats"], trial["max_abs_independent_seed_difference_nats"]) <= tolerance and
                        trial["minimum_score_nats"] >= -tolerance, "Per-bank passing trial exceeds tolerance")
        individual_passed.append(record["status"] == "passed")
        if record["status"] == "passed":
            require(any(t["passed"] and t["n_samples_per_class"] == record["passing_n_samples_per_class"]
                        for t in record["trials"]), "Passing Q has no corresponding trial")
    expected_status = "passed" if all(individual_passed) and all(r["passed"] for r in numerical["global_checks"]) else "precision_pending"
    require(numerical["status"] == expected_status, "Overall integration status mismatch")
    if expected_status != "passed":
        report["remaining_blockers"].append("Plug-in EIG numerical precision remains pending under the fixed 0.01-nat criterion")
    checks["plugin_precision_records"] = {"passed": True, "precision_status": expected_status,
                                           "samples_per_class": q, "tolerance_nats": tolerance,
                                           "maximum_prefix_difference_nats": max(r["prefix_max_abs_nats"] for r in numerical["global_checks"]),
                                           "maximum_scramble_difference_nats": max(r["independent_seed_max_abs_nats"] for r in numerical["global_checks"])}

    metrics = read_csv(results / "pilot_metrics.csv")
    metric_index = {(r["task"], r["method"], int(r["budget"])): r for r in metrics}
    method_rows = summary["method_results"]
    method_index = {(r["task"], r["method"]): r for r in method_rows}
    csv_summary = read_csv(results / "pilot_method_summary.csv")
    csv_index = {(r["task"], r["method"]): r for r in csv_summary}
    expected_pairs = {(task, method) for task in TASKS for method in METHODS}
    require(len(method_rows) == 20 and set(method_index) == expected_pairs, "Expected 20 task/method summaries")
    require(len(csv_summary) == 20 and set(csv_index) == expected_pairs, "Expected 20 CSV summaries")
    require(len(metrics) == 100 and len(metric_index) == 100, "Expected 100 task/method/budget records")
    max_norm, max_gain, recomputed_auc = 0.0, 0.0, {}
    for ti, task in enumerate(TASKS):
        query = query_manifest[task]
        ids = np.asarray(query["training_row_indices"], dtype=np.int64)
        require(0 < len(ids) <= protocol["pilot_n_per_task"] and len(np.unique(ids)) == len(ids), "Invalid query selection")
        require((ids >= 0).all() and (ids < len(train_rows)).all(), "Pilot index outside training data")
        require((train["fold_ids"][ids] == 0).all(), "Pilot queries not restricted to training fold 0")
        np.testing.assert_array_equal(query["cycle_ids"], train["cycle_ids"][ids])
        np.testing.assert_array_equal(query["group_ids"], train["group_ids"][ids])
        require(not set(query["group_ids"]) & set(train["group_ids"][reduced].tolist()), "Pilot query/reference groups overlap")
        require(query == summary["query_manifest"][task], "Query manifest differs from summary")
        c = len(LEVELS[ti])
        target = train["y"][ids, ti]
        require(np.array_equal(np.unique(target), np.arange(c)), "Pilot task lacks a class")
        for method in METHODS:
            data = arrays(results / f"rollout_{task}_{method}.npz")
            n = len(ids)
            for key in ("cycle_ids", "group_ids"):
                np.testing.assert_array_equal(data[key], train[key][ids])
            np.testing.assert_array_equal(data["y"], target)
            logp, chosen = data["logp"], data["selected_channels"]
            require(logp.shape == (n, 5, c) and chosen.shape == (n, 4), "Unexpected rollout shape")
            require(np.issubdtype(chosen.dtype, np.integer) and (chosen >= 0).all() and (chosen < 14).all(), "Invalid channel index")
            require(all(len(np.unique(row)) == 4 for row in chosen), "Physical channel acquired more than once")
            max_norm = max(max_norm, normalization_error(logp))
            close(logp[:, 0], -np.log(c), "Uniform initial diagnostic posterior")
            scores = data["candidate_scores"]
            require(scores.shape == (n, 4, 14), "Unexpected candidate score shape")
            for t in range(4):
                mask = np.zeros((n, 14), dtype=bool)
                if t:
                    mask[np.arange(n)[:, None], chosen[:, :t]] = True
                require(np.isfinite(scores[:, t][~mask]).all() and np.isneginf(scores[:, t][mask]).all(), "Candidate mask mismatch")
                np.testing.assert_array_equal(chosen[:, t], np.argmax(scores[:, t], axis=1))
                close(data["selected_scores"][:, t], scores[np.arange(n), t, chosen[:, t]], "Chosen score mismatch")
            true_logp = logp[np.arange(n)[:, None], np.arange(5)[None, :], target[:, None]]
            gains = data["selected_realized_log_score_gain"]
            close(gains, np.diff(true_logp, axis=1), "Stepwise saved realized gain", atol=1e-8)
            difference = gains.sum(axis=1) - (true_logp[:, -1] - true_logp[:, 0])
            max_gain = max(max_gain, float(np.max(np.abs(difference))))
            close(difference, 0, "Cumulative gain telescoping identity", atol=1e-8)
            bacs = []
            for t in range(5):
                pred = logp[:, t].argmax(axis=1)
                bac = float(np.mean([np.mean(pred[target == k] == k) for k in range(c)]))
                nll = float(-true_logp[:, t].mean())
                row = metric_index[(task, method, t)]
                close(bac, float(row["bac"]), "Saved BAC")
                close(100 * bac, float(row["bac_percent"]), "Saved BAC percent")
                close(nll, float(row["nll_nats"]), "Saved NLL")
                require(int(row["n_cycles"]) == n, "Metric query count differs")
                bacs.append(bac)
            auc = float(sum((bacs[t] + bacs[t + 1]) / 2 for t in range(4)) / 4)
            recomputed_auc[(task, method)] = auc
            for row in (method_index[(task, method)], csv_index[(task, method)]):
                close(auc, float(row["bac_auc_0_4"]), "Saved normalized BAC-AUC")
                close(100 * auc, float(row["bac_auc_0_4_percent"]), "Saved percent BAC-AUC")
                require(int(row["n_queries"]) == n and int(row["max_reads"]) == 4, "Summary query/budget mismatch")
        shared = arrays(results / f"shared_state_{task}.npz")
        np.testing.assert_array_equal(shared["cycle_ids"], train["cycle_ids"][ids])
        np.testing.assert_array_equal(shared["group_ids"], train["group_ids"][ids])
        np.testing.assert_array_equal(shared["y"], target)
        require(shared["methods"].tolist() == list(METHODS), "Shared-state method order differs")
        require(shared["scores"].shape == (4, 5, len(ids), 14), "Shared-state score shape differs")
        require(shared["logq"].shape == (4, len(ids), c), "Shared-state posterior shape differs")
        max_norm = max(max_norm, normalization_error(shared["logq"]))
        for t in range(4):
            mask = shared["observed_masks"][t]
            expected_mask = np.zeros_like(mask)
            expected_mask[:, shared["channel_prefix_order"][:t]] = True
            np.testing.assert_array_equal(mask, expected_mask)
            for values in shared["scores"][t]:
                require(np.isfinite(values[~mask]).all() and np.isneginf(values[mask]).all(), "Shared-state candidate mask differs")
            actual_gain = shared["realized_candidate_log_score_gain"][t]
            require(np.isfinite(actual_gain[~mask]).all() and np.isnan(actual_gain[mask]).all(), "Shared-state outcome mask differs")
    for method in METHODS:
        macro = float(np.mean([recomputed_auc[(task, method)] for task in TASKS]))
        close(macro, summary["four_task_equal_weight_bac_auc_0_4"][method], "Four-task macro BAC-AUC")
    checks["saved_rollouts_and_metrics"] = {"passed": True, "rollouts_checked": 20,
                                            "shared_state_files_checked": 4, "budget_metric_rows_checked": 100,
                                            "maximum_log_normalization_error": max_norm,
                                            "maximum_gain_telescoping_error": max_gain,
                                            "four_task_mean_bac_auc_0_4": summary["four_task_equal_weight_bac_auc_0_4"]}

    saved_hashes = read_json(results / "artifact_hashes.json")
    for filename, expected in saved_hashes.items():
        require(digest(results / filename) == expected, f"Saved pilot artifact changed: {filename}")
    checks["pilot_artifact_integrity"] = {"passed": True, "hashed_pilot_artifacts_checked": len(saved_hashes),
                                          "saved_models_checked": 8, "decoded_array_count": len(decoded)}
    report["status"] = "passed"
    report["scope"] = "verification of saved training-only artifacts; no new fit, score, validation or test evaluation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    server_parent = (Path.home() / "lx_project").resolve()
    if platform.system() != "Linux" or not root.is_relative_to(server_parent):
        raise SystemExit("Execute this verification on the authorized Linux server under ~/lx_project")
    output = args.output.resolve() if args.output else root / "results/artifact_verification.json"
    require(output.is_relative_to(root), "Output report must remain inside the experiment root")
    require(not output.exists(), "Verification report already exists; refusing to overwrite")
    began = time.perf_counter()
    report = {"status": "running", "checked_utc": datetime.now(timezone.utc).isoformat(),
              "hostname": platform.node(), "command": [sys.executable, *sys.argv],
              "script_sha256": digest(Path(__file__)), "checks": {},
              "decoded_array_files": [], "remaining_blockers": []}
    failed = None
    try:
        verify(root, report)
    except Exception as exc:
        report["status"] = "failed"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        failed = exc
    report["elapsed_seconds"] = time.perf_counter() - began
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": report["status"], "output": str(output),
                      "seconds": report["elapsed_seconds"], "check_sections": len(report["checks"]),
                      "decoded_arrays": len(report["decoded_array_files"]),
                      "remaining_blockers": report["remaining_blockers"]}, ensure_ascii=False), flush=True)
    if failed is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
