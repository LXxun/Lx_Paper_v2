"""HYD-003 output verification; run on server after the TRAIN-only pilot."""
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

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

import lda_acquisition as core

TASKS = ("cooler", "valve", "pump", "accumulator")
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig",
           "posterior_mean_separation")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--adaptation-root", type=Path, required=True)
    a = p.parse_args()
    root, source, adaptation = [x.resolve() for x in (a.root, a.source_root, a.adaptation_root)]
    assert platform.system() == "Linux"
    assert all(x.is_relative_to(Path(__file__).resolve().parents[3]) for x in (root, source, adaptation))
    target = root / "results/pilot_verification.json"
    assert not target.exists(), "Never overwrite verification artifacts."
    begin = time.perf_counter()
    count = 0
    def check(condition, description):
        nonlocal count
        if not bool(condition):
            raise AssertionError(description)
        count += 1
    def close(x, y, description, atol=2e-8, rtol=2e-9):
        np.testing.assert_allclose(x, y, atol=atol, rtol=rtol, err_msg=description)
        nonlocal count
        count += 1
    pilot = root / "results/train_pilot_v1"
    summary = read(pilot / "pilot_summary.json")
    queries = read(source / "results/train_pilot_v1/pilot_query_manifest.json")
    data = load(adaptation / "data/train_temporal.npz")
    check(summary["status"] == "PASS", "Runner status")
    check(summary["validation_test_numeric_arrays_opened"] is False, "Train-only runner scope")
    check(summary["query_manifest"] == queries, "Unchanged original pilot IDs")
    preservation_path = root / "provenance/source_preservation_before.json"
    preservation = read(preservation_path)
    preserved_counts = {}
    for source_name, source_root in (("hydraulic_external_validation", source),
                                      ("hydraulic_diagnostic_adaptation", adaptation)):
        original = preservation[source_name]
        check(sha(source_root / "record_manifest.json") == original["manifest_sha256"],
              f"Original manifest preserved: {source_name}")
        for item in original["files"]:
            old_file = source_root / item["path"]
            check(old_file.stat().st_size == item["bytes"], f"Original size: {old_file}")
            check(sha(old_file) == item["sha256"], f"Original hash: {old_file}")
        preserved_counts[source_name] = len(original["files"])
    code_checks = {}
    for stage in ("preparation", "pilot"):
        frozen = read(root / f"provenance/code_frozen_before_{stage}.json")
        for relative, expected in frozen.items():
            check(sha(root / relative) == expected, f"Frozen code {stage}: {relative}")
        code_checks[stage] = len(frozen)
    frozen_hashes = read(pilot / "artifact_hashes.json")
    for name, expected in frozen_hashes.items():
        check(sha(pilot / name) == expected, f"Artifact hash: {name}")
    bank_manifest = read(root / "models/bank_manifest.json")
    for name, item in bank_manifest.items():
        check(sha(Path(item["path"])) == item["sha256"], f"Prepared bank preserved: {name}")
    with (pilot / "budget_metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = {(r["task"], r["method"], int(r["budget"])): r for r in csv.DictReader(f)}
    descriptions = {(r["task"], r["method"]): r for r in summary["method_results"]}
    macro = {method: [] for method in METHODS}
    max_shared_gain_error = 0.
    with threadpool_limits(limits=2):
        for ti, task in enumerate(TASKS):
            ids = np.asarray(queries[task]["training_row_indices"])
            y = data["y"][ids, ti]
            n, g, f = data["X"][ids].shape
            c = int(data["y"][:, ti].max()) + 1
            path = root / "models" / f"pilot_excluding_fold0_{task}.npz"
            check(sha(path) == bank_manifest[f"pilot_excluding_fold0_{task}"]["sha256"], "Bank hash")
            bank = core.load_bank(path)
            check(not set(bank["source_cycle_ids"]) & set(data["cycle_ids"][ids]), "Query cycle exclusion")
            check(not set(bank["source_group_ids"]) & set(data["group_ids"][ids]), "Query group exclusion")
            check(set(bank["source_fold_ids"].tolist()) == {1, 2, 3, 4}, "Reference folds")
            endpoint = load(pilot / f"full_endpoint_{task}.npz")
            full = core.posterior(data["X"][ids], np.ones((n, g), bool), bank)
            close(endpoint["logp"], full, "Saved full14 endpoint")
            for method in METHODS:
                z = load(pilot / f"rollout_{task}_{method}.npz")
                check(np.array_equal(z["cycle_ids"], data["cycle_ids"][ids]), "Rollout cycle IDs")
                check(np.array_equal(z["group_ids"], data["group_ids"][ids]), "Rollout groups")
                check(np.array_equal(z["y"], y), "Rollout target")
                check(z["logp"].shape == (n, 15, c), "All14 budget curve shape")
                check(np.isfinite(z["logp"]).all(), "Finite log posterior")
                close(logsumexp(z["logp"], axis=2), 0., "Posterior normalization", atol=1e-10, rtol=0)
                close(z["logp"][:, 0], -np.log(c), "Uniform zero-budget prior", atol=1e-12, rtol=0)
                close(z["logp"][:, -1], endpoint["logp"], "Common endpoint all methods")
                mask = np.zeros((n, g), bool)
                for t in range(14):
                    chosen = z["selected_channels"][:, t]
                    values = z["candidate_scores"][:, t]
                    check(np.isfinite(values[~mask]).all(), "Legal candidate finite")
                    check(np.isneginf(values[mask]).all(), "Read candidates masked")
                    check(np.array_equal(chosen, values.argmax(axis=1)), "Argmax action")
                    check(not mask[np.arange(n), chosen].any(), "No repeated channel")
                    close(z["selected_scores"][:, t], values[np.arange(n), chosen], "Selected score")
                    expected = z["logp"][np.arange(n), t + 1, y] - z["logp"][np.arange(n), t, y]
                    close(z["selected_realized_log_score_gain"][:, t], expected, "Realized gain identity")
                    mask[np.arange(n), chosen] = True
                check(mask.all(), "14 reads cover all physical channels")
                close(z["selected_realized_log_score_gain"].sum(axis=1),
                      z["logp"][np.arange(n), -1, y] - z["logp"][np.arange(n), 0, y], "Gain telescope")
                bacs = []
                for t in range(15):
                    predicted = z["logp"][:, t].argmax(axis=1)
                    bac = float(np.mean([np.mean(predicted[y == k] == k) for k in range(c)]))
                    nll = float(-z["logp"][np.arange(n), t, y].mean())
                    row = rows[(task, method, t)]
                    close(float(row["bac"]), bac, "CSV BAC", atol=1e-12, rtol=0)
                    close(float(row["nll_nats"]), nll, "CSV NLL", atol=1e-10, rtol=0)
                    bacs.append(bac)
                auc = float(sum(bacs[t] + bacs[t + 1] for t in range(4)) / 8.)
                close(descriptions[(task, method)]["bac_auc_0_4"], auc, "Normalized low-budget BAC-AUC", atol=1e-12, rtol=0)
                macro[method].append(auc)
            shared = load(pilot / f"shared_state_{task}.npz")
            shared_ids = ids[:12]
            check(np.array_equal(shared["cycle_ids"], data["cycle_ids"][shared_ids]), "Shared query IDs")
            order = np.random.default_rng(2026112003).permutation(14)
            check(np.array_equal(shared["channel_prefix_order"], order), "Predetermined mask order")
            check(np.array_equal(shared["budgets"], [0, 1, 2, 4, 8, 13]), "Shared depths")
            check(shared["methods"].tolist() == list(METHODS), "Shared scorer order")
            for di, depth in enumerate(shared["budgets"]):
                mask = np.zeros((12, 14), bool)
                mask[:, order[:depth]] = True
                check(np.array_equal(shared["observed_masks"][di], mask), "Fixed mask values")
                obs = np.where(mask[:, :, None], data["X"][shared_ids], np.nan)
                check(np.array_equal(shared["observed_values"][di], obs, equal_nan=True), "Unread raw input isolation")
                close(shared["logq"][di], core.posterior(obs, mask, bank), "Common state posterior")
                for mi in range(5):
                    check(np.isfinite(shared["scores"][di, mi][~mask]).all(), "Shared finite candidate")
                    check(np.isneginf(shared["scores"][di, mi][mask]).all(), "Shared read candidate mask")
                check(np.isnan(shared["realized_candidate_log_score_gain"][di][mask]).all(), "Read outcomes undefined")
                # Independently recompute every saved shared-state candidate outcome.
                for j in order[depth:]:
                    after = obs.copy()
                    after[:, j] = data["X"][shared_ids, j]
                    after_mask = mask.copy()
                    after_mask[:, j] = True
                    post = core.posterior(after, after_mask, bank)
                    cls = data["y"][shared_ids, ti]
                    expected = post[np.arange(12), cls] - shared["logq"][di, np.arange(12), cls]
                    saved = shared["realized_candidate_log_score_gain"][di, :, j]
                    max_shared_gain_error = max(max_shared_gain_error, float(np.max(np.abs(saved - expected))))
                    close(saved, expected, "Shared candidate realized gain", atol=2e-7, rtol=2e-9)
            del bank
    for method in METHODS:
        close(summary["four_task_equal_weight_bac_auc_0_4"][method], np.mean(macro[method]),
              "Four-task equal-weight primary endpoint", atol=1e-12, rtol=0)
    result = {"status": "PASS", "completed_utc": datetime.now(timezone.utc).isoformat(),
              "checks_passed": count, "scope": "Independent saved-prediction/metadata verification; no new fit, validation or test evaluation",
              "max_recomputed_shared_candidate_gain_error": max_shared_gain_error,
              "original_source_files_preserved": preserved_counts,
              "frozen_code_files_verified": code_checks,
              "preservation_snapshot_sha256": sha(preservation_path),
              "four_task_equal_weight_bac_auc_0_4": {k: float(np.mean(v)) for k, v in macro.items()},
              "command": [sys.executable, *sys.argv], "script_sha256": sha(Path(__file__)),
              "pilot_summary_sha256": sha(pilot / "pilot_summary.json"),
              "total_seconds": time.perf_counter() - begin,
              "validation_test_numeric_arrays_opened": False}
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
