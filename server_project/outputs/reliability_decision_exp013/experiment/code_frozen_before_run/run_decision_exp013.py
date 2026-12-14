#!/usr/bin/env python3
"""EXP-013 independent-run confirmation with the frozen EXP-012 models.

No fitting or model selection is performed. The only imported EXP-012 routines
are evaluation, numerical summaries, and source/hash utilities. New TEP windows
are an explicit Run101--120 allowlist; excluded windows are never replaced.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np

import run_decision_exp012 as old

VERSION = "decision_exp013_v1"
METHODS, SCM_METHODS, PRIMARY = old.METHODS, old.SCM_METHODS, old.PRIMARY
GRAPH_SEEDS, QUALITIES = old.GRAPH_SEEDS, old.QUALITIES
BOOTSTRAP_SEED, REPEATS = 2026111813, 2000
SCOPE = "independent_run_confirmation"
sha, dump, csv_write, utc = old.sha, old.dump, old.csv_write, old.utc


class Sources(old.Sources):
    """Content identity is independent of a file's multiple scientific roles."""
    def add(self, path, role):
        path = project_path(self.project, path)
        if role == "evaluation" and not self.evaluation_allowed:
            raise RuntimeError("Evaluation cannot be read before frozen models are verified")
        content = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}
        previous = self.files.get(str(path))
        if previous is not None and any(previous[k] != value for k, value in content.items()):
            raise RuntimeError("Source changed during execution: " + str(path))
        roles = sorted(set((previous or {}).get("roles", [])) | {role})
        self.files[str(path)] = {**content, "role": previous["role"] if previous else role, "roles": roles}
        return path


def project_path(project, value):
    path = Path(value)
    path = (project / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(project):
        raise ValueError("Source outside project: " + str(path))
    return path


def verify_generation_lock(path, sources, protocol):
    """The externally timestamped freeze must precede extraction/generation."""
    lock = sources.json(path, "freeze")
    if lock.get("protocol_sha256") != sha(protocol):
        raise ValueError("Protocol differs from the before-generation lock")
    files = lock["files"]
    if isinstance(files, dict):
        files = [{"path": p, "sha256": v if isinstance(v, str) else v["sha256"],
                  **({} if isinstance(v, str) else {"bytes": v.get("bytes")})} for p, v in files.items()]
    if not files:
        raise ValueError("Before-generation lock has no frozen files")
    for row in files:
        p = sources.add(project_path(sources.project, row["path"]), "freeze")
        if sha(p) != row["sha256"] or (row.get("bytes") is not None and p.stat().st_size != row["bytes"]):
            raise ValueError("Before-generation frozen source changed: " + str(p))
    if not lock.get("locked_utc"):
        raise ValueError("Before-generation lock lacks its UTC timestamp")
    return lock


def load_frozen_models(project, prior, sources, out):
    """Hash every original fit-lock entry; read the seven finished fits only."""
    lock_path = prior / "fit_lock_before_evaluation.json"
    lock = sources.json(lock_path, "frozen_model")
    if (lock["primary"] != PRIMARY or lock["training_conditions"] != 7 or
            not lock["all_training_models_finished_before_evaluation"] or lock["evaluation_arrays_loaded"]):
        raise ValueError("Unexpected EXP-012 training lock")
    if len(lock["artifact_sha256"]) != 42:
        raise ValueError("Expected all 42 frozen EXP-012 training artifacts")
    for relative, digest in lock["artifact_sha256"].items():
        p = project_path(prior, relative)
        if sha(sources.add(p, "frozen_model")) != digest:
            raise ValueError("EXP-012 frozen training artifact changed: " + str(p))
    for absolute, digest in lock["source_sha256"].items():
        p = project_path(project, absolute)
        if sha(sources.add(p, "frozen_training_source")) != digest:
            raise ValueError("EXP-012 frozen training source changed: " + str(p))
    fitted, models = {}, []
    for key in ["tep"] + [(s, q) for s in GRAPH_SEEDS for q in QUALITIES]:
        relative = Path("tep") if key == "tep" else Path("scm") / f"seed_{key[0]}" / key[1]
        src, dest = prior / "training" / relative, out / "training" / relative
        dest.mkdir(parents=True)
        model = sources.json(src / "model.json", "frozen_model")
        legacy = sources.json(src / "legacy_model.json", "frozen_model")
        if not all(v["success"] for v in model["optimization"].values()):
            raise ValueError("A frozen model's optimizer did not converge")
        for name in ("model.json", "legacy_model.json"):
            shutil.copyfile(src / name, dest / name)
            models.append({"path": str(src / name), "copied_to": str(dest / name), "sha256": sha(src / name)})
        if key == "tep":
            p = project / "outputs/reliability_v1/reference_bank.npz"
            bank = sources.npz(p, "frozen_training_source")
            v1lock = sources.json(project / "outputs/reliability_v1/selection_lock_before_test.json", "frozen_training_source")
            if sha(p) != v1lock["artifact_sha256"]["reference_bank.npz"] or bank["X"].shape != (1157, 41):
                raise ValueError("Original TEP training reference bank differs")
        else:
            training = sources.npz(project / "outputs/reliability_confirmation_v1/scm" / f"seed_{key[0]}" / "training_and_models.npz", "frozen_training_source")
            bank = {"X": training["train_x"], "y": training["train_y"], "means": training[f"mu_{key[1]}"][0],
                    "variances": training[f"var_{key[1]}"][0], "oof_terms": training[f"oof_terms_{key[1]}"]}
        fitted[key] = bank, model, legacy
    result = {"locked_utc": utc(), "primary": PRIMARY, "no_refitting": True, "models": models,
              "prior_fit_lock_sha256": sha(lock_path), "training_conditions": 7,
              "evaluation_arrays_loaded": False, "all_prior_fit_artifacts_and_sources_verified": True}
    dump(out / "frozen_models_before_evaluation.json", result)
    return fitted, result


def records(path, sources, role):
    p = sources.add(path, role)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


def audit_tep_records(prior, current, protocol, extraction):
    expected_old = {(f, r) for f in range(1, 29) for r in range(1, 101)}
    old_positions = [(int(r["fault_id"]), int(r["run_id"])) for r in prior]
    old_seeds = [int(r["seed"]) for r in prior]
    if len(prior) != 2800 or set(old_positions) != expected_old or len(set(old_seeds)) != 2800:
        raise ValueError("Prior TEP manifest union is not the frozen 2800 unique runs")
    expected_new = {(f, r) for f in range(1, 29) for r in range(101, 121)}
    positions = [(int(r["fault_id"]), int(r["run_id"])) for r in current]
    seeds = [int(r["seed"]) for r in current]
    if len(current) != 560 or set(positions) != expected_new:
        raise ValueError("TEP confirmation must account for exactly Run101--120 x28")
    if (set(positions) & set(old_positions) or set(seeds) & set(old_seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("TEP actual seed or position collision; no replacement permitted")
    if (set(protocol["fault_ids"]) != set(range(1, 29)) or
            set(protocol["requested_run_ids_per_fault"]) != set(range(101, 121)) or
            protocol["window_zero_based_rows"] != [600, 700] or protocol["columns_zero_based"] != list(range(1, 42)) or
            protocol["mode"] != 1 or protocol["magnitude_percent"] != 100 or
            not extraction["all_requested_runs_accounted_for"]):
        raise ValueError("Unexpected TEP extraction protocol or incomplete manifest")
    accepted, excluded = [], []
    allowed_exclusions = {"run_ended_before_complete_fixed_window", "fixed_timestamp_grid_mismatch", "nonfinite_fixed_window_values"}
    for row in sorted(current, key=lambda r: (r["fault_id"], r["run_id"])):
        if row["status"] == "excluded":
            if row.get("reason") not in allowed_exclusions:
                raise ValueError("Unexpected TEP exclusion reason")
            excluded.append(row)
        elif row["status"] == "included":
            if (row["mode"] != 1 or row["magnitude_percent"] != 100 or
                    row["raw_row_interval_zero_based"] != [600, 700] or
                    row["measurement_column_indices_zero_based"] != list(range(1, 42))):
                raise ValueError("Unexpected TEP included-record metadata")
            accepted.append(row)
        else:
            raise ValueError("Unknown TEP record status")
    counts = Counter(int(row["fault_id"]) for row in accepted)
    if any(counts[c] == 0 for c in range(1, 29)):
        raise ValueError("At least one TEP class has no complete confirmation window")
    audit = {"requested": 560, "accepted": len(accepted), "excluded": excluded,
             "counts_by_fault": dict(sorted(counts.items())), "prior_records": 2800, "prior_unique_actual_seeds": 2800,
             "actual_seeds_all_requests_unique_and_disjoint": True, "source_positions_disjoint": True,
             "no_replacements": True, "all_rows_partition": "confirmation", "extractor_split_ignored": True}
    return accepted, audit


def load_tep_confirmation(project, directory, sources):
    old_records = []
    for name in ("mode1_minimal_v1", "mode1_confirmation_v1", "mode1_confirmation_v2"):
        old_records.extend(records(project / "data/tep" / name / "run_manifest.jsonl", sources, "prior_seed_metadata"))
    current = records(directory / "run_manifest.jsonl", sources, "evaluation")
    protocol = sources.json(directory / "protocol_frozen_before_extraction.json", "evaluation")
    extraction = sources.json(directory / "extraction_summary.json", "evaluation")
    accepted, audit = audit_tep_records(old_records, current, protocol, extraction)
    features, metadata = [], []
    for index, row in enumerate(accepted):
        path = project_path(directory, row["npz_file"])
        raw = sources.npz(path, "evaluation")
        if sha(path) != row["npz_sha256"]:
            raise ValueError("New TEP raw-window archive checksum differs")
        x, window = raw["mean_measurements"], raw["measurements"]
        if window.shape != (100, 41) or x.shape != (41,) or not np.isfinite(window).all():
            raise ValueError("Invalid TEP confirmation window")
        np.testing.assert_array_equal(x, window.mean(axis=0))
        np.testing.assert_allclose(raw["time_hours"], np.arange(600, 700) * .05, rtol=0, atol=1e-8)
        digest = hashlib.sha256(np.asarray(window, dtype=np.float64).tobytes(order="C")).hexdigest()
        if digest != row["measurements_float64_c_order_sha256"]:
            raise ValueError("New TEP measurement content checksum differs")
        features.append(x)
        metadata.append({**row, "original_row": index, "partition": "confirmation",
                         "extractor_original_partition_ignored": row["split"]})
    data = {"X": np.stack(features), "y": np.array([r["fault_id"] - 1 for r in metadata], int),
            "seed": np.array([r["seed"] for r in metadata], np.uint64),
            "run_id": np.array([r["run_id"] for r in metadata], int), "original_rows": np.arange(len(metadata))}
    inventory = {"fault_id": np.array([r["fault_id"] for r in old_records], int),
                 "run_id": np.array([r["run_id"] for r in old_records], int),
                 "seed": np.array([r["seed"] for r in old_records], np.uint64)}
    return data, metadata, audit, inventory


def derived_seed(graph_seed):
    return int(np.random.SeedSequence([BOOTSTRAP_SEED, int(graph_seed)]).generate_state(1, dtype=np.uint64)[0])


def validate_scm(states, source):
    mask, obs = states["mask"], states["observed_x"]
    rows, state_y, source_y = states["source_rows"], states["source_y"], source["y"]
    if mask.dtype != bool or mask.shape != (640, 12) or source["x"].shape != (320, 12):
        raise ValueError("EXP-013 SCM requires 320 runs and 640 shared states")
    np.testing.assert_array_equal(np.bincount(source_y, minlength=4), 80)
    np.testing.assert_array_equal(rows, source["source_rows"])
    np.testing.assert_array_equal(mask, source["masks"])
    np.testing.assert_array_equal(state_y, source_y[rows])
    np.testing.assert_array_equal(np.bincount(rows, minlength=320), 2)
    budgets, counts = np.unique(mask.sum(axis=1), return_counts=True)
    np.testing.assert_array_equal(budgets, [0, 1, 2, 4, 8])
    np.testing.assert_array_equal(counts, 128)
    np.testing.assert_array_equal(obs[mask], source["x"][rows][mask])
    if not np.isnan(obs[~mask]).all() or not np.isfinite(obs[mask]).all():
        raise ValueError("SCM hidden query values exposed")
    oracle = states["oracle_gain"]
    if not np.isnan(oracle[mask]).all() or not np.isfinite(oracle[~mask]).all():
        raise ValueError("Invalid conditional oracle candidates")
    np.testing.assert_allclose(np.exp(states["logq"]).sum(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(states["true_conditional_class_posterior"].sum(axis=1), 1, atol=1e-12)


def validate_scm_source(source, graph_seed):
    import scm_generate as scm
    y, seeds = source["y"], source["run_seeds"]
    if source["trajectories"].shape != (320, 96, 12) or not np.isfinite(source["trajectories"]).all():
        raise ValueError("Invalid SCM confirmation trajectories")
    np.testing.assert_array_equal(y, np.repeat(np.arange(4), 80))
    expected = np.array([scm.child_seed(graph_seed, 1301, c, r) for c in range(4) for r in range(80)], np.uint64)
    np.testing.assert_array_equal(seeds, expected)
    np.testing.assert_array_equal(source["x"], source["trajectories"][:, 64:].mean(axis=1))
    np.testing.assert_array_equal(source["source_rows"], np.repeat(np.arange(320), 2))
    expected_masks = np.zeros((640, 12), bool)
    expected_mask_seeds = []
    for row in range(320):
        for slot in range(2):
            seed = scm.child_seed(graph_seed, 1302, row, slot)
            expected_mask_seeds.append(seed)
            budget = (0, 1, 2, 4, 8)[(row + 2 * slot) % 5]
            expected_masks[2 * row + slot, np.random.default_rng(seed).choice(12, budget, replace=False)] = True
    np.testing.assert_array_equal(source["mask_seeds"], np.asarray(expected_mask_seeds, np.uint64))
    np.testing.assert_array_equal(source["masks"], expected_masks)


def verify_scm_generation(directory, sources, generation_lock, protocol, out):
    """Audit completed source generation before computing any method score."""
    def read(name):
        return sources.json(directory / name, "evaluation_provenance")
    before, after, completed = (read(name) for name in (
        "generation_manifest_before.json", "source_manifest_after.json", "completion.json"))
    if (before["root_freeze_lock_sha256"] != sha(generation_lock) or before["protocol_sha256"] != sha(protocol) or
            before["new_trajectories_generated"] or before["methods_evaluated"]):
        raise ValueError("SCM generation does not correspond to the before-data freeze")
    if (completed["status"] != "completed" or not completed["all_inputs_unchanged"] or
            not completed["all_seed_independence_checks_passed"] or completed["models_fitted"] != 0 or
            completed["method_scores_computed"] or not after["all_inputs_unchanged"]):
        raise ValueError("SCM source generation failed its completion checks")
    conditions = {(r["graph_seed"], r["quality"]): r for r in completed["conditions"]}
    if len(completed["conditions"]) != 6 or set(conditions) != {(s, q) for s in GRAPH_SEEDS for q in QUALITIES}:
        raise ValueError("SCM generator did not complete all six prespecified conditions")
    expected_before = {r["path"]: (r["sha256"], r["bytes"]) for r in before["files"]}
    expected_after = {r["path"]: (r["sha256"], r["bytes"]) for r in after["files"]}
    if expected_before != expected_after:
        raise ValueError("SCM generator source manifest changed")
    for row in after["files"]:
        path = sources.add(project_path(sources.project, row["path"]), "evaluation_provenance")
        if sha(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise ValueError("SCM generator input changed")
    artifacts = read("artifact_sha256.json")
    for relative, digest in artifacts.items():
        path = sources.add(project_path(directory, relative), "evaluation_provenance")
        if sha(path) != digest:
            raise ValueError("Generated SCM artifact changed: " + str(path))
    independence = read("seed_independence.json")
    if not independence["passed"] or not all(independence["checks"].values()):
        raise ValueError("SCM source seeds failed their isolation check")
    if (independence["state_namespace"] != 1301 or independence["mask_namespace"] != 1302 or
            independence["runs_per_class"] != 80 or tuple(independence["graph_seeds"]) != GRAPH_SEEDS):
        raise ValueError("SCM source generator used a different namespace or size")
    inventory = sources.npz(directory / "old_seed_inventory.npz", "evaluation_provenance")["run_seeds"]
    inventoried = set()
    for row in independence["old_source_files"]:
        path = sources.add(project_path(sources.project, row["path"]), "prior_seed_metadata")
        if sha(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise ValueError("Old SCM seed source differs")
        # Only allowlisted seed arrays are read from older data archives.
        with np.load(path, allow_pickle=False) as archive:
            for name, count in row["seed_array_counts"].items():
                if name != "run_seeds" and not name.endswith("_run_seeds"):
                    raise ValueError("Non-seed array in old SCM seed inventory")
                values = archive[name]
                if values.dtype.kind not in "iu" or values.ndim != 1 or len(values) != count:
                    raise ValueError("Invalid old SCM seed array")
                inventoried.update(map(int, values))
    np.testing.assert_array_equal(inventory, np.asarray(sorted(inventoried), np.uint64))
    runs, masks = [], []
    audit_orders = []
    copy_names = ["generation_manifest_before.json", "source_manifest_after.json", "completion.json", "seed_independence.json", "old_seed_inventory.npz", "artifact_sha256.json"]
    for seed in GRAPH_SEEDS:
        prefix = Path(f"seed_{seed}")
        source = sources.npz(directory / prefix / "independent_state_sources.npz", "evaluation")
        validate_scm_source(source, seed)
        runs.extend(map(int, source["run_seeds"]))
        masks.extend(map(int, source["mask_seeds"]))
        lockname = prefix / "integration_lock_before_method_evaluation.json"
        lock = read(lockname)
        original = sources.add(sources.project / "outputs/reliability_confirmation_v1/scm" / prefix / "integration_lock_before_state_generation.json", "frozen_training_source")
        if lock["method_scores_computed"] or lock["original_lock_sha256"] != sha(original):
            raise ValueError("SCM integration lock differs from the frozen original")
        copy_names.append(lockname)
        for quality in QUALITIES:
            auditname = prefix / f"oracle_audit_{quality}.json"
            audit = read(auditname)
            if not audit["passed"] or sha(directory / auditname) != lock["audit_sha256"][quality]:
                raise ValueError("New SCM oracle integration audit failed or changed")
            copy_names.append(auditname)
            item, olditem = lock["qualities"][quality], conditions[(seed, quality)]
            for key in ("old_amplitude_nodes", "old_noise_nodes", "selected_amplitude_nodes", "selected_noise_nodes"):
                if audit[key] != item[key]:
                    raise ValueError("SCM integration audit and lock disagree")
            if (olditem["source_runs"] != 320 or olditem["states"] != 640 or
                    olditem["source_class_counts"] != [80] * 4 or
                    olditem["budget_counts"] != {str(b): 128 for b in (0, 1, 2, 4, 8)} or
                    olditem["oracle_amplitude_nodes"] != item["selected_amplitude_nodes"] or
                    olditem["oracle_noise_nodes"] != item["selected_noise_nodes"]):
                raise ValueError("SCM completion counts or integration orders disagree")
            audit_orders.append({"graph_seed": seed, "quality": quality, **item})
    checks = {"new_trajectory_seeds_unique": len(set(runs)) == len(runs),
              "new_mask_seeds_unique": len(set(masks)) == len(masks),
              "new_trajectory_seeds_disjoint_from_all_old_scm": not bool(set(runs) & inventoried),
              "new_mask_seeds_disjoint_from_old_trajectory_seeds": not bool(set(masks) & inventoried),
              "new_trajectory_and_mask_seeds_disjoint": not bool(set(runs) & set(masks))}
    if (not all(checks.values()) or checks != independence["checks"] or len(runs) != 960 or len(masks) != 1920 or
            independence["old_unique_trajectory_seeds"] != len(inventoried) or
            independence["new_trajectory_seeds"] != len(runs) or independence["new_mask_seeds"] != len(masks)):
        raise ValueError("SCM seed inventory differs from actual generated arrays")
    for relative in copy_names:
        destination = out / "scm/generation_records" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directory / relative, destination)
    result = {"generator_directory": str(directory), "passed": True, "generation_lock_sha256": sha(generation_lock),
              "source_manifest_unchanged": True, "seed_checks_recomputed": checks, "oracle_orders": audit_orders,
              "old_unique_trajectory_seeds": len(inventoried), "new_unique_sources": len(runs), "new_mask_seeds": len(masks),
              "models_fitted": 0, "method_scores_computed_before_driver": False}
    dump(out / "scm_generation_verified.json", result)
    return result


def macro_perturbed(conditions, distributions):
    selected = [r for r in conditions if r["quality"] == "perturbed"]
    if {r["graph_seed"] for r in selected} != set(GRAPH_SEEDS) or len(selected) != 3:
        raise ValueError("Expected the three prespecified perturbed graphs")
    summary, saved, comparisons = {}, {}, {}
    for method in SCM_METHODS:
        summary[method] = {}
        for metric in old.SCM_METRICS:
            point = np.mean([r["summary"][method][metric]["mean"] for r in selected])
            draws = np.mean([distributions[(r["graph_seed"], "perturbed")][method + "__" + metric] for r in selected], axis=0)
            summary[method][metric] = old.interval(point, draws)
            saved[method + "__" + metric] = draws
    for method in SCM_METHODS:
        if method == PRIMARY:
            continue
        comparisons[method] = {}
        for metric in old.SCM_METRICS:
            delta = summary[PRIMARY][metric]["mean"] - summary[method][metric]["mean"]
            diff = saved[PRIMARY + "__" + metric] - saved[method + "__" + metric]
            comparisons[method][metric] = old.interval(delta, diff)
            saved["joint_minus_" + method + "__" + metric] = diff
    return {"scope": SCOPE, "graph_seeds": GRAPH_SEEDS, "quality": "perturbed", "summary": summary,
            "comparisons": comparisons, "seed": BOOTSTRAP_SEED, "resamples": REPEATS,
            "direction": "joint_gate minus comparator", "aggregation": "equal mean of three graph-level metrics; RMSE averaged after each graph square root",
            "bootstrap": "independent graph substreams; within graph class-stratified source-run clusters retain both states",
            "graph_substream_seeds": {str(s): derived_seed(s) for s in GRAPH_SEEDS}}, saved


def evaluate_scm(out, source_dir, fitted, sources, device):
    conditions, all_draws, state_rows, candidate_rows = [], {}, [], []
    for seed in GRAPH_SEEDS:
        src, dst = source_dir / f"seed_{seed}", out / f"seed_{seed}"
        dst.mkdir(parents=True)
        source = sources.npz(src / "independent_state_sources.npz", "evaluation")
        validate_scm_source(source, seed)
        np.savez_compressed(dst / "original_state_sources.npz", **source)
        indices, edges = old.draw_runs(source["y"], repeats=REPEATS, seed=derived_seed(seed))
        for quality in QUALITIES:
            states = sources.npz(src / f"shared_states_{quality}.npz", "evaluation")
            validate_scm(states, source)
            bank, model, legacy = fitted[(seed, quality)]
            logq, obs, mask = (states[k] for k in ("logq", "observed_x", "mask"))
            terms = old.core.likelihood_terms(source["x"][states["source_rows"]], bank["means"], bank["variances"])
            np.testing.assert_allclose(logq, old.core.log_softmax((terms * mask[:, None, :]).sum(axis=2)), rtol=1e-10, atol=1e-9)
            h = old.weight.class_conditional_gains(logq, obs, mask, bank, device=device, h=.5, kappa=8)
            masses, alpha = old.all_weights(logq, obs, mask, bank, model, legacy)
            masses["true_weight_probe"] = states["true_conditional_class_posterior"].copy()
            alpha.update(q=np.zeros(len(mask)), neighbor=np.ones(len(mask)))
            scores = {m: old.weight.weighted_scores(h, masses[m], mask) for m in SCM_METHODS}
            original_q = old.core.scores(logq, obs, mask, bank, bandwidth=.5, kappa=8, device=device)
            np.testing.assert_allclose(scores["q"][~mask], original_q[~mask], rtol=1e-9, atol=1e-9)
            values, allowed = old.scm_measurements(states, scores, masses)
            summary, paired, draws = old.scm_bootstrap(values, states["source_rows"], source["y"], states["source_y"], indices, edges)
            paired.update(seed=BOOTSTRAP_SEED, graph_substream_seed=derived_seed(seed), scope=SCOPE)
            all_draws[(seed, quality)] = draws
            for method in SCM_METHODS:
                a = np.asarray(alpha.get(method, np.full(len(mask), np.nan)))
                finite = a[np.isfinite(a)]
                summary[method]["alpha"] = {"mean": float(finite.mean()), "p10_p50_p90": np.quantile(finite, [.1, .5, .9]).tolist()} if len(finite) else None
            arrays = {**states, "score_ccg": original_q, "H": h, "stop_allowed": allowed,
                **{f"weight_{m}": masses[m] for m in SCM_METHODS}, **{f"score_{m}": scores[m] for m in SCM_METHODS},
                **{f"alpha_{m}": np.asarray(alpha.get(m, np.full(len(mask), np.nan))) for m in SCM_METHODS},
                **{f"metric_{m}__{k}": v for m, body in values.items() for k, v in body.items()}}
            np.savez_compressed(dst / f"state_results_{quality}.npz", **arrays)
            np.savez_compressed(dst / f"bootstrap_{quality}.npz", **draws)
            dump(dst / f"summary_{quality}.json", summary)
            dump(dst / f"paired_bootstrap_{quality}.json", paired)
            condition = {"graph_seed": seed, "quality": quality, "source_runs": len(source["y"]), "states": len(mask),
                         "stop_allowed_states": int(allowed.sum()), "summary": summary, "bootstrap": paired,
                         "q_reproduction_max_absolute_error": float(np.max(np.abs(scores["q"][~mask] - original_q[~mask])))}
            conditions.append(condition)
            for i in range(len(mask)):
                for method in SCM_METHODS:
                    state_rows.append({"graph_seed": seed, "quality": quality, "state": i, "source_run": int(states["source_rows"][i]),
                        "class": int(states["source_y"][i]), "budget": int(mask[i].sum()), "stop_allowed": bool(allowed[i]), "method": method,
                        **{k: v[i] for k, v in values[method].items()}, "alpha": arrays[f"alpha_{method}"][i]})
                for j in np.flatnonzero(~mask[i]):
                    candidate_rows.append({"graph_seed": seed, "quality": quality, "state": i, "source_run": int(states["source_rows"][i]),
                        "class": int(states["source_y"][i]), "budget": int(mask[i].sum()), "channel": int(j), "oracle_gain": states["oracle_gain"][i, j],
                        **{f"H_class_{c}": h[i, c, j] for c in range(h.shape[1])}, **{f"score_{m}": scores[m][i, j] for m in SCM_METHODS}})
            print(json.dumps({"stage": "scm_confirmation", "graph_seed": seed, "quality": quality}), flush=True)
    macro, draws = macro_perturbed(conditions, all_draws)
    dump(out / "macro_perturbed.json", macro)
    np.savez_compressed(out / "macro_perturbed_draws.npz", **draws)
    dump(out / "summary.json", {"scope": SCOPE, "conditions": conditions, "macro_perturbed": macro})
    csv_write(out / "state_method_metrics.csv", state_rows)
    csv_write(out / "candidate_scores.csv", candidate_rows)
    return {"conditions": 6, "unique_source_runs": 960, "states_across_conditions": 3840,
            "state_method_rows": len(state_rows), "candidate_rows": len(candidate_rows), "no_refitting": True}


def confirmation_summaries(rolls, indices, edges):
    rows, summary, paired, draws = old.tep_metrics(rolls, indices, edges)
    for row in rows:
        row["split"] = "confirmation"
    paired.update(seed=BOOTSTRAP_SEED, scope=SCOPE)
    stopping, stopdraws, perrun = old.tep_stopping(rolls, indices, edges)
    stopping.update(seed=BOOTSTRAP_SEED, scope=SCOPE + "; per-method exact-cost accounting, descriptive only, no new deployment policy")
    return rows, summary, paired, draws, stopping, stopdraws, perrun


def evaluate_tep(out, project, directory, fitted, sources, device):
    out.mkdir(parents=True)
    data, metadata, audit, inventory = load_tep_confirmation(project, directory, sources)
    np.savez_compressed(out / "confirmation_arrays.npz", **data)
    np.savez_compressed(out / "prior_run_inventory.npz", **inventory)
    shutil.copyfile(directory / "run_manifest.jsonl", out / "request_manifest.jsonl")
    dump(out / "source_rows.json", metadata)
    dump(out / "input_audit.json", audit)
    bank, model, legacy = fitted
    x = (data["X"] - bank["scaler_mean"]) / bank["scaler_scale"]
    rolls = {}
    for method in METHODS:
        roll = old.rollout(x, data["y"], data["original_rows"], bank, model, legacy, method, device)
        roll["source_seeds"] = data["seed"]
        np.savez_compressed(out / (method + ".npz"), **roll)
        rolls[method] = roll
        np.testing.assert_allclose(roll["logp_full41"], rolls["q"]["logp_full41"], rtol=1e-10, atol=1e-9)
        print(json.dumps({"stage": "tep_confirmation", "method": method, "seconds": float(roll["elapsed_seconds"])}), flush=True)
    indices, edges = old.draw_runs(data["y"], repeats=REPEATS, seed=BOOTSTRAP_SEED)
    rows, summary, paired, draws, stopping, stopdraws, perrun = confirmation_summaries(rolls, indices, edges)
    for name, body in (("metrics_full", rows), ("summary", summary), ("paired_bootstrap", paired), ("stopping_summary", stopping)):
        dump(out / (name + ".json"), body)
    csv_write(out / "metrics.csv", rows)
    np.savez_compressed(out / "paired_bootstrap_draws.npz", **draws)
    np.savez_compressed(out / "stopping_bootstrap_draws.npz", **stopdraws)
    np.savez_compressed(out / "stopping_per_run.npz", **perrun)
    return {"requested": 560, "runs": len(data["y"]), "excluded": len(audit["excluded"]), "methods": 8,
            "budget_metric_rows": len(rows), "same_full41_endpoint": True, "old_seed_disjoint": True, "no_replacements": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "output-dir", "protocol-file", "pre-evaluation-lock", "scm-source-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tep-source-dir", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    started = time.perf_counter()
    project = args.project_root.resolve()
    out = project_path(project, args.output_dir)
    if out == project or out.exists():
        raise ValueError("Use a fresh experiment output directory inside the project")
    protocol = project_path(project, args.protocol_file)
    generation_lock = project_path(project, args.pre_evaluation_lock)
    scm_source = project_path(project, args.scm_source_dir)
    tep_source = project_path(project, args.tep_source_dir or "data/tep/mode1_confirmation_exp013")
    out.mkdir(parents=True)
    sources = Sources(project)
    frozen = verify_generation_lock(generation_lock, sources, protocol)
    shutil.copyfile(generation_lock, out / "before_generation_lock.json")
    sources.add(protocol, "protocol")
    shutil.copyfile(protocol, out / "protocol_frozen_before_run.md")
    code = [Path(__file__).resolve(), Path(old.__file__).resolve(), Path(old.core.__file__).resolve(),
            Path(old.weight.__file__).resolve(), Path(old.decision.__file__).resolve()]
    code += [Path(__file__).parent / name for name in ("test_decision_exp013.py", "scm_generate.py", "validate_shared_state_gain.py", "generate_decision_exp013_scm.py")]
    (out / "code_frozen_before_run").mkdir()
    for path in code:
        sources.add(path, "code")
        shutil.copyfile(path, out / "code_frozen_before_run" / path.name)
    environment = {"python": platform.python_version(), "numpy": np.__version__, "device": args.device, "threads": 2}
    from threadpoolctl import threadpool_info, threadpool_limits
    thread_limit = threadpool_limits(limits=2)
    environment["threadpools_at_start"] = threadpool_info()
    if args.device not in ("cpu", "numpy"):
        import torch
        torch.set_num_threads(2)
        environment.update(torch=torch.__version__, cuda_runtime=torch.version.cuda)
        if args.device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(.3, args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
            environment["cuda_memory_free_before_bytes"] = torch.cuda.mem_get_info(args.device)[0]
    dump(out / "configuration_frozen_before_run.json", {"version": VERSION, "started_utc": utc(), "primary": PRIMARY,
        "methods": METHODS, "scm_methods": SCM_METHODS, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": REPEATS,
        "scope": SCOPE, "no_refitting": True, "h": .5, "kappa": 8, "negative_tolerance": old.TOLERANCE,
        "scm_source_dir": str(scm_source), "tep_source_dir": str(tep_source),
        "prior_experiment_dir": str(project / "outputs/reliability_decision_exp012/experiment"),
        "generation_lock_sha256": sha(generation_lock), "generation_locked_utc": frozen["locked_utc"], "environment": environment})
    fitted, model_lock = load_frozen_models(project, project / "outputs/reliability_decision_exp012/experiment", sources, out)
    sources.verify()
    dump(out / "source_manifest_before_evaluation.json", {"files": list(sources.files.values())})
    sources.evaluation_allowed = True
    generator_checks = verify_scm_generation(scm_source, sources, generation_lock, protocol, out)
    scm_checks = evaluate_scm(out / "scm", scm_source, fitted, sources, args.device)
    tep_checks = evaluate_tep(out / "tep/confirmation", project, tep_source, fitted["tep"], sources, args.device)
    dump(out / "source_manifest_before_final_check.json", {"files": list(sources.files.values())})
    sources.verify()
    dump(out / "source_manifest_after.json", {"source_unchanged": True, "files": list(sources.files.values())})
    if args.device.startswith("cuda"):
        environment["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
        environment["cuda_memory_free_after_bytes"] = torch.cuda.mem_get_info(args.device)[0]
    dump(out / "environment.json", environment)
    dump(out / "checks.json", {"scm": scm_checks, "scm_generation": generator_checks, "tep": tep_checks, "sources_unchanged": True,
        "original_training_banks_and_models_loaded_without_refit": True, "no_development_result_selection": True,
        "generation_lock_sha256": sha(generation_lock), "prior_fit_lock_sha256": model_lock["prior_fit_lock_sha256"]})
    dump(out / "completion.json", {"version": VERSION, "status": "completed", "completed_utc": utc(),
        "seconds": time.perf_counter() - started, "primary": PRIMARY, "scm": scm_checks, "tep": tep_checks,
        "scope": SCOPE, "source_files": len(sources.files)})
    dump(out / "artifact_sha256.json", {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})


if __name__ == "__main__":
    main()
