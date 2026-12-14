#!/usr/bin/env python3
"""DGR-003: frozen-checkpoint comparison on the existing confirmation cohort, server only.

No fitting or parameter selection occurs here. EXP-013 Run101--120 contains
560 source runs already evaluated with earlier methods. This is a frozen-baseline
addition to that existing independent-source confirmation cohort, not a newly
unopened blind test. All intervals condition on the frozen model, bank and masks.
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

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from data_adapter import network_features, masked_state_mse
from direct_gain_model import DirectGainRegressor, legal_argmax

BUDGETS = np.array([0, 1, 2, 4, 8, 12, 16])
METHODS = ["direct_gain_regression", "CCG", "Global_OOF"]
MASK_SEED = 2026111908
N_RUNS = 560
BOOTSTRAP_SEED = 2026111909
REPEATS = 2000


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")


def csv_write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(safe(rows))


class Inputs:
    def __init__(self, project):
        self.project = project.resolve()
        self.files = {}

    def add(self, path, role):
        path = Path(path).resolve()
        if not path.is_relative_to(self.project):
            raise ValueError("Input escapes authorized project: " + str(path))
        record = {"path": str(path), "sha256": sha(path),
                  "bytes": path.stat().st_size, "role": role}
        if str(path) in self.files and self.files[str(path)] != record:
            raise RuntimeError("Input changed during evaluation: " + str(path))
        self.files[str(path)] = record
        return path

    def json(self, path, role):
        return json.loads(self.add(path, role).read_text(encoding="utf-8-sig"))

    def npz(self, path, role):
        with np.load(self.add(path, role), allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}

    def verify(self):
        for record in list(self.files.values()):
            self.add(record["path"], record["role"])


def assert_passed(report, label):
    if not (report.get("status") == "PASS" or report.get("boundary_pass") is True
            or report.get("all_checks_passed") is True):
        raise RuntimeError(label + " does not explicitly pass")


def bound_hash(lock, names, path):
    """Read a named digest or an explicit artifact mapping in a fit lock."""
    for name in names:
        value = lock.get(name)
        if isinstance(value, str) and len(value) == 64:
            return value
        if isinstance(value, dict):
            for label, digest in value.items():
                if Path(label).name == path.name and isinstance(digest, str):
                    return digest
    for key in ("artifact_sha256", "artifacts", "source_sha256", "checkpoint"):
        mapping = lock.get(key, {})
        if isinstance(mapping, dict):
            if Path(mapping.get("path", "")).name == path.name and "sha256" in mapping:
                return mapping["sha256"]
            for label, value in mapping.items():
                if Path(label).name == path.name:
                    if isinstance(value, str):
                        return value
                    if isinstance(value, dict):
                        return value.get("sha256")
    return None


def posterior_from_observed(observed, mask, bank, core):
    """Inference signature deliberately excludes labels and unread values."""
    if not np.isnan(observed[~mask]).all() or not np.isfinite(observed[mask]).all():
        raise ValueError("Observation boundary must hide unread values")
    terms = core.likelihood_terms(np.where(mask, observed, 0.),
                                  bank["means"], bank["variances"])
    return core.log_softmax(np.where(mask[:, None, :], terms, 0.).sum(axis=2)
                            - np.log(bank["means"].shape[0]))


def statistics(output, mse, gains, chosen, qmax, labels, source, budget):
    """Mean candidates, then equal budgets/runs within class, equal classes.

    Bootstrap sampling is of source runs within each fault class. All budgets,
    methods and metric contrasts use identical run multiplicities. Confidence
    strata condition the original fixed weights and are exploratory only.
    """
    n, k, m = len(labels), len(BUDGETS), len(METHODS)
    counts = np.bincount(labels, minlength=28)
    np.testing.assert_array_equal(np.unique(labels), np.arange(28))
    fixed_weight = np.broadcast_to((1. / (28 * counts[labels] * k))[:, None],
                                  (n, k)).copy()
    np.testing.assert_allclose(fixed_weight.sum(), 1.)
    mse = mse.reshape(n, k, m)
    gains = gains.reshape(n, k, m)
    chosen = chosen.reshape(n, k, m)
    confidence = qmax.reshape(n, k)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = [np.flatnonzero(labels == c) for c in range(28)]
    indices = np.concatenate([rng.choice(g, size=(REPEATS, len(g)), replace=True)
                              for g in groups], axis=1)
    multiplicities = np.stack([np.bincount(row, minlength=n) for row in indices])
    np.savez_compressed(output / "bootstrap_indices.npz", indices=indices,
                        class_run_counts=counts, seed=np.asarray(BOOTSTRAP_SEED))
    primary = np.broadcast_to(BUDGETS < 16, (n, k))
    scopes = {"decision_budget_lt16": primary,
              "budget_eq16": np.broadcast_to(BUDGETS == 16, (n, k)),
              "all_budgets": np.ones((n, k), dtype=bool)}
    for j, b in enumerate(BUDGETS):
        scopes["budget_" + str(b)] = np.broadcast_to(np.arange(k) == j, (n, k))
    scopes.update({"decision_low_confidence_lt0.5": primary & (confidence < .5),
                   "decision_mid_confidence_0.5_to0.95": primary & (confidence >= .5) & (confidence < .95),
                   "decision_high_confidence_ge0.95": primary & (confidence >= .95)})
    metric_rows, comparisons, coverage, draws, changes = [], [], [], {}, []
    pairs = [(0, 1), (0, 2), (1, 2)]
    for name, take in scopes.items():
        weight = fixed_weight * take
        mass = float(weight.sum())
        denominator = multiplicities @ weight.sum(axis=1)
        valid = denominator > 0
        coverage.append({"scope": name, "n_states": int(take.sum()),
                         "n_sources": int(take.any(axis=1).sum()),
                         "n_classes": int(np.unique(labels[take.any(axis=1)]).size),
                         "original_weight_mass": mass,
                         "valid_bootstrap_draws": int(valid.sum()),
                         "exploratory_confidence_stratum": "confidence" in name,
                         "weighting": "original fixed state weights conditioned on scope"})
        for metric, values in (("candidate_mse", mse), ("candidate_rmse", mse),
                               ("selected_realized_gain", gains)):
            numerator = (weight[:, :, None] * values).sum(axis=1)
            point = numerator.sum(axis=0) / mass if mass else np.full(m, np.nan)
            dist = np.divide(multiplicities @ numerator, denominator[:, None],
                             out=np.full((REPEATS, m), np.nan), where=valid[:, None])
            if metric == "candidate_rmse":
                point, dist = np.sqrt(point), np.sqrt(dist)
            draws[name + "__" + metric] = dist
            for j, method in enumerate(METHODS):
                interval = np.percentile(dist[valid, j], [2.5, 97.5]) if valid.any() else [np.nan] * 2
                metric_rows.append({"scope": name, "metric": metric, "method": method,
                                    "value": point[j], "ci95_low": interval[0], "ci95_high": interval[1],
                                    "unit": "nats_squared" if metric == "candidate_mse" else "nats"})
            for a, b in pairs:
                difference = dist[:, a] - dist[:, b]
                interval = np.percentile(difference[valid], [2.5, 97.5]) if valid.any() else [np.nan] * 2
                row = {"scope": name, "metric": metric, "method": METHODS[a],
                       "reference": METHODS[b], "difference": point[a] - point[b],
                       "ci95_low": interval[0], "ci95_high": interval[1],
                       "valid_bootstrap_draws": int(valid.sum()),
                       "prespecified_primary": name == "decision_budget_lt16"
                       and metric == "candidate_mse" and (a, b) == (0, 1)}
                if metric == "candidate_mse":
                    ok = valid & (dist[:, b] > 0)
                    relative = 100 * difference[ok] / dist[ok, b]
                    rel_interval = np.percentile(relative, [2.5, 97.5]) if ok.any() else [np.nan] * 2
                    row.update(relative_difference_percent=100 * (point[a] - point[b]) / point[b]
                               if point[b] > 0 else np.nan,
                               relative_ci95_low_percent=rel_interval[0],
                               relative_ci95_high_percent=rel_interval[1])
                comparisons.append(row)
        for a, b in pairs:
            changes.append({"scope": name, "method": METHODS[a], "reference": METHODS[b],
                            "weighted_action_disagreement": float(np.sum(weight * (chosen[:, :, a] != chosen[:, :, b])) / mass)
                            if mass else np.nan})
    for filename, rows in (("metrics.csv", metric_rows), ("paired_comparisons.csv", comparisons),
                            ("stratum_coverage.csv", coverage), ("selection_changes.csv", changes)):
        csv_write(output / filename, rows)
    np.savez_compressed(output / "bootstrap_metric_draws.npz", **draws,
                        method_names=np.asarray(METHODS))
    np.savez_compressed(output / "per_state_metrics.npz", candidate_mse=mse,
                        selected_realized_gain=gains, chosen=chosen, fixed_state_weight=fixed_weight,
                        y=labels, source=source.reshape(n, k), budget=budget.reshape(n, k),
                        maxq=confidence, method_names=np.asarray(METHODS))
    return {"metrics": metric_rows, "paired_comparisons": comparisons,
            "coverage": coverage, "selection_changes": changes,
            "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": REPEATS,
                          "method": "paired percentile bootstrap, source-run clusters within fault class",
                          "refits_model": False, "same_draws_for_all_methods_and_budgets": True}}


def run(args):
    started = time.perf_counter()
    root, project = args.root.resolve(), args.project_root.resolve()
    if platform.system() != "Linux" or not root.resolve().is_relative_to(Path(__file__).resolve().parents[3]) or not root.is_relative_to(project):
        raise RuntimeError("Numerical evaluation must run under project directory on Linux server")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no silent device fallback")
    output = root / "evaluation"
    if output.exists():
        raise FileExistsError("Evaluation directory already exists; no overwrite or automatic rerun")
    inputs = Inputs(project)
    boundary_path = args.boundary_audit or root / "audit" / "boundary.json"
    boundary = inputs.json(boundary_path, "source_dependency_boundary")
    assert_passed(boundary, "Boundary audit")
    training_root = project / "experiments" / "direct_gain_regression_development"
    assert_passed(inputs.json(training_root / "training" / "completion.json", "completed_original_training"), "Training")
    lock_path = training_root / "training" / "fit_lock.json"
    lock = inputs.json(lock_path, "original_training_fit_lock")
    checkpoint_path = inputs.add(training_root / "training" / "checkpoints" / "best_training.pt", "frozen_original_checkpoint")
    expected = bound_hash(lock, ["checkpoint_sha256", "best_checkpoint_sha256", "best_training_sha256"], checkpoint_path)
    if expected != sha(checkpoint_path):
        raise RuntimeError("Best training checkpoint is not bound by original fit lock")
    training_config_path = training_root / "configs" / "full_development_plan.json"
    training_config = inputs.json(training_config_path, "original_training_protocol")
    config_hash = bound_hash(lock, ["config_sha256", "configuration_sha256"], training_config_path)
    if config_hash != sha(training_config_path):
        raise RuntimeError("Original training config differs from original fit lock")
    config_path = root / "configs" / "confirmation_plan.json"
    config = inputs.json(config_path, "new_confirmation_protocol")
    if bound_hash(boundary, ["config_sha256"], config_path) != sha(config_path):
        raise RuntimeError("Confirmation config differs from pre-evaluation boundary audit")
    protocol = config["evaluation"]
    if protocol["mask_seed"] != MASK_SEED or protocol["bootstrap_seed"] != BOOTSTRAP_SEED or protocol["bootstrap_repeats"] != REPEATS:
        raise RuntimeError("Confirmation protocol seeds/repeats differ from predeclared constants")
    freeze = inputs.json(root / "frozen_inputs" / "masks_frozen.json", "confirmation_mask_freeze")
    mask_path = inputs.add(root / "frozen_inputs" / "masks.npy", "confirmation_shared_masks")
    mask_sha = sha(mask_path)
    if freeze["masks_sha256"] != mask_sha:
        raise RuntimeError("Frozen confirmation mask hash differs")
    np.testing.assert_array_equal(training_config["training"]["budgets"], BUDGETS)
    if "mask_sha256" in protocol and protocol["mask_sha256"] != mask_sha:
        raise RuntimeError("Confirmation protocol mask hash differs")
    for name in ("data_adapter.py", "direct_gain_model.py"):
        script_path = inputs.add(root / "scripts" / name, "unchanged_original_model_or_adapter_code")
        if lock.get("script_sha256", {}).get("scripts/" + name) != sha(script_path):
            raise RuntimeError("Model/adapter source differs from original training fit lock: " + name)
    script_path = inputs.add(root / "scripts" / "evaluate_confirmation.py", "new_confirmation_evaluation_source")
    if bound_hash(boundary, ["script_sha256"], script_path) != sha(script_path):
        raise RuntimeError("Confirmation evaluation script differs from pre-evaluation boundary audit")
    core_path = inputs.add(project / "outputs/reliability_decision_exp012/experiment/code_frozen_before_run/reliability_core.py",
                           "frozen_ccg_source_code")
    if lock.get("source_sha256", {}).get("frozen_core") != sha(core_path):
        raise RuntimeError("Frozen CCG core differs from training fit lock")
    spec = importlib.util.spec_from_file_location("frozen_exp012_dgr003_eval", core_path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    # All inference choices are locked before confirmation outcome computation.
    output.mkdir()
    dump(output / "evaluation_start_lock.json", {
        "utc": utc(), "boundary_audit_sha256": sha(boundary_path),
        "training_fit_lock_sha256": sha(lock_path), "checkpoint_sha256": sha(checkpoint_path),
        "config_sha256": sha(config_path), "training_config_sha256": sha(training_config_path),
        "mask_sha256": mask_sha,
        "evaluation_script_sha256": sha(__file__), "evaluation_has_fitting_code": False,
        "status": "FROZEN_BEFORE_CONFIRMATION_OUTCOME_COMPUTATION",
        "scope": "frozen baseline addition on existing EXP-013 Run101--120 confirmation cohort; previously evaluated by earlier methods"})
    checks = []

    def check(name, condition, **detail):
        checks.append({"name": name, "passed": bool(condition), **detail})
        if not condition:
            dump(output / "checks_failed.json", {"status": "FAIL", "checks": checks})
            raise AssertionError(name)

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.3, 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    manifest_path = project / "data" / "tep" / "mode1_confirmation_exp013" / "run_manifest.jsonl"
    inputs.add(manifest_path, "original_source_manifest")
    check("manifest_hash_matches_mask_freeze", sha(manifest_path) == freeze["manifest_sha256"])
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8-sig").splitlines() if line]
    included = [row for row in records if row["status"] == "included"]
    selected = list(enumerate(included))  # This entire manifest is the EXP-013 confirmation source set.
    check("original_560_confirmation_run_order", len(selected) == N_RUNS and
          [i for i, _ in selected] == freeze["original_rows"] and
          [row["npz_file"] for _, row in selected] == freeze["run_archive_order"])
    confirmation_path = project / "outputs/reliability_decision_exp013/experiment/tep/confirmation/confirmation_arrays.npz"
    data = inputs.npz(confirmation_path, "original_560_confirmation_arrays")
    bank_path = project / "outputs/reliability_v1/reference_bank.npz"
    if lock.get("source_sha256", {}).get("deployment_bank") != sha(bank_path):
        raise RuntimeError("Deployment bank differs from training fit lock")
    bank = inputs.npz(bank_path, "frozen_deployment_diagnoser_and_reference_bank")
    labels, seeds, rows = (np.asarray(data[key]) for key in ("y", "seed", "original_rows"))
    np.testing.assert_array_equal(labels, [row["fault_id"] - 1 for _, row in selected])
    np.testing.assert_array_equal(seeds, [row["seed"] for _, row in selected])
    np.testing.assert_array_equal(rows, [i for i, _ in selected])
    check("560_unique_sources_and_28_classes_each20", len(np.unique(seeds)) == N_RUNS and
          np.array_equal(np.bincount(labels, minlength=28), np.full(28, 20)))
    np.testing.assert_array_equal(data["run_id"], [row["run_id"] for _, row in selected])
    check("confirmation_array_shape_finite", data["X"].shape == (N_RUNS, 41) and np.isfinite(data["X"]).all())
    masks = np.load(mask_path, allow_pickle=False)
    check("mask_shape_dtype_budget", masks.shape == (N_RUNS, 7, 41) and masks.dtype == bool and
          np.array_equal(masks.sum(axis=2), np.broadcast_to(BUDGETS, (N_RUNS, 7))))
    reconstructed_masks = np.zeros_like(masks)
    mask_rng = np.random.default_rng(MASK_SEED)
    for source_index in range(N_RUNS):
        for budget_index, read_count in enumerate(BUDGETS):
            reconstructed_masks[source_index, budget_index, mask_rng.choice(41, int(read_count), replace=False)] = True
    check("masks_reproduce_label_independent_frozen_generator", np.array_equal(masks, reconstructed_masks))
    standardized = (data["X"] - bank["scaler_mean"]) / bank["scaler_scale"]
    source = np.repeat(np.arange(N_RUNS), len(BUDGETS))
    budget = np.tile(BUDGETS, N_RUNS)
    mask = masks.reshape(-1, 41)
    candidate = ~mask
    observed = np.where(mask, standardized[source], np.nan)
    logq = posterior_from_observed(observed, mask, bank, core)
    q = np.exp(logq)
    features = network_features(observed, mask, q)
    check("observed_input_isolation", np.isnan(observed[~mask]).all() and
          np.array_equal(features[:, :41][~mask], np.zeros((~mask).sum())))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = DirectGainRegressor(channels=41, classes=28, width=128, dropout=.3).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    s2 = float(checkpoint["s2"])
    check("frozen_training_scale", np.isclose(s2, training_config["training"]["s2"], rtol=0, atol=1e-15), s2=s2)
    check("network_architecture", sum(p.numel() for p in model.parameters()) == 36009,
          parameters=sum(p.numel() for p in model.parameters()))

    def predict(observed_values, *, validate=True):
        feature = network_features(observed_values, mask, q, validate_observed=validate)
        with torch.inference_mode():
            return model.gains(torch.as_tensor(feature, dtype=torch.float32, device=device), s2).cpu().numpy().astype(np.float64)

    timings = {}
    torch.cuda.synchronize()
    phase = time.perf_counter()
    direct = predict(observed)
    torch.cuda.synchronize()
    timings["direct_gain_regression_inference_seconds"] = time.perf_counter() - phase
    mutated = observed.copy()
    mutated[~mask] = np.random.default_rng(2026111909).normal(size=(~mask).sum()) * 1e10
    check("unread_values_cannot_change_network_features", np.array_equal(features,
          network_features(mutated, mask, q, validate_observed=False)))
    mutated_prediction = predict(mutated, validate=False)
    check("unread_values_cannot_change_network_predictions", np.array_equal(direct, mutated_prediction),
          max_abs_error=float(np.max(np.abs(direct - mutated_prediction))))
    predicted = {"direct_gain_regression": direct}
    for name, mode in (("CCG", "contextual"), ("Global_OOF", "global")):
        torch.cuda.synchronize()
        phase = time.perf_counter()
        predicted[name] = core.scores(logq, observed, mask, bank, mode=mode,
                                      bandwidth=.5, kappa=8, device="cuda:0", batch_size=16,
                                      dtype="float64")
        torch.cuda.synchronize()
        timings[name + "_inference_seconds"] = time.perf_counter() - phase
        print(json.dumps({"stage": "frozen_scores_complete", "method": name,
                          "states": len(source), "seconds": timings[name + "_inference_seconds"]}), flush=True)
    chosen = np.column_stack([legal_argmax(predicted[name], candidate)[0] for name in METHODS])
    check("all_actions_are_unread_candidates", candidate[np.arange(len(source))[:, None], chosen].all())
    # Diagnosis and all action choices above consume no labels or unread values.
    prediction_digest = hashlib.sha256(np.stack([predicted[name] for name in METHODS], axis=2).tobytes()).hexdigest()
    dump(output / "predictions_before_targets.json", {"utc": utc(), "method_names": METHODS,
        "predictions_sha256_array_bytes": prediction_digest, "choices_frozen": True,
        "evaluation_labels_used_for_prediction": False, "unread_measurements_used_for_prediction": False})
    terms = core.likelihood_terms(standardized[source], bank["means"], bank["variances"])
    delta = terms[np.arange(len(source)), labels[source], :] - core.logsumexp(logq[:, :, None] + terms, axis=1)
    target = np.where(candidate, delta, np.nan)
    mse = np.column_stack([masked_state_mse(predicted[name], target, candidate) for name in METHODS])
    gains = target[np.arange(len(source))[:, None], chosen]
    check("legal_targets_and_metrics_finite", np.isfinite(target[candidate]).all() and
          np.isfinite(mse).all() and np.isfinite(gains).all())
    check("signed_target_retained", (target[candidate] < 0).any(),
          negative_target_count=int((target[candidate] < 0).sum()))
    # Independently calculate selected-candidate log-posterior improvements.
    posterior_delta_errors = []
    for j in range(len(METHODS)):
        selected_terms = terms[np.arange(len(source)), :, chosen[:, j]]
        updated = core.log_softmax(logq + selected_terms)
        actual = updated[np.arange(len(source)), labels[source]] - logq[np.arange(len(source)), labels[source]]
        posterior_delta_errors.append(float(np.max(np.abs(actual - gains[:, j]))))
    check("gain_target_equals_log_posterior_improvement", max(posterior_delta_errors) < 1e-9,
          max_abs_error=max(posterior_delta_errors))
    altered_target, altered_prediction = target.copy(), direct.copy()
    altered_target[~candidate], altered_prediction[~candidate] = 1e20, -1e20
    check("candidate_loss_ignores_read_channels", np.array_equal(mse[:, 0],
          masked_state_mse(altered_prediction, altered_target, candidate)))
    probe_rows = np.array([0, 1, 4, 6, 200, 777, len(source) - 1])
    precision = {}
    for name, mode in (("CCG", "contextual"), ("Global_OOF", "global")):
        cpu = core.scores(logq[probe_rows], observed[probe_rows], mask[probe_rows], bank,
                          mode=mode, bandwidth=.5, kappa=8, device="numpy")
        legal = candidate[probe_rows]
        error = float(np.max(np.abs(cpu[legal] - predicted[name][probe_rows][legal])))
        precision[name + "_cpu_cuda_max_abs_error"] = error
        check(name + "_float64_cpu_cuda_identity", np.allclose(cpu[legal], predicted[name][probe_rows][legal],
              rtol=1e-9, atol=1e-10), max_abs_error=error)
    scores = np.stack([predicted[name] for name in METHODS], axis=2)
    np.savez_compressed(output / "shared_states_and_predictions.npz", source=source,
                        source_seeds=seeds[source], original_rows=rows[source], y=labels[source],
                        budget=budget, mask=mask, observed_x=observed, logq=logq, q=q,
                        scores=scores, candidate_mask=candidate, Delta=target,
                        chosen=chosen, candidate_mse=mse, selected_realized_gain=gains,
                        method_names=np.asarray(METHODS))
    dump(output / "source_rows.json", [{"original_row": i, **row} for i, row in selected])
    results = statistics(output, mse, gains, chosen, q.max(axis=1), labels, source, budget)
    inputs.verify()
    dump(output / "input_hashes_verified.json", {"status": "PASS", "before_after_identical": True,
         "verified_utc": utc(), "files": list(inputs.files.values())})
    dump(output / "checks.json", {"status": "PASS", "checks": checks})
    results.update({"experiment": "DGR-003", "status": "PASS",
                    "scope": "frozen baseline addition on existing EXP-013 independent-source confirmation cohort; earlier method outcomes previously examined",
                    "n_sources": N_RUNS, "n_states": len(source), "n_primary_states": int((budget < 16).sum()),
                    "n_budget16_states": int((budget == 16).sum()), "budgets": BUDGETS,
                    "method_names": METHODS, "primary_endpoint": "candidate MSE, direct_gain_regression minus CCG, t<16",
                    "weighting": "mean over legal candidates per state; equal budgets and runs within class; equal 28 classes",
                    "selected_gain_interpretation": "realized signed log-score gain on shared states; no conditional oracle",
                    "budget16_interpretation": "estimator diagnostic; proposed next action would exceed original 16-read limit",
                    "model_checkpoint_sha256": sha(checkpoint_path), "training_selected_epoch": checkpoint["epoch"],
                    "s2": s2, "mask_sha256": mask_sha, "fit_or_selection_using_confirmation": False,
                    "diagnostician_fitted_in_evaluation": False, "reference_bank_fitted_in_evaluation": False,
                    "independent_confirmation_evaluated": True, "newly_unopened_blind_test": False, "timing": timings,
                    "precision_checks": precision,
                    "target_identity_max_abs_error": max(posterior_delta_errors),
                    "runtime": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
                                "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                                "cpu_threads": 2, "cuda_memory_fraction": .3,
                                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(0)},
                    "elapsed_seconds": time.perf_counter() - started, "completed_utc": utc()})
    dump(output / "summary.json", results)
    dump(output / "completion.json", {"status": "PASS", "summary_sha256": sha(output / "summary.json"),
         "completed_utc": utc(), "all_checks_passed": True})
    print(json.dumps({"stage": "confirmation_evaluation_complete", "status": "PASS",
                      "seconds": results["elapsed_seconds"], "primary_states": results["n_primary_states"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--boundary-audit", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
