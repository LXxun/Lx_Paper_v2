#!/usr/bin/env python3
"""Fit the single frozen DGR-002 regressor on EXP-012 training states.

No development data are opened. The checkpoint and complete fit manifest are
locked before this process reports completion; evaluation is a separate stage.
Run on the authorized CUDA server only. All earlier artifacts remain read-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import socket
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

import numpy as np
import torch
from torch import nn

from data_adapter import common_network_coordinates, masked_state_mse, network_features
from direct_gain_model import DirectGainRegressor, candidate_mse_torch, legal_argmax

SEED = 2026111906
PATIENCE = 20
RELATIVE_IMPROVEMENT = 1e-5
BUDGETS = [0, 1, 2, 4, 8, 12, 16]


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def cuda_clock():
    torch.cuda.synchronize(0)
    return time.perf_counter()


def run(root, project, config_path):
    if platform.system() != "Linux" or not Path(project).resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise RuntimeError("Numerical work must run on the authorized Linux server")
    if not root.is_relative_to(project) or root == project:
        raise ValueError("An independent experiment root inside the project is required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no silent CPU fallback")
    started = time.perf_counter()
    output = root / "training"
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    original = project / "outputs/reliability_decision_exp012/experiment"
    train = original / "training/tep"
    inputs = {
        "states": train / "states.npz",
        "nested": train / "nested_arrays.npz",
        "original_model": train / "model.json",
        "original_audit": train / "audit.json",
        "deployment_bank": project / "outputs/reliability_v1/reference_bank.npz",
        "deployment_selection_lock": project / "outputs/reliability_v1/selection_lock_before_test.json",
        "frozen_core": original / "code_frozen_before_run/reliability_core.py",
        "original_configuration": original / "configuration_frozen_before_run.json",
    }
    scripts = {str(p.relative_to(root)): p for p in sorted((root / "scripts").glob("*.py"))}
    configs = {str(p.relative_to(root)): p for p in sorted((root / "configs").glob("*")) if p.is_file()}
    if not config_path.is_relative_to(root):
        raise ValueError("Training configuration must be preserved within the experiment root")
    configs[str(config_path.relative_to(root))] = config_path
    before = {role: {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
              for role, path in inputs.items()}
    scripts_before = {name: sha(path) for name, path in scripts.items()}
    configs_before = {name: sha(path) for name, path in configs.items()}
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = config["training"]
    expected = {"seed": SEED, "batch_size": 128, "max_epochs": 200,
                "learning_rate": .001, "dropout": .3, "hidden": [128, 128],
                "weight_decay": 0.0}
    for key, value in expected.items():
        if cfg[key] != value:
            raise ValueError(f"Frozen configuration mismatch for {key}: {cfg[key]} != {value}")
    dump(output / "provenance_before.json", {"sources": before, "scripts": scripts_before,
                                               "configs": configs_before, "created_utc": utc()})
    dump(output / "started.json", {"experiment": "DGR-002", "created_utc": utc(),
         "argv": sys.argv, "development_numeric_reads": False, "test_numeric_reads": False,
         "diagnostic_models_fitted": 0, "reference_models_fitted": 0,
         "provenance_sha256": sha(output / "provenance_before.json")})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.3, 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda:0")
    states, nested, bank = (read_npz(inputs[key]) for key in ("states", "nested", "deployment_bank"))
    original_model = json.loads(inputs["original_model"].read_text(encoding="utf-8"))
    selection_lock = json.loads(inputs["deployment_selection_lock"].read_text(encoding="utf-8"))
    checks = []

    def check(name, condition, **detail):
        checks.append({"name": name, "passed": bool(condition), **detail})
        if not condition:
            dump(output / "checks_failed.json", {"status": "FAIL", "checks": checks})
            raise AssertionError(name)

    def close(name, actual, expected_array, atol=1e-10, rtol=1e-10):
        difference = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected_array))))
        check(name, np.allclose(actual, expected_array, atol=atol, rtol=rtol), max_absolute_error=difference)

    check("deployment_bank_matches_original_lock",
          before["deployment_bank"]["sha256"] == selection_lock["artifact_sha256"]["reference_bank.npz"])
    n, channels = states["mask"].shape
    check("all_training_states_retained", n == 8099 and channels == 41
          and nested["source_X_native"].shape == (1157, 41))
    check("source_labels_match_frozen_bank", np.array_equal(nested["source_y"], bank["y"]))
    check("source_folds_match_frozen_bank", np.array_equal(nested["source_fold_ids"], bank["fold_ids"]))
    mask = np.asarray(states["mask"], dtype=bool)
    candidate = np.asarray(states["candidate_mask"], dtype=bool)
    target = np.asarray(states["Delta"], dtype=np.float64)
    q = np.asarray(states["q"], dtype=np.float64)
    budget = np.asarray(states["budget"], dtype=np.int64)
    source_row = np.asarray(states["source_row"], dtype=np.int64)
    labels = np.asarray(states["labels"], dtype=np.int64)
    folds = np.asarray(states["fold_id"], dtype=np.int64)
    weight = np.asarray(states["training_weight"], dtype=np.float64)
    s2 = float(original_model["s2"])
    check("mask_and_budget_definitions", np.array_equal(candidate, ~mask)
          and np.array_equal(mask.sum(axis=1), budget)
          and np.array_equal(np.unique(budget), BUDGETS))
    check("all_1157_sources_seven_states", np.array_equal(np.bincount(source_row, minlength=1157), np.full(1157, 7)))
    check("each_source_seven_original_budgets", all(np.array_equal(budget[source_row == s], BUDGETS) for s in range(1157)))
    check("state_source_labels_and_folds", np.array_equal(labels, nested["source_y"][source_row])
          and np.array_equal(folds, nested["source_fold_ids"][source_row]))
    check("all28classes", np.array_equal(np.unique(labels), np.arange(28)))
    check("legal_targets_finite_and_masked_targets_nan", np.isfinite(target[candidate]).all() and np.isnan(target[~candidate]).all())
    expected_weight = 1. / (28 * np.bincount(nested["source_y"], minlength=28)[labels] * 7)
    close("original_weights_unchanged", weight, expected_weight, atol=1e-15)
    close("original_weights_sum_one", weight.sum(), 1., atol=1e-14)
    check("frozen_s2_positive", np.isfinite(s2) and s2 > 0)
    close("original_s2_recomputed", np.dot(weight, np.square(np.where(candidate, target, 0)).sum(axis=1) / candidate.sum(axis=1)), s2, atol=1e-10)
    close("q_matches_original_logq", q, np.exp(states["logq"]), atol=1e-12)
    close("q_normalized", q.sum(axis=1), np.ones(n), atol=1e-12)
    close("source_native_reconstruction", nested["source_X_native"], bank["X"] * bank["scaler_scale"] + bank["scaler_mean"], atol=1e-12)
    network_x = common_network_coordinates(states["observed_x"], mask, folds, nested, bank)
    expected_network_x = (nested["source_X_native"][source_row] - bank["scaler_mean"]) / bank["scaler_scale"]
    close("observed_network_common_coordinates", network_x[mask], expected_network_x[mask], atol=1e-12)
    check("unread_values_nan_at_network_boundary", np.isnan(network_x[~mask]).all())
    features = network_features(network_x, mask, q)
    check("observed_only110feature_definition", features.shape == (n, 110)
          and np.array_equal(features[:, :41], np.where(mask, network_x, 0))
          and np.array_equal(features[:, 41:82], mask.astype(float))
          and np.array_equal(features[:, 82:], q) and np.isfinite(features).all())
    altered_x = network_x.copy()
    altered_x[~mask] = np.random.default_rng(SEED + 1).normal(0, 1e6, int((~mask).sum()))
    altered_features = network_features(altered_x, mask, q, validate_observed=False)
    check("unread_mutation_feature_isolation", np.array_equal(features, altered_features))
    spec = importlib.util.spec_from_file_location("frozen_exp012_dgr002", inputs["frozen_core"])
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    for f in range(5):
        index = np.flatnonzero(folds == f)
        check(f"outer{f}_fit_excludes_query_sources", np.array_equal(nested["outer_fit_mask"][f], nested["source_fold_ids"] != f))
        xx = ((nested["source_X_native"][source_row[index]] - nested["outer_scaler_mean"][f]) / nested["outer_scaler_scale"][f])
        ell = core.likelihood_terms(xx, nested["outer_means"][f], nested["outer_variances"][f])
        logq = core.log_softmax(np.where(mask[index, None, :], ell, 0).sum(axis=2) - np.log(28))
        close(f"outer{f}_posterior_original", logq, states["logq"][index])
        delta = ell[np.arange(len(index)), labels[index], :] - core.logsumexp(states["logq"][index, :, None] + ell, axis=1)
        close(f"outer{f}_signed_target_original", delta[candidate[index]], target[index][candidate[index]])
    xt = torch.as_tensor(features, dtype=torch.float32, device=device)
    yt = torch.as_tensor(target / np.sqrt(s2), dtype=torch.float32, device=device)
    mt = torch.as_tensor(candidate, dtype=torch.bool, device=device)
    wt = torch.as_tensor(weight, dtype=torch.float32, device=device)
    model = DirectGainRegressor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=0., foreach=False)
    check("linear_signed_output", isinstance(model.network[-1], nn.Linear))
    check("optimizer_only_regressor", {id(p) for group in optimizer.param_groups for p in group["params"]}
          == {id(p) for p in model.parameters()} and all(name.startswith("network.") for name, _ in model.named_parameters()))
    network_configuration = {"input": 110, "hidden": [128, 128], "activations": "ReLU", "dropout": .3,
                             "output": 41, "output_activation": "none", "dtype": "float32"}
    configuration = {"experiment": "DGR-002", "seed": SEED, "network": network_configuration,
                     "n_states": n, "n_sources": 1157, "s2": s2, "training": cfg,
                     "patience": PATIENCE, "relative_improvement": RELATIVE_IMPROVEMENT,
                     "patience_rule": "Reset only if full dropout-off training objective < significant_best * (1 - 1e-5); otherwise increment. Exact lowest objective checkpoint is saved independently.",
                     "objective": "sum original training_weight * per-state mean legal-candidate squared gain error / frozen s2",
                     "regularization_penalty": 0.0, "parameter_search": False,
                     "development_numeric_reads": False, "test_numeric_reads": False,
                     "environment": {"hostname": "anonymous", "platform": platform.platform(),
                         "python": sys.version, "executable": sys.executable, "numpy": np.__version__,
                         "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
                         "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                         "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                         "cpu_threads": 2, "device": "cuda:0", "gpu_memory_fraction": .3,
                         "deterministic_algorithms": True},
                     "parameter_count": sum(p.numel() for p in model.parameters()),
                     "source_sha256": {k: v["sha256"] for k, v in before.items()},
                     "script_sha256": scripts_before, "config_sha256": configs_before,
                     "argv": sys.argv}
    dump(output / "configuration.json", configuration)

    def predict():
        model.eval()
        with torch.inference_mode():
            return model.gains(xt, s2).cpu().numpy().astype(np.float64)

    def objective(pred):
        return float(np.dot(weight, masked_state_mse(pred, target, candidate)) / s2)

    def save(name, epoch, value):
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "s2": s2, "epoch": int(epoch), "weighted_normalized_mse": float(value),
                    "network_configuration": network_configuration, "seed": SEED,
                    "source_sha256": configuration["source_sha256"]}, checkpoints / name)

    initial_prediction = predict()
    initial_objective = objective(initial_prediction)
    check("initial_objective_finite", np.isfinite(initial_objective))
    reference_loss = masked_state_mse(initial_prediction, target, candidate)
    actual_loss = candidate_mse_torch(torch.as_tensor(initial_prediction, device=device), torch.as_tensor(target, device=device), mt).cpu().numpy()
    close("candidate_loss_float64_reference", actual_loss, reference_loss, atol=1e-10, rtol=1e-12)
    altered_prediction = initial_prediction.copy()
    altered_target = target.copy()
    altered_prediction[~candidate] = -1e20
    altered_target[~candidate] = 1e20
    altered_loss = candidate_mse_torch(torch.as_tensor(altered_prediction, device=device), torch.as_tensor(altered_target, device=device), mt).cpu().numpy()
    check("candidate_loss_ignores_observed_outputs", np.array_equal(actual_loss, altered_loss))
    save("initial.pt", 0, initial_objective)
    save("best_training.pt", 0, initial_objective)
    exact_best = significant_best = initial_objective
    best_epoch = stale = total_steps = 0
    history = [{"epoch": 0, "weighted_normalized_mse": initial_objective,
                "weighted_mse_nats2": initial_objective * s2, "regularization_term": 0.,
                "elapsed_training_seconds": 0., "patience_counter": 0}]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    training_started = cuda_clock()
    stop_reason = "max_epochs"
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        permutation = torch.randperm(n, generator=generator).to(device)
        batch_losses = []
        for offset in range(0, n, cfg["batch_size"]):
            index = permutation[offset:offset + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = (wt[index] * candidate_mse_torch(model(xt[index]), yt[index], mt[index])).sum() * (n / len(index))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite batch loss epoch={epoch}, offset={offset}")
            loss.backward()
            if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise FloatingPointError(f"Nonfinite gradient epoch={epoch}, offset={offset}")
            optimizer.step()
            total_steps += 1
            batch_losses.append(float(loss.detach().cpu()))
        pred = predict()
        value = objective(pred)
        if not np.isfinite(value):
            raise FloatingPointError(f"Nonfinite training objective epoch={epoch}")
        if value < exact_best:
            exact_best, best_epoch = value, epoch
            save("best_training.pt", epoch, value)
        significant_improvement = value < significant_best * (1. - RELATIVE_IMPROVEMENT)
        if significant_improvement:
            significant_best, stale = value, 0
        else:
            stale += 1
        history.append({"epoch": epoch, "weighted_normalized_mse": value,
                        "weighted_mse_nats2": value * s2, "regularization_term": 0.,
                        "mean_stochastic_minibatch_loss": float(np.mean(batch_losses)),
                        "elapsed_training_seconds": cuda_clock() - training_started,
                        "patience_counter": stale, "significant_best_objective": significant_best,
                        "significant_improvement": bool(significant_improvement), "exact_best_epoch": best_epoch})
        if epoch == 1 or epoch % 10 == 0 or stale >= PATIENCE:
            print(json.dumps({"epoch": epoch, "training_mse": value * s2, "best_epoch": best_epoch,
                              "patience": stale, "seconds": history[-1]["elapsed_training_seconds"]}), flush=True)
        if stale >= PATIENCE:
            stop_reason = "training_patience20"
            break
    training_seconds = cuda_clock() - training_started
    final_prediction = predict()
    final_objective = objective(final_prediction)
    save("final.pt", epoch, final_objective)
    dump(output / "training_curve.json", history)
    best = torch.load(checkpoints / "best_training.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    prediction = predict()
    close("best_checkpoint_objective_reproduced", objective(prediction), exact_best, atol=1e-12, rtol=0.)
    with torch.inference_mode():
        mutated_prediction = model.gains(torch.as_tensor(altered_features, dtype=torch.float32, device=device), s2).cpu().numpy().astype(np.float64)
    check("unread_mutation_prediction_isolation", np.array_equal(prediction, mutated_prediction))
    reloaded = DirectGainRegressor().to(device)
    reloaded.load_state_dict(torch.load(checkpoints / "best_training.pt", map_location=device, weights_only=True)["model_state_dict"])
    reloaded.eval()
    with torch.inference_mode():
        reloaded_prediction = reloaded.gains(xt, s2).cpu().numpy().astype(np.float64)
    check("checkpoint_reload_exact", np.array_equal(prediction, reloaded_prediction))
    check("training_steps_and_history_consistent", len(history) == epoch + 1 and total_steps == epoch * int(np.ceil(n / cfg["batch_size"])))
    check("all_training_losses_finite", all(np.isfinite(row["weighted_normalized_mse"]) for row in history))
    scopes = {"all_states": np.ones(n, dtype=bool), "decision_t_lt_16": budget < 16,
              "terminal_t_eq_16": budget == 16}
    scopes.update({f"budget_{b}": budget == b for b in BUDGETS})
    arrays = {"source_row": source_row, "state_id": np.arange(n), "y": labels, "budget": budget,
              "fold_id": folds, "weight": weight, "candidate_mask": candidate, "target": target,
              "prediction_initial": initial_prediction, "prediction_final": final_prediction}
    metrics = []
    for method, pred in {"direct_gain_regression": prediction, "ccg": states["Gq"]}.items():
        selected, scores = legal_argmax(pred, candidate)
        check(f"{method}_selects_legal_candidates", candidate[np.arange(n), selected].all() and np.isneginf(scores[~candidate]).all())
        mse = masked_state_mse(pred, target, candidate)
        gains = target[np.arange(n), selected]
        arrays[f"prediction_{method}"] = pred
        arrays[f"selected_{method}"] = selected
        arrays[f"state_mse_{method}"] = mse
        arrays[f"selected_realized_gain_{method}"] = gains
        for scope, index in scopes.items():
            w = weight[index] / weight[index].sum()
            mean = float(np.dot(w, mse[index]))
            metrics.append({"method": method, "scope": scope, "n_states": int(index.sum()),
                            "n_sources": int(len(np.unique(source_row[index]))),
                            "candidate_mse_nats2": mean, "candidate_rmse_nats": float(np.sqrt(mean)),
                            "mean_selected_realized_gain_nats": float(np.dot(w, gains[index])),
                            "interpretation": "in-sample training diagnostics"})
    np.savez_compressed(output / "predictions.npz", **arrays)
    dump(output / "metrics.json", metrics)
    after = {name: {**entry, "after_sha256": sha(inputs[name]),
                   "unchanged": sha(inputs[name]) == entry["sha256"]} for name, entry in before.items()}
    check("all_original_inputs_unchanged", all(entry["unchanged"] for entry in after.values()))
    check("all_fit_scripts_unchanged", all(sha(scripts[name]) == value for name, value in scripts_before.items()))
    check("all_fit_configs_unchanged", all(sha(configs[name]) == value for name, value in configs_before.items()))
    dump(output / "provenance_after.json", after)
    dump(output / "checks.json", {"status": "PASS", "n_checks": len(checks), "checks": checks})
    summary = {"status": "PASS", "experiment": "DGR-002", "n_states": n, "n_sources": 1157,
               "epochs_completed": epoch, "optimizer_steps": total_steps, "stop_reason": stop_reason,
               "best_epoch": best_epoch, "final_patience_counter": stale,
               "initial_weighted_mse_nats2": initial_objective * s2,
               "final_weighted_mse_nats2": final_objective * s2,
               "best_weighted_mse_nats2": exact_best * s2,
               "initial_weighted_normalized_mse": initial_objective,
               "final_weighted_normalized_mse": final_objective,
               "best_weighted_normalized_mse": exact_best,
               "training_objective_reduction_percent": 100 * (initial_objective - exact_best) / initial_objective,
               "regularization_penalty": 0., "training_seconds": training_seconds,
               "total_seconds": time.perf_counter() - started,
               "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
               "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
               "checks_passed": len(checks), "negative_target_count": int((target[candidate] < 0).sum()),
               "negative_prediction_count": int((prediction[candidate] < 0).sum()),
               "s2": s2, "metrics": metrics, "development_numeric_reads": False,
               "test_numeric_reads": False, "diagnostic_models_fitted": 0,
               "interpretation": "Training-only fit diagnostics; no generalization claim before separate frozen evaluation."}
    dump(output / "summary.json", summary)
    checkpoint_path = checkpoints / "best_training.pt"
    fit_lock = {"status": "PASS", "experiment": "DGR-002", "frozen_utc": utc(),
                "development_numeric_reads": False, "test_numeric_reads": False,
                "checkpoint": {"path": str(checkpoint_path.relative_to(root)), "sha256": sha(checkpoint_path),
                               "epoch": best_epoch, "weighted_normalized_mse": exact_best},
                "source_sha256": configuration["source_sha256"], "script_sha256": scripts_before,
                "config_sha256": configs_before, "training_configuration_sha256": sha(output / "configuration.json"),
                "prediction_sha256": sha(output / "predictions.npz"),
                "checks_sha256": sha(output / "checks.json"), "summary_sha256": sha(output / "summary.json"),
                "checkpoint_selection": "Exact minimum full dropout-off weighted training objective only; no development selection"}
    dump(output / "fit_lock.json", fit_lock)
    dump(output / "completion.json", {"status": "PASS", "completed_utc": utc(),
         "fit_lock_path": "training/fit_lock.json", "fit_lock_sha256": sha(output / "fit_lock.json"),
         "best_checkpoint_path": str(checkpoint_path.relative_to(root)), "best_checkpoint_sha256": sha(checkpoint_path),
         "development_numeric_reads": False, "test_numeric_reads": False,
         "checks_passed": len(checks), "epochs_completed": epoch, "best_epoch": best_epoch})
    print(json.dumps({"status": "PASS", "epochs": epoch, "best_epoch": best_epoch,
                      "training_seconds": training_seconds, "best_mse": exact_best * s2,
                      "checks": len(checks), "fit_lock": str(output / "fit_lock.json")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    config_path = args.config.resolve() if args.config else root / "configs/full_development_plan.json"
    run(root, project, config_path)


if __name__ == "__main__":
    main()
