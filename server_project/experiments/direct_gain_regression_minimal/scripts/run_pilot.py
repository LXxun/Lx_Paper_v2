"""Run the single frozen CUDA training-pipeline pilot, never development/test.

Usage (server only):
    python -u -B scripts/run_pilot.py --root "$PWD"

This run intentionally reports in-sample diagnostics, not generalization.
Full EXP-012 fitting and any development evaluation are separate future runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch
from torch import nn

from data_adapter import network_features, masked_state_mse
from direct_gain_model import DirectGainRegressor, candidate_mse_torch, legal_argmax


SEED = 2026111906
EPOCHS = 50
BATCH_SIZE = 128
LR = 0.001


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def clock() -> float:
    torch.cuda.synchronize(0)
    return time.perf_counter()


def array_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {"min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()), "negative_count": int((values < 0).sum()),
            "size": int(values.size)}


def run(root: Path) -> None:
    if platform.system() != "Linux" or not root.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise RuntimeError("Numerical pilot must run on the authorized Linux server under project")
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires the authorized CUDA GPU; no silent CPU fallback")
    output = root / "results" / "training_pilot_v1"
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.3, 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda:0")
    data_path = root / "data" / "pilot.npz"
    with np.load(data_path, allow_pickle=False) as z:
        data = {k: np.array(z[k]) for k in z.files}
    required = ("network_x", "mask", "q", "Delta", "candidate_mask", "weight",
                "source_row", "y", "budget", "fold_id", "G_ccg", "G_global", "s2")
    missing = sorted(set(required) - data.keys())
    if missing:
        raise ValueError(f"Missing pilot arrays: {missing}")
    network_x = np.asarray(data["network_x"], dtype=np.float64)
    mask = np.asarray(data["mask"], dtype=bool)
    q = np.asarray(data["q"], dtype=np.float64)
    target = np.asarray(data["Delta"], dtype=np.float64)
    candidate = np.asarray(data["candidate_mask"], dtype=bool)
    weight = np.asarray(data["weight"], dtype=np.float64)
    budget = np.asarray(data["budget"], dtype=np.int64)
    s2 = float(data["s2"])
    checks = []

    def check(name: str, condition, **details) -> None:
        checks.append({"name": name, "passed": bool(condition), **details})
        if not condition:
            write_json(output / "checks_failed.json", {"status": "FAIL", "checks": checks})
            raise AssertionError(name)

    n, channels = network_x.shape
    classes = q.shape[1]
    check("pilot_dimensions", n == 784 and channels == 41 and classes == 28,
          shape=list(network_x.shape), q_shape=list(q.shape))
    check("112_unique_training_sources", len(np.unique(data["source_row"])) == 112)
    check("each_source_has_seven_budget_states", all(np.sum(data["source_row"] == s) == 7 for s in np.unique(data["source_row"])))
    check("mask_consistency", np.array_equal(candidate, ~mask) and np.array_equal(mask.sum(axis=1), budget))
    check("candidate_counts", np.array_equal(candidate.sum(axis=1), 41 - budget))
    check("finite_legal_targets", np.isfinite(target[candidate]).all())
    check("unread_nan_and_observed_finite", np.isnan(network_x[~mask]).all() and np.isfinite(network_x[mask]).all())
    check("posterior_valid", np.isfinite(q).all() and (q >= 0).all() and np.allclose(q.sum(axis=1), 1, rtol=0, atol=1e-10))
    check("weights_normalized_positive", (weight > 0).all() and np.isclose(weight.sum(), 1, rtol=0, atol=1e-10))
    check("frozen_target_scale_positive", np.isfinite(s2) and s2 > 0, s2=s2)
    # Renormalizing the subset has no sample-dependent effect on the original weighting.
    weight = weight / weight.sum()
    features = np.asarray(network_features(network_x, mask, q), dtype=np.float64)
    check("input_shape_and_finiteness", features.shape == (n, 110) and np.isfinite(features).all())
    check("feature_definition", np.array_equal(features[:, :41], np.where(mask, network_x, 0))
          and np.array_equal(features[:, 41:82], mask.astype(float))
          and np.array_equal(features[:, 82:], q))
    perturbed_x = network_x.copy()
    perturbed_x[~mask] = np.random.default_rng(SEED + 1).normal(0, 1e6, int((~mask).sum()))
    perturbed_features = network_features(perturbed_x, mask, q, validate_observed=False)
    check("unread_value_isolation_features", np.array_equal(features, perturbed_features))
    xt = torch.as_tensor(features, dtype=torch.float32, device=device)
    yt = torch.as_tensor(target / np.sqrt(s2), dtype=torch.float32, device=device)
    mt = torch.as_tensor(candidate, dtype=torch.bool, device=device)
    wt = torch.as_tensor(weight, dtype=torch.float32, device=device)
    model = DirectGainRegressor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0, foreach=False)
    check("signed_linear_output_layer", isinstance(model.network[-1], nn.Linear))
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    check("optimizer_contains_only_direct_regressor", optimizer_ids == {id(p) for p in model.parameters()})
    check("no_diagnostician_parameters", all(name.startswith("network.") for name, _ in model.named_parameters()))
    configuration = {
        "experiment": "DGR-001", "stage": "training_pipeline_pilot_only", "seed": SEED,
        "n_states": n, "n_sources": 112, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "network": {"input": 110, "hidden": [128, 128], "activations": "ReLU", "dropout": 0.3,
                    "output": 41, "output_activation": "none", "dtype": "float32"},
        "optimizer": {"name": "Adam", "lr": LR, "weight_decay": 0, "foreach": False},
        "s2": s2, "objective": "sum normalized original state weights * legal-candidate MSE / frozen full-training s2",
        "minibatch_objective": "n_states / batch_size_actual * sum batch weights * legal-candidate normalized MSE",
        "checkpoint_selection": "minimum full-subset weighted training objective with dropout disabled; includes initialization",
        "no_target_clipping": True, "diagnostician_frozen": True, "development_evaluated": False,
        "final_test_evaluated": False, "cuda_device": 0, "cpu_threads": 2, "gpu_memory_fraction_limit": 0.3,
        "argv": sys.argv, "python": sys.version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "data_sha256": digest(data_path),
        "script_sha256": {p.name: digest(p) for p in sorted((root / "scripts").glob("*.py"))},
    }
    write_json(output / "configuration.json", configuration)

    def predict() -> np.ndarray:
        model.eval()
        with torch.inference_mode():
            return model.gains(xt, s2).cpu().numpy().astype(np.float64)

    def objective(pred: np.ndarray) -> float:
        return float(np.dot(weight, masked_state_mse(pred, target, candidate)) / s2)

    def save_checkpoint(name: str, epoch: int, value: float) -> None:
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "s2": s2, "epoch": epoch, "weighted_normalized_mse": value,
                    "network_configuration": configuration["network"], "seed": SEED,
                    "data_sha256": configuration["data_sha256"]}, checkpoints / name)

    initial_prediction = predict()
    initial_objective = objective(initial_prediction)
    check("initial_loss_finite", np.isfinite(initial_objective), value=initial_objective)
    baseline_statewise = masked_state_mse(initial_prediction, target, candidate)
    torch_statewise = candidate_mse_torch(torch.as_tensor(initial_prediction, device=device),
                                         torch.as_tensor(target, device=device), mt).cpu().numpy()
    loss_max_difference = float(np.max(np.abs(baseline_statewise - torch_statewise)))
    check("torch_candidate_loss_matches_float64_reference", np.allclose(baseline_statewise, torch_statewise, rtol=1e-12, atol=1e-10),
          max_abs_difference=loss_max_difference)
    altered_target = target.copy()
    altered_target[~candidate] = 1e20
    altered_prediction = initial_prediction.copy()
    altered_prediction[~candidate] = -1e20
    altered_loss = candidate_mse_torch(torch.as_tensor(altered_prediction, device=device),
                                      torch.as_tensor(altered_target, device=device), mt).cpu().numpy()
    check("loss_ignores_illegal_candidates", np.array_equal(torch_statewise, altered_loss))
    save_checkpoint("initial.pt", 0, initial_objective)
    save_checkpoint("best_training.pt", 0, initial_objective)
    best_objective, best_epoch = initial_objective, 0
    history = [{"epoch": 0, "weighted_mse_nats2": initial_objective * s2,
                "weighted_normalized_mse": initial_objective, "regularization_term": 0.0,
                "elapsed_training_seconds": 0.0}]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    training_started = clock()
    total_steps = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(n, generator=generator).to(device)
        batch_loss_values = []
        for offset in range(0, n, BATCH_SIZE):
            idx = permutation[offset:offset + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss = (wt[idx] * candidate_mse_torch(model(xt[idx]), yt[idx], mt[idx])).sum() * (n / len(idx))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite minibatch loss epoch={epoch} offset={offset}")
            loss.backward()
            if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise FloatingPointError(f"Nonfinite gradient epoch={epoch} offset={offset}")
            optimizer.step()
            batch_loss_values.append(float(loss.detach().cpu()))
            total_steps += 1
        pred = predict()
        full_objective = objective(pred)
        if not np.isfinite(full_objective):
            raise FloatingPointError(f"Nonfinite complete-subset objective at epoch {epoch}")
        history.append({"epoch": epoch, "weighted_mse_nats2": full_objective * s2,
                        "weighted_normalized_mse": full_objective, "regularization_term": 0.0,
                        "mean_stochastic_minibatch_loss": float(np.mean(batch_loss_values)),
                        "elapsed_training_seconds": clock() - training_started})
        if full_objective < best_objective:
            best_objective, best_epoch = full_objective, epoch
            save_checkpoint("best_training.pt", epoch, full_objective)
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps({"epoch": epoch, "weighted_normalized_mse": full_objective,
                              "best_epoch": best_epoch, "seconds": history[-1]["elapsed_training_seconds"]}), flush=True)
    training_seconds = clock() - training_started
    final_prediction = predict()
    final_objective = objective(final_prediction)
    save_checkpoint("final.pt", EPOCHS, final_objective)
    write_json(output / "training_curve.json", history)
    best = torch.load(checkpoints / "best_training.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    prediction = predict()
    check("best_checkpoint_objective_reproduced", np.isclose(objective(prediction), best_objective, rtol=0, atol=1e-12))
    with torch.inference_mode():
        unchanged = model.gains(torch.as_tensor(perturbed_features, dtype=torch.float32, device=device), s2).cpu().numpy().astype(np.float64)
    check("unread_value_isolation_prediction", np.array_equal(prediction, unchanged))
    reloaded_model = DirectGainRegressor().to(device)
    reloaded_model.load_state_dict(torch.load(checkpoints / "best_training.pt", map_location=device, weights_only=True)["model_state_dict"])
    reloaded_model.eval()
    with torch.inference_mode():
        reloaded_prediction = reloaded_model.gains(xt, s2).cpu().numpy().astype(np.float64)
    check("checkpoint_reload_exact", np.array_equal(prediction, reloaded_prediction))
    check("fifty_epochs_completed_no_early_stopping", len(history) == 51 and total_steps == 50 * int(np.ceil(n / BATCH_SIZE)))
    check("all_training_losses_finite", all(np.isfinite(r["weighted_normalized_mse"]) for r in history))
    check("data_file_unchanged", digest(data_path) == configuration["data_sha256"])

    predictions = {"direct_gain_regression": prediction,
                   "ccg": np.asarray(data["G_ccg"], dtype=np.float64),
                   "global_oof": np.asarray(data["G_global"], dtype=np.float64)}
    scopes = {"all_states": np.ones(n, dtype=bool), "decision_t_lt_16": budget < 16,
              "terminal_t_eq_16": budget == 16}
    scopes.update({f"budget_{int(t)}": budget == t for t in np.unique(budget)})
    metric_records = []
    arrays = {"source_row": data["source_row"], "state_id": data.get("state_id", np.arange(n)),
              "y": data["y"], "budget": budget, "fold_id": data["fold_id"], "weight": weight,
              "candidate_mask": candidate, "target": target,
              "prediction_initial": initial_prediction, "prediction_final": final_prediction}
    interface_started = clock()
    for method, pred in predictions.items():
        selected, scores = legal_argmax(pred, candidate)
        check(f"{method}_no_observed_candidate_selected", candidate[np.arange(n), selected].all()
              and np.isneginf(scores[~candidate]).all())
        state_mse = masked_state_mse(pred, target, candidate)
        realized_gain = target[np.arange(n), selected]
        arrays[f"prediction_{method}"] = pred
        arrays[f"selected_{method}"] = selected
        arrays[f"state_mse_{method}"] = state_mse
        arrays[f"selected_realized_gain_{method}"] = realized_gain
        for scope, idx in scopes.items():
            if not idx.any():
                continue
            scope_weight = weight[idx] / weight[idx].sum()
            mse = float(np.dot(scope_weight, state_mse[idx]))
            metric_records.append({"method": method, "scope": scope, "n_states": int(idx.sum()),
                                   "n_sources": len(np.unique(data["source_row"][idx])),
                                   "original_subset_weight_fraction": float(weight[idx].sum()),
                                   "candidate_mse_nats2": mse, "candidate_rmse_nats": float(np.sqrt(mse)),
                                   "mean_selected_realized_gain_nats": float(np.dot(scope_weight, realized_gain[idx])),
                                   "unweighted_candidate_mse_nats2": float(np.mean(state_mse[idx])),
                                   "unweighted_mean_selected_realized_gain_nats": float(np.mean(realized_gain[idx])),
                                   "interpretation": "in-sample training pilot; terminal states estimate candidates beyond the 16-read acquisition cap" if scope == "terminal_t_eq_16" else "in-sample training pilot"})
    interface_seconds = clock() - interface_started
    np.savez_compressed(output / "shared_state_comparison.npz", **arrays)
    write_json(output / "shared_state_metrics.json", metric_records)
    # Time the regressor only. Frozen CCG/Global tables are not assigned lookup
    # times as if they were complete inference times.
    inference_timings = []
    for _ in range(5):
        t0 = clock()
        predict()
        inference_timings.append(clock() - t0)
    write_json(output / "checks.json", {"status": "PASS", "n_checks": len(checks), "checks": checks})
    summary = {
        "status": "PASS", "experiment": "DGR-001", "stage": "training_pipeline_pilot_only",
        "n_states": n, "n_sources": 112, "n_classes": classes, "n_channels": channels,
        "n_decision_states": int((budget < 16).sum()), "n_terminal_estimation_states": int((budget == 16).sum()),
        "epochs": EPOCHS, "optimizer_steps": total_steps, "best_epoch": best_epoch,
        "initial_weighted_normalized_mse": initial_objective,
        "final_weighted_normalized_mse": final_objective,
        "best_weighted_normalized_mse": best_objective,
        "initial_weighted_mse_nats2": initial_objective * s2,
        "final_weighted_mse_nats2": final_objective * s2,
        "best_weighted_mse_nats2": best_objective * s2,
        "training_objective_reduction_percent": 100 * (initial_objective - best_objective) / initial_objective,
        "regularization_penalty": 0.0,
        "training_convergence_status": "fixed 50 epochs completed; no claim of optimizer convergence",
        "selected_checkpoint": "checkpoints/best_training.pt",
        "signed_target_statistics": array_summary(target[candidate]),
        "signed_prediction_statistics": array_summary(prediction[candidate]),
        "feature_statistics": array_summary(features),
        "training_seconds": training_seconds, "comparison_interface_seconds": interface_seconds,
        "direct_regressor_inference_784_states_seconds": inference_timings,
        "direct_regressor_median_inference_seconds": float(np.median(inference_timings)),
        "baseline_score_times": "CCG/Global frozen estimates were supplied by preparation; lookup is not full inference cost",
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "total_seconds": time.perf_counter() - started,
        "checks_passed": len(checks), "development_evaluated": False, "final_test_evaluated": False,
        "interpretation": "Pipeline validation only. Training-state MSE and selected realized gains do not demonstrate generalization or acquisition performance.",
        "metrics": metric_records,
    }
    write_json(output / "summary.json", summary)
    files = [{"path": str(p.relative_to(output)), "bytes": p.stat().st_size, "sha256": digest(p)}
             for p in sorted(output.rglob("*")) if p.is_file()]
    write_json(output / "artifact_hashes.json", files)
    print(json.dumps({"status": "PASS", "training_seconds": training_seconds,
                      "best_epoch": best_epoch, "best_weighted_mse_nats2": best_objective * s2,
                      "checks_passed": len(checks), "output": str(output)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        run(root)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
