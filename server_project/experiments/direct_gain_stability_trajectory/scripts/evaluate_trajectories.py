#!/usr/bin/env python3
"""DGR-004 frozen-policy trajectories and common-state evaluation, server only.

No fitting or selection occurs here. A policy receives only observed values,
their mask and a frozen diagnostic posterior. Ground truth and hidden values
are available solely to the acquisition environment and post-choice audit.
Model seeds are repeated fits, never additional independent source runs.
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
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from data_adapter import network_features, masked_state_mse
from direct_gain_model import DirectGainRegressor, legal_argmax

BUDGETS = np.asarray([0, 1, 2, 4, 8, 12, 16], dtype=np.int64)
LIMIT = 16
MASK_SEED = 2026112302
DEVICE = "cuda:0"


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def json_new(path, value):
    """Exclusive creation: completed or partial original artifacts are preserved."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def npz_new(path, **arrays):
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def check(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def within(path, parent):
    return path == parent or parent in path.parents


def posterior(observed, mask, bank, core):
    check(np.isnan(observed[~mask]).all(), "Unread observations must be NaN")
    check(np.isfinite(observed[mask]).all(), "Observed values must be finite")
    terms = core.likelihood_terms(np.where(mask, observed, 0.), bank["means"], bank["variances"])
    return core.log_softmax(np.where(mask[:, None, :], terms, 0.).sum(axis=2)
                            - np.log(bank["means"].shape[0]))


class Policies:
    def __init__(self, bank, core, checkpoint_specs):
        self.bank, self.core = bank, core
        self.models, self.info = {}, {}
        for name, path, expected_sha in checkpoint_specs:
            check(sha(path) == expected_sha, "Checkpoint digest mismatch: " + str(path))
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            config = checkpoint["network_configuration"]
            hidden = config.get("hidden", [128, 128])
            width = int(config.get("width", hidden[0]))
            check(width == 128 and hidden == [128, 128], "Unexpected network capacity")
            model = DirectGainRegressor(channels=41, classes=28, width=width,
                                        dropout=float(config["dropout"])).to(DEVICE)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            s2 = float(checkpoint["s2"])
            check(np.isfinite(s2) and s2 > 0, "Invalid frozen target scale")
            self.models[name] = (model, s2)
            self.info[name] = {"checkpoint": str(path), "sha256": expected_sha,
                               "s2": s2, "seed": int(checkpoint["seed"]),
                               "epoch": int(checkpoint["epoch"]),
                               "network_configuration": config}
        self.names = ["CCG", "Global_OOF"] + list(self.models)

    def score(self, name, observed, mask, logq):
        """This public policy boundary has no y, raw X or future observation."""
        check(mask.dtype == np.dtype(bool), "Mask must be boolean")
        check(np.isnan(observed[~mask]).all(), "Policy was given unread measurements")
        if name in ("CCG", "Global_OOF"):
            return self.core.scores(logq, observed, mask, self.bank,
                                    mode="contextual" if name == "CCG" else "global",
                                    bandwidth=.5, kappa=8., device=DEVICE,
                                    batch_size=16, dtype="float64")
        features = network_features(observed, mask, np.exp(logq))
        model, s2 = self.models[name]
        pieces = []
        with torch.inference_mode():
            for start in range(0, len(features), 4096):
                tensor = torch.as_tensor(features[start:start + 4096], dtype=torch.float32,
                                         device=DEVICE)
                pieces.append(model.gains(tensor, s2).cpu().numpy().astype(np.float64))
        return np.concatenate(pieces, axis=0)


def gpu_snapshot():
    torch.cuda.synchronize()
    return {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}


def resume_artifact(path, fingerprint):
    meta_path = path.with_suffix(".json")
    if not path.exists() and not meta_path.exists():
        return None
    check(path.is_file() and meta_path.is_file(),
          "Partial artifact retained; inspect/move it before rerun: " + str(path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    check(meta.get("status") == "complete" and meta.get("input_fingerprint") == fingerprint,
          "Cannot resume artifact from different or incomplete inputs: " + str(path))
    check(meta.get("npz_sha256") == sha(path), "Completed artifact digest changed")
    print(json.dumps({"stage": "reuse_completed", "path": str(path)}), flush=True)
    return meta


def run_trajectory(name, data, bank, core, policies, output, fingerprint):
    destination = output / "trajectories" / (name + ".npz")
    previous = resume_artifact(destination, fingerprint)
    if previous is not None:
        return previous
    x, y = data["X"], data["y"].astype(np.int64)
    n, d = x.shape
    c = bank["means"].shape[0]
    rows = np.arange(n)
    # Environmental measurements. This tensor never crosses Policies.score.
    terms = core.likelihood_terms(x, bank["means"], bank["variances"])
    full_logq = core.log_softmax(terms.sum(axis=2) - np.log(c))
    mask = np.zeros((n, d), dtype=bool)
    logq = np.full((n, c), -np.log(c), dtype=np.float64)
    history = np.empty((n, LIMIT + 1, c), dtype=np.float64)
    history[:, 0] = logq
    actions = np.empty((n, LIMIT), dtype=np.int64)
    predicted = np.empty((n, LIMIT), dtype=np.float64)
    actual = np.empty_like(predicted)
    all_scores = np.empty((n, LIMIT, d), dtype=np.float64)
    score_seconds = 0.
    max_gain_error, max_state_error = 0., 0.
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for t in range(LIMIT):
        observed = np.where(mask, x, np.nan)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        raw_score = policies.score(name, observed, mask, logq)
        torch.cuda.synchronize()
        score_seconds += time.perf_counter() - tic
        action, score = legal_argmax(raw_score, ~mask)
        check((~mask[rows, action]).all(), "Policy selected an already read channel")
        # The action is frozen before its environmental likelihood is revealed.
        selected_terms = terms[rows, :, action]
        updated = core.log_softmax(logq + selected_terms)
        gain = updated[rows, y] - logq[rows, y]
        independent_gain = selected_terms[rows, y] - core.logsumexp(logq + selected_terms, axis=1)
        max_gain_error = max(max_gain_error, float(np.max(np.abs(gain - independent_gain))))
        actions[:, t], predicted[:, t], actual[:, t] = action, score[rows, action], gain
        all_scores[:, t] = score
        mask[rows, action] = True
        logq = updated
        history[:, t + 1] = logq
        reconstructed = posterior(np.where(mask, x, np.nan), mask, bank, core)
        max_state_error = max(max_state_error, float(np.max(np.abs(logq - reconstructed))))
        check(np.allclose(logq, reconstructed, rtol=1e-10, atol=1e-8), "Sequential posterior disagrees with observed-state posterior")
        print(json.dumps({"stage": "trajectory_step", "method": name,
                          "t": t + 1, "sources": n}), flush=True)
    check(np.all(mask.sum(axis=1) == LIMIT), "Incorrect reading count")
    check(np.isfinite(actual).all() and np.isfinite(predicted).all(), "Nonfinite selected gains")
    check(max_gain_error < 1e-8, "Selected gain disagrees with log-score improvement")
    # Verify all independently acquired paths reach the identical full endpoint.
    extended = logq.copy()
    for channel in range(d):
        take = ~mask[:, channel]
        if take.any():
            extended[take] = core.log_softmax(extended[take] + terms[take, :, channel])
    full_error = float(np.max(np.abs(extended - full_logq)))
    check(np.allclose(extended, full_logq, rtol=1e-10, atol=1e-8), "Full-acquisition endpoint mismatch")
    npz_new(destination, logq=history, actions=actions, predicted_gains=predicted,
            realized_gains=actual, scores=all_scores, full_logq=full_logq,
            source=np.arange(n), y=y, seed=data["seed"], run_id=data["run_id"],
            fault_id=data["fault_id"], budgets=np.arange(LIMIT + 1),
            method_name=np.asarray(name))
    meta = {"status": "complete", "utc": utc(), "input_fingerprint": fingerprint,
            "npz_sha256": sha(destination), "method": name, "n_sources": n,
            "reading_limit": LIMIT, "scoring_seconds": score_seconds,
            "wall_seconds": time.perf_counter() - started, **gpu_snapshot(),
            "checks": {"unread_input_isolation": True, "legal_actions": True,
                       "max_selected_gain_identity_error": max_gain_error,
                       "max_observed_posterior_error": max_state_error,
                       "max_full_endpoint_error": full_error,
                       "tie_break": "smallest channel index", "labels_seen_by_policy": False},
            "full_endpoint_note": "Remaining channels appended only to verify endpoint; primary trajectory ends at 16."}
    json_new(destination.with_suffix(".json"), meta)
    return meta


def shared_states(data, bank, core, prior_path):
    x, y = data["X"], data["y"].astype(np.int64)
    n, d = x.shape
    source = np.repeat(np.arange(n), len(BUDGETS))
    budget = np.tile(BUDGETS, n)
    if prior_path is not None:
        old = load_npz(prior_path)
        check(np.array_equal(old["source"], source), "Reused states have different source order")
        check(np.array_equal(old["source_seeds"], data["seed"][source]), "Reused source identities disagree")
        check(np.array_equal(old["y"], y[source]), "Reused source labels disagree")
        check(np.array_equal(old["budget"], budget), "Reused budgets disagree")
        mask, logq, delta = old["mask"], old["logq"], old["Delta"]
        check(mask.dtype == np.dtype(bool), "Reused mask is not boolean")
        observed = np.where(mask, x[source], np.nan)
        check(np.allclose(observed, old["observed_x"], rtol=1e-12, atol=1e-12, equal_nan=True),
              "Prepared standardized cohort disagrees with reused observations")
        check(np.allclose(posterior(observed, mask, bank, core), logq, rtol=1e-10, atol=1e-9),
              "Frozen bank does not reproduce shared diagnostic posteriors")
        check(np.array_equal(old["candidate_mask"], ~mask), "Reused candidate mask differs")
    else:
        old = None
        rng = np.random.default_rng(MASK_SEED)
        mask = np.zeros((len(source), d), dtype=bool)
        for i, t in enumerate(budget):
            mask[i, rng.choice(d, int(t), replace=False)] = True
        observed = np.where(mask, x[source], np.nan)
        logq = posterior(observed, mask, bank, core)
        delta = None
    check(np.array_equal(mask.sum(axis=1), budget), "Shared mask budget mismatch")
    # Environmental target calculation occurs independently of every prediction.
    terms = core.likelihood_terms(x[source], bank["means"], bank["variances"])
    true_delta = terms[np.arange(len(source)), y[source], :] - core.logsumexp(logq[:, :, None] + terms, axis=1)
    true_delta = np.where(~mask, true_delta, np.nan)
    target_error = 0.
    if delta is not None:
        target_error = float(np.max(np.abs(delta[~mask] - true_delta[~mask])))
        check(np.allclose(delta[~mask], true_delta[~mask], rtol=1e-10, atol=1e-9),
              "Reused realized gain targets disagree with frozen deployment diagnostician")
    else:
        delta = true_delta
    return {"source": source, "y": y[source], "seed": data["seed"][source],
            "run_id": data["run_id"][source], "fault_id": data["fault_id"][source],
            "budget": budget, "mask": mask, "observed_x": observed,
            "logq": logq, "Delta": delta, "candidate_mask": ~mask}, old, target_error


def run_shared(data, bank, core, policies, output, fingerprint, prior_path):
    destination = output / "shared_states.npz"
    previous = resume_artifact(destination, fingerprint)
    if previous is not None:
        return previous
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    state, old, target_error = shared_states(data, bank, core, prior_path)
    predictions, timings, old_errors = [], {}, {}
    features = network_features(state["observed_x"], state["mask"], np.exp(state["logq"]))
    mutated = state["observed_x"].copy()
    mutated[~state["mask"]] = 1e100
    check(np.array_equal(features, network_features(mutated, state["mask"],
              np.exp(state["logq"]), validate_observed=False)), "Unread-value feature isolation failed")
    candidate = state["candidate_mask"]
    for name in policies.names:
        torch.cuda.synchronize()
        tic = time.perf_counter()
        score = policies.score(name, state["observed_x"], state["mask"], state["logq"])
        torch.cuda.synchronize()
        timings[name] = time.perf_counter() - tic
        check(np.isfinite(score[candidate]).all(), "Nonfinite shared-state candidate estimate")
        if old is not None and name in ("CCG", "Global_OOF", "DGR_original"):
            old_name = "direct_gain_regression" if name == "DGR_original" else name
            old_index = list(old["method_names"].astype(str)).index(old_name)
            original = old["scores"][:, :, old_index]
            error = float(np.max(np.abs(score[candidate] - original[candidate])))
            old_errors[name] = error
            check(np.allclose(score[candidate], original[candidate], rtol=1e-6 if name == "DGR_original" else 1e-9,
                              atol=1e-6 if name == "DGR_original" else 1e-10),
                  "Original frozen baseline no longer reproduces: " + name)
        predictions.append(np.where(candidate, score, -np.inf))
        print(json.dumps({"stage": "shared_scores", "method": name,
                          "states": len(score), "seconds": timings[name]}), flush=True)
    scores = np.stack(predictions, axis=2)
    chosen = np.column_stack([legal_argmax(scores[:, :, j], candidate)[0]
                              for j in range(len(policies.names))])
    mse = np.column_stack([masked_state_mse(scores[:, :, j], state["Delta"], candidate)
                           for j in range(len(policies.names))])
    selected = state["Delta"][np.arange(len(candidate))[:, None], chosen]
    check(candidate[np.arange(len(candidate))[:, None], chosen].all(), "Illegal shared-state action")
    check(np.isfinite(mse).all() and np.isfinite(selected).all(), "Nonfinite shared-state metrics")
    npz_new(destination, **state, q=np.exp(state["logq"]), scores=scores,
            chosen=chosen, candidate_mse=mse, selected_realized_gain=selected,
            method_names=np.asarray(policies.names))
    meta = {"status": "complete", "utc": utc(), "input_fingerprint": fingerprint,
            "npz_sha256": sha(destination), "n_sources": len(data["X"]),
            "n_states": len(candidate), "n_primary_states": int((state["budget"] < LIMIT).sum()),
            "mask_seed_if_new": MASK_SEED if prior_path is None else None,
            "reused_states": str(prior_path) if prior_path else None,
            "primary_range": "t < 16", "supplementary_range": "t = 16",
            "scoring_seconds": timings, "wall_seconds": time.perf_counter() - started,
            **gpu_snapshot(), "checks": {"unread_feature_mutation_invariance": True,
                    "target_max_abs_reconstruction_error": target_error,
                    "original_prediction_max_abs_errors": old_errors,
                    "same_states_posteriors_candidates_targets_for_all_methods": True},
            "sampling_unit": "source run; model seeds are repeated fits, not independent observations"}
    json_new(destination.with_suffix(".json"), meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "evaluation", "fresh"), default="development")
    parser.add_argument("--smoke", action="store_true", help="Only first eight bank training rows, never a cohort evaluation")
    args = parser.parse_args()
    check(platform.system() == "Linux", "Numerical execution is restricted to the Linux 4090 server")
    root, project = args.root.resolve(), args.project_root.resolve()
    allowed = Path("/home/ubuntu/lx_project").resolve()
    check(within(project, allowed) and within(root, project / "experiments"), "Experiment paths must remain under lx_project/project/experiments")
    check(root.name == "direct_gain_stability_trajectory", "Refusing unexpected experiment directory")
    check(torch.cuda.is_available(), "CUDA required; no CPU fallback")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    bank_path = project / "outputs/reliability_v1/reference_bank.npz"
    core_path = project / "outputs/reliability_decision_exp012/experiment/code_frozen_before_run/reliability_core.py"
    spec = importlib.util.spec_from_file_location("dgr004_frozen_core", core_path)
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    spec.loader.exec_module(core)
    bank = load_npz(bank_path)
    inputs = [bank_path, core_path, Path(__file__).resolve(),
              Path(__file__).resolve().with_name("data_adapter.py"),
              Path(__file__).resolve().with_name("direct_gain_model.py")]
    original = project / "experiments/direct_gain_regression_development/training/checkpoints/best_training.pt"
    checkpoint_specs = [("DGR_original", original, sha(original))]
    inputs.append(original)
    lock_path = root / "training/selection_lock.json"
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        inputs.append(lock_path)
        check(len(lock["models"]) == 5, "Selection lock must freeze all five model seeds")
        check(len({int(item["seed"]) for item in lock["models"]}) == 5, "Model seeds must be distinct")
        for item in lock["models"]:
            checkpoint = (root / item["checkpoint"]).resolve()
            check(within(checkpoint, root), "Selected checkpoint outside new experiment")
            checkpoint_specs.append(("DGR_seed_" + str(int(item["seed"])), checkpoint, item["sha256"]))
            inputs.append(checkpoint)
    else:
        check(args.smoke, "Complete five-seed selection lock required before cohort evaluation")
    policies = Policies(bank, core, checkpoint_specs)
    if lock_path.is_file():
        for item in lock["models"]:
            info = policies.info["DGR_seed_" + str(int(item["seed"]))]
            check(info["seed"] == int(item["seed"]), "Selected seed disagrees with checkpoint")
            check(float(info["network_configuration"]["dropout"]) == float(lock["selected_config"]["dropout"]),
                  "Checkpoint configuration disagrees with lock")
    prior_path = None
    if args.smoke:
        data = {"X": bank["X"][:8], "y": bank["y"][:8], "seed": np.arange(8),
                "run_id": np.full(8, -1), "fault_id": bank["y"][:8]}
        output = root / "smoke"
    else:
        data_path = root / "data" / ("cohort_" + args.cohort + ".npz")
        data = load_npz(data_path)
        inputs.append(data_path)
        output = root / "evaluation" / args.cohort
        if args.cohort == "fresh":
            boundary_path = root / "data/fresh_boundary.json"
            boundary = json.loads(boundary_path.read_text(encoding="utf-8"))
            check(boundary.get("status") == "PASS" and boundary.get("independent_sources") is True,
                  "Fresh evaluation requires a passing independent-source boundary audit")
            inputs.append(boundary_path)
        if args.cohort != "fresh":
            prior_directory = "direct_gain_regression_development" if args.cohort == "development" else "direct_gain_regression_confirmation"
            prior_path = project / "experiments" / prior_directory / "evaluation/shared_states_and_predictions.npz"
            inputs.append(prior_path)
    check(data["X"].ndim == 2 and data["X"].shape[1] == 41 and np.isfinite(data["X"]).all(), "Invalid standardized cohort X")
    check(bank["means"].shape == (28, 41), "Unexpected frozen diagnostic dimensions")
    n = len(data["X"])
    for key in ("y", "seed", "run_id", "fault_id"):
        check(data[key].shape == (n,), "Invalid cohort identity vector: " + key)
    check(len(np.unique(data["seed"])) == n, "Duplicate source identities")
    check(np.array_equal(data["y"], data["y"].astype(np.int64)) and ((data["y"] >= 0) & (data["y"] < 28)).all(), "Invalid class labels")
    hashes = {str(path): sha(path) for path in inputs}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    (output / "trajectories").mkdir(exist_ok=True)
    manifest_path = output / "inputs.json"
    manifest = {"input_fingerprint": fingerprint, "files_sha256": hashes,
                "method_names": policies.names, "cohort": "training_smoke" if args.smoke else args.cohort,
                "n_sources": n, "device": torch.cuda.get_device_name(0),
                "torch_version": str(torch.__version__), "numpy_version": np.__version__,
                "checkpoints": policies.info, "score_precision": "float64 CCG/Global; float32 network",
                "model_seed_role": "repeated training fits; same evaluation sources", "utc": utc()}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        check(existing["input_fingerprint"] == fingerprint, "Output directory is bound to different inputs; originals preserved")
    else:
        check(not any((output / "trajectories").iterdir()) and not (output / "shared_states.npz").exists(),
              "Artifacts exist without their input manifest; refusing overwrite")
        json_new(manifest_path, manifest)
    complete_path = output / "complete.json"
    if complete_path.exists():
        completed = json.loads(complete_path.read_text(encoding="utf-8"))
        check(completed["input_fingerprint"] == fingerprint, "Completion fingerprint differs")
        for name in policies.names:
            resume_artifact(output / "trajectories" / (name + ".npz"), fingerprint)
        resume_artifact(output / "shared_states.npz", fingerprint)
        print(json.dumps({"status": "already_complete", "output": str(output)}), flush=True)
        return
    results = {}
    for name in policies.names:
        results[name] = run_trajectory(name, data, bank, core, policies, output, fingerprint)
    shared = run_shared(data, bank, core, policies, output, fingerprint, prior_path)
    check(all(sha(path) == digest for path, digest in hashes.items()), "An input changed during evaluation")
    json_new(complete_path, {"status": "complete", "utc": utc(), "input_fingerprint": fingerprint,
             "n_sources": n, "method_names": policies.names, "trajectory_metadata": results,
             "shared_metadata": shared, "input_hashes_unchanged": True,
             "scope": "training-only smoke" if args.smoke else "frozen policy comparison",
             "statistics_note": "Paired inference must cluster source runs within classes and retain five fits together."})
    print(json.dumps({"status": "complete", "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
