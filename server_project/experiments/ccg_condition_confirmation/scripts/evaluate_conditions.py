#!/usr/bin/env python3
"""Frozen TEP condition transfer: existing models, no fitting or selection.

Scores receive only observed values, channel masks and the diagnostic posterior.
Candidate outcomes are evaluated after scoring. The original 41-channel scaler,
Gaussian diagnostic, OOF/plugin banks and five DGR-004 models remain frozen.
"""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, ast, hashlib, importlib.util, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

DEVICE, LIMIT, MASK_SEED = "cuda:0", 16, 2026112341
BUDGETS = np.asarray([0, 1, 2, 4, 8, 12, 16], dtype=np.int64)
BASE_METHODS = ["CCG", "Global_OOF", "kNN", "Plug_in_EIG", "Posterior_separation", "CCG_deploy"]
DGR_SEEDS = list(range(2026112311, 2026112316))


def require(value, message):
    if not bool(value):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_new(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def npz_new(path, **arrays):
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **arrays)


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def utc():
    return datetime.now(timezone.utc).isoformat()


def validate_state(observed, mask, logq):
    require(observed.ndim == 2 and mask.shape == observed.shape and mask.dtype == bool, "Invalid observed-state mask")
    require(np.isnan(observed[~mask]).all() and np.isfinite(observed[mask]).all(), "Unread values crossed policy boundary")
    require(logq.shape == (len(observed), 28) and np.isfinite(logq).all(), "Invalid posterior")
    np.testing.assert_allclose(np.exp(logq).sum(axis=1), 1., atol=1e-10, rtol=0)


def posterior(observed, mask, bank, core):
    require(np.isnan(observed[~mask]).all(), "Unread values passed to posterior")
    terms = core.likelihood_terms(np.where(mask, observed, 0.), bank["means"], bank["variances"])
    return core.log_softmax(np.where(mask[:, None], terms, 0.).sum(axis=2))


class Policies:
    def __init__(self, bank, plugin, core, adapter, model_module, specifications):
        self.bank, self.plugin, self.core, self.adapter = bank, plugin, core, adapter
        self.deploy = {k: v for k, v in bank.items() if not k.startswith("_")}
        self.deploy["oof_terms"] = core.likelihood_terms(bank["X"], bank["means"], bank["variances"])
        self.models, self.info = {}, {}
        for seed, path, digest in specifications:
            require(sha(path) == digest, "DGR checkpoint fingerprint mismatch")
            cp = torch.load(path, map_location="cpu", weights_only=True)
            cfg = cp["network_configuration"]
            require(cp["seed"] == seed and cfg["width"] == 128 and cfg["dropout"] == .3
                    and cfg["id"] == "lr1e3_drop3" and cfg["lr"] == .001, "Unfrozen DGR specification")
            model = model_module.DirectGainRegressor(channels=41, classes=28, width=128, dropout=.3).to(DEVICE)
            model.load_state_dict(cp["model_state_dict"], strict=True)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            s2 = float(cp["s2"])
            require(np.isfinite(s2) and s2 > 0, "Invalid frozen regression scale")
            name = f"DGR_seed_{seed}"
            self.models[name] = model, s2
            self.info[name] = {"checkpoint": str(path), "sha256": digest, "seed": seed,
                               "epoch": int(cp["epoch"]), "s2": s2, "configuration": cfg}
        self.names = BASE_METHODS + list(self.models)
        self.knn_ell = torch.as_tensor(self.deploy["oof_terms"], dtype=torch.float64, device=DEVICE)
        self.knn_true = self.knn_ell[torch.arange(len(bank["y"]), device=DEVICE),
                                   torch.as_tensor(bank["y"], dtype=torch.long, device=DEVICE)]

    def knn(self, observed, mask, logq):
        """Original stable Euclidean k=40, deployment H(q), all references at t0."""
        out = np.empty_like(observed)
        empty = ~mask.any(axis=1)
        for is_empty in (True, False):
            sources = np.flatnonzero(empty == is_empty)
            for first in range(0, len(sources), 8):
                rows = sources[first:first + 8]
                if is_empty:
                    indices = np.broadcast_to(np.arange(len(self.bank["X"])), (len(rows), len(self.bank["X"]))).copy()
                else:
                    diff = np.where(mask[rows, None], np.nan_to_num(observed[rows])[:, None] - self.bank["X"][None], 0.)
                    distance = np.square(diff).sum(axis=2) / mask[rows].sum(axis=1)[:, None]
                    indices = np.argsort(distance, axis=1, kind="stable")[:, :40]
                with torch.inference_mode():
                    index = torch.as_tensor(indices, dtype=torch.long, device=DEVICE)
                    lq = torch.as_tensor(logq[rows], dtype=torch.float64, device=DEVICE)
                    gain = self.knn_true[index] - torch.logsumexp(lq[:, None, :, None] + self.knn_ell[index], dim=2)
                    out[rows] = gain.mean(dim=1).cpu().numpy()
        return out

    def score(self, name, observed, mask, logq):
        """Public policy ABI contains no query labels or unread-value backing array."""
        validate_state(observed, mask, logq)
        if name in ("CCG", "Global_OOF", "CCG_deploy", "Plug_in_EIG"):
            reference = self.plugin if name == "Plug_in_EIG" else self.deploy if name == "CCG_deploy" else self.bank
            mode = "global" if name in ("Global_OOF", "Plug_in_EIG") else "contextual"
            score = self.core.scores(logq, observed, mask, reference, mode=mode,
                                    bandwidth=.5, kappa=8., device=DEVICE, batch_size=8, dtype="float64")
        elif name == "kNN":
            score = self.knn(observed, mask, self.core.log_softmax(logq))
        elif name == "Posterior_separation":
            q, mu = np.exp(logq), self.bank["means"]
            score = q @ np.square(mu) - np.square(q @ mu)
        else:
            features = self.adapter.network_features(observed, mask, np.exp(logq))
            model, s2 = self.models[name]
            values = []
            with torch.inference_mode():
                for first in range(0, len(features), 2048):
                    x = torch.as_tensor(features[first:first + 2048], dtype=torch.float32, device=DEVICE)
                    values.append(model.gains(x, s2).cpu().numpy().astype(np.float64))
            score = np.concatenate(values)
        require(np.isfinite(score[~mask]).all(), "Nonfinite legal score")
        return np.where(mask, -np.inf, score)


def masks_for_sources(seeds):
    rng = np.random.default_rng(MASK_SEED)
    templates = np.stack([rng.permutation(41) for _ in range(8)])
    template_ids = np.asarray([int.from_bytes(hashlib.sha256(f"{MASK_SEED}|{int(seed)}".encode()).digest()[:8], "big") % 8
                               for seed in seeds], dtype=np.int64)
    source = np.repeat(np.arange(len(seeds)), len(BUDGETS))
    budget = np.tile(BUDGETS, len(seeds))
    mask = np.zeros((len(source), 41), bool)
    for i, (row, count) in enumerate(zip(source, budget)):
        mask[i, templates[template_ids[row], :count]] = True
    return source, budget, mask, templates, template_ids


def check_frozen_implementation(bank, plugin, core, policies, original_path):
    """Small training-only cross-check; never uses new-condition observations."""
    x = bank["X"][:8]
    src, budget, mask, _, _ = masks_for_sources(np.arange(8))
    take = np.asarray([0, 1, 2, 3, 4, 5, 6, 13, 20, 27, 34, 41])
    mask, obs = mask[take], np.where(mask[take], x[src[take]], np.nan)
    lq = posterior(obs, mask, bank, core)
    # Execute only the frozen legacy kNN function, avoiding its CLI/import side effects.
    tree = ast.parse(original_path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "knn_empirical_scores")
    namespace = {"np": np, "core": core, "log_softmax": core.log_softmax}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(original_path), "exec"), namespace)
    reference_scores = {
        "CCG": core.scores(lq, obs, mask, bank, mode="contextual", bandwidth=.5, kappa=8, device="cpu", batch_size=2),
        "Global_OOF": core.scores(lq, obs, mask, bank, mode="global", bandwidth=.5, kappa=8, device="cpu", batch_size=2),
        "Plug_in_EIG": core.scores(lq, obs, mask, plugin, mode="global", bandwidth=.5, kappa=8, device="cpu", batch_size=2),
        "kNN": namespace["knn_empirical_scores"](lq, obs, mask, policies.deploy, k=40, device="cpu"),
        "Posterior_separation": np.exp(lq) @ np.square(bank["means"]) - np.square(np.exp(lq) @ bank["means"]),
        "CCG_deploy": core.scores(lq, obs, mask, policies.deploy, mode="contextual", bandwidth=.5, kappa=8, device="cpu", batch_size=2)}
    errors = {}
    for name, expected in reference_scores.items():
        actual = policies.score(name, obs, mask, lq)
        np.testing.assert_allclose(actual[~mask], expected[~mask], rtol=1e-9, atol=1e-9, err_msg=name)
        require(np.isneginf(actual[mask]).all(), "Illegal-score masking failed")
        errors[name] = float(np.max(np.abs(actual[~mask] - expected[~mask])))
    for key in ("X", "y", "means", "variances", "scaler_mean", "scaler_scale"):
        np.testing.assert_array_equal(policies.deploy[key], bank[key])
    features = policies.adapter.network_features(obs, mask, np.exp(lq))
    changed = obs.copy(); changed[~mask] = 1e100
    np.testing.assert_array_equal(features, policies.adapter.network_features(changed, mask, np.exp(lq), validate_observed=False))
    for name in policies.models:
        score = policies.score(name, obs, mask, lq)
        require(np.isfinite(score[~mask]).all(), "Frozen DGR failed training-only probe")
    return {"status": "PASS", "training_only_states": len(take), "frozen_score_max_absolute_errors": errors,
            "DGR_unread_input_mutation_invariance": True, "candidate_mask": True,
            "CCG_deploy_only_reference_likelihood_changes": True,
            "CCG_deploy_denominator": "Original query logq; original outer q, context distances, bandwidth and ESS rule retained",
            "original_knn_source": str(original_path), "original_knn_source_sha256": sha(original_path)}


def resume(path, fingerprint):
    meta_path = path.with_suffix(".json")
    if not path.exists() and not meta_path.exists():
        return None
    require(path.is_file() and meta_path.is_file(), f"Partial output preserved; inspect before resuming: {path}")
    meta = read(meta_path)
    require(meta["status"] == "complete" and meta["input_fingerprint"] == fingerprint, "Cannot resume incompatible artifact")
    require(meta["npz_sha256"] == sha(path), "Existing output hash changed")
    return meta


def gpu_snapshot():
    torch.cuda.synchronize()
    return {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}


def trajectory(name, data, bank, core, policies, output, fingerprint):
    path = output / "trajectories" / f"{name}.npz"
    previous = resume(path, fingerprint)
    if previous is not None:
        return previous
    x, y = data["X"], data["y"].astype(np.int64)
    n, d = x.shape; rows = np.arange(n)
    terms = core.likelihood_terms(x, bank["means"], bank["variances"])
    full = core.log_softmax(terms.sum(axis=2))
    mask = np.zeros_like(x, dtype=bool)
    lq = np.full((n, 28), -np.log(28.))
    history = np.empty((n, 17, 28)); history[:, 0] = lq
    actions = np.empty((n, 16), np.int64)
    predicted, actual = np.empty((n, 16)), np.empty((n, 16))
    scores = np.empty((n, 16, 41))
    seconds, max_posterior_error, max_gain_error = 0., 0., 0.
    torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
    for step in range(16):
        observed = np.where(mask, x, np.nan)
        torch.cuda.synchronize(); t = time.perf_counter()
        value = policies.score(name, observed, mask, lq)
        torch.cuda.synchronize(); seconds += time.perf_counter() - t
        action = np.argmax(value, axis=1)
        require((~mask[rows, action]).all(), "Already read channel selected")
        # Outcomes are accessed only after choices have been fixed.
        revealed = terms[rows, :, action]
        updated = core.log_softmax(lq + revealed)
        gain = updated[rows, y] - lq[rows, y]
        independent = revealed[rows, y] - core.logsumexp(lq + revealed, axis=1)
        max_gain_error = max(max_gain_error, float(np.max(np.abs(gain - independent))))
        actions[:, step], predicted[:, step], actual[:, step], scores[:, step] = action, value[rows, action], gain, value
        mask[rows, action] = True
        lq = updated; history[:, step + 1] = lq
        checkq = posterior(np.where(mask, x, np.nan), mask, bank, core)
        max_posterior_error = max(max_posterior_error, float(np.max(np.abs(lq - checkq))))
        np.testing.assert_allclose(lq, checkq, rtol=1e-10, atol=1e-8)
        print(json.dumps({"stage": "trajectory", "method": name, "read_count": step + 1, "sources": n}), flush=True)
    np.testing.assert_allclose(max_gain_error, 0., rtol=0, atol=1e-8)
    extended = core.log_softmax(lq + np.where(~mask[:, None], terms, 0.).sum(axis=2))
    np.testing.assert_allclose(extended, full, rtol=1e-10, atol=1e-8)
    npz_new(path, logq=history, actions=actions, predicted_gains=predicted, realized_gains=actual,
            scores=scores, full_logq=full, source=rows, y=y, seed=data["seed"], run_id=data["run_id"],
            fault_id=data["fault_id"], budgets=np.arange(17), method_name=np.asarray(name))
    meta = {"status": "complete", "utc": utc(), "input_fingerprint": fingerprint, "npz_sha256": sha(path),
            "method": name, "n_sources": n, "reading_limit": 16, "scoring_seconds": seconds,
            "wall_seconds": time.perf_counter() - started, **gpu_snapshot(),
            "score_units": "squared standardized signal" if name == "Posterior_separation" else "nats",
            "checks": {"max_posterior_error": max_posterior_error, "max_gain_identity_error": max_gain_error,
                       "labels_seen_by_policy": False, "legal_actions": True, "full_endpoint_identity": True},
            "full_endpoint_scope": "Independent all-41 diagnostic endpoint; not an extension of the 16-read policy evaluation"}
    json_new(path.with_suffix(".json"), meta)
    return meta


def shared(data, bank, core, policies, output, fingerprint):
    path = output / "shared_states.npz"
    previous = resume(path, fingerprint)
    if previous is not None:
        return previous
    started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    source, budget, mask, templates, template_ids = masks_for_sources(data["seed"])
    observed = np.where(mask, data["X"][source], np.nan)
    lq = posterior(observed, mask, bank, core)
    candidate, timings, estimates = ~mask, {}, []
    for name in policies.names:
        torch.cuda.synchronize(); t = time.perf_counter()
        estimates.append(policies.score(name, observed, mask, lq))
        torch.cuda.synchronize(); timings[name] = time.perf_counter() - t
        print(json.dumps({"stage": "shared", "method": name, "states": len(source), "seconds": timings[name]}), flush=True)
    scores = np.stack(estimates, axis=2)
    chosen = np.argmax(scores, axis=1)
    # Freeze all candidate estimates before accessing true labels/unread outcomes.
    y = data["y"][source].astype(np.int64)
    terms = core.likelihood_terms(data["X"][source], bank["means"], bank["variances"])
    delta = terms[np.arange(len(source)), y] - core.logsumexp(lq[:, :, None] + terms, axis=1)
    delta = np.where(candidate, delta, np.nan)
    selected = delta[np.arange(len(source))[:, None], chosen]
    mse = np.full((len(source), len(policies.names)), np.nan)
    for j, name in enumerate(policies.names):
        if name != "Posterior_separation":
            mse[:, j] = policies.adapter.masked_state_mse(scores[:, :, j], delta, candidate)
    accuracy_delta = ((lq[:, :, None] + terms).argmax(axis=1) == y[:, None]).astype(float) - (lq.argmax(axis=1) == y)[:, None]
    accuracy_delta = np.where(candidate, accuracy_delta, np.nan)
    require(candidate[np.arange(len(source))[:, None], chosen].all(), "Illegal shared-state choice")
    npz_new(path, source=source, y=y, seed=data["seed"][source], run_id=data["run_id"][source],
            fault_id=data["fault_id"][source], budget=budget, mask=mask, observed_x=observed, logq=lq, q=np.exp(lq),
            Delta=delta, delta_accuracy=accuracy_delta, candidate_mask=candidate, scores=scores,
            chosen=chosen, selected_channels=chosen, candidate_mse=mse, selected_realized_gain=selected,
            method_names=np.asarray(policies.names), mask_templates=templates, mask_template_id=template_ids[source])
    meta = {"status": "complete", "utc": utc(), "input_fingerprint": fingerprint, "npz_sha256": sha(path),
            "n_sources": len(data["X"]), "n_states": len(source), "n_primary_states": int((budget < 16).sum()),
            "budgets": BUDGETS.tolist(), "primary_range": "t < 16", "supplementary_range": "t = 16 only",
            "mask_seed": MASK_SEED, "mask_rule": "8 permutation templates; SHA256(f'{mask_seed}|{actual_source_seed}') first 8 bytes big-endian mod 8; nested prefixes",
            "mask_uses_labels_values_or_predictions": False, "source_order": "source-major, seven budgets per source; source indexes trajectory rows",
            "scoring_seconds": timings, "wall_seconds": time.perf_counter() - started, **gpu_snapshot(),
            "candidate_mse_excluded_methods": ["Posterior_separation"], "true_target": "realized deployment diagnostic log-score improvement, not conditional oracle",
            "same_states_posteriors_candidates_targets_for_all_methods": True, "labels_seen_by_policy": False}
    json_new(path.with_suffix(".json"), meta)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--cohort", choices=["mode1_mag50", "mode2_mag100"], required=True)
    p.add_argument("--smoke", action="store_true", help="Only first eight original training rows; no new-condition data opened")
    args = p.parse_args(); root, project = args.root.resolve(), args.project_root.resolve()
    require(platform.system() == "Linux" and root.is_relative_to(Path(__file__).resolve().parents[3])
            and project.is_relative_to(Path(__file__).resolve().parents[3]), "Numerical work is restricted to authorized Linux environment")
    require(root.name == "ccg_condition_confirmation", "Unexpected output experiment")
    require(torch.cuda.is_available(), "CUDA is required; no CPU fallback")
    torch.set_num_threads(2); torch.set_num_interop_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30, 0)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    stable = project / "experiments/direct_gain_stability_trajectory"
    paths = {"bank": project / "outputs/reliability_v1/reference_bank.npz",
             "plugin": project / "outputs/reliability_v1/plugin_reference_bank.npz",
             "baseline_lock": project / "outputs/reliability_v1/selection_lock_before_test.json",
             "core": project / "outputs/reliability_decision_exp012/experiment/code_frozen_before_run/reliability_core.py",
             "old_runner": project / "outputs/reliability_decision_exp012/experiment/code_frozen_before_run/run_reliability_v1.py",
             "adapter": stable / "scripts/data_adapter.py", "model": stable / "scripts/direct_gain_model.py",
             "selection": stable / "training/selection_lock.json",
             "protocol": root / "configs" / ("preflight.json" if args.smoke else "protocol.json"),
             "script": Path(__file__).resolve()}
    require(all(path.is_file() for path in paths.values()), "Required frozen inputs missing")
    lock = read(paths["selection"])
    require(lock["selected_config"]["id"] == "lr1e3_drop3" and [m["seed"] for m in lock["models"]] == DGR_SEEDS,
            "Unexpected frozen five-seed DGR selection")
    core = import_file("condition_frozen_core", paths["core"])
    adapter = import_file("condition_frozen_adapter", paths["adapter"])
    model_module = import_file("condition_frozen_DGR", paths["model"])
    bank, plugin = load(paths["bank"]), load(paths["plugin"])
    baseline_lock = read(paths["baseline_lock"])
    require(baseline_lock["selected_bandwidth"] == .5 and baseline_lock["kappa"] == 8
            and baseline_lock["selected_knn_k"] == 40, "Original baseline parameters differ")
    for key in ("bank", "plugin"):
        require(sha(paths[key]) == baseline_lock["artifact_sha256"][paths[key].name], "Original baseline artifact changed")
    require(sha(paths["old_runner"]) == baseline_lock["code_sha256"]["run_reliability_v1.py"], "Original comparison source changed")
    require(bank["means"].shape == (28, 41), "Unexpected diagnostic dimensions")
    require(sha(paths["bank"]) == lock["input_sha256"]["bank"], "Diagnostic bank differs from frozen DGR training")
    for name in ("adapter", "model"):
        require(sha(paths[name]) == lock["input_sha256"][paths[name].name], "Frozen DGR implementation differs")
    for key in ("means", "variances"):
        np.testing.assert_array_equal(bank[key], plugin[key])
    specifications = []
    for item in lock["models"]:
        path = (stable / item["checkpoint"]).resolve()
        require(path.is_relative_to(stable), "Checkpoint escapes frozen experiment")
        paths[f"checkpoint_{item['seed']}"] = path
        specifications.append((int(item["seed"]), path, item["sha256"]))
    policies = Policies(bank, plugin, core, adapter, model_module, specifications)
    if args.smoke:
        data = {"X": bank["X"][:8].copy(), "y": bank["y"][:8].copy(), "seed": np.arange(8),
                "run_id": np.full(8, -1), "fault_id": bank["y"][:8].copy() + 1}
        output = root / "smoke" / "training"
    else:
        paths["cohort"] = root / "data" / f"cohort_{args.cohort}.npz"
        paths["boundary"] = root / "data" / f"boundary_{args.cohort}.json"
        boundary = read(paths["boundary"])
        require(boundary["status"] == "PASS", "Condition/source boundary audit must pass before evaluation")
        require(boundary["condition"] == args.cohort, "Boundary audit names a different condition")
        require(boundary["cohort_sha256"] == sha(paths["cohort"]), "Cohort differs from boundary-audited arrays")
        require(boundary["protocol_sha256"] == sha(paths["protocol"]), "Boundary audit used a different protocol")
        require(boundary["frozen_bank_sha256"] == sha(paths["bank"]), "Boundary audit used a different diagnostic bank")
        data = load(paths["cohort"])
        require("nativeX" in data and data["nativeX"].shape[1:] == (41,), "Expected unstandardized nativeX")
        data["X"] = (data["nativeX"] - bank["scaler_mean"]) / bank["scaler_scale"]
        output = root / "evaluation" / args.cohort
    n = len(data["X"])
    require(data["X"].shape == (n, 41) and np.isfinite(data["X"]).all(), "Invalid original-scale-transformed cohort")
    for key in ("y", "seed", "run_id", "fault_id"):
        require(data[key].shape == (n,) and np.array_equal(data[key], data[key].astype(np.int64)), "Invalid integer identity vector")
    require(len(np.unique(data["seed"])) == n, "Duplicate actual source seed")
    require(((data["y"] >= 0) & (data["y"] < 28)).all(), "Invalid diagnosis class")
    if not args.smoke:
        require(np.array_equal(np.unique(data["y"]), np.arange(28)), "Condition lacks diagnosis classes")
        np.testing.assert_array_equal(data["fault_id"], data["y"] + 1)
    hashes = {str(path): sha(path) for path in paths.values()}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True); (output / "trajectories").mkdir(exist_ok=True)
    manifest_path = output / "inputs.json"
    if manifest_path.exists():
        require(read(manifest_path)["input_fingerprint"] == fingerprint, "Existing evaluation bound to different frozen inputs")
    else:
        require(not any((output / "trajectories").iterdir()) and not (output / "shared_states.npz").exists(), "Outputs exist without provenance")
        json_new(manifest_path, {"utc": utc(), "input_fingerprint": fingerprint, "files_sha256": hashes,
                 "method_names": policies.names, "cohort": "training_only_smoke" if args.smoke else args.cohort,
                 "n_sources": n, "checkpoints": policies.info, "torch": str(torch.__version__),
                 "device": torch.cuda.get_device_name(0), "CUDA_memory_fraction_limit": .30, "batch_size": 8,
                 "no_training_or_recalibration": True, "CCG_G_evaluated": False,
                 "standardization": "Original training-bank mean/scale; no per-condition fit",
                 "model_seed_role": "Repeated frozen fits, not additional independent source runs"})
    completed = output / "complete.json"
    if completed.exists():
        require(read(completed)["input_fingerprint"] == fingerprint, "Completion fingerprint differs")
        for name in policies.names:
            resume(output / "trajectories" / f"{name}.npz", fingerprint)
        resume(output / "shared_states.npz", fingerprint)
        print(json.dumps({"status": "already_complete", "output": str(output)}), flush=True); return
    checkpath = output / "implementation_checks.json"
    if not checkpath.exists():
        checks = check_frozen_implementation(bank, plugin, core, policies, paths["old_runner"])
        checks["input_fingerprint"] = fingerprint
        json_new(checkpath, checks)
    else:
        require(read(checkpath)["status"] == "PASS" and read(checkpath)["input_fingerprint"] == fingerprint, "Prior check differs")
    trajectories = {name: trajectory(name, data, bank, core, policies, output, fingerprint) for name in policies.names}
    states = shared(data, bank, core, policies, output, fingerprint)
    require(all(sha(path) == digest for path, digest in hashes.items()), "Frozen input changed during evaluation")
    json_new(completed, {"status": "complete", "utc": utc(), "input_fingerprint": fingerprint,
             "n_sources": n, "method_names": policies.names, "trajectory_metadata": trajectories,
             "shared_metadata": states, "input_hashes_unchanged": True, "model_fits": 0,
             "scope": "training-only smoke" if args.smoke else "frozen diagnostic/model condition-transfer evaluation"})
    print(json.dumps({"status": "complete", "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
