#!/usr/bin/env python3
"""Prepare the fixed EXP-012 training-only direct-gain regression pilot.

Run only on the authorized 4090 server. No development/test numerical arrays,
new diagnostic fitting, parameter search, or replacement of old outputs.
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
import socket
import sys
import time

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"
import numpy as np
from data_adapter import common_network_coordinates, masked_state_mse, network_features, outer_reference_bank

SEED = 2026111906
PER_CLASS = 4
BUDGETS = [0, 1, 2, 4, 8, 12, 16]


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project, root = args.project_root.resolve(), args.root.resolve()
    if os.name == "nt" or not Path(project).resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise RuntimeError("Numerical experiments are authorized on the project server only")
    if not root.is_relative_to(project) or root == project:
        raise ValueError("Use an independent experiment directory inside the project")
    out = root / "data"
    out.mkdir(parents=True, exist_ok=True)
    sentinel = out / "preparation_started.json"
    if sentinel.exists() or (out / "pilot.npz").exists():
        raise FileExistsError("Pilot already started; preserve products and logs")
    started = time.perf_counter()
    experiment = project / "outputs/reliability_decision_exp012/experiment"
    train = experiment / "training/tep"
    frozen_core = experiment / "code_frozen_before_run/reliability_core.py"
    inputs = {
        "states": train / "states.npz", "nested": train / "nested_arrays.npz",
        "original_model": train / "model.json", "original_audit": train / "audit.json",
        "bank": project / "outputs/reliability_v1/reference_bank.npz",
        "selection_lock": project / "outputs/reliability_v1/selection_lock_before_test.json",
        "core": frozen_core, "preparation_script": Path(__file__).resolve(),
        "adapter_script": Path(__file__).with_name("data_adapter.py").resolve(),
        "original_config": experiment / "configuration_frozen_before_run.json",
    }
    for config in sorted((root / "configs").glob("*")):
        if config.is_file(): inputs["new_config_" + config.name] = config
    before = {role: {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
              for role, path in inputs.items()}
    dump(out / "provenance_before.json", before)
    dump(sentinel, {"utc": utc(), "seed": SEED, "sources_per_class": PER_CLASS,
        "budgets": BUDGETS, "device": "cuda:0", "threads": 2,
        "gpu_memory_fraction": .3, "development_numeric_reads": False,
        "test_numeric_reads": False, "diagnostic_models_fitted": 0,
        "source_preservation_manifest_sha256": sha(out / "provenance_before.json")})
    import torch
    from threadpoolctl import threadpool_limits, threadpool_info
    thread_limiter = threadpool_limits(limits=2)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot preparation was fixed to cuda:0; GPU unavailable")
    torch.cuda.set_per_process_memory_fraction(.3, 0)
    torch.cuda.reset_peak_memory_stats(0)
    environment = {"hostname": "anonymous", "platform": platform.platform(),
        "python": sys.version, "executable": sys.executable, "numpy": np.__version__,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "device": "cuda:0", "threads": 2,
        "gpu_memory_fraction": .3, "threadpools": threadpool_info(),
        "command": sys.argv, "started_utc": utc()}
    dump(out / "preparation_environment.json", environment)
    spec = importlib.util.spec_from_file_location("frozen_exp012_core_direct_gain", frozen_core)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    states, nested, deployment = (read_npz(inputs[key]) for key in ("states", "nested", "bank"))
    model = json.loads(inputs["original_model"].read_text(encoding="utf-8"))
    lock = json.loads(inputs["selection_lock"].read_text(encoding="utf-8"))
    if sha(inputs["bank"]) != lock["artifact_sha256"]["reference_bank.npz"]:
        raise RuntimeError("Deployment bank does not match the original selection lock")
    checks = []
    def record(name, value=True, **detail):
        if not bool(value): raise AssertionError(name)
        checks.append({"name": name, "passed": True, **clean(detail)})
    def close(name, actual, expected, atol=1e-9, rtol=1e-9):
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=name)
        error = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
        record(name, max_absolute_error=error, atol=atol, rtol=rtol)
        return error
    record("source dimensions", nested["source_X_native"].shape == (1157, 41)
           and states["mask"].shape == (8099, 41))
    np.testing.assert_array_equal(nested["source_y"], deployment["y"])
    np.testing.assert_array_equal(nested["source_fold_ids"], deployment["fold_ids"])
    np.testing.assert_array_equal(states["candidate_mask"], ~states["mask"])
    np.testing.assert_array_equal(states["budget"], states["mask"].sum(axis=1))
    np.testing.assert_array_equal(states["labels"], nested["source_y"][states["source_row"]])
    np.testing.assert_array_equal(states["fold_id"], nested["source_fold_ids"][states["source_row"]])
    np.testing.assert_array_equal(np.unique(states["labels"]), np.arange(28))
    np.testing.assert_array_equal(np.unique(states["budget"]), BUDGETS)
    np.testing.assert_array_equal(np.bincount(states["source_row"], minlength=1157), np.full(1157, 7))
    record("all original state source, label, fold, mask and budget definitions")
    count = np.bincount(nested["source_y"], minlength=28)
    expected_weight = 1. / (28 * count[states["labels"]] * 7)
    close("original training weights", states["training_weight"], expected_weight, atol=1e-15)
    close("original training weight total", states["training_weight"].sum(), 1., atol=1e-14)
    close("native source reconstruction", nested["source_X_native"],
          deployment["X"] * deployment["scaler_scale"] + deployment["scaler_mean"], atol=1e-12)
    rng = np.random.default_rng(SEED)
    selected_sources = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(nested["source_y"] == c), PER_CLASS, replace=False)
        for c in range(28)]))
    state_id = np.flatnonzero(np.isin(states["source_row"], selected_sources))
    record("fixed pilot sizes", len(selected_sources) == 112 and len(state_id) == 784)
    s = {key: value[state_id] for key, value in states.items()}
    for source in selected_sources:
        np.testing.assert_array_equal(s["budget"][s["source_row"] == source], BUDGETS)
    record("all seven budgets retained for every selected source including budget16")
    valid, mask = s["candidate_mask"], s["mask"]
    record("unread observed values absent", np.isnan(s["observed_x"][~mask]).all()
           and np.isfinite(s["observed_x"][mask]).all())
    for key in ("Delta", "Gq"):
        record(key + " candidate target layout", np.isfinite(s[key][valid]).all()
               and np.isnan(s[key][~valid]).all())
    close("q exp logq", s["q"], np.exp(s["logq"]), atol=1e-12)
    close("q normalized", s["q"].sum(axis=1), np.ones(len(state_id)), atol=1e-12)
    network_x = common_network_coordinates(s["observed_x"], mask, s["fold_id"], nested, deployment)
    native_expected = nested["source_X_native"][s["source_row"]]
    unified_expected = (native_expected - deployment["scaler_mean"]) / deployment["scaler_scale"]
    close("network observed common coordinates", network_x[mask], unified_expected[mask], atol=1e-12)
    feature = network_features(network_x, mask, s["q"])
    record("network feature layout", feature.shape == (784, 110) and np.isfinite(feature).all())
    changed = network_x.copy(); changed[~mask] = 1e200
    np.testing.assert_array_equal(feature, network_features(changed, mask, s["q"], validate_observed=False))
    changed[~mask] = -1e200
    np.testing.assert_array_equal(feature, network_features(changed, mask, s["q"], validate_observed=False))
    record("unread values do not enter network features")
    gglobal = np.full_like(s["Delta"], np.nan)
    fold_records = []
    for fold in range(5):
        take = np.flatnonzero(s["fold_id"] == fold)
        if not len(take): continue
        bank, fold_audit = outer_reference_bank(fold, nested, core)
        x = ((native_expected[take] - nested["outer_scaler_mean"][fold])
             / nested["outer_scaler_scale"][fold])
        observed = s["observed_x"][take]
        close(f"fold{fold} observed coordinates", observed[mask[take]], x[mask[take]], atol=1e-12)
        observed_terms = core.likelihood_terms(np.nan_to_num(observed), bank["means"], bank["variances"])
        logq = core.log_softmax(np.where(mask[take, None, :], observed_terms, 0.).sum(axis=2) - np.log(28))
        close(f"fold{fold} observed-only posterior", logq, s["logq"][take])
        ell = core.likelihood_terms(x, bank["means"], bank["variances"])
        delta = ell[np.arange(len(take)), s["labels"][take], :] - core.logsumexp(logq[:, :, None] + ell, axis=1)
        target_error = close(f"fold{fold} exact original signed target", delta[valid[take]], s["Delta"][take][valid[take]])
        ccg = core.scores(s["logq"][take], observed, mask[take], bank,
                          mode="contextual", bandwidth=.5, kappa=8., device="cuda:0", batch_size=16)
        ccg_error = close(f"fold{fold} saved CCG reproduction", ccg[valid[take]], s["Gq"][take][valid[take]])
        glob = core.scores(s["logq"][take], observed, mask[take], bank,
                           mode="global", bandwidth=.5, kappa=8., device="cuda:0", batch_size=16)
        record(f"fold{fold} candidate baseline masks", np.isneginf(ccg[mask[take]]).all()
               and np.isneginf(glob[mask[take]]).all() and np.isfinite(glob[valid[take]]).all())
        gglobal[take] = np.where(mask[take], np.nan, glob)
        # Independent CPU forward comparison on one saved state per outer fold.
        reference = core.scores(s["logq"][take[:1]], observed[:1], mask[take[:1]], bank,
                                mode="global", bandwidth=.5, kappa=8., device="numpy")
        close(f"fold{fold} Global GPU CPU agreement", glob[:1][valid[take[:1]]], reference[valid[take[:1]]])
        bank.pop("_device_cache", None)
        fold_records.append({**fold_audit, "pilot_states": len(take),
                             "target_max_abs_error": target_error, "ccg_max_abs_error": ccg_error})
        print(json.dumps({"stage": "frozen_outer_bank_forward_complete", "fold": fold,
                          "states": len(take), "elapsed_seconds": time.perf_counter()-started}), flush=True)
    weight = s["training_weight"] / s["training_weight"].sum()
    for name, score in (("CCG", s["Gq"]), ("Global OOF", gglobal)):
        mse = masked_state_mse(score, s["Delta"], valid)
        altered = score.copy(); altered[~valid] = 1e200
        np.testing.assert_array_equal(mse, masked_state_mse(altered, s["Delta"], valid))
        record(name + " observed outputs do not affect candidate MSE")
    np.savez_compressed(out / "pilot.npz", network_x=network_x, mask=mask,
        q=s["q"], logq=s["logq"], Delta=s["Delta"], candidate_mask=valid,
        weight=weight, original_weight=s["training_weight"], source_row=s["source_row"],
        y=s["labels"], budget=s["budget"], fold_id=s["fold_id"], state_id=state_id,
        G_ccg=s["Gq"], G_global=gglobal, s2=np.array(float(model["s2"])))
    dump(out / "pilot_manifest.json", {"seed": SEED, "sampling": "default_rng; class order 0..27; choose four without replacement; sort source IDs; retain original state order",
        "selected_source_rows": selected_sources, "selected_state_ids": state_id,
        "class_counts_sources": np.bincount(nested["source_y"][selected_sources], minlength=28),
        "budgets": BUDGETS, "states": len(state_id), "source_runs": len(selected_sources),
        "original_weight_mass": float(s["training_weight"].sum()), "weight_rule": "Original training_weight divided by subset total; no new class balancing",
        "network_coordinates": "Observed outer coordinates -> observed native -> frozen full-training scaler; q and Delta unchanged",
        "fold_reference_audits": fold_records, "pilot_sha256": sha(out / "pilot.npz"),
        "source_manifest_sha256": sha(out / "provenance_before.json"),
        "diagnostic_models_fitted": 0, "development_numeric_reads": False, "test_numeric_reads": False})
    after = {role: {**entry, "after_sha256": sha(inputs[role]),
                   "unchanged": sha(inputs[role]) == entry["sha256"]} for role, entry in before.items()}
    dump(out / "provenance_after.json", after)
    record("all protected sources unchanged", all(row["unchanged"] for row in after.values()))
    seconds = time.perf_counter() - started
    summary = {"status": "PASS", "scope": "Training-only fixed small pilot preparation; no model training or development evaluation",
        "checks": checks, "check_count": len(checks), "states": len(state_id), "source_runs": len(selected_sources),
        "candidate_values": int(valid.sum()), "negative_candidate_targets": int((s["Delta"][valid] < 0).sum()),
        "target_min": float(s["Delta"][valid].min()), "target_max": float(s["Delta"][valid].max()),
        "s2_original_full_training": float(model["s2"]), "seconds": seconds,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(0), "finished_utc": utc()}
    dump(out / "preparation_checks.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "states", "source_runs", "check_count", "seconds", "gpu_peak_allocated_bytes")}), flush=True)
    _ = thread_limiter


if __name__ == "__main__":
    main()
