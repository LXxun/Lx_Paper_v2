#!/usr/bin/env python3
"""Generate independent EXP-013 SCM sources and audited conditional oracle gains.

No model fitting, acquisition scoring, method comparison, or sample replacement
is performed here. All previous artifacts are read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np

import reliability_core as core
import scm_generate as scm
import validate_shared_state_gain as original

VERSION = "decision_exp013_independent_scm_v1"
GRAPH_SEEDS = (2026111801, 2026111802, 2026111803)
QUALITIES = ("clean", "perturbed")
BUDGETS = (0, 1, 2, 4, 8)
RUNS_PER_CLASS = 80
STATE_NAMESPACE = 1301
MASK_NAMESPACE = 1302
TOLERANCE = .002
MAX_REFERENCE_ORDER = 1024
sha, dump, utc = original.sha, original.dump, original.utc


def load_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key].copy() for key in arrays.files}


def path_from_record(project, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project / path).resolve()


def verify_frozen_inputs(project, freeze_lock):
    """Check the root lock and all 42 EXP-012 fitted training artifacts."""
    locked = json.loads(freeze_lock.read_text(encoding="utf-8"))
    paths = {freeze_lock.resolve()}
    for record in locked["files"]:
        path = path_from_record(project, record["path"])
        if sha(path) != record["sha256"]:
            raise ValueError(f"Pre-generation freeze hash mismatch: {path}")
        if "bytes" in record and path.stat().st_size != record["bytes"]:
            raise ValueError(f"Pre-generation freeze size mismatch: {path}")
        paths.add(path)
    exp012 = project / "outputs/reliability_decision_exp012/experiment"
    fit_path = exp012 / "fit_lock_before_evaluation.json"
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    if fit["training_conditions"] != 7 or not fit["all_training_models_finished_before_evaluation"]:
        raise ValueError("Expected the seven frozen EXP-012 training conditions")
    if len(fit["artifact_sha256"]) != 42:
        raise ValueError("Expected exactly 42 frozen EXP-012 training artifacts")
    paths.add(fit_path)
    for relative, expected in fit["artifact_sha256"].items():
        path = (exp012 / relative).resolve()
        if not path.is_relative_to(exp012.resolve()) or sha(path) != expected:
            raise ValueError(f"EXP-012 training artifact mismatch: {path}")
        paths.add(path)
    return locked, paths


def collect_old_seed_inventory(project, excluded=()):
    """Inventory actual stored SCM source seeds; never reconstruct replacements.

    Mandatory inputs are the three frozen training banks and original independent
    source files. Available pilot/cohort and other SCM NPZs are also inspected.
    Repeated copies are retained in provenance but deduplicated in the seed set.
    """
    excluded = [Path(p).resolve() for p in excluded]
    mandatory = {project / "outputs/reliability_confirmation_v1/scm" / f"seed_{g}" / name
                 for g in GRAPH_SEEDS
                 for name in ("training_and_models.npz", "independent_state_sources.npz")}
    for path in mandatory:
        if not path.is_file():
            raise FileNotFoundError(f"Missing mandatory old SCM provenance: {path}")
    paths = set(mandatory)
    for directory in (project / "data/scm", project / "outputs"):
        if not directory.exists():
            continue
        for path in directory.rglob("*.npz"):
            resolved = path.resolve()
            if any(resolved.is_relative_to(folder) for folder in excluded):
                continue
            relative = path.relative_to(project)
            if (directory == project / "data/scm" or "scm" in relative.parts
                    or path.name.startswith("cohort_seed_")):
                paths.add(path)
    records, seeds = [], set()
    for path in sorted(paths):
        with np.load(path, allow_pickle=False) as arrays:
            keys = [key for key in arrays.files if key == "run_seeds" or key.endswith("_run_seeds")]
            if not keys:
                if path in mandatory:
                    raise ValueError(f"Mandatory provenance has no source seed array: {path}")
                continue
            counts = {}
            for key in keys:
                values = arrays[key]
                if values.dtype.kind not in "iu" or values.ndim != 1:
                    raise ValueError(f"Invalid seed array: {path}/{key}")
                seeds.update(map(int, values))
                counts[key] = len(values)
        records.append({"path": path.resolve().as_posix(), "sha256": sha(path),
                        "bytes": path.stat().st_size, "seed_array_counts": counts})
    return np.array(sorted(seeds), dtype=np.uint64), records


def planned_seeds(graph_seed, runs_per_class=RUNS_PER_CLASS):
    run_seeds = np.array([scm.child_seed(graph_seed, STATE_NAMESPACE, c, r)
                         for c in range(scm.CLASSES) for r in range(runs_per_class)], dtype=np.uint64)
    mask_seeds = np.array([scm.child_seed(graph_seed, MASK_NAMESPACE, row, slot)
                          for row in range(len(run_seeds)) for slot in (0, 1)], dtype=np.uint64)
    return run_seeds, mask_seeds


def check_seed_independence(old_seeds, plans):
    runs = np.concatenate([item[0] for item in plans.values()])
    masks = np.concatenate([item[1] for item in plans.values()])
    overlaps = np.intersect1d(old_seeds, runs)
    checks = {"new_trajectory_seeds_unique": len(np.unique(runs)) == len(runs),
              "new_mask_seeds_unique": len(np.unique(masks)) == len(masks),
              "new_trajectory_seeds_disjoint_from_all_old_scm": len(overlaps) == 0,
              "new_mask_seeds_disjoint_from_old_trajectory_seeds": not len(np.intersect1d(old_seeds, masks)),
              "new_trajectory_and_mask_seeds_disjoint": not len(np.intersect1d(runs, masks))}
    return {"passed": all(checks.values()), "checks": checks,
            "old_unique_trajectory_seeds": len(old_seeds), "new_trajectory_seeds": len(runs),
            "new_mask_seeds": len(masks), "trajectory_collision_values": overlaps.tolist(),
            "replacement_or_seed_changes_permitted": False}


def generate_sources(truth_a, graph_seed, runs_per_class=RUNS_PER_CLASS):
    run_seeds, mask_seeds = planned_seeds(graph_seed, runs_per_class)
    labels = np.repeat(np.arange(scm.CLASSES, dtype=np.int16), runs_per_class)
    trajectories, amplitudes = [], []
    for seed, label in zip(run_seeds, labels):
        trajectory, amplitude = scm.generate_run(truth_a, int(seed), int(label))
        trajectories.append(trajectory)
        amplitudes.append(amplitude)
    trajectories = np.stack(trajectories)
    rows = np.repeat(np.arange(len(labels), dtype=np.int32), 2)
    slots = np.tile(np.arange(2, dtype=np.int16), len(labels))
    masks = np.zeros((len(rows), scm.CHANNELS), dtype=bool)
    for state, (row, slot, seed) in enumerate(zip(rows, slots, mask_seeds)):
        budget = BUDGETS[(int(row) + 2 * int(slot)) % len(BUDGETS)]
        masks[state, np.random.default_rng(int(seed)).choice(scm.CHANNELS, budget, replace=False)] = True
    return {"x": trajectories[:, scm.FEATURE_START:].mean(axis=1), "y": labels,
            "run_seeds": run_seeds, "amplitudes": np.array(amplitudes), "trajectories": trajectories,
            "source_rows": rows, "masks": masks, "mask_seeds": mask_seeds, "state_slots": slots}


def fixed_audit_indices(masks, state_y):
    budgets = masks.sum(axis=1)
    indices = []
    for cls in range(scm.CLASSES):
        for budget in BUDGETS:
            eligible = np.flatnonzero((state_y == cls) & (budgets == budget))
            if not len(eligible):
                raise ValueError(f"No predetermined audit state for class {cls}, budget {budget}")
            indices.append(int(eligible[0]))
    return np.array(indices, dtype=np.int32)


def audit_condition(oracle, logq, observed, masks, state_y, means, variances,
                    old_orders=(128, 128), tolerance=TOLERANCE,
                    max_reference=MAX_REFERENCE_ORDER):
    """Audit only predetermined states, before any method scores are computed.

    Each failing coordinate doubles for the entire condition. Both coordinates
    are rechecked at the resulting common corner. 1024 is the largest reference
    order: failure of a 512->1024 comparison stops, rather than accepting 1024.
    """
    indices = fixed_audit_indices(masks, state_y)
    cache = {}

    def evaluate(a, n):
        key = (a, n)
        if key not in cache:
            gains, posterior = [], []
            for state in indices:
                gain, prob = oracle.gains(logq[state], observed[state], masks[state], means, variances, a, n)
                if (not np.isfinite(gain[~masks[state]]).all() or not np.isfinite(prob).all()
                        or np.any(prob < 0) or not np.isclose(prob.sum(), 1, atol=1e-10, rtol=0)):
                    raise ValueError(f"Nonfinite or unnormalized oracle at audit state {state}, orders {key}")
                gains.append(gain)
                posterior.append(prob)
            cache[key] = np.stack(gains), np.stack(posterior)
        return cache[key]

    a, n = map(int, old_orders)
    rounds, passed = [], False
    while True:
        if 2 * a > max_reference or 2 * n > max_reference:
            raise ValueError("Audit base orders exceed maximum reference allowance")
        baseline, _ = evaluate(a, n)
        amp, _ = evaluate(2 * a, n)
        noise, _ = evaluate(a, 2 * n)
        delta_a = np.nanmax(np.abs(amp - baseline), axis=1)
        delta_n = np.nanmax(np.abs(noise - baseline), axis=1)
        pass_a, pass_n = bool(delta_a.max() <= tolerance), bool(delta_n.max() <= tolerance)
        rounds.append({"amplitude_nodes": a, "noise_nodes": n,
                       "amplitude_reference_nodes": 2 * a, "noise_reference_nodes": 2 * n,
                       "amplitude_max_abs_difference": float(delta_a.max()),
                       "noise_max_abs_difference": float(delta_n.max()),
                       "amplitude_difference_by_audit_state": delta_a.tolist(),
                       "noise_difference_by_audit_state": delta_n.tolist(),
                       "amplitude_passed": pass_a, "noise_passed": pass_n})
        if pass_a and pass_n:
            passed = True
            break
        if (not pass_a and 2 * a >= max_reference) or (not pass_n and 2 * n >= max_reference):
            break
        if not pass_a:
            a *= 2
        if not pass_n:
            n *= 2
    audit = {"passed": passed, "selection": "first state of each class and budget, by source row",
             "audit_state_indices": indices.tolist(), "audit_state_labels": state_y[indices].tolist(),
             "audit_budgets": masks[indices].sum(axis=1).tolist(), "tolerance_nats": tolerance,
             "maximum_reference_nodes": max_reference,
             "old_amplitude_nodes": int(old_orders[0]), "old_noise_nodes": int(old_orders[1]),
             "selected_amplitude_nodes": a if passed else None,
             "selected_noise_nodes": n if passed else None,
             "method_scores_computed": False, "rounds": rounds}
    arrays = {"state_indices": indices}
    for (a0, n0), (gain, posterior) in cache.items():
        arrays[f"gain_a{a0}_n{n0}"] = gain
        arrays[f"posterior_a{a0}_n{n0}"] = posterior
    return audit, arrays


def compute_shared_states(source, bank, oracle, orders):
    rows, masks = source["source_rows"], source["masks"]
    x = source["x"][rows]
    observed = np.where(masks, x, np.nan)
    logq = original.observed_posteriors(x, masks, bank["means"], bank["variances"])
    gains, posteriors = np.empty_like(x), np.empty_like(logq)
    empty_cache = None
    for state in range(len(x)):
        if not masks[state].any() and empty_cache is not None:
            gain, posterior = empty_cache
        else:
            gain, posterior = oracle.gains(logq[state], observed[state], masks[state],
                bank["means"], bank["variances"], orders[0], orders[1])
            if not masks[state].any():
                empty_cache = gain, posterior
        gains[state], posteriors[state] = gain, posterior
    if (not np.isfinite(gains[~masks]).all() or not np.isnan(gains[masks]).all()
            or not np.isfinite(posteriors).all() or np.any(posteriors < 0)
            or not np.allclose(posteriors.sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise ValueError("Full-condition oracle finite/normalization check failed")
    return {"observed_x": observed, "mask": masks, "logq": logq,
            "true_conditional_class_posterior": posteriors, "oracle_gain": gains,
            "source_rows": rows, "source_y": source["y"][rows]}


def manifest_records(paths):
    return [{"path": path.resolve().as_posix(), "sha256": sha(path), "bytes": path.stat().st_size}
            for path in sorted(paths)]


def verify_records(records):
    for row in records:
        if sha(row["path"]) != row["sha256"]:
            raise ValueError(f"Read-only input changed during generation: {row['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--protocol-file", required=True, type=Path)
    parser.add_argument("--freeze-lock", required=True, type=Path)
    args = parser.parse_args()
    project, out = args.project_root.resolve(), args.output_dir.resolve()
    protocol, freeze = args.protocol_file.resolve(), args.freeze_lock.resolve()
    if out.exists() or out == project or not out.is_relative_to(project):
        raise ValueError("Use a fresh output directory inside the project")
    started = time.perf_counter()
    locked, paths = verify_frozen_inputs(project, freeze)
    if sha(protocol) != locked["protocol_sha256"]:
        raise ValueError("Protocol does not match pre-generation freeze lock")
    old_seeds, seed_files = collect_old_seed_inventory(project, excluded=(project / "outputs/reliability_decision_exp013", out))
    plans = {graph: planned_seeds(graph) for graph in GRAPH_SEEDS}
    independence = check_seed_independence(old_seeds, plans)
    paths.update(Path(row["path"]) for row in seed_files)
    old_root = project / "outputs/reliability_confirmation_v1/scm"
    for graph in GRAPH_SEEDS:
        paths.add(old_root / f"seed_{graph}" / "integration_lock_before_state_generation.json")
    script_dir = Path(__file__).resolve().parent
    code_paths = [Path(__file__).resolve(), Path(core.__file__).resolve(), Path(scm.__file__).resolve(),
                  Path(original.__file__).resolve(), script_dir / "test_decision_exp013_scm.py"]
    paths.update(code_paths)
    paths.add(protocol)
    records = manifest_records(paths)
    out.mkdir(parents=True)
    (out / "code_frozen_before_run").mkdir()
    for path in code_paths:
        shutil.copyfile(path, out / "code_frozen_before_run" / path.name)
    shutil.copyfile(protocol, out / "protocol_frozen_before_run.md")
    dump(out / "generation_manifest_before.json", {"version": VERSION, "locked_utc": utc(),
        "protocol_sha256": sha(protocol), "root_freeze_lock_sha256": sha(freeze), "files": records,
        "new_trajectories_generated": False, "methods_evaluated": False})
    dump(out / "seed_independence.json", {**independence, "old_source_files": seed_files,
        "state_namespace": STATE_NAMESPACE, "mask_namespace": MASK_NAMESPACE,
        "graph_seeds": GRAPH_SEEDS, "runs_per_class": RUNS_PER_CLASS})
    np.savez_compressed(out / "old_seed_inventory.npz", run_seeds=old_seeds)
    np.savez_compressed(out / "planned_new_seeds.npz", **{
        f"{name}_{graph}": plan[index] for graph, plan in plans.items()
        for index, name in enumerate(("run_seeds", "mask_seeds"))})
    if not independence["passed"]:
        raise ValueError("Seed independence audit failed; no trajectories generated")
    from threadpoolctl import threadpool_limits
    import scipy
    thread_limit = threadpool_limits(limits=2)
    dump(out / "configuration.json", {"version": VERSION, "started_utc": utc(),
        "graph_seeds": GRAPH_SEEDS, "runs_per_class": RUNS_PER_CLASS, "states_per_run": 2,
        "budgets": BUDGETS, "state_namespace": STATE_NAMESPACE, "mask_namespace": MASK_NAMESPACE,
        "oracle_tolerance_nats": TOLERANCE, "max_reference_nodes": MAX_REFERENCE_ORDER,
        "no_model_fit_or_acquisition_scores": True, "fixed_diagnostic_member": 0,
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "threads": 2})
    completed = []
    try:
        for graph in GRAPH_SEEDS:
            target = out / f"seed_{graph}"
            target.mkdir()
            training = load_npz(old_root / f"seed_{graph}/training_and_models.npz")
            integration = json.loads((old_root / f"seed_{graph}/integration_lock_before_state_generation.json").read_text(encoding="utf-8"))
            oracle = original.ConditionalOracle(training["truth_feature_means"], training["truth_feature_noise_covariance"])
            source = generate_sources(training["truth_A"], graph)
            if not np.array_equal(source["run_seeds"], plans[graph][0]) or not np.array_equal(source["mask_seeds"], plans[graph][1]):
                raise ValueError("Generated seeds differ from pre-generation plan")
            np.savez_compressed(target / "independent_state_sources.npz", **source)
            x, masks = source["x"][source["source_rows"]], source["masks"]
            observed = np.where(masks, x, np.nan)
            state_y = source["y"][source["source_rows"]]
            audits, banks = {}, {}
            for quality in QUALITIES:
                bank = {"means": training[f"mu_{quality}"][0], "variances": training[f"var_{quality}"][0]}
                banks[quality] = bank
                old = integration["qualities"][quality]
                orders = old["selected_amplitude_nodes"], old["selected_noise_nodes"]
                if orders != (128, 128):
                    raise ValueError("Original frozen oracle orders are not 128/128")
                logq = original.observed_posteriors(x, masks, bank["means"], bank["variances"])
                audit, arrays = audit_condition(oracle, logq, observed, masks, state_y,
                    bank["means"], bank["variances"], old_orders=orders)
                dump(target / f"oracle_audit_{quality}.json", audit)
                np.savez_compressed(target / f"oracle_audit_{quality}.npz", **arrays)
                if not audit["passed"]:
                    raise RuntimeError(f"Numerical precision audit failed: {graph}/{quality}; no state omitted")
                audits[quality] = audit
                print(json.dumps({"stage": "oracle_audit_passed", "graph_seed": graph, "quality": quality,
                                  "amplitude_nodes": audit["selected_amplitude_nodes"],
                                  "noise_nodes": audit["selected_noise_nodes"]}), flush=True)
            dump(target / "integration_lock_before_method_evaluation.json", {"locked_utc": utc(),
                "original_lock_sha256": sha(old_root / f"seed_{graph}/integration_lock_before_state_generation.json"),
                "qualities": {q: {key: audits[q][key] for key in ("old_amplitude_nodes", "old_noise_nodes",
                    "selected_amplitude_nodes", "selected_noise_nodes")} for q in QUALITIES},
                "audit_sha256": {q: sha(target / f"oracle_audit_{q}.json") for q in QUALITIES},
                "method_scores_computed": False})
            for quality in QUALITIES:
                orders = audits[quality]["selected_amplitude_nodes"], audits[quality]["selected_noise_nodes"]
                states = compute_shared_states(source, banks[quality], oracle, orders)
                np.savez_compressed(target / f"shared_states_{quality}.npz", **states)
                completed.append({"graph_seed": graph, "quality": quality, "source_runs": len(source["y"]),
                    "states": len(state_y), "budget_counts": {str(b): int(np.sum(masks.sum(axis=1) == b)) for b in BUDGETS},
                    "source_class_counts": np.bincount(source["y"], minlength=scm.CLASSES).tolist(),
                    "oracle_amplitude_nodes": orders[0], "oracle_noise_nodes": orders[1]})
                print(json.dumps({"stage": "shared_states_generated", **completed[-1],
                                  "seconds_total": time.perf_counter() - started}), flush=True)
        verify_records(records)
        dump(out / "source_manifest_after.json", {"all_inputs_unchanged": True, "verified_utc": utc(), "files": records})
        dump(out / "completion.json", {"version": VERSION, "status": "completed", "completed_utc": utc(),
            "seconds": time.perf_counter() - started, "conditions": completed,
            "all_inputs_unchanged": True, "all_seed_independence_checks_passed": True,
            "models_fitted": 0, "method_scores_computed": False})
        dump(out / "artifact_sha256.json", {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    except Exception as exc:
        dump(out / "failure.json", {"failed_utc": utc(), "type": type(exc).__name__, "message": str(exc),
                                   "completed_conditions": completed, "no_replacement_or_method_selection": True})
        raise
    finally:
        thread_limit.restore_original_limits()


if __name__ == "__main__":
    main()
