#!/usr/bin/env python3
"""Generate the preregistered small dynamic-SCM pilot using NumPy only.

The clean graph is a structure-known reference, not a learned causal graph.
The perturbed graphs are exogenous prior errors fixed without using validation
or test data. Model fitting can access training trajectories only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


CHANNELS = 12
CLASSES = 4
MEMBERS = 5
LENGTH = 96
BURN_IN = 64
FAULT_START = 32
FEATURE_START = 64
SPLIT_COUNTS = {"train": 120, "val": 40, "test": 80}
SPLIT_CODES = {"train": 101, "val": 102, "test": 103, "normal_train": 104}
NORMAL_TRAIN_RUNS = 120
NOISE_SD = 0.35
AMPLITUDE_LOG_SD = 0.30
RIDGE_ALPHA = 0.001
VAR_FLOOR = 0.0001
STABILITY_LIMIT = 0.98
EDGE_DROP_FRACTION = 0.25
EDGE_ADD_FRACTION = 0.10


def child_seed(seed: int, *parts: int) -> int:
    return int(np.random.SeedSequence([seed, *parts]).generate_state(1, dtype=np.uint64)[0])


def spectral_radius(a: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(a))))


def make_truth(seed: int) -> np.ndarray:
    """A[child, parent] connects previous-time parent to current child.

    Lower-triangular lag links make stability transparent while permitting
    accumulated effects in downstream channels larger than at the source.
    The topology and base coefficients are fixed before any simulated data.
    Each replicate has small independent coefficient jitter, not tuned graphs.
    """
    rng = np.random.default_rng(child_seed(seed, 901))
    diagonal = np.array([0.52, 0.56, 0.49, 0.59, 0.63, 0.61,
                         0.65, 0.60, 0.68, 0.64, 0.66, 0.70])
    a = np.diag(diagonal + rng.uniform(-0.025, 0.025, CHANNELS))
    edges = [
        (4, 0, 0.36), (4, 1, 0.30),
        (5, 1, 0.35), (5, 2, 0.32),
        (6, 2, 0.38), (6, 3, 0.28),
        (7, 0, 0.31), (7, 3, -0.34),
        (8, 4, 0.34), (8, 5, 0.25),
        (9, 5, 0.29), (9, 6, 0.35),
        (10, 6, 0.30), (10, 7, 0.32),
        (11, 8, 0.24), (11, 9, 0.27), (11, 10, -0.22),
    ]
    for child, parent, coefficient in edges:
        a[child, parent] = coefficient * rng.uniform(0.95, 1.05)
    assert spectral_radius(a) < 1.0
    return a


def generate_run(a: np.ndarray, run_seed: int, fault_class: int | None) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(run_seed)
    amplitude = 0.0 if fault_class is None else float(
        rng.lognormal(-0.5 * AMPLITUDE_LOG_SD**2, AMPLITUDE_LOG_SD)
    )
    state = np.zeros(CHANNELS, dtype=np.float64)
    for _ in range(BURN_IN):
        state = a @ state + rng.normal(0.0, NOISE_SD, CHANNELS)
    trajectory = np.empty((LENGTH, CHANNELS), dtype=np.float64)
    for t in range(LENGTH):
        state = a @ state + rng.normal(0.0, NOISE_SD, CHANNELS)
        if fault_class is not None and t >= FAULT_START:
            state[fault_class] += amplitude
        trajectory[t] = state
    return trajectory, amplitude


def generate_split(a: np.ndarray, seed: int, split: str, per_class: int) -> dict[str, np.ndarray]:
    records, labels, run_ids, run_seeds, amplitudes = [], [], [], [], []
    for c in range(CLASSES):
        for run in range(per_class):
            run_seed = child_seed(seed, SPLIT_CODES[split], c, run)
            trajectory, amplitude = generate_run(a, run_seed, c)
            records.append(trajectory)
            labels.append(c)
            run_ids.append(f"scm_s{seed}_{split}_c{c}_r{run:03d}")
            run_seeds.append(run_seed)
            amplitudes.append(amplitude)
    trajectories = np.stack(records)
    return {
        "trajectories": trajectories,
        "x": trajectories[:, FEATURE_START:, :].mean(axis=1),
        "y": np.array(labels, dtype=np.int16),
        "run_ids": np.array(run_ids),
        "run_seeds": np.array(run_seeds, dtype=np.uint64),
        "amplitudes": np.array(amplitudes, dtype=np.float64),
    }


def generate_normal_train(a: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    run_seeds = np.array([
        child_seed(seed, SPLIT_CODES["normal_train"], 0, i)
        for i in range(NORMAL_TRAIN_RUNS)
    ], dtype=np.uint64)
    trajectories = np.stack([generate_run(a, int(s), None)[0] for s in run_seeds])
    return {
        "trajectories": trajectories,
        "run_ids": np.array([f"scm_s{seed}_train_normal_r{i:03d}" for i in range(NORMAL_TRAIN_RUNS)]),
        "run_seeds": run_seeds,
    }


def make_masks(a: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    true_mask = a != 0.0
    clean = np.repeat(true_mask[None, :, :], MEMBERS, axis=0)
    perturbed = clean.copy()
    # Possible added links obey the same lag ordering. Diagonal self-lags are
    # always retained. Structural misspecification does not imply instability.
    allowed = np.tril(np.ones_like(true_mask), k=-1)
    true_edges = np.argwhere(true_mask & allowed)
    absent_edges = np.argwhere((~true_mask) & allowed)
    n_drop = max(1, int(round(len(true_edges) * EDGE_DROP_FRACTION)))
    n_add = max(1, int(round(len(absent_edges) * EDGE_ADD_FRACTION)))
    edits = []
    for m in range(MEMBERS):
        rng = np.random.default_rng(child_seed(seed, 902, m))
        deleted = true_edges[rng.choice(len(true_edges), size=n_drop, replace=False)]
        added = absent_edges[rng.choice(len(absent_edges), size=n_add, replace=False)]
        for child, parent in deleted:
            perturbed[m, child, parent] = False
        for child, parent in added:
            perturbed[m, child, parent] = True
        edits.append({
            "member": m,
            "seed": child_seed(seed, 902, m),
            "deleted_child_parent": deleted.tolist(),
            "added_child_parent": added.tolist(),
            "deleted_count": len(deleted),
            "added_count": len(added),
        })
    return clean, perturbed, edits


def fit_ridge_a(x_previous: np.ndarray, x_current: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    n = len(x_previous)
    gram_all = x_previous.T @ x_previous / n
    cross_all = x_previous.T @ x_current / n
    a = np.zeros((CHANNELS, CHANNELS), dtype=np.float64)
    for target in range(CHANNELS):
        parents = np.flatnonzero(mask[target])
        gram = gram_all[np.ix_(parents, parents)] + RIDGE_ALPHA * np.eye(len(parents))
        cross = cross_all[parents, target]
        a[target, parents] = np.linalg.solve(gram, cross)
    radius_before = spectral_radius(a)
    scale = 1.0
    if radius_before >= STABILITY_LIMIT:
        scale = STABILITY_LIMIT / radius_before
        a *= scale
    return a, {
        "transition_count": n,
        "spectral_radius_before": radius_before,
        "spectral_radius_after": spectral_radius(a),
        "stability_scale": scale,
        "stability_correction_applied": scale < 1.0,
    }


def expected_feature(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    expected = np.zeros(CHANNELS, dtype=np.float64)
    outputs = []
    for t in range(LENGTH):
        expected = a @ expected
        if t >= FAULT_START:
            expected += b
        if t >= FEATURE_START:
            outputs.append(expected.copy())
    return np.stack(outputs).mean(axis=0)


def fit_ensembles(
    train_trajectories: np.ndarray,
    train_y: np.ndarray,
    normal_train_trajectories: np.ndarray,
    masks_clean: np.ndarray,
    masks_perturbed: np.ndarray,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict]:
    """No validation/test argument exists: all estimated quantities use train.

    A uses normal trajectories and fault trajectories strictly before onset.
    Known candidate source c permits an additive intervention only at node c.
    Letting b be dense could absorb errors in A and would change the question.
    """
    arrays = {}
    fit_meta = {"clean": [], "perturbed": []}
    class_indices = [np.flatnonzero(train_y == c) for c in range(CLASSES)]
    features = train_trajectories[:, FEATURE_START:, :].mean(axis=1)
    bootstrap_normal, bootstrap_prefault, bootstrap_fault = [], [], []
    for m in range(MEMBERS):
        rng = np.random.default_rng(child_seed(seed, 903, m))
        normal_indices = rng.integers(0, len(normal_train_trajectories), len(normal_train_trajectories))
        prefault_indices = rng.integers(0, len(train_trajectories), len(train_trajectories))
        fault_indices = np.stack([rng.choice(idx, len(idx), replace=True) for idx in class_indices])
        bootstrap_normal.append(normal_indices)
        bootstrap_prefault.append(prefault_indices)
        bootstrap_fault.append(fault_indices)
    arrays["model_bootstrap_normal_train_indices"] = np.stack(bootstrap_normal)
    arrays["model_bootstrap_prefault_train_indices"] = np.stack(bootstrap_prefault)
    arrays["model_bootstrap_fault_train_indices"] = np.stack(bootstrap_fault)

    for quality, masks in [("clean", masks_clean), ("perturbed", masks_perturbed)]:
        models_a, models_b, models_mu, models_var = [], [], [], []
        for m in range(MEMBERS):
            normal = normal_train_trajectories[bootstrap_normal[m]]
            prefault = train_trajectories[bootstrap_prefault[m], :FAULT_START]
            previous = np.concatenate([
                normal[:, :-1].reshape(-1, CHANNELS), prefault[:, :-1].reshape(-1, CHANNELS)
            ])
            current = np.concatenate([
                normal[:, 1:].reshape(-1, CHANNELS), prefault[:, 1:].reshape(-1, CHANNELS)
            ])
            a, member_meta = fit_ridge_a(previous, current, masks[m])
            b_by_class = np.zeros((CLASSES, CHANNELS), dtype=np.float64)
            mu = np.empty((CLASSES, CHANNELS), dtype=np.float64)
            var = np.empty_like(mu)
            for c in range(CLASSES):
                selected = bootstrap_fault[m][c]
                trajectories = train_trajectories[selected]
                previous_fault = trajectories[:, FAULT_START - 1:LENGTH - 1, :]
                current_fault = trajectories[:, FAULT_START:, :]
                residual = current_fault - previous_fault @ a.T
                b_by_class[c, c] = float(residual[:, :, c].mean())
                mu[c] = expected_feature(a, b_by_class[c])
                # Gaussian MLE for variance with the mechanism-predicted mean
                # held fixed. Bias is retained in MSE, not secretly recentered.
                residual_features = features[selected] - mu[c]
                var[c] = np.maximum(np.mean(residual_features**2, axis=0), VAR_FLOOR)
            member_meta.update({
                "member": m,
                "bootstrap_seed": child_seed(seed, 903, m),
                "A_fit_sources": ["normal_train", "train_time_0_through_31"],
                "b_and_variance_fit_source": "train_only",
                "b_nonzero_allowed_nodes_by_class": [0, 1, 2, 3],
                "variance_entries_at_floor": int(np.count_nonzero(var == VAR_FLOOR)),
            })
            fit_meta[quality].append(member_meta)
            models_a.append(a)
            models_b.append(b_by_class)
            models_mu.append(mu)
            models_var.append(var)
        arrays[f"model_A_{quality}"] = np.stack(models_a)
        arrays[f"model_b_{quality}"] = np.stack(models_b)
        arrays[f"mu_{quality}"] = np.stack(models_mu)
        arrays[f"var_{quality}"] = np.stack(models_var)
        arrays[f"model_mask_{quality}"] = masks
    return arrays, fit_meta


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(seed: int, output_dir: Path) -> dict:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    truth_a = make_truth(seed)
    splits = {split: generate_split(truth_a, seed, split, n) for split, n in SPLIT_COUNTS.items()}
    normal = generate_normal_train(truth_a, seed)
    clean_masks, perturbed_masks, edits = make_masks(truth_a, seed)
    fitted, fit_meta = fit_ensembles(
        splits["train"]["trajectories"], splits["train"]["y"], normal["trajectories"],
        clean_masks, perturbed_masks, seed,
    )
    arrays = dict(fitted)
    for split, data in splits.items():
        arrays.update({f"{split}_{key}": value for key, value in data.items()})
    arrays.update({f"normal_train_{key}": value for key, value in normal.items()})
    arrays["truth_A"] = truth_a
    arrays["truth_mask"] = truth_a != 0.0
    arrays["class_prior"] = np.full(CLASSES, 1.0 / CLASSES)
    arrays["model_prior"] = np.full(MEMBERS, 1.0 / MEMBERS)
    arrays["query_costs"] = np.ones(CHANNELS)

    ids = [set(data["run_ids"].tolist()) for data in splits.values()] + [set(normal["run_ids"].tolist())]
    seeds = [set(map(int, data["run_seeds"])) for data in splits.values()] + [set(map(int, normal["run_seeds"]))]
    checks = {
        "run_ids_disjoint": all(not a & b for i, a in enumerate(ids) for b in ids[i + 1:]),
        "run_seeds_disjoint": all(not a & b for i, a in enumerate(seeds) for b in seeds[i + 1:]),
        "each_run_used_once": all(len(ids[i]) == len(data["run_ids"]) for i, data in enumerate(splits.values())),
        "all_arrays_finite": all(np.isfinite(a).all() for a in arrays.values() if a.dtype.kind in "fiu"),
        "truth_stable": spectral_radius(truth_a) < 1.0,
        "all_models_stable": all(spectral_radius(a) <= STABILITY_LIMIT + 1e-10 for q in ["clean", "perturbed"] for a in arrays[f"model_A_{q}"]),
        "positive_observation_variances": all(np.all(arrays[f"var_{q}"] >= VAR_FLOOR) for q in ["clean", "perturbed"]),
        "exact_feature_recomputation": all(np.array_equal(data["x"], data["trajectories"][:, FEATURE_START:].mean(axis=1)) for data in splits.values()),
        "bootstrap_normal_indices_in_training_bounds": bool(np.all((arrays["model_bootstrap_normal_train_indices"] >= 0) & (arrays["model_bootstrap_normal_train_indices"] < len(normal["trajectories"])))),
        "bootstrap_prefault_indices_in_training_bounds": bool(np.all((arrays["model_bootstrap_prefault_train_indices"] >= 0) & (arrays["model_bootstrap_prefault_train_indices"] < len(splits["train"]["y"])))),
        "bootstrap_fault_indices_in_correct_training_class": all(
            np.all(splits["train"]["y"][arrays["model_bootstrap_fault_train_indices"][:, c]] == c)
            for c in range(CLASSES)
        ),
        "estimated_A_zeros_outside_supplied_mask": all(
            np.all(arrays[f"model_A_{q}"][~arrays[f"model_mask_{q}"]] == 0.0)
            for q in ["clean", "perturbed"]
        ),
        "estimated_b_only_at_candidate_injection_node": all(
            np.count_nonzero(arrays[f"model_b_{q}"][:, c, np.arange(CHANNELS) != c]) == 0
            for q in ["clean", "perturbed"] for c in range(CLASSES)
        ),
        "likelihood_shapes_match_contract": all(
            arrays[f"{quantity}_{q}"].shape == (MEMBERS, CLASSES, CHANNELS)
            for quantity in ["mu", "var"] for q in ["clean", "perturbed"]
        ),
    }
    # Reproduce one complete trajectory per split from only saved seeds + A.
    checks["seed_reconstruction_exact"] = all(
        np.array_equal(generate_run(truth_a, int(data["run_seeds"][0]), int(data["y"][0]))[0], data["trajectories"][0])
        for data in splits.values()
    ) and np.array_equal(generate_run(truth_a, int(normal["run_seeds"][0]), None)[0], normal["trajectories"][0])
    if not all(checks.values()):
        raise AssertionError(checks)
    output_path = output_dir / f"seed_{seed}.npz"
    np.savez_compressed(output_path, **arrays)
    with np.load(output_path, allow_pickle=False) as loaded:
        checks["npz_readback_exact"] = set(loaded.files) == set(arrays) and all(
            np.array_equal(loaded[name], value) for name, value in arrays.items()
        )
    if not checks["npz_readback_exact"]:
        raise AssertionError("NPZ readback mismatch")
    metadata = {
        "schema_version": "scm_pilot_v1",
        "seed": seed,
        "purpose": "small controlled mechanism precheck; not evidence of TEP or industrial effectiveness",
        "dynamics": "x_t = A x_(t-1) + amplitude * e_class * 1(t >= 32) + eps_t",
        "matrix_orientation": "A[child, parent] is lagged parent -> current child",
        "initialization": {"zero_state_before_burn_in": True, "normal_burn_in_steps": BURN_IN},
        "channels": CHANNELS,
        "classes": CLASSES,
        "candidate_injection_nodes": [0, 1, 2, 3],
        "ensemble_members": MEMBERS,
        "length": LENGTH,
        "fault_start_zero_based": FAULT_START,
        "feature_definition": "mean of each channel over t=64,...,95; one query reveals this whole 32-frame channel mean",
        "query_cost": "one per previously unobserved channel; finite pool of 12; no repeated queries",
        "feature_scaling": "none; native simulated units",
        "split_counts_per_class": SPLIT_COUNTS,
        "split_total_counts": {s: len(d["y"]) for s, d in splits.items()},
        "normal_train_runs": NORMAL_TRAIN_RUNS,
        "noise": {"distribution": "independent Gaussian innovations", "sd": NOISE_SD},
        "amplitude": {
            "distribution": "positive lognormal", "log_mean": -0.5 * AMPLITUDE_LOG_SD**2,
            "log_sd": AMPLITUDE_LOG_SD, "mean": 1.0,
            "same_distribution_all_splits": True,
        },
        "missingness": "none in the first pilot; unqueried channels are hidden by the acquisition evaluator",
        "clean_prior": "known true lag-graph mask, coefficients estimated from training data",
        "perturbed_prior": {
            "rule": "independent member-specific uniform deletion/addition of directed lag edges; self-lags retained; only strict lower-triangle candidates",
            "drop_fraction_of_true_offdiagonal_edges": EDGE_DROP_FRACTION,
            "add_fraction_of_absent_allowed_edges": EDGE_ADD_FRACTION,
            "uses_validation_or_test": False,
            "edits": edits,
        },
        "fitting": {
            "A": "run-level bootstrap; ridge zero-intercept regression on normal training transitions and pre-onset transitions of fault training runs",
            "ridge_objective": "mean squared residual + alpha * squared coefficient norm per target",
            "ridge_alpha": RIDGE_ALPHA,
            "injection": "class c known additive intervention at node c only; estimate residual mean over training t=32,...,95",
            "feature_mean": "propagate fitted A and fitted sparse intervention from normal mean zero, average predicted t=64,...,95",
            "feature_variance": "training bootstrap mean squared feature residual around fixed predicted feature mean, floored",
            "variance_floor": VAR_FLOOR,
            "stability_correction": f"if spectral radius >= {STABILITY_LIMIT}, multiply all A entries by {STABILITY_LIMIT}/radius before fitting b",
            "class_prior": [0.25] * CLASSES,
            "model_prior": [0.2] * MEMBERS,
            "conditional_likelihood": "diagonal Gaussian p(x | class, model); ignores residual cross-channel dependence",
            "member_details": fit_meta,
            "pairing": "clean and perturbed conditions reuse exactly the same member bootstrap index arrays",
            "data_access_boundary": "fit_ensembles accepts training arrays and prior masks only; no validation/test array or truth coefficient argument",
        },
        "limitations": [
            "Known candidate injection locations and known onset/window; no fault detection or onset localization evaluated.",
            "Four positive additive faults, one amplitude distribution, no mixed faults and no domain shift.",
            "Diagonal Gaussian likelihood is an approximation; shared random amplitude and propagation induce dependence.",
            "Perturbed masks are an externally defined stress test, not a calibrated posterior over industrial causal graphs.",
            "Truth_A and truth_mask must not be used by acquisition or prediction strategies.",
            "Recorded query cost denotes information access, not demonstrated sensor hardware savings.",
        ],
        "validation": {"passed": all(checks.values()), "checks": {k: bool(v) for k, v in checks.items()}},
        "array_shapes": {k: list(v.shape) for k, v in arrays.items()},
        "array_dtypes": {k: str(v.dtype) for k, v in arrays.items()},
        "output_npz": output_path.name,
        "output_sha256": sha256(output_path),
        "generation_seconds": round(time.time() - started, 3),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
    }
    metadata_path = output_dir / f"seed_{seed}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"seed": seed, "npz": str(output_path), "metadata": str(metadata_path),
            "passed": metadata["validation"]["passed"], "seconds": metadata["generation_seconds"],
            "counts": metadata["split_total_counts"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="one replicate; omit to build 11, 23, 47")
    args = parser.parse_args()
    seeds = [args.seed] if args.seed is not None else [11, 23, 47]
    for seed in seeds:
        print(json.dumps(build(seed, args.output_dir), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
