#!/usr/bin/env python3
"""Independent read-only COND-001 verification; no scorer imports or training.

Reconstructs Gaussian posteriors, actions, outcomes, all metric aggregates and
the complete saved source/model-seed bootstrap from frozen inputs and outputs.
Numerical execution is restricted to the authorized Linux server.
"""
from __future__ import annotations
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"
import argparse, ast, csv, hashlib, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

MASK_SEED, BOOTSTRAP_SEED, REPEATS = 2026112341, 2026112342, 2000
BUDGETS = [0, 1, 2, 4, 8, 12, 16]
METHODS = ["CCG", "Global_OOF", "kNN", "Plug_in_EIG", "Posterior_separation", "CCG_deploy"] + [f"DGR_seed_{s}" for s in range(2026112311, 2026112316)]
ALL_METHODS = METHODS + ["DGR_seed_mean"]


def require(value, message):
    if not bool(value):
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def close(a, b, message, *, rtol=1e-10, atol=1e-7):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape, message + ": shape mismatch")
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True, err_msg=message)
    take = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[take] - b[take]))) if take.any() else 0.


def normalize(x):
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def densities(x, mean, variance):
    residual = x[:, None] - mean[None]
    return -.5 * residual * residual / variance[None] - .5 * np.log(variance)[None] - .5 * np.log(2 * np.pi)


class Inputs:
    def __init__(self, allowed_archives=None):
        self.hashes = {}
        self.allowed_archives = allowed_archives or {}
        self.historical_script_mappings = []

    def track(self, path):
        path = Path(path).resolve()
        actual = sha(path)
        if str(path) in self.hashes:
            require(self.hashes[str(path)] == actual, f"File changed between reads: {path}")
        self.hashes[str(path)] = actual
        return path

    def npz(self, path):
        with np.load(self.track(path), allow_pickle=False) as z:
            return {key: z[key] for key in z.files}

    def json(self, path):
        return json.loads(self.track(path).read_text(encoding="utf-8-sig"))

    def csv(self, path):
        with self.track(path).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def assert_hashes(self, mapping):
        for path, expected in mapping.items():
            original = self.track(path)
            actual = sha(original)
            if actual == expected:
                continue
            archived = self.allowed_archives.get(str(original))
            require(archived is not None and Path(archived).is_file(), f"Recorded input hash differs: {path}")
            archived = self.track(archived)
            require(sha(archived) == expected, "Historical smoke script does not match original recorded hash")
            self.historical_script_mappings.append({"original_path": str(original), "recorded_sha256": expected,
                "current_sha256": actual, "verified_archived_path": str(archived),
                "reason": "Explicit training-smoke evaluator snapshot; original manifest remains unchanged"})


def verify_state_artifacts(root, project, cohort, smoke, inputs):
    directory = root / "smoke/training" if smoke else root / "evaluation" / cohort
    manifest = inputs.json(directory / "inputs.json")
    completion = inputs.json(directory / "complete.json")
    require(completion["status"] == "complete", "Evaluation is incomplete")
    require(manifest["input_fingerprint"] == completion["input_fingerprint"], "Completion provenance mismatch")
    inputs.assert_hashes(manifest["files_sha256"])
    bank = inputs.npz(project / "outputs/reliability_v1/reference_bank.npz")
    if smoke:
        data = {"X": bank["X"][:8], "y": bank["y"][:8], "seed": np.arange(8),
                "run_id": np.full(8, -1), "fault_id": bank["y"][:8] + 1}
    else:
        data = inputs.npz(root / "data" / f"cohort_{cohort}.npz")
        boundary = inputs.json(root / "data" / f"boundary_{cohort}.json")
        require(boundary["status"] == "PASS" and boundary["condition"] == cohort, "Condition audit incomplete")
        require(boundary["cohort_sha256"] == sha(root / "data" / f"cohort_{cohort}.npz"), "Cohort was changed after boundary audit")
        require(boundary["frozen_bank_sha256"] == sha(project / "outputs/reliability_v1/reference_bank.npz"), "Bank boundary mismatch")
        require(boundary["protocol_sha256"] == sha(root / "configs/protocol.json"), "Protocol boundary mismatch")
        data["X"] = (data["nativeX"] - bank["scaler_mean"]) / bank["scaler_scale"]
    y, n = data["y"].astype(int), len(data["X"])
    require(len(np.unique(data["seed"])) == n, "Duplicated source IDs")
    likelihood = densities(data["X"], bank["means"], bank["variances"])
    full = normalize(likelihood.sum(axis=2))
    histories, maximum = [], {"trajectory_posterior": 0., "trajectory_gain": 0., "shared_posterior": 0., "shared_gain": 0.}
    for method in METHODS:
        path = directory / "trajectories" / f"{method}.npz"
        z, meta = inputs.npz(path), inputs.json(path.with_suffix(".json"))
        require(meta["status"] == "complete" and meta["npz_sha256"] == sha(path)
                and meta["input_fingerprint"] == manifest["input_fingerprint"], "Trajectory provenance differs")
        require(z["logq"].shape == (n, 17, 28) and z["actions"].shape == (n, 16)
                and z["scores"].shape == (n, 16, 41), "Trajectory shape differs")
        for key in ("y", "seed", "run_id", "fault_id"):
            np.testing.assert_array_equal(z[key], data[key])
        np.testing.assert_array_equal(z["budgets"], np.arange(17))
        mask = np.zeros((n, 41), bool)
        preceding = np.full((n, 28), -np.log(28.))
        close(z["logq"][:, 0], preceding, "Uniform prior")
        for t in range(16):
            score, action = z["scores"][:, t], z["actions"][:, t]
            require(np.isneginf(score[mask]).all() and np.isfinite(score[~mask]).all(), "Illegal/nonfinite trajectory scores")
            np.testing.assert_array_equal(action, np.argmax(score, axis=1))
            require((~mask[np.arange(n), action]).all(), "Trajectory repeats a read")
            close(z["predicted_gains"][:, t], score[np.arange(n), action], "Saved selected scores")
            mask[np.arange(n), action] = True
            following = normalize(np.where(mask[:, None], likelihood, 0.).sum(axis=2))
            maximum["trajectory_posterior"] = max(maximum["trajectory_posterior"], close(z["logq"][:, t + 1], following, "Independent Gaussian trajectory"))
            gain = following[np.arange(n), y] - preceding[np.arange(n), y]
            maximum["trajectory_gain"] = max(maximum["trajectory_gain"], close(z["realized_gains"][:, t], gain, "Independent trajectory gain"))
            preceding = following
        close(z["full_logq"], full, "All-41 diagnostic endpoint")
        histories.append(z["logq"])
    path = directory / "shared_states.npz"
    z, meta = inputs.npz(path), inputs.json(path.with_suffix(".json"))
    require(meta["status"] == "complete" and meta["npz_sha256"] == sha(path)
            and meta["input_fingerprint"] == manifest["input_fingerprint"], "Shared-state provenance differs")
    np.testing.assert_array_equal(z["method_names"].astype(str), METHODS)
    source = np.repeat(np.arange(n), 7)
    budget = np.tile(BUDGETS, n)
    np.testing.assert_array_equal(z["source"], source)
    np.testing.assert_array_equal(z["budget"], budget)
    for key in ("y", "seed", "run_id", "fault_id"):
        np.testing.assert_array_equal(z[key], data[key][source])
    rng = np.random.default_rng(MASK_SEED)
    templates = np.stack([rng.permutation(41) for _ in range(8)])
    ids = np.asarray([int.from_bytes(hashlib.sha256(f"{MASK_SEED}|{int(seed)}".encode()).digest()[:8], "big") % 8 for seed in data["seed"]])
    mask = np.zeros((len(source), 41), bool)
    for i, (row, b) in enumerate(zip(source, budget)):
        mask[i, templates[ids[row], :b]] = True
    np.testing.assert_array_equal(z["mask_templates"], templates)
    np.testing.assert_array_equal(z["mask_template_id"], ids[source])
    np.testing.assert_array_equal(z["mask"], mask)
    np.testing.assert_array_equal(z["candidate_mask"], ~mask)
    close(z["observed_x"], np.where(mask, data["X"][source], np.nan), "Observed-only shared inputs")
    state_likelihood = likelihood[source]
    lq = normalize(np.where(mask[:, None], state_likelihood, 0.).sum(axis=2))
    maximum["shared_posterior"] = close(z["logq"], lq, "Independent shared posterior")
    close(z["q"], np.exp(lq), "Shared probability field")
    delta = state_likelihood[np.arange(len(source)), y[source]] - np.logaddexp.reduce(lq[:, :, None] + state_likelihood, axis=1)
    maximum["shared_gain"] = close(z["Delta"][~mask], delta[~mask], "Independent all-candidate realized gains")
    require(np.isneginf(z["scores"][mask]).all() and np.isfinite(z["scores"][~mask]).all(), "Bad saved shared scores")
    chosen = z["scores"].argmax(axis=1)
    np.testing.assert_array_equal(z["chosen"], chosen)
    np.testing.assert_array_equal(z["selected_channels"], chosen)
    gain = delta[np.arange(len(source))[:, None], chosen]
    close(z["selected_realized_gain"], gain, "Shared selected actual gains")
    residual = np.where((~mask)[:, :, None], z["scores"], 0.) - np.where(~mask, delta, 0.)[:, :, None]
    mse = np.square(residual).sum(axis=1) / (~mask).sum(axis=1)[:, None]
    mse[:, METHODS.index("Posterior_separation")] = np.nan
    close(z["candidate_mse"], mse, "Candidate mean squared errors")
    after_correct = ((lq[:, :, None] + state_likelihood).argmax(axis=1) == y[source, None]).astype(float)
    accuracy_delta = after_correct - (lq.argmax(axis=1) == y[source])[:, None]
    close(z["delta_accuracy"][~mask], accuracy_delta[~mask], "Immediate accuracy changes")
    report = {"sources": n, "methods": len(METHODS), "shared_states": len(source), "checks": maximum,
              "mask_reconstruction": "PASS: seed-only hashes, templates and nested prefixes", "full_endpoint": "PASS",
              "policy_scores_recomputed": False, "new_training": False}
    return data, np.stack(histories, axis=3), full, mse, gain, report


def independently_aggregate(data, history, full, state_mse, state_gain):
    n, m, y = len(data["y"]), len(METHODS), data["y"].astype(int)
    correct = (history.argmax(axis=2) == y[:, None, None]).astype(float) * 100
    nll = -history[np.arange(n)[:, None], np.arange(17)[None], y[:, None], :]
    values, balanced, sqrt = {}, {}, {}
    def add(metric, scope, value, balance, root=False):
        key = metric, scope
        values[key], balanced[key], sqrt[key] = value, balance, root
    for b in range(17):
        add("BAC", f"budget_{b}", correct[:, b], True)
        add("NLL", f"budget_{b}", nll[:, b], False)
    low = correct[:, [0, 1, 2, 4, 8]]
    add("BAC_AUC", "budgets_0_1_2_4_8", np.einsum("nbm,b->nm", low, np.asarray([.5, 1., 1.5, 3., 2.])) / 8, True)
    add("BAC_AUC", "all_budgets_0_to_16", (.5 * correct[:, 0] + correct[:, 1:16].sum(axis=1) + .5 * correct[:, 16]) / 16, True)
    add("NLL_AUC", "all_budgets_0_to_16", (.5 * nll[:, 0] + nll[:, 1:16].sum(axis=1) + .5 * nll[:, 16]) / 16, False)
    add("BAC", "full_41_channels", np.repeat(((full.argmax(axis=1) == y) * 100.)[:, None], m, axis=1), True)
    add("NLL", "full_41_channels", np.repeat((-full[np.arange(n), y])[:, None], m, axis=1), False)
    mse, gain = state_mse.reshape(n, 7, m), state_gain.reshape(n, 7, m)
    scopes = [("decision_t_lt_16", np.arange(6)), ("terminal_t_eq_16", np.asarray([6])), ("all_sampled_budgets", np.arange(7))]
    scopes.extend((f"budget_{b}", np.asarray([i])) for i, b in enumerate(BUDGETS))
    for scope, take in scopes:
        add("candidate_MSE", scope, mse[:, take].mean(axis=1), True)
        add("candidate_RMSE", scope, mse[:, take].mean(axis=1), True, True)
        add("selected_realized_gain", scope, gain[:, take].mean(axis=1), True)
    return values, balanced, sqrt


def verify_statistics(root, cohort, data, values, balanced, square_root, inputs):
    folder = root / "analysis" / cohort
    complete, summary = inputs.json(folder / "completion.json"), inputs.json(folder / "summary.json")
    require(complete["status"] == summary["status"] == "PASS", "Analysis incomplete")
    require(complete["summary_sha256"] == sha(folder / "summary.json"), "Analysis summary changed")
    inputs.assert_hashes(summary["inputs_sha256"])
    boot = inputs.npz(folder / "bootstrap_draws.npz")
    pairs, metrics = inputs.csv(folder / "paired_comparisons.csv"), inputs.csv(folder / "metrics.csv")
    keys = list(zip(boot["metric_names"].astype(str), boot["scopes"].astype(str)))
    require(len(keys) == len(values) and set(keys) == set(values), "Metric inventory differs")
    np.testing.assert_array_equal(boot["method_names"].astype(str), ALL_METHODS)
    y, n = data["y"].astype(int), len(data["y"])
    np.testing.assert_array_equal(boot["source_seeds"], data["seed"])
    np.testing.assert_array_equal(boot["y"], y)
    blocks = [np.flatnonzero(y == c) for c in range(28)]
    require(all(len(block) for block in blocks), "Missing frozen diagnosis class")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = np.concatenate([rng.choice(block, (REPEATS, len(block)), replace=True) for block in blocks], axis=1)
    seed_indices = rng.integers(0, 5, (REPEATS, 5), dtype=np.int32)
    np.testing.assert_array_equal(boot["indices"], indices)
    np.testing.assert_array_equal(boot["model_seed_indices"], seed_indices)
    require(int(boot["seed"]) == BOOTSTRAP_SEED, "Bootstrap seed differs")
    raw = np.stack([values[key] for key in keys], axis=2)
    raw_error = close(boot["original_run_metric_values"], raw, "Independent source-level metric values")
    class_weights = 1. / (28 * np.bincount(y)[y])
    balance_columns = np.asarray([balanced[key] for key in keys])
    root_columns = np.asarray([square_root[key] for key in keys])
    point = np.empty((12, len(keys)))
    initial = raw.mean(axis=0)
    initial[:, balance_columns] = np.einsum("n,nmk->mk", class_weights, raw[:, :, balance_columns])
    initial[:, root_columns] = np.sqrt(initial[:, root_columns])
    point[:11] = initial; point[11] = initial[6:11].mean(axis=0)
    point_error = close(boot["point_values"], point, "Independent point aggregation")
    draws = np.empty((REPEATS, 12, len(keys))); nested = np.empty_like(draws)
    for b, index in enumerate(indices):
        # Direct resampling, independent of the analyzer's count-matrix products.
        np.testing.assert_array_equal(np.bincount(y[index], minlength=28), np.bincount(y, minlength=28))
        resampled = raw[index]
        result = resampled.mean(axis=0)
        result[:, balance_columns] = np.einsum("n,nmk->mk", class_weights[index], resampled[:, :, balance_columns])
        result[:, root_columns] = np.sqrt(result[:, root_columns])
        draws[b, :11] = nested[b, :11] = result
        draws[b, 11] = result[6:11].mean(axis=0)
        nested[b, 11] = result[6:11][seed_indices[b]].mean(axis=0)
    draw_error = close(boot["conditional_source_draws"], draws, "All source bootstrap draws")
    nested_error = close(boot["seed_source_draws"], nested, "All source/model-seed bootstrap draws")
    expected_keys = {(method, *key) for j, method in enumerate(ALL_METHODS) for k, key in enumerate(keys) if np.isfinite(point[j, k])}
    require({(row["method"], row["metric"], row["scope"]) for row in metrics} == expected_keys, "Metric CSV coverage differs")
    table_error = 0.
    for row in metrics:
        j, k = ALL_METHODS.index(row["method"]), keys.index((row["metric"], row["scope"]))
        expected = np.r_[point[j, k], np.percentile(draws[:, j, k], [2.5, 97.5]), np.percentile(nested[:, j, k], [2.5, 97.5])]
        actual = np.asarray([float(row[key]) for key in ("value", "source_ci_low", "source_ci_high", "seed_source_ci_low", "seed_source_ci_high")])
        table_error = max(table_error, close(actual, expected, "Metric CSV value and intervals"))
        require(int(row["n_sources"]) == n and int(row["n_classes"]) == 28, "Metric source counts differ")
        if row["method"] == "DGR_seed_mean":
            close(float(row["between_seed_sd"]), point[6:11, k].std(ddof=1), "Training-seed spread")
    comparisons = [("CCG", "DGR_seed_mean"), ("CCG", "Global_OOF"), ("CCG", "kNN"), ("CCG", "Plug_in_EIG"),
                   ("CCG", "Posterior_separation"), ("CCG_deploy", "CCG"), ("DGR_seed_mean", "Global_OOF")]
    comparisons.extend(("CCG", f"DGR_seed_{seed}") for seed in range(2026112311, 2026112316))
    expected_pairs = {(left, right, *key) for left, right in comparisons for k, key in enumerate(keys)
                      if np.isfinite(point[ALL_METHODS.index(left), k]) and np.isfinite(point[ALL_METHODS.index(right), k])}
    require({(row["left"], row["right"], row["metric"], row["scope"]) for row in pairs} == expected_pairs, "Paired CSV coverage differs")
    for row in pairs:
        a, b, k = ALL_METHODS.index(row["left"]), ALL_METHODS.index(row["right"]), keys.index((row["metric"], row["scope"]))
        delta = point[a, k] - point[b, k]
        expected = np.r_[delta, np.percentile(draws[:, a, k] - draws[:, b, k], [2.5, 97.5]),
                         np.percentile(nested[:, a, k] - nested[:, b, k], [2.5, 97.5])]
        actual = np.asarray([float(row[key]) for key in ("difference", "source_ci_low", "source_ci_high", "seed_source_ci_low", "seed_source_ci_high")])
        table_error = max(table_error, close(actual, expected, "Paired CSV values and intervals"))
        if point[b, k] != 0:
            close(float(row["relative_difference_percent"]), 100 * delta / point[b, k], "Relative difference direction")
    return {"status": "PASS", "replicates": REPEATS, "metric_descriptors": len(keys), "metric_rows": len(metrics),
            "paired_rows": len(pairs), "max_raw_metric_error": raw_error, "max_point_error": point_error,
            "max_source_draw_error": draw_error, "max_seed_source_draw_error": nested_error,
            "max_CSV_value_or_interval_error": table_error, "bootstrap_indices_reproduced_from_seed": True,
            "all_metrics_and_all_pair_intervals_reconstructed": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--cohort", choices=["mode1_mag50", "mode2_mag100"], required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--evaluation-only", action="store_true", help="Verify state/trajectory outputs before statistical analysis")
    args = p.parse_args(); root, project = args.root.resolve(), args.project_root.resolve()
    require(platform.system() == "Linux" and root.is_relative_to(Path(__file__).resolve().parents[3])
            and project.is_relative_to(Path(__file__).resolve().parents[3]), "Server-only numerical verification")
    label = "training_smoke" if args.smoke else args.cohort + ("_evaluation" if args.evaluation_only else "")
    output = root / "verification" / f"{label}.json"
    require(not output.exists(), "Prior verification report must be preserved")
    started = time.perf_counter()
    # Only this explicitly named preflight source may be resolved to its saved
    # historical script. Formal results and every other input require exact
    # current-path agreement with the original manifest.
    archives = {str((root / "scripts/evaluate_conditions.py").resolve()): root / "smoke/training/evaluate_conditions_smoke.py"} if args.smoke else {}
    inputs = Inputs(archives)
    inputs.track(Path(__file__))
    data, history, full, mse, gain, state_report = verify_state_artifacts(root, project, args.cohort, args.smoke, inputs)
    statistical_report = {"status": "not_requested", "reason": "Training smoke or evaluation-only stage"}
    if not args.smoke and not args.evaluation_only:
        values, balanced, square_root = independently_aggregate(data, history, full, mse, gain)
        statistical_report = verify_statistics(root, args.cohort, data, values, balanced, square_root, inputs)
    require(all(sha(path) == value for path, value in inputs.hashes.items()), "An input changed during verification")
    report = {"status": "PASS", "cohort": label, "state_artifacts": state_report, "statistics": statistical_report,
              "runtime_seconds": time.perf_counter() - started, "utc": datetime.now(timezone.utc).isoformat(),
              "independence": "NumPy reconstruction; imports no evaluator/analyzer/policy code; no scoring or model fitting",
              "inputs_sha256": inputs.hashes, "historical_script_mappings": inputs.historical_script_mappings,
              "inputs_unchanged": True, "command": [sys.executable, *sys.argv]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False); f.write("\n")
    print(json.dumps({"status": "PASS", "report": str(output), "seconds": report["runtime_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
