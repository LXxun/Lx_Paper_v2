#!/usr/bin/env python3
"""Independent read-only DGR-004 result verification; run only on the server.

No experimental module or analysis function is imported. Frozen Gaussian
parameters and saved actions suffice to reconstruct diagnostic posteriors.
Only the new verification/<cohort>.json report is written. Existing products
are never changed, including a prior verification report.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "2")

import numpy as np


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contains(parent, path):
    return parent == path or parent in path.parents


def normalized_log_weights(values):
    # Different reduction from reliability_core.logsumexp: logaddexp.reduce.
    return values - np.logaddexp.reduce(values, axis=1, keepdims=True)


def gaussian_terms(x, means, variances):
    # Independent diagonal Gaussian log density; no experimental code import.
    centered = np.asarray(x, dtype=np.float64)[:, None, :] - means[None, :, :]
    return (-0.5 * centered * centered / variances[None, :, :]
            - 0.5 * np.log(variances)[None, :, :] - 0.5 * np.log(2.0 * np.pi))


def close(left, right, message, atol=1e-8, rtol=1e-10):
    left, right = np.asarray(left), np.asarray(right)
    require(left.shape == right.shape, message + ": shape mismatch")
    require(np.isfinite(left).all() and np.isfinite(right).all(),
            message + ": nonfinite compared value")
    error = float(np.max(np.abs(left - right))) if left.size else 0.0
    require(np.allclose(left, right, atol=atol, rtol=rtol),
            f"{message}: maximum absolute difference {error:.17g}")
    return error


def strings(array):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in array]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "evaluation", "fresh"), required=True)
    args = parser.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    allowed = Path("/home/ubuntu/lx_project").resolve()
    require(platform.system() == "Linux", "Numerical verification must run on the Linux server")
    require(contains(allowed, project) and contains(project / "experiments", root),
            "Paths must stay inside the authorized lx_project project/experiments directory")
    require(root.name == "direct_gain_stability_trajectory", "Unexpected experiment directory")
    destination = root / "verification" / (args.cohort + ".json")
    require(not destination.exists(), "Existing verification report preserved: " + str(destination))
    started = time.perf_counter()
    inputs = {}
    report = {
        "experiment": "DGR-004", "cohort": args.cohort, "status": "RUNNING",
        "independent_implementation": "NumPy only; no imports from evaluator, analyzer or frozen policy code",
        "scope": "Saved action legality, diagnostic reconstruction, realized gains, full endpoints, shared targets and metric point estimates; no model fitting or bootstrap rerun",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": f"python scripts/verify_results.py --root {root} --project-root {project} --cohort {args.cohort}",
        "inputs_sha256": inputs,
    }

    def track(path):
        path = Path(path).resolve()
        digest = sha(path)
        if str(path) in inputs:
            require(inputs[str(path)] == digest, "Input changed between reads: " + str(path))
        inputs[str(path)] = digest
        return path

    def load_npz(path):
        with np.load(track(path), allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def load_json(path):
        return json.loads(track(path).read_text(encoding="utf-8-sig"))

    def load_csv(path):
        with track(path).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    try:
        track(__file__)
        protocol = load_json(root / "configs/protocol.json")
        lock = load_json(root / "training/selection_lock.json")
        require(lock["protocol_sha256"] == sha(root / "configs/protocol.json"),
                "Selection lock protocol hash mismatch")
        for item in lock["models"]:
            checkpoint_path = (root / item["checkpoint"]).resolve()
            require(contains(root, checkpoint_path), "Selected checkpoint outside experiment")
            require(sha(track(checkpoint_path)) == item["sha256"], "Selected checkpoint hash mismatch")
        model_seeds = [int(item["seed"]) for item in lock["models"]]
        require(len(model_seeds) == 5 and len(set(model_seeds)) == 5,
                "Exactly five distinct selected model seeds required")
        if "seeds" in protocol:
            require(sorted(model_seeds) == sorted(map(int, protocol["seeds"])),
                    "Selected model seeds differ from protocol")
        methods = ["CCG", "Global_OOF", "DGR_original"] + [f"DGR_seed_{seed}" for seed in sorted(model_seeds)]
        seed_methods = methods[3:]
        aggregate = "DGR_seed_mean"
        all_methods = methods + [aggregate]
        evaluation = root / "evaluation" / args.cohort
        analysis = root / "analysis" / args.cohort
        manifest = load_json(evaluation / "inputs.json")
        completion = load_json(evaluation / "complete.json")
        require(completion.get("status") == "complete", "Evaluation is not complete")
        require(completion["input_fingerprint"] == manifest["input_fingerprint"],
                "Evaluation completion and input manifest differ")
        for path, digest in manifest["files_sha256"].items():
            require(sha(track(path)) == digest, "Evaluation input differs from its frozen hash: " + path)
        if args.cohort == "fresh":
            boundary = load_json(root / "data/fresh_boundary.json")
            require(boundary.get("status") == "PASS" and boundary.get("independent_sources") is True,
                    "Fresh-source audit did not pass")
        acompletion = load_json(analysis / "completion.json")
        asummary_path = analysis / "summary.json"
        asummary = load_json(asummary_path)
        require(acompletion.get("status") == "PASS" and asummary.get("status") == "PASS",
                "Analysis is not complete")
        require(acompletion["summary_sha256"] == sha(asummary_path), "Analysis summary hash mismatch")
        for path, digest in asummary["inputs_sha256"].items():
            require(sha(track(path)) == digest, "Analysis input differs from its recorded hash: " + path)

        data = load_npz(root / "data" / f"cohort_{args.cohort}.npz")
        bank = load_npz(project / "outputs/reliability_v1/reference_bank.npz")
        x = np.asarray(data["X"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.int64)
        n, d = x.shape
        means = np.asarray(bank["means"], dtype=np.float64)
        variances = np.asarray(bank["variances"], dtype=np.float64)
        c = len(means)
        require(x.shape == (n, 41) and means.shape == variances.shape == (28, 41),
                "Unexpected diagnostic dimensions")
        require(np.isfinite(x).all() and np.isfinite(means).all() and
                np.isfinite(variances).all() and (variances > 0).all(), "Invalid Gaussian inputs")
        require(y.shape == (n,) and ((y >= 0) & (y < c)).all(), "Invalid class labels")
        require(len(np.unique(data["seed"])) == n, "Duplicate source identities")
        classes = np.unique(y)
        require(np.array_equal(classes, np.arange(c)), "Incomplete class coverage")
        class_indices = [np.flatnonzero(y == cls) for cls in classes]
        terms = gaussian_terms(x, means, variances)
        full_expected = normalized_log_weights(terms.sum(axis=2))
        rows = np.arange(n)
        expected = {}
        details = []

        def balanced(values):
            # Explicit class means, independent of analyzer's weight matrix.
            return float(np.mean([np.asarray(values)[block].mean() for block in class_indices]))

        def put(method, metric, scope, value):
            key = (method, metric, scope)
            require(key not in expected, "Duplicate independently reconstructed metric: " + str(key))
            expected[key] = float(value)

        for method in methods:
            path = evaluation / "trajectories" / (method + ".npz")
            saved = load_npz(path)
            meta = load_json(path.with_suffix(".json"))
            require(meta["npz_sha256"] == sha(path) and meta["input_fingerprint"] == manifest["input_fingerprint"],
                    "Trajectory digest/fingerprint mismatch: " + method)
            for key in ("y", "seed", "run_id", "fault_id"):
                require(np.array_equal(saved[key], data[key]), f"Trajectory source identity mismatch: {method}/{key}")
            require(np.array_equal(saved["source"], rows), "Trajectory source order mismatch")
            require(np.array_equal(saved["budgets"], np.arange(17)), "Trajectory budgets mismatch")
            require(str(saved["method_name"].item()) == method, "Trajectory method name mismatch")
            actions = saved["actions"]
            scores = np.asarray(saved["scores"], dtype=np.float64)
            history = np.asarray(saved["logq"], dtype=np.float64)
            require(actions.shape == (n, 16) and np.issubdtype(actions.dtype, np.integer), "Invalid action array")
            require(scores.shape == (n, 16, d) and history.shape == (n, 17, c), "Invalid trajectory shape")
            require(((actions >= 0) & (actions < d)).all(), "Action outside channel range")
            mask = np.zeros((n, d), dtype=bool)
            reconstructed = np.empty_like(history)
            reconstructed[:, 0] = -np.log(c)
            predicted_error = 0.0
            for t in range(16):
                action = actions[:, t]
                require((~mask[rows, action]).all(), f"Repeated channel at step {t}: {method}")
                require(np.isfinite(scores[:, t][~mask]).all(), f"Nonfinite legal score: {method}/{t}")
                require(np.isneginf(scores[:, t][mask]).all(), f"Illegal scores not masked: {method}/{t}")
                chosen = np.argmax(np.where(mask, -np.inf, scores[:, t]), axis=1)
                require(np.array_equal(chosen, action), f"Saved action differs from legal score argmax: {method}/{t}")
                predicted_error = max(predicted_error, close(
                    saved["predicted_gains"][:, t], scores[rows, t, action],
                    f"Selected predicted gain mismatch: {method}/{t}", atol=1e-12, rtol=1e-12))
                mask[rows, action] = True
                # Rebuild from the observed set, without sequential evaluator code.
                observed_log_density = np.where(mask[:, None, :], terms, 0.0).sum(axis=2)
                reconstructed[:, t + 1] = normalized_log_weights(observed_log_density)
            posterior_error = close(history, reconstructed, "Diagnostic posterior mismatch: " + method)
            realized = np.diff(reconstructed[rows[:, None], np.arange(17)[None, :], y[:, None]], axis=1)
            gain_error = close(saved["realized_gains"], realized, "Realized gain mismatch: " + method)
            endpoint_error = close(saved["full_logq"], full_expected, "Full endpoint mismatch: " + method)
            # Extend saved terminal posterior with exactly the remaining channels.
            extended = normalized_log_weights(history[:, 16] + np.where(~mask[:, None, :], terms, 0.0).sum(axis=2))
            extension_error = close(extended, full_expected, "Remaining-channel endpoint mismatch: " + method)
            correct = (np.argmax(history, axis=2) == y[:, None]).astype(float) * 100.0
            nll = -history[rows[:, None], np.arange(17)[None, :], y[:, None]]
            # Exact trapezoid coefficients for x=[0,1,2,4,8], independently expanded.
            low_area = (0.5 * correct[:, 0] + correct[:, 1] + 1.5 * correct[:, 2]
                        + 3.0 * correct[:, 4] + 2.0 * correct[:, 8]) / 8.0
            full_area = (0.5 * correct[:, 0] + correct[:, 1:16].sum(axis=1) + 0.5 * correct[:, 16]) / 16.0
            nll_area = (0.5 * nll[:, 0] + nll[:, 1:16].sum(axis=1) + 0.5 * nll[:, 16]) / 16.0
            for t in range(17):
                put(method, "BAC", f"budget_{t}", balanced(correct[:, t]))
                put(method, "NLL", f"budget_{t}", nll[:, t].mean())
            put(method, "BAC_AUC", "budgets_0_1_2_4_8", balanced(low_area))
            put(method, "BAC_AUC", "all_budgets_0_to_16", balanced(full_area))
            put(method, "NLL_AUC", "all_budgets_0_to_16", nll_area.mean())
            prediction_disagreement = np.argmax(history, axis=2) != np.argmax(reconstructed, axis=2)
            # Posterior agreement can differ at floating-point class ties; report explicitly.
            details.append({"method": method, "legal_unique_actions": True,
                            "max_posterior_absolute_error": posterior_error,
                            "max_realized_gain_absolute_error": gain_error,
                            "max_selected_prediction_absolute_error": predicted_error,
                            "max_full_endpoint_absolute_error": endpoint_error,
                            "max_extended_endpoint_absolute_error": extension_error,
                            "reconstructed_argmax_disagreements": int(prediction_disagreement.sum()),
                            "primary_BAC_AUC": expected[(method, "BAC_AUC", "budgets_0_1_2_4_8")]})
        report["trajectories"] = details

        shared_path = evaluation / "shared_states.npz"
        shared = load_npz(shared_path)
        shared_meta = load_json(shared_path.with_suffix(".json"))
        require(shared_meta["npz_sha256"] == sha(shared_path) and
                shared_meta["input_fingerprint"] == manifest["input_fingerprint"],
                "Shared-state digest/fingerprint mismatch")
        source = np.asarray(shared["source"], dtype=np.int64)
        budget = np.asarray(shared["budget"], dtype=np.int64)
        mask = np.asarray(shared["mask"], dtype=bool)
        candidates = np.asarray(shared["candidate_mask"], dtype=bool)
        ns = len(source)
        require(source.shape == budget.shape == (ns,) and ((source >= 0) & (source < n)).all(), "Invalid shared source array")
        require(mask.shape == candidates.shape == (ns, d) and np.array_equal(candidates, ~mask), "Candidate-mask inconsistency")
        require(np.array_equal(mask.sum(axis=1), budget), "Shared budget differs from observation mask")
        require(len(set(zip(source.tolist(), budget.tolist()))) == ns, "Duplicate shared run/budget state")
        for key in ("y", "seed", "run_id", "fault_id"):
            require(np.array_equal(shared[key], data[key][source]), "Shared source identity mismatch: " + key)
        require(np.isnan(shared["observed_x"][~mask]).all(), "Unread shared value was exposed")
        observed_error = close(shared["observed_x"][mask], x[source][mask], "Shared observed values mismatch")
        state_terms = terms[source]
        state_logq = normalized_log_weights(np.where(mask[:, None, :], state_terms, 0.0).sum(axis=2))
        shared_q_error = close(shared["logq"], state_logq, "Shared posterior reconstruction mismatch")
        close(shared["q"], np.exp(state_logq), "Shared probability reconstruction mismatch")
        actual_delta = state_terms[np.arange(ns), y[source], :] - np.logaddexp.reduce(state_logq[:, :, None] + state_terms, axis=1)
        target_error = close(shared["Delta"][candidates], actual_delta[candidates], "Shared realized target reconstruction mismatch")
        shared_methods = strings(shared["method_names"])
        require(set(shared_methods) == set(methods) and len(shared_methods) == len(methods), "Shared method set differs")
        method_order = [shared_methods.index(method) for method in methods]
        predictions = np.asarray(shared["scores"], dtype=np.float64)[:, :, method_order]
        targets = np.asarray(shared["Delta"], dtype=np.float64)
        m = len(methods)
        state_mse, state_gain = np.empty((ns, m)), np.empty((ns, m))
        chosen = np.empty((ns, m), dtype=int)
        for s in range(ns):
            legal = np.flatnonzero(candidates[s])
            require(len(legal) > 0 and np.isfinite(predictions[s, legal]).all(), "Invalid shared candidate scores")
            estimates = predictions[s, legal]
            residuals = estimates - targets[s, legal, None]
            state_mse[s] = np.mean(residuals * residuals, axis=0)
            chosen[s] = legal[np.argmax(estimates, axis=0)]
            state_gain[s] = targets[s, chosen[s]]
        require(np.array_equal(chosen, shared["chosen"][:, method_order]), "Shared chosen candidates differ from legal argmax")
        saved_mse_error = close(shared["candidate_mse"][:, method_order], state_mse, "Saved shared per-state MSE mismatch")
        saved_gain_error = close(shared["selected_realized_gain"][:, method_order], state_gain, "Saved shared selected gain mismatch")
        scopes = [("decision_t_lt_16", budget < 16), ("terminal_t_eq_16", budget == 16),
                  ("all_sampled_budgets", np.ones(ns, dtype=bool))]
        scopes += [(f"budget_{b}", budget == b) for b in sorted(set(budget.tolist()))]
        for scope, take in scopes:
            per_source_mse, per_source_gain = np.empty((n, m)), np.empty((n, m))
            sizes = []
            for s in range(n):
                keep = take & (source == s)
                require(keep.any(), "Missing shared source/budget coverage: " + scope)
                sizes.append(int(keep.sum()))
                per_source_mse[s] = state_mse[keep].mean(axis=0)
                per_source_gain[s] = state_gain[keep].mean(axis=0)
            require(len(set(sizes)) == 1, "Unequal shared-state coverage: " + scope)
            for j, method in enumerate(methods):
                mse_value = balanced(per_source_mse[:, j])
                put(method, "candidate_MSE", scope, mse_value)
                put(method, "candidate_RMSE", scope, np.sqrt(mse_value))
                put(method, "selected_realized_gain", scope, balanced(per_source_gain[:, j]))
        # Mean of individually evaluated metrics, never probabilities or scores.
        dimensions = [(metric, scope) for method, metric, scope in expected if method == "CCG"]
        for metric, scope in dimensions:
            put(aggregate, metric, scope, np.mean([expected[(method, metric, scope)] for method in seed_methods]))
        report["shared_states"] = {"sources": n, "states": ns,
                                    "max_observed_value_error": observed_error,
                                    "max_logq_error": shared_q_error,
                                    "max_target_error": target_error,
                                    "max_saved_state_MSE_error": saved_mse_error,
                                    "max_saved_selected_gain_error": saved_gain_error,
                                    "scopes": [scope for scope, _ in scopes]}

        metrics = load_csv(analysis / "metrics.csv")
        required_columns = {"cohort", "method", "metric", "scope", "unit", "higher_is_better", "value",
                            "source_ci_low", "source_ci_high", "seed_source_ci_low", "seed_source_ci_high",
                            "n_sources", "n_classes", "n_model_seeds"}
        require(len(metrics) > 0 and required_columns.issubset(metrics[0]), "metrics.csv schema missing required fields")
        actual_keys = [(r["method"], r["metric"], r["scope"]) for r in metrics]
        require(len(set(actual_keys)) == len(metrics) and set(actual_keys) == set(expected), "metrics.csv metric coverage or duplicates differ")
        max_metric_error = 0.0
        for row in metrics:
            key = (row["method"], row["metric"], row["scope"])
            require(row["cohort"] == args.cohort, "Metric cohort mismatch")
            require(int(row["n_sources"]) == n and int(row["n_classes"]) == c, "Metric source/class count mismatch")
            require(int(row["n_model_seeds"]) == (5 if row["method"] == aggregate else 1), "Metric seed count mismatch")
            unit = {"BAC": "percent", "BAC_AUC": "percent", "NLL": "nats", "NLL_AUC": "nats",
                    "candidate_MSE": "nats_squared", "candidate_RMSE": "nats", "selected_realized_gain": "nats"}[row["metric"]]
            require(row["unit"] == unit, "Metric unit mismatch: " + str(key))
            higher = row["metric"] in ("BAC", "BAC_AUC", "selected_realized_gain")
            require(row["higher_is_better"] == str(higher), "Metric comparison direction mismatch")
            max_metric_error = max(max_metric_error, close(np.asarray(float(row["value"])), np.asarray(expected[key]),
                                                           "Analysis point value mismatch: " + str(key), atol=1e-10, rtol=1e-10))
            for prefix in ("source", "seed_source"):
                low, high = float(row[prefix + "_ci_low"]), float(row[prefix + "_ci_high"])
                require(np.isfinite([low, high]).all() and low <= high, "Malformed stored CI; not independently re-estimated")
        pairs = load_csv(analysis / "paired_comparisons.csv")
        max_pair_error = 0.0
        for row in pairs:
            left = expected[(row["left"], row["metric"], row["scope"])]
            right = expected[(row["right"], row["metric"], row["scope"])]
            max_pair_error = max(max_pair_error, close(np.asarray(float(row["difference"])), np.asarray(left - right),
                                                       "Paired point difference mismatch", atol=1e-10, rtol=1e-10))
        primary = [r for r in pairs if r["primary_contrast"] == "True"]
        require(len(primary) == 1 and primary[0]["left"] == "CCG" and primary[0]["right"] == aggregate and
                primary[0]["metric"] == "BAC_AUC" and primary[0]["scope"] == "budgets_0_1_2_4_8",
                "Primary contrast definition mismatch")
        report["analysis_crosscheck"] = {"metric_rows": len(metrics), "paired_rows": len(pairs),
                                         "maximum_metric_absolute_difference": max_metric_error,
                                         "maximum_pair_difference_error": max_pair_error,
                                         "primary_CCG_minus_five_seed_mean": float(primary[0]["difference"]),
                                         "BAC_weighting": "explicit equal-class mean of within-class source means",
                                         "NLL_weighting": "equal source runs",
                                         "seed_aggregation": "mean of five separately evaluated metric values",
                                         "bootstrap_note": "CI schema and finite ordered endpoints checked; bootstrap draws not recalculated"}
        require(all(sha(path) == digest for path, digest in inputs.items()), "An input changed during verification")
        report.update(status="PASS", n_sources=n, n_classes=c, n_methods=len(methods),
                      inputs_unchanged=True, wall_seconds=time.perf_counter() - started)
    except Exception as exc:
        report.update(status="FAIL", error_type=type(exc).__name__, error=str(exc),
                      wall_seconds=time.perf_counter() - started)
        raise
    finally:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"status": report["status"], "cohort": args.cohort,
                          "report": str(destination)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
