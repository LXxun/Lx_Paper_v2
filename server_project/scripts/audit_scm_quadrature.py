#!/usr/bin/env python3
"""Audit Gauss-Hermite sensitivity on fixed TRAIN-only states.

This script never selects a method hyperparameter or modifies configuration.
Orders start at Q11/Q21/Q41 and escalate through Q81/Q161/Q321/Q641 (or
the CLI limit) only when the predefined numerical gate requires it.
No order is certified exact MI. High-order stability is the core's concern.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from acquisition_core import GaussianCommittee


ORDERS = (11, 21, 41)
LAMBDAS = (0.0, 0.1, 0.3, 1.0)
PAIRS = ((11, 21), (21, 41), (11, 41))
BOUND_TOLERANCE = 1e-8
ADAPTIVE_DIFFERENCE_TOLERANCE = 0.005
DEFAULT_MAX_QUADRATURE_ORDER = 641


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def entropy_bounds(log_joint):
    # All observed states are normalized by the core. Compute bounds directly
    # from joint weights without relying on a utility implementation helper.
    p = np.exp(log_joint)
    p = p / p.sum(axis=(1, 2), keepdims=True)
    py = p.sum(axis=1)
    entropy_y = -np.sum(py * np.log(np.maximum(py, np.finfo(float).tiny)), axis=1)
    entropy_joint = -np.sum(p * np.log(np.maximum(p, np.finfo(float).tiny)), axis=(1, 2))
    return entropy_y, entropy_joint - entropy_y, entropy_joint


def location(array, labels, mask=None):
    candidate = np.asarray(array).copy()
    if mask is not None:
        candidate[mask] = -np.inf
    flat = int(np.argmax(candidate))
    i, j = np.unravel_index(flat, candidate.shape)
    return {"state": labels[i], "state_index": int(i), "channel": int(j), "value": float(candidate[i, j])}


def summarize_bounds(d, u, hy, hm_y, hmy, labels, observed):
    quantities = {"D": d, "U": u}
    bounds = {"D": hy[:, None], "U": hm_y[:, None], "D_plus_U": hmy[:, None]}
    quantities["D_plus_U"] = d + u
    results = {}
    for name, values in quantities.items():
        below = -values
        above = values - bounds[name]
        available = values[~observed]
        results[name] = {
            "minimum_all_channels": float(values.min()),
            "maximum_all_channels": float(values.max()),
            "minimum_available_channels": float(available.min()),
            "negative_count_raw": int(np.count_nonzero(values < 0.0)),
            "negative_count_beyond_tolerance": int(np.count_nonzero(values < -BOUND_TOLERANCE)),
            "negative_available_count_beyond_tolerance": int(np.count_nonzero(available < -BOUND_TOLERANCE)),
            "upper_bound_exceedance_count_raw": int(np.count_nonzero(above > 0.0)),
            "upper_bound_exceedance_count_beyond_tolerance": int(np.count_nonzero(above > BOUND_TOLERANCE)),
            "upper_bound_available_exceedance_count_beyond_tolerance": int(np.count_nonzero(above[~observed] > BOUND_TOLERANCE)),
            "largest_lower_bound_exceedance": max(0.0, float(below.max())),
            "largest_upper_bound_exceedance": max(0.0, float(above.max())),
            "worst_lower_bound_location": location(below, labels),
            "worst_upper_bound_location": location(above, labels),
        }
    return results


def audit_one(data_dir, seed, quality, max_order):
    data_path = data_dir / f"seed_{seed}.npz"
    loaded_keys = ["train_x", "train_y", "train_run_ids", f"mu_{quality}", f"var_{quality}"]
    with np.load(data_path, allow_pickle=False) as data:
        train_y = np.asarray(data["train_y"])
        classes = np.unique(train_y)
        if len(classes) != 4 or any(np.count_nonzero(train_y == c) < 2 for c in classes):
            raise ValueError("Audit requires four classes with at least two training runs each")
        selected_indices = np.concatenate([np.flatnonzero(train_y == c)[:2] for c in classes])
        x = np.array(data["train_x"][selected_indices], dtype=np.float64)
        run_ids = data["train_run_ids"][selected_indices].tolist()
        committee = GaussianCommittee(data[f"mu_{quality}"], data[f"var_{quality}"], batch_size=8)
    if len(x) != 8 or x.shape[1] < 2:
        raise ValueError("Audit requires at least eight training runs and two channels")
    initial = committee.initial(1)
    after0 = committee.observe(committee.initial(8), np.zeros(8, dtype=int), x[:, 0])
    after01 = committee.observe(after0, np.ones(8, dtype=int), x[:, 1])
    state = np.concatenate([initial, after0, after01], axis=0)
    observed = np.zeros((len(state), committee.D), dtype=bool)
    observed[1:9, 0] = True
    observed[9:, :2] = True
    labels = ["initial"] + [f"train_index_{i}_after_channel_0" for i in selected_indices] + [
        f"train_index_{i}_after_channels_0_1" for i in selected_indices
    ]
    hy, hm_y, hmy = entropy_bounds(state)
    by_order = {}
    utilities = {}
    for order in ORDERS:
        d, u, _ = committee.utilities(state, quadrature_nodes=order)
        if not np.isfinite(d).all() or not np.isfinite(u).all():
            raise AssertionError(f"Non-finite utilities: seed={seed}, quality={quality}, Q={order}")
        utilities[order] = (d, u)
        by_order[str(order)] = {
            "bounds": summarize_bounds(d, u, hy, hm_y, hmy, labels, observed),
            "D": d.tolist(),
            "U": u.tolist(),
        }
    comparisons = {}
    pairs = list(PAIRS)
    adaptive_steps = []
    while pairs:
        low, high = pairs.pop(0)
        d_low, u_low = utilities[low]
        d_high, u_high = utilities[high]
        d_error, u_error = np.abs(d_low - d_high), np.abs(u_low - u_high)
        item = {
            "max_absolute_D_difference": float(d_error.max()),
            "max_absolute_U_difference": float(u_error.max()),
            "max_absolute_D_available_difference": float(d_error[~observed].max()),
            "max_absolute_U_available_difference": float(u_error[~observed].max()),
            "D_difference_location": location(d_error, labels),
            "U_difference_location": location(u_error, labels),
            "selection_agreement": {},
        }
        for lam in LAMBDAS:
            lower_scores = d_low - lam * u_low
            higher_scores = d_high - lam * u_high
            lower_scores[observed] = -np.inf
            higher_scores[observed] = -np.inf
            lower_choices = lower_scores.argmax(axis=1)
            higher_choices = higher_scores.argmax(axis=1)
            if observed[np.arange(len(state)), lower_choices].any() or observed[np.arange(len(state)), higher_choices].any():
                raise AssertionError("Already observed channel selected")
            agree = lower_choices == higher_choices
            sorted_high = np.sort(higher_scores, axis=1)
            high_margin = sorted_high[:, -1] - sorted_high[:, -2]
            # Difference under the higher-order approximation, not true regret.
            higher_score_loss = higher_scores[np.arange(len(state)), higher_choices] - higher_scores[np.arange(len(state)), lower_choices]
            item["selection_agreement"][str(lam)] = {
                "agree_count": int(agree.sum()),
                "state_count": len(state),
                "agreement_fraction": float(agree.mean()),
                "lower_order_choices": lower_choices.tolist(),
                "higher_order_choices": higher_choices.tolist(),
                "higher_order_top_two_score_margin": high_margin.tolist(),
                "max_higher_order_score_loss_for_lower_order_choice": float(higher_score_loss.max()),
                "disagreements": [
                    {"state": labels[i], "lower_choice": int(lower_choices[i]),
                     "higher_choice": int(higher_choices[i]),
                     "higher_order_margin": float(high_margin[i]),
                     "higher_order_score_loss": float(higher_score_loss[i])}
                    for i in np.flatnonzero(~agree)
                ],
            }
        comparisons[f"Q{low}_vs_Q{high}"] = item
        if low != 11 and high < max_order:
            reasons = []
            if max(item["max_absolute_D_difference"], item["max_absolute_U_difference"]) >= ADAPTIVE_DIFFERENCE_TOLERANCE:
                reasons.append("maximum_all_channel_D_or_U_adjacent_order_difference_at_least_0.005_nats")
            if any(e["negative_count_beyond_tolerance"] or e["upper_bound_exceedance_count_beyond_tolerance"] for e in by_order[str(high)]["bounds"].values()):
                reasons.append("higher_order_information_bound_violation")
            if reasons:
                next_order = 2 * high - 1
                next_d, next_u, _ = committee.utilities(state, quadrature_nodes=next_order)
                if not np.isfinite(next_d).all() or not np.isfinite(next_u).all():
                    raise AssertionError(f"Non-finite Q{next_order} utilities")
                utilities[next_order] = (next_d, next_u)
                by_order[str(next_order)] = {
                    "bounds": summarize_bounds(next_d, next_u, hy, hm_y, hmy, labels, observed),
                    "D": next_d.tolist(), "U": next_u.tolist(),
                }
                pairs.append((high, next_order))
                adaptive_steps.append({"from_comparison": f"Q{low}_vs_Q{high}", "added_order": next_order, "reasons": reasons})
    return {
        "seed": seed, "prior_quality": quality, "input_npz": str(data_path),
        "input_npz_sha256": digest(data_path), "loaded_array_keys": loaded_keys,
        "training_indices": selected_indices.tolist(), "training_run_ids": run_ids,
        "training_state_class_labels": train_y[selected_indices].tolist(),
        "adaptive_escalation_steps": adaptive_steps,
        "states": labels, "observed_masks": observed.tolist(),
        "entropy_bounds_nats": {"H_Y": hy.tolist(), "H_M_given_Y": hm_y.tolist(), "H_M_Y": hmy.tolist()},
        "by_order": by_order, "comparisons": comparisons,
    }


def aggregate(results):
    summary = {"comparison": {}, "bounds": {}}
    comparison_names = list(dict.fromkeys(name for r in results for name in r["comparisons"]))
    for name in comparison_names:
        items = [r["comparisons"][name] for r in results if name in r["comparisons"]]
        summary["comparison"][name] = {
            key: max(item[key] for item in items)
            for key in ["max_absolute_D_difference", "max_absolute_U_difference",
                        "max_absolute_D_available_difference", "max_absolute_U_available_difference"]
        }
        agreements = {}
        for lam in LAMBDAS:
            entries = [item["selection_agreement"][str(lam)] for item in items]
            n = sum(e["state_count"] for e in entries)
            agree = sum(e["agree_count"] for e in entries)
            agreements[str(lam)] = {
                "agree_count": agree, "state_count": n, "agreement_fraction": agree / n,
                "max_higher_order_score_loss_for_lower_order_choice": max(
                    e["max_higher_order_score_loss_for_lower_order_choice"] for e in entries
                ),
            }
        summary["comparison"][name]["selection_agreement"] = agreements
        summary["comparison"][name]["scenario_replicate_count"] = len(items)
    significant_violations = 0
    orders = sorted(set(int(order) for r in results for order in r["by_order"]))
    for order in orders:
        order_result = {}
        for quantity in ["D", "U", "D_plus_U"]:
            entries = [r["by_order"][str(order)]["bounds"][quantity] for r in results if str(order) in r["by_order"]]
            combined = {
                "minimum_all_channels": min(e["minimum_all_channels"] for e in entries),
                "largest_lower_bound_exceedance": max(e["largest_lower_bound_exceedance"] for e in entries),
                "largest_upper_bound_exceedance": max(e["largest_upper_bound_exceedance"] for e in entries),
                "negative_count_beyond_tolerance": sum(e["negative_count_beyond_tolerance"] for e in entries),
                "upper_bound_exceedance_count_beyond_tolerance": sum(e["upper_bound_exceedance_count_beyond_tolerance"] for e in entries),
            }
            significant_violations += combined["negative_count_beyond_tolerance"] + combined["upper_bound_exceedance_count_beyond_tolerance"]
            order_result[quantity] = combined
        summary["bounds"][str(order)] = order_result
    summary["has_bound_violation_beyond_tolerance"] = significant_violations > 0
    summary["has_any_top_choice_disagreement"] = any(
        e["agreement_fraction"] < 1.0
        for item in summary["comparison"].values() for e in item["selection_agreement"].values()
    )
    optional_orders = sorted(set(int(q) for r in results for q in r["by_order"]) - set(ORDERS))
    summary["optional_order_scenario_replicate_count"] = {
        str(order): sum(str(order) in r["by_order"] for r in results) for order in optional_orders
    }
    highest_order = []
    for r in results:
        highest = max(int(q) for q in r["by_order"])
        name = f"Q{(highest + 1) // 2}_vs_Q{highest}"
        item = r["comparisons"][name]
        largest_difference = max(item["max_absolute_D_difference"], item["max_absolute_U_difference"])
        largest_choice_loss = max(e["max_higher_order_score_loss_for_lower_order_choice"] for e in item["selection_agreement"].values())
        bound_violation = any(e["negative_count_beyond_tolerance"] or e["upper_bound_exceedance_count_beyond_tolerance"] for e in r["by_order"][str(highest)]["bounds"].values())
        highest_order.append({
            "seed": r["seed"], "prior_quality": r["prior_quality"], "highest_order_comparison": name,
            "largest_all_channel_D_or_U_difference": largest_difference,
            "largest_choice_score_loss": largest_choice_loss,
            "utility_difference_at_or_above_predefined_tolerance": largest_difference >= ADAPTIVE_DIFFERENCE_TOLERANCE,
            "highest_order_bound_violation": bool(bound_violation),
            "precision_gate_met": largest_difference < ADAPTIVE_DIFFERENCE_TOLERANCE and not bound_violation,
        })
    summary["highest_order_sensitivity_by_scenario"] = highest_order
    summary["has_highest_order_sensitivity_warning"] = any(
        not r["precision_gate_met"]
        for r in highest_order
    )
    summary["precision_gate_met_all_scenarios"] = all(r["precision_gate_met"] for r in highest_order)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    parser.add_argument("--max-order", type=int, default=DEFAULT_MAX_QUADRATURE_ORDER,
                        help="maximum adaptive order: 41, 81, 161, 321, 641, ...; default 641")
    args = parser.parse_args()
    multiplier, remainder = divmod(args.max_order - 1, 40)
    if remainder or multiplier < 1 or multiplier & (multiplier - 1):
        parser.error("--max-order must be in the 41, 81, 161, 321, 641, ... sequence")
    started = time.time()
    results = []
    for seed in args.seeds:
        for quality in ["clean", "perturbed"]:
            result = audit_one(args.data_dir, seed, quality, args.max_order)
            results.append(result)
            print(json.dumps({"completed_seed": seed, "quality": quality,
                              "seconds_so_far": round(time.time() - started, 3)}), flush=True)
    summary = aggregate(results)
    report = {
        "schema_version": "scm_quadrature_audit_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_completed": True,
        "numerical_warning": summary["has_bound_violation_beyond_tolerance"] or summary["has_any_top_choice_disagreement"] or summary["has_highest_order_sensitivity_warning"],
        "seeds": args.seeds, "base_orders": list(ORDERS), "lambdas_checked": list(LAMBDAS),
        "bounds_tolerance_nats": BOUND_TOLERANCE,
        "state_protocol": "One initial state plus the first two training rows per class after observing channel 0, then channels 0 and 1; 17 states per seed/scenario. Training labels are used only for fixed balanced audit-state selection, never diagnosis accuracy.",
        "adaptive_precision_rule": {"gate": "max all-channel absolute adjacent-order difference for BOTH D and U is strictly below 0.005 nats, and no higher-order information-bound violation",
                                    "difference_tolerance_nats": ADAPTIVE_DIFFERENCE_TOLERANCE,
                                    "bound_tolerance_nats": BOUND_TOLERANCE,
                                    "maximum_order": args.max_order,
                                    "decision_uses_diagnostic_accuracy": False,
                                    "decision_uses_top_choice_agreement": False},
        "inputs_excluded": ["validation features", "validation labels", "test features", "test labels", "truth arrays"],
        "interpretation": [
            "Reported differences are quadrature-order sensitivity, not errors relative to exact MI.",
            "Successive quadrature differences are only a convergence diagnostic; even Q321 is not certified exact.",
            "No method hyperparameter is chosen and no configuration is changed.",
            "All utility matrices include already observed channels for diagnostics; selection comparisons mask them.",
            "Strict argmax uses the lowest-index tie break, matching NumPy; top-choice changes near ties need score-margin context.",
            "The fixed two training rows per class form a small audit set, not an exhaustive convergence certificate.",
        ],
        "summary": summary, "results": results,
        "duration_seconds": round(time.time() - started, 3),
        "core_script_sha256": digest(Path(__file__).with_name("acquisition_core.py")),
        "audit_script_sha256": digest(Path(__file__)),
        "numpy_version": np.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "audit_completed": True,
                      "numerical_warning": report["numerical_warning"], "summary": summary}), flush=True)


if __name__ == "__main__":
    main()
