#!/usr/bin/env python3
"""Read-only audit and report of outer-class-weight TEP experiments.

Recomputes trajectory metrics, calibration objectives, stopping policies and
saved-bootstrap percentiles. Fits nothing and draws no new bootstrap samples.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

VERSION = "weight_tep_report_v2"
OUTER = ["q", "neighbor", "half", "global", "temperature", "gate"]
BACKGROUND = ["posterior_mean_separation", "knn_empirical_gain", "oof_global", "plugin_eig"]
METHODS = OUTER + BACKGROUND
DATASETS = ["validation", "old_test", "confirmation_v1", "confirmation_v2"]
BUDGETS = [0, 1, 2, 4, 8, 16, 41]
AUC_BUDGETS = [0, 1, 2, 4, 8]
MAIN = ["gate", "q", "global", "neighbor", "temperature"]
LABELS = {"gate": "State-dependent gate", "q": "Original CCG weights", "neighbor": "Neighbor weights",
          "half": "Equal mixture", "global": "Global mixture", "temperature": "Temperature weights",
          "posterior_mean_separation": "Posterior separation", "knn_empirical_gain": "Full kNN empirical gain",
          "oof_global": "OOF global gain", "plugin_eig": "Plug-in EIG"}
COLORS = dict(zip(MAIN, ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]))
METRICS = {"bac": "balanced_accuracy_observed_classes", "nll": "nll_all_28_classes",
           "macro_f1": "macro_f1_observed_classes", "accuracy": "accuracy"}
PAIR_METRICS = {"auc_0_8": "normalized_bac_auc_0_8", "bac8": "bac_at_8", "bac16": "bac_at_16",
                "nll8": "nll_at_8", "nll16": "nll_at_16"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


class Sources:
    def __init__(self):
        self.files = {}

    def add(self, path):
        path = Path(path).resolve()
        entry = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}
        if str(path) in self.files and self.files[str(path)] != entry:
            raise RuntimeError("Source changed during report: " + str(path))
        self.files[str(path)] = entry
        return path

    def json(self, path):
        return json.loads(self.add(path).read_text(encoding="utf-8"))

    def npz(self, path):
        with np.load(self.add(path), allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}

    def verify(self):
        for path in list(self.files):
            self.add(path)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def close(actual, expected, note, atol=1e-10):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=atol, err_msg=note)


def logsoftmax(values):
    peak = values.max(axis=-1, keepdims=True)
    return values - peak - np.log(np.exp(values - peak).sum(axis=-1, keepdims=True))


def point(y, correct, nll, cost=None):
    result = {"bac": float(np.mean([correct[y == c].mean() for c in np.unique(y)])), "nll": float(nll.mean())}
    if cost is not None:
        result["cost"] = float(cost.mean())
    return result


def metrics(y, lp):
    pred = lp.argmax(axis=1)
    result = point(y, (pred == y).astype(float), -lp[np.arange(len(y)), y])
    result["macro_f1"] = float(np.mean([2 * np.sum((pred == c) & (y == c)) /
                                        (np.sum(pred == c) + np.sum(y == c)) for c in np.unique(y)]))
    result["accuracy"] = float(np.mean(pred == y))
    return result


def load_rollout(path, method, sources):
    r = sources.npz(path)
    y, lp = r["ys"], r["logp_states_0_to_16"]
    n = len(y)
    if lp.shape != (n, 17, 28) or r["logp_full41"].shape != (n, 28) or r["paths"].shape != (n, 41):
        raise ValueError("Unexpected trajectory shape: " + str(path))
    np.testing.assert_array_equal(np.unique(y), np.arange(28))
    for key in ["logp_states_0_to_16", "logp_full41", "maxgain", "predicted_selected_gains", "realized_selected_gains"]:
        if not np.isfinite(r[key]).all():
            raise ValueError("Nonfinite trajectory field: " + key)
    for key in ["maxgain", "predicted_selected_gains", "realized_selected_gains"]:
        if r[key].shape != (n, 16):
            raise ValueError("Unexpected gain shape")
    np.testing.assert_array_equal(np.sort(r["paths"], axis=1), np.broadcast_to(np.arange(41), (n, 41)))
    close(np.exp(lp).sum(axis=2), 1, "Posterior normalization")
    close(np.exp(r["logp_full41"]).sum(axis=1), 1, "Full posterior normalization")
    truth = lp[np.arange(n)[:, None], np.arange(17)[None, :], y[:, None]]
    close(np.diff(truth, axis=1), r["realized_selected_gains"], "Realized gains align with states")
    close(r["predicted_selected_gains"], r["maxgain"], "Selected action is score maximum")
    if len(r["source_seeds"]) != n or len(np.unique(r["source_seeds"])) != n:
        raise ValueError("Missing or repeated run seeds")
    if method in OUTER:
        mass, alpha = r["auxiliary_class_weights_0_to_15"], r["mixture_alpha_0_to_15"]
        if mass.shape != (n, 16, 28) or alpha.shape != (n, 16) or not np.isfinite(mass).all() or (mass < 0).any():
            raise ValueError("Invalid outer-weight trajectories")
        close(mass.sum(axis=2), 1, "Auxiliary class-weight normalization")
        if method in ["gate", "global", "half"]:
            if not np.isfinite(alpha).all() or (alpha < 0).any() or (alpha > 1).any():
                raise ValueError("Invalid mixture alpha")
        elif not np.isnan(alpha).all():
            raise ValueError("Non-mixture rule should not report an alpha")
        if method == "q":
            close(mass, np.exp(lp[:, :16]), "q outer weights equal original diagnosis")
        if str(r["gain_unit"].item()) != "nats":
            raise ValueError("Outer gains must have nats units")
    return r


def describe(roll, dataset, method):
    curve = {b: metrics(roll["ys"], roll["logp_full41"] if b == 41 else roll["logp_states_0_to_16"][:, b]) for b in BUDGETS}
    row = {"dataset": dataset, "scope": "independent_confirmation" if dataset == "confirmation_v2" else "reused_data",
           "method": method, "type": "outer_weight_only" if method in OUTER else "background_multiple_components",
           "n": len(roll["ys"]), "normalized_bac_auc_0_8": float(np.trapezoid([curve[b]["bac"] for b in AUC_BUDGETS], AUC_BUDGETS) / 8),
           "elapsed_seconds": float(roll["elapsed_seconds"])}
    for budget in [4, 8, 16, 41]:
        for metric in ["bac", "nll", "macro_f1"]:
            row[f"{metric}_at_{budget}"] = curve[budget][metric]
    return row, curve


def verify_calibration(model, states):
    labels, source, folds, mask = (states[k] for k in ["labels", "source_row", "fold_id", "mask"])
    y_count, c = len(labels), model["classes"]
    unique, first = np.unique(source, return_index=True)
    np.testing.assert_array_equal(unique, np.arange(len(unique)))
    run_y, run_folds = labels[first], folds[first]
    np.testing.assert_array_equal(labels, run_y[source])
    np.testing.assert_array_equal(folds, run_folds[source])
    np.testing.assert_array_equal(mask.sum(axis=1), states["budget"])
    if not np.isnan(states["observed_x"][~mask]).all() or not np.isfinite(states["observed_x"][mask]).all():
        raise ValueError("Calibration hidden-value mask differs")
    counts = np.bincount(run_y, minlength=c)
    state_counts = np.bincount(source)
    np.testing.assert_array_equal(state_counts, len(model["state_budgets"]))
    for run in unique:
        np.testing.assert_array_equal(np.sort(states["budget"][source == run]), model["state_budgets"])
    expected_weight = 1 / (c * counts[labels] * state_counts[source])
    close(expected_weight, states["training_weight"], "Class/run-balanced calibration weights")
    close(expected_weight.sum(), 1, "Training weights sum to one")
    q, neighbor, logq = states["q"], states["r"], states["logq"]
    close(q, np.exp(logq), "OOF probabilities")
    close(q.sum(axis=1), 1, "OOF normalization")
    close(neighbor.sum(axis=1), 1, "Neighbor normalization")
    for row in range(y_count):
        refs = states["neighbor_indices"][row]
        refs = refs[refs >= 0]
        k = int(states["effective_k"][row])
        if len(refs) != k or (k and np.any(run_folds[refs] == folds[row])):
            raise ValueError("Neighbor whole-fold exclusion failed")
        pool = run_folds != folds[row]
        eligible = np.bincount(run_y[pool], minlength=c)
        np.testing.assert_array_equal(eligible, states["eligible_class_counts"][row])
        np.testing.assert_array_equal(np.bincount(run_y[refs], minlength=c), states["neighbor_class_counts"][row])
        if int(pool.sum()) != int(states["eligible_reference_count"][row]):
            raise ValueError("Eligible reference count differs")
        if k == 0:
            if mask[row].any():
                raise ValueError("Observed state unexpectedly has no neighbors")
            close(neighbor[row], 1 / c, "Empty-state uniform prior")
        else:
            if k != min(model["k"], int(pool.sum())):
                raise ValueError("Unexpected neighbor k")
            corrected = states["neighbor_class_counts"][row] / eligible
            corrected /= corrected.sum()
            pseudo = model["total_pseudocount"]
            close(neighbor[row], (k * corrected + pseudo / c) / (k + pseudo), "Prior-corrected neighbor weights")
    def entropy(p):
        logs = np.zeros_like(p)
        np.log(p, out=logs, where=p > 0)
        return -(p * logs).sum(axis=1) / np.log(c)
    features = np.column_stack([mask.mean(axis=1), entropy(q), entropy(neighbor), .5 * np.abs(q - neighbor).sum(axis=1),
                               q.max(axis=1), neighbor.max(axis=1), np.log1p(states["mean_squared_distance"])])
    close(features, states["features_raw"], "Calibration feature construction")
    mean = (expected_weight[:, None] * features).sum(axis=0)
    scale = np.sqrt((expected_weight[:, None] * (features - mean) ** 2).sum(axis=0))
    scale = np.where(scale > 1e-12, scale, 1)
    close(mean, model["feature_mean"], "Weighted feature means")
    close(scale, model["feature_scale"], "Weighted feature scales")
    z = (features - mean) / scale
    close(z, states["features_standardized"], "Standardized calibration features")
    index = np.arange(y_count)
    logq_y, logr_y = logq[index, labels], np.log(neighbor[index, labels])
    slopes = np.asarray(model["gate_slopes"])
    eta = model["gate_intercept"] + z @ slopes
    alpha = np.exp(-np.logaddexp(0, -eta))
    log_mix = np.logaddexp(-np.logaddexp(0, eta) + logq_y, -np.logaddexp(0, -eta) + logr_y)
    close(alpha, states["fitted_gate_alpha"], "Saved fitted gate alpha")
    nll = float(-expected_weight @ log_mix)
    regularizer = .5 * model["slope_l2"] * np.square(slopes).sum()
    optimization = model["optimization"]
    close(nll, optimization["gate"]["unpenalized_training_nll"], "Gate training NLL")
    close(nll + regularizer, optimization["gate"]["final_objective"], "Gate penalized objective")
    derivative = expected_weight * (alpha - np.exp(-np.logaddexp(0, -eta) + logr_y - log_mix))
    gradient = np.r_[derivative.sum(), z.T @ derivative + model["slope_l2"] * slopes]
    close(np.max(np.abs(gradient)), optimization["gate"]["gradient_inf_norm"], "Gate final gradient")
    close(-expected_weight @ logq_y, optimization["q_training_nll"], "q training NLL")
    close(-expected_weight @ logr_y, optimization["neighbor_training_nll"], "Neighbor training NLL")
    a = model["global_alpha"]
    mixed = logq_y if a == 0 else logr_y if a == 1 else np.logaddexp(np.log1p(-a) + logq_y, np.log(a) + logr_y)
    close(-expected_weight @ mixed, optimization["global"]["training_nll"], "Global mixture training NLL")
    temp = logsoftmax(logq / model["temperature"])
    close(-expected_weight @ temp[index, labels], optimization["temperature"]["training_nll"], "Temperature training NLL")
    if not all(optimization[m]["success"] for m in ["gate", "global", "temperature"]):
        raise ValueError("A calibration optimizer did not report convergence")
    return {"runs": len(unique), "states": y_count, "classes": c, "budgets": model["state_budgets"],
            "whole_fold_neighbor_exclusion_verified": True, "prior_correction_verified": True,
            "class_run_weights_verified": True, "fit_objectives_and_gradient_recomputed": True,
            "gate_training_alpha_mean": float(alpha.mean()), "gate_training_alpha_weighted_mean": float(expected_weight @ alpha)}


def verify_pairs(dataset, rows, source, sources):
    record = sources.json(source / "paired_bootstrap.json")
    draws = sources.npz(source / "paired_bootstrap_draws.npz")
    if set(record["comparisons"]) != set(METHODS) - {"gate"}:
        raise ValueError("Incomplete prespecified paired comparisons")
    results = []
    for method, entries in record["comparisons"].items():
        for metric, field in PAIR_METRICS.items():
            estimate = rows["gate"][field] - rows[method][field]
            item = entries[metric]
            close(estimate, item["difference"], "Paired metric difference")
            distribution = draws[method + "__" + metric]
            if distribution.shape != (record["resamples"],) or not np.isfinite(distribution).all():
                raise ValueError("Invalid paired bootstrap draws")
            close(np.percentile(distribution, [2.5, 97.5]), item["ci95"], "Paired CI from saved draws")
            results.append({"dataset": dataset, "comparator": method, "metric": metric, "gate_minus_comparator": estimate,
                            "ci95_low": item["ci95"][0], "ci95_high": item["ci95"][1], "resamples": record["resamples"],
                            "seed": record["seed"], "unit": "nats" if metric.startswith("nll") else "fraction"})
    return results


def stop_values(roll):
    y, lp = roll["ys"], roll["logp_states_0_to_16"]
    n = len(y)
    condition = roll["maxgain"][:, 1:16] <= 0
    cost = np.where(condition.any(axis=1), condition.argmax(axis=1) + 1, 16).astype(int)
    correct = (lp.argmax(axis=2) == y[:, None]).astype(float)
    nll = -lp[np.arange(n)[:, None], np.arange(17)[None, :], y[:, None]]
    return {"bac": correct[np.arange(n), cost], "nll": nll[np.arange(n), cost], "cost": cost.astype(float)}, correct, nll


def mixture_values(roll, specification):
    _, correct, nll = stop_values(roll)
    a, b, p = specification["low_budget"], specification["high_budget"], specification["high_probability"]
    if not (0 <= a <= b <= 16 and 0 <= p <= 1):
        raise ValueError("Invalid mixture specification")
    return {"bac": (1 - p) * correct[:, a] + p * correct[:, b], "nll": (1 - p) * nll[:, a] + p * nll[:, b],
            "cost": np.full(len(correct), (1 - p) * a + p * b)}


def verify_stopping(dataset, rolls, cost_lock, source, sources):
    record = sources.json(source / "stopping_summary.json")
    draws = sources.npz(source / "stopping_bootstrap_draws.npz")
    saved = sources.npz(source / "stopping_per_run.npz")
    y = rolls["gate"]["ys"]
    stop = stop_values(rolls["gate"])[0]
    gate_point = point(y, stop["bac"], stop["nll"], stop["cost"])
    for key in gate_point:
        close(gate_point[key], record["gate_stop"][key], "Gate stopping point")
    expected_names = {m + "_tau0" for m in OUTER} | {m + "_fixed" + str(b) for m in ["gate", "q"] for b in [12, 13, 14, 16]}
    expected_names |= {m + "_" + kind for m in ["gate", "q"] for kind in ["validation_cost_mix", "exact_cost_mix"]}
    expected_names.add("q_own_validation_cost_mix")
    if {r["policy"] for r in record["policies"]} != expected_names or len(record["policies"]) != 19:
        raise ValueError("Missing a prespecified stopping comparison")
    results = []
    for row in record["policies"]:
        name, method, kind, spec = (row[k] for k in ["policy", "method", "kind", "specification"])
        if kind == "tau0":
            values = stop_values(rolls[method])[0]
        else:
            if kind == "validation_cost_mix":
                if spec != cost_lock["gate"]:
                    raise ValueError("Both gate/q validation mixes must use the gate cost lock")
            elif kind == "own_validation_cost_mix":
                if method != "q" or spec != cost_lock["q"]:
                    raise ValueError("Own-validation q cost lock differs")
            elif kind == "exact_cost_mix":
                mean = gate_point["cost"]
                close([spec["low_budget"], spec["high_budget"], spec["high_probability"], spec["expected_cost"]],
                      [np.floor(mean), np.ceil(mean), mean - np.floor(mean), mean], "Gate cost matched on both orderings")
            elif kind == "fixed":
                if spec["low_budget"] != spec["high_budget"] or spec["low_budget"] not in [12, 13, 14, 16] or spec["high_probability"] != 0:
                    raise ValueError("Unexpected fixed budget")
            else:
                raise ValueError("Unknown stopping policy")
            values = mixture_values(rolls[method], spec)
        estimate = point(y, values["bac"], values["nll"], values["cost"])
        result = {"dataset": dataset, "policy": name, "method": method, "kind": kind, "n": len(y),
                  "low_budget": spec["low_budget"] if spec else None, "high_budget": spec["high_budget"] if spec else None,
                  "high_probability": spec["high_probability"] if spec else None}
        for key in ["bac", "nll", "cost"]:
            close(values[key], saved[name + "__" + key], "Stopping per-run expected metrics")
            close(estimate[key], row["point"][key], "Stopping point estimate")
            delta = gate_point[key] - estimate[key]
            close(delta, row["gate_minus_policy"][key]["difference"], "Gate-stop minus policy")
            distribution = draws[name + "__" + key]
            if distribution.shape != (record["resamples"],) or not np.isfinite(distribution).all():
                raise ValueError("Invalid stopping bootstrap draws")
            interval = np.percentile(distribution, [2.5, 97.5])
            close(interval, row["gate_minus_policy"][key]["ci95"], "Stopping difference CI from saved draws")
            if kind == "exact_cost_mix" and key == "cost":
                close(delta, 0, "Exact matching cost point")
                close(distribution, 0, "Exact matching cost in each saved draw")
            result.update({key: estimate[key], "gate_stop_minus_" + key: delta,
                           "gate_stop_minus_" + key + "_ci_low": float(interval[0]), "gate_stop_minus_" + key + "_ci_high": float(interval[1])})
        results.append(result)
    return results


def alpha_diagnostics(dataset, rolls, model):
    rows = []
    for method in OUTER:
        roll = rolls[method]
        alpha = roll["mixture_alpha_0_to_15"]
        if method == "half":
            close(alpha, .5, "Fixed half-mixture alpha")
        if method == "global":
            close(alpha, model["global_alpha"], "Global alpha frozen across states")
        for state in range(16):
            values = alpha[:, state]
            available = np.isfinite(values).all()
            q = np.exp(roll["logp_states_0_to_16"][:, state])
            mass = roll["auxiliary_class_weights_0_to_15"][:, state]
            rows.append({"dataset": dataset, "method": method, "state_budget": state,
                         "alpha_mean": float(values.mean()) if available else None,
                         "alpha_p10": float(np.percentile(values, 10)) if available else None,
                         "alpha_median": float(np.median(values)) if available else None,
                         "alpha_p90": float(np.percentile(values, 90)) if available else None,
                         "outer_vs_diagnostic_tv_mean": float((.5 * np.abs(mass - q).sum(axis=1)).mean()),
                         "scope": "policy-own trajectories, not matched states"})
    return rows


def plot(out, curves, stopping, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=300)
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)
    for key, factor, ylabel in [("bac", 100, "Balanced accuracy (%)"), ("nll", 1, "Negative log-likelihood (nats)")]:
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        for method, marker in zip(MAIN, ["o", "s", "^", "D", "v"]):
            ax.plot(BUDGETS[:-1], [factor * curves[method][b][key] for b in BUDGETS[:-1]],
                    color=COLORS[method], marker=marker, markersize=4, label=LABELS[method], linewidth=2.2 if method == "gate" else 1.5)
        ax.set(xlabel="Acquired channels", ylabel=ylabel, xticks=BUDGETS[:-1], xlim=(-.3, 16.3),
               title=f"Independent TEP confirmation v2 | n = {n}")
        ax.legend(frameon=False, fontsize=8.2)
        ax.grid(axis="y", color=".9", linewidth=.7)
        save(fig, "confirmation_v2_" + key + "_budget")
    fixed = sorted([r for r in stopping if r["method"] == "q" and r["kind"] == "fixed"], key=lambda r: r["cost"])
    lookup = {r["policy"]: r for r in stopping}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, key, factor, ylabel in zip(axes, ["bac", "nll"], [100, 1], ["Balanced accuracy (%)", "Negative log-likelihood (nats)"]):
        ax.plot([r["cost"] for r in fixed], [factor * r[key] for r in fixed], "o--", color=COLORS["q"],
                markersize=4, label="Original CCG order: fixed budgets")
        for name, marker, color, label in [("gate_tau0", "*", COLORS["gate"], "Gate: stop at nonpositive gain"),
                                           ("q_tau0", "X", COLORS["q"], "Original CCG: stop")]:
            r = lookup[name]
            ax.scatter(r["cost"], factor * r[key], marker=marker, color=color, s=130 if marker == "*" else 50, label=label, zorder=4)
        ax.set(xlabel="Mean acquired channels", ylabel=ylabel)
        ax.grid(color=".92", linewidth=.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    note = "\nGate: all runs read 16; gate exact-cost mix = gate fixed-16" if lookup["gate_tau0"]["cost"] == 16 else ""
    fig.suptitle("Independent confirmation v2 | Fixed stopping threshold; point estimates" + note, fontsize=11)
    save(fig, "confirmation_v2_stopping_cost")
    return matplotlib.__version__


def interval(row, key, factor=1):
    return f"{factor*row[key]:+.4f} [{factor*row[key+'_ci_low']:+.4f}, {factor*row[key+'_ci_high']:+.4f}]"


def report(summary):
    model = summary["calibration_model"]
    pairs = {(r["dataset"], r["comparator"], r["metric"]): r for r in summary["paired_differences"]}
    lines = ["# EXP-010–011：外层类别权重的 TEP 与停止实验记录", "",
             f"生成时间：{summary['generated_utc']}。主规则在评估前固定为 gate，报告不根据结果改选方法。", "",
             "## 设计与训练核验", "",
             "q、neighbor、half、global、temperature、gate 共享原诊断器和类内候选收益 H。只有收益汇总的外层类别权重不同；辅助权重不替换诊断更新。四种背景对照在相同运行上重新执行，但涉及更多组件变化。",
             f"校准仅使用原训练的 {summary['calibration_audit']['runs']} 条运行、{summary['calibration_audit']['states']} 个折外状态。按运行、类别平衡，邻域排除查询运行整折。k={model['k']}，总伪计数={model['total_pseudocount']:g}，目标先验 uniform。",
             f"训练拟合的全局混合 α={model['global_alpha']:.8f}，温度 T={model['temperature']:.8f}。gate 在标准化状态特征上拟合，斜率 L2 系数={model['slope_l2']:g}；完整参数、优化状态与目标复算结果保存在 summary.json。",
             "新 confirmation_v2 为独立确认；validation、old_test、confirmation_v1 为已有集合复用。验证只锁部署混合成本，不用于选择 gate 或调节停止阈值。", "",
             "## 独立确认的预定主比较：gate 减 q", "",
             "| 指标 | 差值 | 95% 配对区间 |", "|---|---:|---|"]
    for metric, label, factor in [("auc_0_8", "归一化 BAC AUC0–8 (百分点)", 100), ("bac8", "BAC@8 (百分点)", 100),
                                   ("bac16", "BAC@16 (百分点)", 100), ("nll8", "NLL@8 (nats)", 1), ("nll16", "NLL@16 (nats)", 1)]:
        r = pairs[("confirmation_v2", "q", metric)]
        lines.append(f"| {label} | {factor*r['gate_minus_comparator']:+.4f} | [{factor*r['ci95_low']:+.4f}, {factor*r['ci95_high']:+.4f}] |")
    lines += ["", "BAC/AUC 的正值、NLL 的负值有利于 gate。区间直接核对已保存的 2000 次按类分层、运行级配对重采样；没有重新抽样。", ""]
    for dataset in ["confirmation_v2", "validation", "old_test", "confirmation_v1"]:
        rows = summary["comparison"][dataset]
        scope = "新增独立确认" if dataset == "confirmation_v2" else "复用集合"
        lines += [f"### {dataset}（{scope}，n={rows['gate']['n']}）", "",
                  "| 方法 | AUC0–8 (%) | BAC@4 (%) | BAC@8 (%) | BAC@16 (%) | NLL@8 | NLL@16 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for method in ["gate"] + [m for m in METHODS if m != "gate"]:
            r = rows[method]
            lines.append(f"| {LABELS[method]} | {100*r['normalized_bac_auc_0_8']:.3f} | {100*r['bac_at_4']:.3f} | {100*r['bac_at_8']:.3f} | {100*r['bac_at_16']:.3f} | {r['nll_at_8']:.6f} | {r['nll_at_16']:.6f} |")
        lines.append("")
    lines += ["comparison.csv 另含全部方法的 macro-F1 与 41 通道共同终点；paired_differences.csv 保留四个集合所有主规则减对照的差值和区间。所有预定方法都保留，不按结果隐藏对照。", "",
              "![BAC](confirmation_v2_bac_budget.png)", "", "![NLL](confirmation_v2_nll_budget.png)", "",
              "## 新确认的完整配对对照", "", "AUC、BAC 差值单位为百分点，NLL 为 nats；括号为 95% 配对区间。", "",
              "| 对照 | ΔAUC [CI] | ΔBAC@8 [CI] | ΔNLL@8 [CI] |", "|---|---|---|---|"]
    for method in [m for m in METHODS if m != "gate"]:
        cells = []
        for metric, factor in [("auc_0_8", 100), ("bac8", 100), ("nll8", 1)]:
            r = pairs[("confirmation_v2", method, metric)]
            cells.append(f"{factor*r['gate_minus_comparator']:+.4f} [{factor*r['ci95_low']:+.4f}, {factor*r['ci95_high']:+.4f}]")
        lines.append(f"| {LABELS[method]} | " + " | ".join(cells) + " |")
    costs = summary["validation_cost_lock"]["specifications"]
    stop_lookup = {r["policy"]: r for r in summary["stopping"]["confirmation_v2"]}
    stop_gate = stop_lookup["gate_tau0"]
    stop_note = ("新确认中 gate 的全部运行都读取16个通道；其 τ=0 停止、exact_cost_mix 和自身 fixed16 完全相同，"
                 "相应差值及区间为0。当前门控没有带来提前停止或读取节省。" if stop_gate["cost"] == 16 else
                 f"新确认中 gate 停止平均读取 {stop_gate['cost']:.6f} 个通道；成本变化与性能差值分别列于下表。")
    lines += ["", "## τ=0 停止与相同平均成本", "",
              "至少读 1 个通道，首个 state t≥1 的最大收益≤0 时停止，否则到16。bootstrap 差值均为 gate 停止减该对照。固定阈值，没有停止参数选优。",
              f"gate 的验证成本锁为 {costs['gate']['expected_cost']:.6f}；q 自身成本锁为 {costs['q']['expected_cost']:.6f}。gate_validation_cost_mix 与 q_validation_cost_mix 都使用 gate 的验证锁；q_own_validation_cost_mix 单独使用 q 的自身锁。",
              "exact_cost_mix 只依赖当前集合的 gate 停止成本，在 gate 或 q 的排序上做相邻整数预算混合；这是评估时的成本核算对照。每次 bootstrap 仅从成本重算混合概率，成本差为零。所有混合使用逐运行指标的精确期望，不融合预测概率。", "",
              stop_note, "",
              "| 策略 | 平均成本 | BAC (%) | NLL | ΔBAC [CI] | ΔNLL [CI] | Δ成本 [CI] |",
              "|---|---:|---:|---:|---|---|---|"]
    for r in summary["stopping"]["confirmation_v2"]:
        lines.append(f"| {r['policy']} | {r['cost']:.4f} | {100*r['bac']:.3f} | {r['nll']:.6f} | {interval(r,'gate_stop_minus_bac',100)} | {interval(r,'gate_stop_minus_nll')} | {interval(r,'gate_stop_minus_cost')} |")
    lines += ["", "![Stopping](confirmation_v2_stopping_cost.png)", "",
              "停止图展示 gate/q 停止与 q 固定预算曲线的点估计；重合的成本混合点由表格完整列出。配对差值区间见表，不把差值区间误画成单方法的绝对区间。四集合全部停止策略及区间见 stopping_comparison.csv。",
              "alpha_diagnostics.csv 保存各预算的门控系数与辅助概率相对原诊断概率的 TV。它们来自各策略自己的轨迹，不能当成相同状态下的机制对照。", "",
              "## 来源与复现", "",
              f"源目录：`{summary['experiment_dir']}`。总执行时间 {summary['completion']['seconds']:.3f} 秒；逐方法耗时见 comparison.csv，设备和显存见 summary.json。",
              f"模型锁 SHA256：`{summary['fit_lock_sha256']}`。验证成本锁 SHA256：`{summary['validation_cost_lock_sha256']}`。",
              "- 原轨迹、拟合状态、指标 JSON 与 bootstrap draws 经来源哈希与数值核验。",
              "- source_manifest.json：逐文件绝对路径、字节数、SHA256；report_manifest.json：本报告产物哈希。",
              "- 全部点指标由 NPZ 复算，全部区间核对原有 draws；本脚本不拟合、不选参、不新采样。",
              "- 正负结果均完整记录；是否保留新的门控贡献，依据预定主比较与单因素对照决定。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", "--source", dest="experiment_dir", required=True)
    parser.add_argument("--output-dir", "--out", dest="output_dir")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    source = Path(args.experiment_dir).resolve()
    if not (source / "calibration_model.json").is_file() and (source / "tep" / "calibration_model.json").is_file():
        source = source / "tep"
    sources = Sources()
    completion = sources.json(source / "completion.json")
    if completion["status"] != "completed" or completion["primary"] != "gate" or set(completion["methods"]) != set(METHODS):
        raise ValueError("Incomplete or unexpected frozen experiment")
    for name, expected in sources.json(source / "artifact_sha256.json").items():
        path = sources.add(source / name)
        if sources.files[str(path)]["sha256"] != expected:
            raise ValueError("Source artifact hash mismatch: " + name)
    frozen = sources.json(source / "frozen_before_fit.json")
    fit = sources.json(source / "fit_lock_before_evaluation.json")
    model = sources.json(source / "calibration_model.json")
    states = sources.npz(source / "calibration_states.npz")
    if sha(source / "calibration_model.json") != fit["calibration_model_sha256"] or sha(source / "calibration_states.npz") != fit["calibration_states_sha256"]:
        raise ValueError("Fitted model/state hash changed")
    if not (frozen["no_method_selection"] and fit["validation_not_used_for_selection"] and fit["old_model_and_reference_unchanged"]):
        raise ValueError("Frozen protocol flags differ")
    calibration_audit = verify_calibration(model, states)
    cost_lock = sources.json(source / "validation_cost_lock_before_test.json")
    original = sources.json(source / "summary.json")
    original_metrics = {(r["split"], r["method"], r["budget"]): r for r in sources.json(source / "metrics_full.json")}
    run_checks = {r["dataset"]: r for r in sources.json(source / "checks.json")}
    tables, all_curves, all_rolls, paired_rows, stop_rows, alpha_rows = {}, {}, {}, [], {}, []
    for dataset in DATASETS:
        tables[dataset], all_curves[dataset], all_rolls[dataset] = {}, {}, {}
        for method in METHODS:
            roll = load_rollout(source / dataset / (method + ".npz"), method, sources)
            row, curve = describe(roll, dataset, method)
            if all_rolls[dataset]:
                reference = all_rolls[dataset]["q"]
                for key in ["ys", "original_rows", "source_seeds"]:
                    np.testing.assert_array_equal(roll[key], reference[key])
                close(roll["logp_full41"], reference["logp_full41"], "Shared full endpoint", atol=1e-9)
            for budget, values in curve.items():
                expected = original_metrics[(dataset, method, budget)]
                for key, long_name in METRICS.items():
                    close(values[key], expected[long_name], "Recomputed budget metric")
            for key, value in original[dataset][method].items():
                close(row[key], value, "Original AUC/summary metric")
            tables[dataset][method], all_curves[dataset][method], all_rolls[dataset][method] = row, curve, roll
        if len(roll["ys"]) != completion["datasets"][dataset] or not run_checks[dataset]["same_full41_endpoint"]:
            raise ValueError("Dataset completion record differs")
        close(float(all_rolls[dataset]["q"]["q_identity_max_absolute_error"]), run_checks[dataset]["q_identity_max_absolute_error"], "q identity audit")
        paired_rows.extend(verify_pairs(dataset, tables[dataset], source / dataset, sources))
        stop_rows[dataset] = verify_stopping(dataset, all_rolls[dataset], cost_lock["specifications"], source / dataset, sources)
        alpha_rows.extend(alpha_diagnostics(dataset, all_rolls[dataset], model))
    for method in OUTER:
        cost = stop_values(all_rolls["validation"][method])[0]["cost"].mean()
        spec = cost_lock["specifications"][method]
        close([spec["low_budget"], spec["high_budget"], spec["high_probability"], spec["expected_cost"]],
              [np.floor(cost), np.ceil(cost), cost - np.floor(cost), cost], "Validation-only cost lock")
    audit = sources.json(source / "new_data_audit" / "input_audit.json")
    meta = sources.json(source / "new_data_audit" / "source_rows.json")
    arrays = sources.npz(source / "new_data_audit" / "confirmation_arrays.npz")
    fresh = all_rolls["confirmation_v2"]["gate"]
    if len(fresh["ys"]) != 560 or audit["accepted"] != 560 or audit["prior_rows"] != 2240:
        raise ValueError("Unexpected independent confirmation count")
    np.testing.assert_array_equal(np.bincount(fresh["ys"], minlength=28), 20)
    np.testing.assert_array_equal(audit["counts"], np.bincount(fresh["ys"], minlength=28))
    np.testing.assert_array_equal(arrays["y"], fresh["ys"])
    np.testing.assert_array_equal(arrays["seed"], fresh["source_seeds"])
    np.testing.assert_array_equal(arrays["seed"], [r["seed"] for r in meta])
    np.testing.assert_array_equal(arrays["run_id"], [r["run_id"] for r in meta])
    np.testing.assert_array_equal(fresh["ys"] + 1, [r["fault_id"] for r in meta])
    if not audit["actual_seeds_disjoint_from_all2240"] or not audit["new_actual_seeds_unique"]:
        raise ValueError("Independent seed audit did not pass")
    for dataset in DATASETS[:-1]:
        if np.intersect1d(fresh["source_seeds"], all_rolls[dataset]["gate"]["source_seeds"]).size:
            raise ValueError("Independent confirmation overlaps a reused evaluation set")
    summary = {"version": VERSION, "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
               "experiment_dir": str(source), "report_script_sha256": sha(__file__),
               "report_environment": {"python": platform.python_version(), "numpy": np.__version__},
               "fit_lock_sha256": sha(source / "fit_lock_before_evaluation.json"),
               "validation_cost_lock_sha256": sha(source / "validation_cost_lock_before_test.json"),
               "frozen_before_fit": frozen, "fit_lock": fit, "calibration_model": model, "calibration_audit": calibration_audit,
               "validation_cost_lock": cost_lock, "new_confirmation_audit": audit, "comparison": tables,
               "paired_differences": paired_rows, "stopping": stop_rows, "alpha_diagnostics": alpha_rows,
               "completion": completion, "environment": sources.json(source / "environment.json"), "original_checks": run_checks,
               "verification": {"all_metrics_recomputed": True, "all_paired_intervals_match_saved_draws": True,
                                "all_stopping_per_run_values_recomputed": True, "all_stopping_intervals_match_saved_draws": True,
                                "calibration_objectives_recomputed": True, "all_full41_endpoints_match": True}}
    sources.verify()
    receipt = {"status": "read_only_checks_passed", "datasets": len(DATASETS), "methods": len(METHODS),
               "comparison_rows": 40, "paired_rows": len(paired_rows), "stopping_rows": sum(map(len, stop_rows.values())),
               "calibration_states": calibration_audit["states"], "source_files": len(sources.files)}
    if args.check_only:
        print(json.dumps(receipt))
        return
    if not args.output_dir:
        parser.error("--output-dir is required unless --check-only is used")
    out = Path(args.output_dir).resolve()
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError("Use an independent report directory outside the source tree")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh report directory")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "comparison.csv", [r for table in tables.values() for r in table.values()])
    write_csv(out / "paired_differences.csv", paired_rows)
    write_csv(out / "stopping_comparison.csv", [r for rows in stop_rows.values() for r in rows])
    write_csv(out / "alpha_diagnostics.csv", alpha_rows)
    write_csv(out / "budget_metrics.csv", [{"dataset": d, "method": m, "budget": b, **v}
              for d, methods in all_curves.items() for m, curve in methods.items() for b, v in curve.items()])
    summary["report_environment"]["matplotlib"] = plot(out, all_curves["confirmation_v2"], stop_rows["confirmation_v2"], len(fresh["ys"]))
    dump(out / "summary.json", summary)
    (out / "report_zh.md").write_text(report(summary), encoding="utf-8")
    sources.verify()
    dump(out / "source_manifest.json", {"source_unchanged_after_analysis": True, "file_count": len(sources.files), "files": list(sources.files.values())})
    dump(out / "report_manifest.json", {"version": VERSION, "script_sha256": sha(__file__),
         "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(out.iterdir()) if p.is_file()}})
    print(json.dumps({**receipt, "status": "completed", "output_dir": str(out)}))


if __name__ == "__main__":
    main()
