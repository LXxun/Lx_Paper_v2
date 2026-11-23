#!/usr/bin/env python3
"""Read frozen TEP trajectories, verify reported results, and summarize confirmation.

No training, selection, threshold optimization, or new bootstrap is performed.
All predictive and stopping point estimates are recomputed from raw trajectories.
Existing bootstrap intervals are retained with their original comparison scope.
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

VERSION = "confirmation_report_v1"
BUDGETS = [0, 1, 2, 4, 8, 16, 41]
AUC_BUDGETS = [0, 1, 2, 4, 8]
MAIN = ["ccg", "posterior_mean_separation", "plugin_eig", "knn_empirical_gain", "oof_global"]
METHODS = MAIN + ["mean_separation_fixed", "posterior_fisher", "oof_fixed", "insample_contextual"]
STOP_METHODS = ["ccg", "posterior_mean_separation", "knn_empirical_gain"]
LABELS = {"ccg": "CCG", "posterior_mean_separation": "Posterior separation", "plugin_eig": "Plug-in EIG",
          "knn_empirical_gain": "kNN empirical gain", "oof_global": "OOF global",
          "mean_separation_fixed": "Fixed separation", "posterior_fisher": "Posterior Fisher",
          "oof_fixed": "OOF fixed", "insample_contextual": "In-sample contextual"}
COLORS = dict(zip(MAIN, ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]))
METRIC_KEYS = {"bac": "balanced_accuracy_observed_classes", "nll": "nll_all_28_classes",
               "macro_f1": "macro_f1_observed_classes", "accuracy": "accuracy"}
PAIR_KEYS = {"auc_0_8": "normalized_bac_auc_0_8", "bac8": "bac_at_8", "bac16": "bac_at_16", "nll8": "nll_at_8"}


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
        record = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}
        if str(path) in self.files and self.files[str(path)] != record:
            raise RuntimeError("Source changed: " + str(path))
        self.files[str(path)] = record
        return path

    def json(self, path):
        return json.loads(self.add(path).read_text(encoding="utf-8"))

    def npz(self, path):
        with np.load(self.add(path), allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}

    def verify_unchanged(self):
        for path in list(self.files):
            self.add(path)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def csv_write(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def close(actual, expected, description):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, err_msg=description)


def load_rollout(path, sources):
    roll = sources.npz(path)
    lp, y = roll["logp_states_0_to_16"], roll["ys"]
    n = len(y)
    if lp.shape != (n, 17, 28) or y.shape != (n,) or roll["logp_full41"].shape != (n, 28):
        raise ValueError("Unexpected trajectory shape: " + str(path))
    if y.dtype.kind not in "iu" or not np.array_equal(np.unique(y), np.arange(28)):
        raise ValueError("All 28 classes must be represented: " + str(path))
    if roll["paths"].shape != (n, 41) or roll["maxgain"].shape != (n, 16):
        raise ValueError("Unexpected acquisition shape: " + str(path))
    for key in ("logp_states_0_to_16", "logp_full41", "maxgain", "realized_selected_gains"):
        if not np.isfinite(roll[key]).all():
            raise ValueError("Nonfinite trajectory field: " + str(path) + ":" + key)
    np.testing.assert_array_equal(np.sort(roll["paths"], axis=1), np.broadcast_to(np.arange(41), (n, 41)))
    close(np.exp(lp).sum(axis=2), 1.0, "Posterior normalization")
    close(np.exp(roll["logp_full41"]).sum(axis=1), 1.0, "Full posterior normalization")
    truth_lp = lp[np.arange(n)[:, None], np.arange(17)[None, :], y[:, None]]
    close(np.diff(truth_lp, axis=1), roll["realized_selected_gains"], "Realized gain indexing")
    return roll


def metrics(y, lp):
    prediction = lp.argmax(axis=1)
    groups = [y == c for c in np.unique(y)]
    f1 = [2 * np.sum((prediction == c) & (y == c)) / (np.sum(prediction == c) + np.sum(y == c))
          for c in np.unique(y)]
    return {"bac": float(np.mean([np.mean(prediction[g] == y[g]) for g in groups])),
            "nll": float(-lp[np.arange(len(y)), y].mean()), "macro_f1": float(np.mean(f1)),
            "accuracy": float(np.mean(prediction == y))}


def describe(roll, dataset, method):
    per_budget = {b: metrics(roll["ys"], roll["logp_full41"] if b == 41 else roll["logp_states_0_to_16"][:, b])
                  for b in BUDGETS}
    row = {"dataset": dataset, "method": method, "n": len(roll["ys"]),
           "normalized_bac_auc_0_8": float(np.trapezoid([per_budget[b]["bac"] for b in AUC_BUDGETS], AUC_BUDGETS) / 8)}
    for b in [4, 8, 16, 41]:
        for key in ("bac", "nll", "macro_f1"):
            row[f"{key}_at_{b}"] = per_budget[b][key]
    return row, per_budget


def verify_phase(directory, sources):
    completion = sources.json(directory / "completion.json")
    if completion["status"] != "completed":
        raise ValueError("Incomplete experiment: " + str(directory))
    for name, expected in sources.json(directory / "checksums_sha256.json").items():
        path = sources.add(directory / name)
        if sources.files[str(path)]["sha256"] != expected:
            raise ValueError("Result checksum mismatch: " + str(path))
    return completion


def load_dataset(directory, name, sources):
    completion = verify_phase(directory, sources)
    recorded = {(r["method"], int(r["budget"])): r for r in sources.json(directory / "metrics_full.json")}
    auc_recorded = sources.json(directory / "auc_summary.json")
    rolls, rows, curves = {}, {}, {}
    for method in METHODS:
        roll = load_rollout(directory / (method + ".npz"), sources)
        row, curve = describe(roll, name, method)
        if rolls:
            np.testing.assert_array_equal(roll["ys"], rolls["ccg"]["ys"])
            np.testing.assert_array_equal(roll["original_rows"], rolls["ccg"]["original_rows"])
            close(roll["logp_full41"], rolls["ccg"]["logp_full41"], "Common full endpoint")
        for budget, values in curve.items():
            original = recorded[(method, budget)]
            for key, source_key in METRIC_KEYS.items():
                close(values[key], original[source_key], f"{name}/{method}/{budget}/{key}")
        for key, expected in auc_recorded[method].items():
            close(row[key], expected, f"{name}/{method}/{key}")
        rolls[method], rows[method], curves[method] = roll, row, curve
    timing = sources.json(directory / "timing.json")
    for method, roll in rolls.items():
        close(float(roll["elapsed_seconds"]), timing[method], "Per-method elapsed time")
    return {"directory": str(directory), "rolls": rolls, "rows": rows, "curves": curves,
            "completion": completion, "paired_bootstrap": sources.json(directory / "paired_bootstrap.json"),
            "stopping_probe": sources.json(directory / "stopping_probe.json"),
            "environment": sources.json(directory / "environment.json"), "timing": timing}


def normalize_pairs(dataset, data):
    original = data["paired_bootstrap"]
    result = []
    for method in METHODS[1:]:
        recorded = original["comparisons"].get(method, {})
        for metric, key in PAIR_KEYS.items():
            delta = data["rows"]["ccg"][key] - data["rows"][method][key]
            estimate, interval = None, None
            if dataset == "confirmation" and metric in recorded:
                estimate, interval = recorded[metric]["difference"], recorded[metric]["ci95"]
            elif dataset == "old_test":
                old_key = {"auc_0_8": "bac_auc", "nll8": "nll8"}.get(metric)
                if old_key and old_key + "_difference" in recorded:
                    estimate = recorded[old_key + "_difference"]
                    interval = recorded[old_key + "_95_percentile_ci"]
            if estimate is not None:
                close(delta, estimate, f"Bootstrap point difference: {dataset}/{method}/{metric}")
                if len(interval) != 2 or not np.isfinite(interval).all() or interval[0] > interval[1]:
                    raise ValueError("Malformed bootstrap interval")
            result.append({"dataset": dataset, "comparator": method, "metric": metric,
                           "difference_ccg_minus_comparator": delta, "ci95_low": interval[0] if interval else None,
                           "ci95_high": interval[1] if interval else None, "ci_available": interval is not None,
                           "resamples": original["resamples"] if interval else None,
                           "unit": "nats" if metric == "nll8" else "fraction"})
    return result


def stopping_values(roll):
    n = len(roll["ys"])
    eligible = roll["maxgain"][:, 1:16] <= 0
    cost = np.where(eligible.any(axis=1), eligible.argmax(axis=1) + 1, 16).astype(int)
    lp = roll["logp_states_0_to_16"][np.arange(n), cost]
    return cost, metrics(roll["ys"], lp)


def verify_probe(roll, probe):
    cost, values = stopping_values(roll)
    np.testing.assert_array_equal(cost, probe["stop_budgets"])
    close([cost.mean(), np.median(cost), *np.percentile(cost, [10, 90])],
          [probe["budget_mean"], probe["budget_median"], probe["budget_p10"], probe["budget_p90"]], "Stop costs")
    for key, original in METRIC_KEYS.items():
        close(values[key], probe["metrics"][original], "Stop metric: " + key)
    return cost, values


def expected_policy(roll, low, high, probability):
    if not (0 <= low <= high <= 16 and 0 <= probability <= 1):
        raise ValueError("Invalid budget mixture")
    y, lp = roll["ys"], roll["logp_states_0_to_16"]
    correct = (lp.argmax(axis=2) == y[:, None]).astype(float)
    expected_correct = (1 - probability) * correct[:, low] + probability * correct[:, high]
    nll = -lp[np.arange(len(y))[:, None], [low, high], y[:, None]]
    return {"bac": float(np.mean([expected_correct[y == c].mean() for c in np.unique(y)])),
            "nll": float(((1 - probability) * nll[:, 0] + probability * nll[:, 1]).mean()),
            "cost": float((1 - probability) * low + probability * high)}


def verify_stopping(stop, stop_dir, datasets, confirmation_label, sources):
    val_cost, _ = stopping_values(datasets["validation"]["rolls"]["ccg"])
    mix = stop["validation_cost_lock"]["mixture"]
    close(mix["expected_cost"], val_cost.mean(), "Validation-only cost lock")
    close([mix["low_budget"], mix["high_budget"], mix["high_probability"]],
          [np.floor(val_cost.mean()), np.ceil(val_cost.mean()), val_cost.mean() - np.floor(val_cost.mean())], "Locked mixture")
    name_map = {"validation": "validation", "old_test": "test", "confirmation": confirmation_label}
    verified = {}
    for dataset, source_name in name_map.items():
        data = datasets[dataset]
        cost, values = stopping_values(data["rolls"]["ccg"])
        stop_point = {"bac": values["bac"], "nll": values["nll"], "cost": float(cost.mean())}
        rows = stop["results"][source_name]
        if len(rows) != 19 or len({r["policy"] for r in rows}) != 19:
            raise ValueError("Expected all 19 prespecified stopping comparisons: " + source_name)
        bootstrap = sources.npz(stop_dir / ("bootstrap_" + source_name + ".npz"))
        for row in rows:
            if row["n"] != len(cost):
                raise ValueError("Stopping dataset size differs")
            if row["policy_kind"] == "tau0":
                point = stop_point
            else:
                low, high, probability = int(row["low_budget"]), int(row["high_budget"]), row["high_probability"]
                if row["policy_kind"] == "validation_locked_mix":
                    close([low, high, probability], [mix["low_budget"], mix["high_budget"], mix["high_probability"]], "Locked policy")
                elif row["policy_kind"] == "transductive_cost_accounting":
                    close([low, high, probability], [np.floor(cost.mean()), np.ceil(cost.mean()), cost.mean() - np.floor(cost.mean())], "Cost-only accounting")
                elif row["policy_kind"] == "fixed_budget":
                    if low != high or low not in [12, 13, 14, 16] or probability != 0:
                        raise ValueError("Unexpected fixed budget")
                else:
                    raise ValueError("Unknown stopping policy")
                point = expected_policy(data["rolls"][row["order_method"]], low, high, probability)
            for key in ("bac", "nll", "cost"):
                close(point[key], row[key], f"Stopping point: {dataset}/{row['policy']}/{key}")
                close(stop_point[key] - point[key], row["stop_minus_" + key], "Paired stopping difference")
                for prefix in ("", "stop_minus_"):
                    field = prefix + key
                    draws = bootstrap[row["policy"] + "__" + field]
                    if draws.shape != (stop["bootstrap"]["repeats"],):
                        raise ValueError("Unexpected saved bootstrap shape")
                    close(np.percentile(draws, [2.5, 97.5]), [row[field + "_ci_low"], row[field + "_ci_high"]], "Saved stopping CI")
        verified[dataset] = [{**row, "dataset": dataset, "source_dataset": source_name} for row in rows]
    return verified


def configure_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    return matplotlib, plt


def plot_results(out, data, stop_rows):
    matplotlib, plt = configure_plots()
    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=300)
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)
    for key, multiplier, ylabel in [("bac", 100, "Balanced accuracy (%)"), ("nll", 1, "Negative log-likelihood (nats)")]:
        fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
        for method, marker in zip(MAIN, ["o", "s", "^", "D", "v"]):
            ax.plot(BUDGETS[:-1], [multiplier * data["curves"][method][b][key] for b in BUDGETS[:-1]],
                    color=COLORS[method], marker=marker, markersize=4, label=LABELS[method],
                    linewidth=2.3 if method == "ccg" else 1.5)
        ax.set(xlabel="Acquired channels", ylabel=ylabel, xticks=BUDGETS[:-1], xlim=(-.3, 16.3),
               title=f"Independent TEP confirmation | n = {data['rows']['ccg']['n']}")
        ax.grid(axis="y", color=".9", linewidth=.7)
        ax.legend(frameon=False, fontsize=8.5)
        save(fig, "confirmation_" + key + "_budget")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    ordered = [r for r in stop_rows if r["order_method"] == "ccg" and r["policy_kind"] == "fixed_budget"]
    ordered.sort(key=lambda r: r["cost"])
    for ax, key, factor, ylabel in zip(axes, ["bac", "nll"], [100, 1], ["Balanced accuracy (%)", "Negative log-likelihood (nats)"]):
        ax.plot([r["cost"] for r in ordered], [factor * r[key] for r in ordered], "o-", color=".5", label="CCG: fixed budget", zorder=2)
        for kind, marker, color, title in [("tau0", "*", COLORS["ccg"], "CCG: stop at nonpositive gain"),
                                          ("validation_locked_mix", "s", "#0072B2", "CCG: validation-locked mix"),
                                          ("transductive_cost_accounting", "D", "#009E73", "CCG: equal-cost accounting")]:
            row = next(r for r in stop_rows if r["order_method"] == "ccg" and r["policy_kind"] == kind)
            ax.scatter(row["cost"], factor * row[key], marker=marker, color=color,
                       s=130 if kind == "tau0" else 44, label=title, zorder=4)
            # Draw the saved percentile interval directly; it need not contain the point estimate.
            ax.vlines(row["cost"], factor * row[key + "_ci_low"], factor * row[key + "_ci_high"], color=color, alpha=.4, linewidth=1)
            ax.hlines(factor * row[key], row["cost_ci_low"], row["cost_ci_high"], color=color, alpha=.4, linewidth=1)
        ax.set(xlabel="Mean acquired channels", ylabel=ylabel)
        ax.grid(color=".92", linewidth=.7)
    axes[0].legend(frameon=False, fontsize=7.7, loc="best")
    fig.suptitle("Independent confirmation | Same CCG ordering; fixed stopping rule")
    save(fig, "confirmation_stopping_cost_performance")
    return matplotlib.__version__


def interval_text(row, metric, factor=1):
    key = "stop_minus_" + metric
    return f"{factor*row[key]:+.4f} [{factor*row[key+'_ci_low']:+.4f}, {factor*row[key+'_ci_high']:+.4f}]"


def report_zh(summary):
    old, new = summary["comparison"]["old_test"], summary["comparison"]["confirmation"]
    settings = summary["locked_settings"]
    audit = summary["confirmation_audit"]
    lines = ["# 冻结方法的独立 TEP 确认记录", "", f"生成时间：{summary['generated_utc']}。", "",
             "## 数据与冻结规则", "",
             f"旧测试集 {old['ccg']['n']} 条；新确认集 {new['ccg']['n']} 条，28 类，每类 {audit['target_per_class']} 条。确认集全部用于评估，不重新划分训练或验证集。来源 run 位置与实际随机种子的独立性由 input_audit.json 记录。",
             f"沿用旧模型、参考库和选参：h={settings['selected_bandwidth']:g}，κ={settings['kappa']:g}，kNN k={settings['selected_knn_k']}，每类积分 Q={settings['quadrature_q']}。停止阈值 τ=0 固定，至少读 1 个通道，最多读 16 个通道。",
             "所有预测指标均从各方法原始 NPZ 轨迹复算，并核对原始指标 JSON。区间沿用预定配对 bootstrap；本脚本不新增重采样、不调参。kNN 是 AACO-inspired 一步经验收益对照。", "",
             "## 全部九种方法：旧测试与新确认", "",
             "AUC 为预算 0、1、2、4、8 的 BAC 梯形积分除以 8；BAC 与 AUC 以下用百分数显示，NLL 用 nats，越低越好。", "",
             "| 方法 | 旧 AUC | 新 AUC | 旧 BAC@8 | 新 BAC@8 | 旧 NLL@8 | 新 NLL@8 | 新 BAC@4 | 新 BAC@16 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        a, b = old[method], new[method]
        lines.append(f"| {LABELS[method]} | {100*a['normalized_bac_auc_0_8']:.3f} | {100*b['normalized_bac_auc_0_8']:.3f} | {100*a['bac_at_8']:.3f} | {100*b['bac_at_8']:.3f} | {a['nll_at_8']:.6f} | {b['nll_at_8']:.6f} | {100*b['bac_at_4']:.3f} | {100*b['bac_at_16']:.3f} |")
    lines += ["", "comparison.csv 另外保留两集合的 BAC、NLL、macro-F1@4/8/16/41。预算曲线展示五种主要方法，完整表保留全部方法。", "",
              "![BAC](confirmation_bac_budget.png)", "", "![NLL](confirmation_nll_budget.png)", "",
              "## CCG 减对照的配对差值", "",
              "表中为差值及 95% percentile 区间。AUC、BAC 的正值有利于 CCG；NLL 的负值有利于 CCG。旧测试未计算的区间明确标记为“未计算”，不补推。", "",
              "| 数据 | 对照 | ΔAUC (百分点) | 95% CI | ΔNLL@8 | 95% CI |", "|---|---|---:|---|---:|---|"]
    pairs = {(r["dataset"], r["comparator"], r["metric"]): r for r in summary["paired_differences"]}
    def ci(row, scale):
        return f"[{scale*row['ci95_low']:+.4f}, {scale*row['ci95_high']:+.4f}]" if row["ci_available"] else "未计算"
    for dataset in ["old_test", "confirmation"]:
        for method in METHODS[1:]:
            a, n = pairs[(dataset, method, "auc_0_8")], pairs[(dataset, method, "nll8")]
            lines.append(f"| {dataset} | {LABELS[method]} | {100*a['difference_ccg_minus_comparator']:+.4f} | {ci(a,100)} | {n['difference_ccg_minus_comparator']:+.6f} | {ci(n,1)} |")
    lines += ["", "新确认的 ΔBAC@8、ΔBAC@16 区间完整保存在 paired_differences.csv；所有区间条件于原来冻结的模型、参考库和选参。", "",
              "## 固定停止与平均成本比较", ""]
    mix = summary["stopping"]["validation_cost_lock"]["mixture"]
    lines += [f"旧验证成本锁定的随机预算混合为 {mix['low_budget']}/{mix['high_budget']}，高预算概率 {mix['high_probability']:.8f}，期望成本 {mix['expected_cost']:.6f}。对测试和确认集均沿用此概率；其平均成本可能与 τ=0 停止策略不同。",
              "另列“等成本核算混合”：仅根据各评估集停止平均成本构造相邻整数预算混合，不使用标签。这是 transductive accounting 描述比较，与验证锁定策略分开。BAC 和 NLL 使用逐运行混合指标的精确期望，不融合预测分布。", ""]
    for dataset in ["old_test", "confirmation"]:
        rows = summary["stopping"]["results"][dataset]
        stop = next(r for r in rows if r["policy_kind"] == "tau0")
        lines += [f"### {dataset}", "", f"τ=0：平均读取 {stop['cost']:.6f} 个通道，BAC={100*stop['bac']:.3f}%，NLL={stop['nll']:.6f}。",
                  "", "| 同 CCG 排序的对照 | 成本 | BAC (%) | NLL | 停止−对照 ΔBAC [95% CI] | ΔNLL [95% CI] | Δ成本 [95% CI] |",
                  "|---|---:|---:|---:|---|---|---|"]
        for row in rows:
            if row["order_method"] != "ccg" or row["policy_kind"] == "tau0":
                continue
            title = {"fixed_budget": f"固定 {row['low_budget']}", "validation_locked_mix": "验证锁定混合",
                     "transductive_cost_accounting": "等成本核算混合"}[row["policy_kind"]]
            lines.append(f"| {title} | {row['cost']:.4f} | {100*row['bac']:.3f} | {row['nll']:.6f} | {interval_text(row,'bac',100)} | {interval_text(row,'nll')} | {interval_text(row,'cost')} |")
        lines.append("")
    lines += ["![Stopping](confirmation_stopping_cost_performance.png)", "",
              "图中短线为各策略指标的边际 95% 区间；判断策略差异应使用上表的配对差值区间。stopping_comparison.csv 保存验证、旧测试、新确认的全部 19 种策略，包括原后验与 kNN 排序的辅助对照。", "",
              "## 来源与运行记录", "",
              f"原选择锁 SHA256：`{summary['selection_lock_sha256']}`。新确认冻结记录中的锁与之相同。全部 41 通道终点一致、源指标复算匹配、停止状态索引及区间来源已核验。",
              f"确认集总耗时 {summary['runtime']['confirmation']['completion']['elapsed_seconds']:.3f} 秒。逐方法耗时、设备及显存记录见 summary.json。", ""]
    for label, path in summary["source_paths"].items():
        lines.append(f"- {label}：`{path}`")
    lines += ["", "source_manifest.json 保存每个读取文件的绝对路径、字节数和 SHA256；report_manifest.json 保存本次报告产物的哈希。所有正负差值都按预定对照完整保留。此报告只覆盖 TEP 与停止比较，SCM 机制实验另行记录。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation-dir", required=True, help="Direct confirmation folder or its parent containing confirmation/")
    parser.add_argument("--old-report", required=True, help="Old report summary.json or its directory")
    parser.add_argument("--old-experiment-dir", help="Override old report experiment_dir when using a local copy")
    parser.add_argument("--stopping-summary", required=True, help="Matched-cost stopping summary.json or its directory")
    parser.add_argument("--stopping-confirmation-label", help="Name used by matched-cost stopping script")
    parser.add_argument("--output-dir")
    parser.add_argument("--check-only", action="store_true", help="Verify all source results without creating output")
    args = parser.parse_args()
    sources = Sources()
    def summary_path(value):
        path = Path(value).resolve()
        return path / "summary.json" if path.is_dir() else path
    old_report_path, stop_path = summary_path(args.old_report), summary_path(args.stopping_summary)
    old_report, stop = sources.json(old_report_path), sources.json(stop_path)
    old_root = Path(args.old_experiment_dir or old_report["experiment_dir"]).resolve()
    confirmation = Path(args.confirmation_dir).resolve()
    if not (confirmation / "metrics_full.json").is_file():
        choices = [confirmation / "confirmation", confirmation / "tep" / "confirmation"]
        confirmation = next((d for d in choices if (d / "metrics_full.json").is_file()), confirmation)
    datasets = {"old_test": load_dataset(old_root / "test", "old_test", sources),
                "confirmation": load_dataset(confirmation, "confirmation", sources)}
    verify_phase(old_root / "validation", sources)
    datasets["validation"] = {"rolls": {m: load_rollout(old_root / "validation" / (m + ".npz"), sources) for m in STOP_METHODS}}
    for method, row in datasets["old_test"]["rows"].items():
        for key, value in row.items():
            if key not in ["dataset", "method"]:
                close(value, old_report["comparison"]["test"][method][key], "Old report agrees with NPZ")
    if old_report["paired_bootstrap"] != datasets["old_test"]["paired_bootstrap"]:
        raise ValueError("Old report bootstrap does not match original phase")
    frozen = sources.json(confirmation / "frozen_before_evaluation.json")
    audit = sources.json(confirmation / "input_audit.json")
    checks = sources.json(confirmation / "checks.json")
    protocol_path = sources.add(confirmation / "protocol_frozen_before_extraction.json")
    sources.json(protocol_path)
    if sources.files[str(protocol_path)]["sha256"] != frozen["protocol_sha256"]:
        raise ValueError("Frozen confirmation protocol hash differs")
    source_rows = sources.json(confirmation / "source_rows.json")
    arrays = sources.npz(confirmation / "confirmation_arrays.npz")
    y = datasets["confirmation"]["rolls"]["ccg"]["ys"]
    if len(y) != 560 or not np.all(np.bincount(y, minlength=28) == 20) or not all(checks.values()):
        raise ValueError("Confirmation coverage or run checks failed")
    if audit["accepted"] != len(y) or audit["target_per_class"] != 20 or audit["missing_by_fault"]:
        raise ValueError("Confirmation input audit disagrees with trajectories")
    for fault, count in audit["counts_by_fault"].items():
        close(count, np.sum(y == int(fault) - 1), "Confirmation class count")
    if not (frozen["no_refitting"] and audit["accepted_seeds_globally_unique"] and audit["accepted_seeds_disjoint_from_all_old_seeds"]):
        raise ValueError("Frozen-model / source independence check failed")
    lock_path = sources.add(old_root / "selection_lock_before_test.json")
    lock_hash = sources.files[str(lock_path)]["sha256"]
    if lock_hash != old_report["selection_lock_sha256"] or lock_hash != frozen["prior_lock_sha256"]:
        raise ValueError("Original selection lock differs")
    lock = sources.json(lock_path)
    settings = old_report["locked_settings"]
    quadrature = sources.json(old_root / "quadrature_audit.json")
    if (sha(old_root / "quadrature_audit.json") != lock["artifact_sha256"]["quadrature_audit.json"] or
            settings["quadrature_q"] != quadrature["selected_q"] or settings["quadrature_passed"] != quadrature["passed"] or
            settings["seed"] != lock["seed"]):
        raise ValueError("Original quadrature/seed settings differ")
    close([frozen["h"], frozen["kappa"], frozen["knn_k"]],
          [settings["selected_bandwidth"], settings["kappa"], settings["selected_knn_k"]], "Frozen settings")
    close([lock["selected_bandwidth"], lock["kappa"], lock["selected_knn_k"]],
          [frozen["h"], frozen["kappa"], frozen["knn_k"]], "Lock settings")
    np.testing.assert_array_equal(arrays["y"], y)
    np.testing.assert_array_equal(arrays["seed"], [r["seed"] for r in source_rows])
    np.testing.assert_array_equal(arrays["run_id"], [r["run_id"] for r in source_rows])
    np.testing.assert_array_equal(y + 1, [r["fault_id"] for r in source_rows])
    if len(np.unique(arrays["seed"])) != len(y):
        raise ValueError("Repeated confirmation seed")
    for roll in datasets["confirmation"]["rolls"].values():
        np.testing.assert_array_equal(roll["source_seeds"], arrays["seed"])
        np.testing.assert_array_equal(roll["original_rows"], np.arange(len(y)))
    for name in ["old_test", "confirmation"]:
        verify_probe(datasets[name]["rolls"]["ccg"], datasets[name]["stopping_probe"])
    label = args.stopping_confirmation_label
    if not label:
        matches = [name for name, path in stop["source_paths"].items() if Path(path).resolve() == confirmation]
        candidates = [name for name in stop["results"] if name not in ["validation", "test"]]
        label = matches[0] if len(matches) == 1 else candidates[0] if len(candidates) == 1 else None
    if label not in stop["results"]:
        raise ValueError("Provide --stopping-confirmation-label for the matching confirmation dataset")
    verified_stop = verify_stopping(stop, stop_path.parent, datasets, label, sources)
    paired = normalize_pairs("old_test", datasets["old_test"]) + normalize_pairs("confirmation", datasets["confirmation"])
    if not all(r["ci_available"] for r in paired if r["dataset"] == "confirmation"):
        raise ValueError("Missing prespecified confirmation comparison interval")
    comparisons = {name: datasets[name]["rows"] for name in ["old_test", "confirmation"]}
    summary = {"version": VERSION, "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
               "report_script_sha256": sha(__file__), "report_environment": {"python": platform.python_version(), "numpy": np.__version__},
               "selection_lock_sha256": lock_hash, "locked_settings": settings, "confirmation_audit": audit,
               "confirmation_frozen": frozen, "confirmation_checks": checks, "comparison": comparisons,
               "paired_differences": paired, "paired_bootstrap_original": {name: datasets[name]["paired_bootstrap"] for name in comparisons},
               "stopping_probe": {name: datasets[name]["stopping_probe"] for name in comparisons},
               "stopping": {"validation_cost_lock": stop["validation_cost_lock"], "bootstrap": stop["bootstrap"],
                            "results": verified_stop, "confirmation_source_label": label},
               "runtime": {name: {key: datasets[name][key] for key in ["completion", "environment", "timing"]} for name in comparisons},
               "source_paths": {"old_experiment": str(old_root), "old_report": str(old_report_path), "confirmation": str(confirmation),
                                "stopping_summary": str(stop_path)},
               "verification": {"predictive_metrics_recomputed": True, "paired_point_differences_recomputed": True,
                                "stopping_points_recomputed": True, "stopping_intervals_match_saved_draws": True,
                                "all_methods_same_full_endpoint": True, "same_original_selection_lock": True}}
    sources.verify_unchanged()
    if args.check_only:
        print(json.dumps({"status": "read_only_checks_passed", "methods": len(METHODS), "new_n": len(y),
                          "comparison_rows": 18, "paired_rows": len(paired), "source_files": len(sources.files)}))
        return
    if not args.output_dir:
        parser.error("--output-dir is required unless --check-only is used")
    out = Path(args.output_dir).resolve()
    for source_dir in [old_root, confirmation, old_report_path.parent, stop_path.parent]:
        if out == source_dir or out.is_relative_to(source_dir):
            raise ValueError("Use a separate report output directory outside sources")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / "comparison.csv", [r for table in comparisons.values() for r in table.values()])
    csv_write(out / "paired_differences.csv", paired)
    csv_write(out / "stopping_comparison.csv", [{**r, "dataset": name} for name, rows in verified_stop.items() for r in rows])
    curve_rows = [{"dataset": name, "method": method, "budget": budget, **values}
                  for name in comparisons for method, curve in datasets[name]["curves"].items() for budget, values in curve.items()]
    csv_write(out / "budget_metrics.csv", curve_rows)
    summary["report_environment"]["matplotlib"] = plot_results(out, datasets["confirmation"], verified_stop["confirmation"])
    dump(out / "summary.json", summary)
    (out / "report_zh.md").write_text(report_zh(summary), encoding="utf-8")
    sources.verify_unchanged()
    dump(out / "source_manifest.json", {"source_unchanged_after_report": True, "file_count": len(sources.files),
                                       "files": list(sources.files.values())})
    dump(out / "report_manifest.json", {"version": VERSION, "script_sha256": sha(__file__),
         "files": {path.name: {"bytes": path.stat().st_size, "sha256": sha(path)} for path in sorted(out.iterdir()) if path.is_file()}})
    print(json.dumps({"status": "completed", "output_dir": str(out), "source_files": len(sources.files), "comparison_rows": 18}))


if __name__ == "__main__":
    main()
