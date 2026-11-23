#!/usr/bin/env python3
"""Read frozen validation/test artifacts and build a reproducible research report.

This script fits nothing, changes no source artifacts, and makes no selections.
Every validation candidate remains in comparison.csv. Figures use the locked
selected settings. Action diagnostics describe each policy's own trajectories.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUDGETS = [0, 1, 2, 4, 8, 16, 41]
CURVE_BUDGETS = BUDGETS[:-1]
AUC_BUDGETS = [0, 1, 2, 4, 8]
MAIN = ["ccg", "posterior_mean_separation", "plugin_eig", "knn_empirical_gain", "oof_global"]
ALL = MAIN + ["mean_separation_fixed", "posterior_fisher", "oof_fixed", "insample_contextual"]
LABELS = {"ccg": "CCG", "posterior_mean_separation": "Posterior separation", "plugin_eig": "Plug-in EIG",
          "knn_empirical_gain": "kNN empirical gain", "oof_global": "OOF global",
          "mean_separation_fixed": "Fixed separation", "posterior_fisher": "Posterior Fisher",
          "oof_fixed": "OOF fixed", "insample_contextual": "In-sample contextual"}
COLORS = dict(zip(MAIN, ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]))
METRIC_KEYS = {"bac": "balanced_accuracy_observed_classes", "nll": "nll_all_28_classes",
               "macro_f1": "macro_f1_observed_classes"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 ** 2), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def manifest(root):
    return {p.relative_to(root).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file()}


def load_rollout(path):
    with np.load(path, allow_pickle=False) as z:
        roll = {k: z[k].copy() for k in z.files}
    y = roll["ys"]
    n, states, classes = roll["logp_states_0_to_16"].shape
    if states != 17 or y.shape != (n,) or roll["paths"].shape != (n, 41):
        raise ValueError("Malformed trajectory: " + str(path))
    for key in ("logp_states_0_to_16", "logp_full41", "predicted_selected_gains", "realized_selected_gains", "maxgain"):
        if not np.isfinite(roll[key]).all():
            raise ValueError("Nonfinite result in " + str(path) + ":" + key)
    if not np.all(np.sort(roll["paths"], axis=1) == np.arange(41)):
        raise ValueError("Path repeats or omits a feature: " + str(path))
    actual = roll["logp_states_0_to_16"][np.arange(n)[:, None], np.arange(17)[None, :], y[:, None]]
    np.testing.assert_allclose(np.diff(actual, axis=1), roll["realized_selected_gains"], rtol=1e-11, atol=1e-11)
    return roll


def metrics(y, logp):
    pred = np.argmax(logp, axis=1)
    classes = np.unique(y)
    recalls = [np.mean(pred[y == c] == c) for c in classes]
    f1 = [2 * np.sum((pred == c) & (y == c)) / (np.sum(pred == c) + np.sum(y == c)) for c in classes]
    return {"bac": float(np.mean(recalls)), "nll": float(-logp[np.arange(len(y)), y].mean()),
            "macro_f1": float(np.mean(f1)), "accuracy": float(np.mean(pred == y))}


def describe(roll, split, method):
    per_budget = {b: metrics(roll["ys"], roll["logp_full41"] if b == 41 else roll["logp_states_0_to_16"][:, b])
                  for b in BUDGETS}
    auc = float(np.trapezoid([per_budget[b]["bac"] for b in AUC_BUDGETS], AUC_BUDGETS) / 8)
    row = {"split": split, "method": method, "n": len(roll["ys"]), "normalized_bac_auc_0_8": auc}
    for b in [4, 8, 16, 41]:
        for key in ["bac", "nll", "macro_f1"]:
            row[f"{key}_at_{b}"] = per_budget[b][key]
    return row, per_budget


def pearson(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    value = float(np.corrcoef(x, y)[0, 1])
    return value if np.isfinite(value) else None


def gain_analysis(rollouts):
    rows, pooled = [], {}
    for name, roll in rollouts.items():
        units = str(roll["gain_unit"].item())
        pred, actual = roll["predicted_selected_gains"], roll["realized_selected_gains"]
        for step in range(16):
            rows.append({"split": "test", "method": name, "state_budget": step, "acquisition_number": step + 1,
                         "n": len(actual), "predicted_score_unit": units, "predicted_score_mean": float(pred[:, step].mean()),
                         "realized_log_score_gain_mean_nats": float(actual[:, step].mean()),
                         "negative_realized_gain_rate": float(np.mean(actual[:, step] < 0)),
                         "negative_predicted_score_rate": float(np.mean(pred[:, step] < 0)),
                         "pearson_predicted_vs_realized": pearson(pred[:, step], actual[:, step]) if units == "nats" else None,
                         "comparison_scope": "policy-own selected trajectories; not matched states"})
        pooled[name] = {"score_unit": units, "mean_realized_gain_nats": float(actual.mean()),
                        "negative_realized_gain_rate": float(np.mean(actual < 0)),
                        "pearson_over_all_selected_steps": pearson(pred.ravel(), actual.ravel()) if units == "nats" else None,
                        "scope": "descriptive pooled steps; repeated runs and policy-own states, not independent matched actions"}
    return rows, pooled


def plot_results(out, curves, comparisons):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    for key, filename, ylabel, multiplier in [("bac", "bac_budget_curves", "Balanced accuracy (%)", 100),
                                               ("nll", "nll_budget_curves", "Negative log-likelihood (nats)", 1)]:
        fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
        for method, marker in zip(MAIN, ["o", "s", "^", "D", "v"]):
            values = [curves[method][b][key] * multiplier for b in CURVE_BUDGETS]
            ax.plot(CURVE_BUDGETS, values, marker=marker, markersize=4, color=COLORS[method],
                    linewidth=2.3 if method == "ccg" else 1.6, label=LABELS[method])
        ax.set(xlabel="Acquired channels", ylabel=ylabel, xticks=CURVE_BUDGETS,
               xlim=(-0.3, 16.3), title="TEP test set | Frozen validation-selected settings")
        ax.set_ylim(bottom=0); ax.grid(axis="y", color="0.9", linewidth=0.7)
        ax.legend(frameon=False, fontsize=8.5, loc="best")
        fig.savefig(out / (filename + ".png"), dpi=300); fig.savefig(out / (filename + ".pdf")); plt.close(fig)
    ranked = sorted(ALL, key=lambda name: comparisons[name]["normalized_bac_auc_0_8"], reverse=True)
    fig, ax = plt.subplots(figsize=(7.3, 4.9), layout="constrained")
    values = [100 * comparisons[name]["normalized_bac_auc_0_8"] for name in ranked]
    bars = ax.barh([LABELS[name] for name in ranked], values,
                   color=[COLORS.get(name, "#999999") for name in ranked], height=0.7)
    ax.invert_yaxis(); ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set(xlabel="Normalized BAC AUC, budgets 0–8 (%)", title="All frozen methods | TEP test set")
    ax.set_xlim(0, max(values) * 1.2); ax.grid(axis="x", color="0.9", linewidth=0.7); ax.set_axisbelow(True)
    fig.savefig(out / "all_methods_auc.png", dpi=300); fig.savefig(out / "all_methods_auc.pdf"); plt.close(fig)


def zh_report(summary):
    lock, results = summary["locked_settings"], summary["comparison"]["test"]
    ours = results["ccg"]
    delta = summary["ccg_minus_baselines"]
    higher = [LABELS[m] for m in ALL[1:] if delta[m]["normalized_bac_auc_0_8"] > 0]
    lower = [LABELS[m] for m in ALL[1:] if delta[m]["normalized_bac_auc_0_8"] < 0]
    equal = [LABELS[m] for m in ALL[1:] if delta[m]["normalized_bac_auc_0_8"] == 0]
    lines = ["# 可靠性修正实验记录", "", f"生成时间：{summary['generated_utc']}。实验产物：`{summary['experiment_dir']}`。", "",
             "## 实验与锁定配置", "",
             f"在原 TEP 划分上运行：训练 {summary['sample_counts']['train']}、验证 {summary['sample_counts']['validation']}、测试 {summary['sample_counts']['test']}。固定全训练集高斯诊断器；选择器最多自适应获取 16 个通道，41 通道结果通过按升序补齐剩余通道计算。",
             f"CCG 带宽 h={lock['selected_bandwidth']:g}，收缩参数 κ={lock['kappa']:g}；kNN 对照 k={lock['selected_knn_k']}。二者分别根据验证集 BAC AUC0–8 最大、NLL@8 最小、最后参数较大优先的规则选择。全部验证候选保留在 comparison.csv 和原始 validation_candidates.json。",
             "kNN 为 AACO-inspired 的一步经验收益对照，使用全训练高斯、按已观察标准化特征找邻居、邻居均匀加权；不是正式 AACO 复现。", "",
             f"Plug-in EIG 使用每类 Q={lock['quadrature_q']} 的确定性分位积分；预定数值审计通过状态为 {str(lock['quadrature_passed']).lower()}。", "",
             "## 主要测试结果", "",
             f"CCG 的 normalized BAC AUC0–8 为 **{100 * ours['normalized_bac_auc_0_8']:.3f}%**，BAC@4 为 **{100 * ours['bac_at_4']:.3f}%**，BAC@8 为 **{100 * ours['bac_at_8']:.3f}%**，NLL@8 为 **{ours['nll_at_8']:.6f}**。",
             f"相对原后验选择，AUC 差为 {100 * delta['posterior_mean_separation']['normalized_bac_auc_0_8']:+.3f} 个百分点，BAC@8 差为 {100 * delta['posterior_mean_separation']['bac_at_8']:+.3f} 个百分点，NLL@8 差为 {delta['posterior_mean_separation']['nll_at_8']:+.6f}（NLL 越小越好）。", "",
             f"AUC 高于：{'、'.join(higher) if higher else '无'}；低于：{'、'.join(lower) if lower else '无'}；相同：{'、'.join(equal) if equal else '无'}。", "",
             "| 方法 | AUC0–8 (%) | BAC@4 (%) | BAC@8 (%) | BAC@16 (%) | NLL@8 | NLL@16 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in ALL:
        r = results[method]
        lines.append(f"| {LABELS[method]} | {100*r['normalized_bac_auc_0_8']:.3f} | {100*r['bac_at_4']:.3f} | {100*r['bac_at_8']:.3f} | {100*r['bac_at_16']:.3f} | {r['nll_at_8']:.6f} | {r['nll_at_16']:.6f} |")
    lines += ["", "AUC 是预算 0、1、2、4、8 的 BAC 梯形积分除以 8；百分数表述仅做显示换算。所有方法的 41 通道终点一致性已由运行程序核验。", "",
              "![BAC curves](bac_budget_curves.png)", "", "![NLL curves](nll_budget_curves.png)", "", "![All-method AUC](all_methods_auc.png)", "",
              "## 配对运行重采样", "", "测试集内按故障类固定样本数、有放回重采样 2000 次；下表为 CCG 减对照，AUC 为百分点，NLL 为 nats。区间条件于已冻结的训练、验证划分与模型。", "",
              "| 对照 | ΔAUC | 95% 区间 | ΔNLL@8 | 95% 区间 |", "|---|---:|---|---:|---|"]
    for name, r in summary["paired_bootstrap"]["comparisons"].items():
        a, b = r["bac_auc_95_percentile_ci"], r["nll8_95_percentile_ci"]
        lines.append(f"| {LABELS.get(name,name)} | {100*r['bac_auc_difference']:+.3f} | [{100*a[0]:+.3f}, {100*a[1]:+.3f}] | {r['nll8_difference']:+.6f} | [{b[0]:+.6f}, {b[1]:+.6f}] |")
    lines += ["", "## 机制对照与动作收益", "",
              "| CCG 对照 | 该对照改变的部分 | ΔAUC (百分点) | ΔBAC@8 (百分点) | ΔNLL@8 |",
              "|---|---|---:|---:|---:|"]
    for name, explanation in [("oof_global", "取消局部已观察上下文加权"),
                               ("insample_contextual", "交叉拟合参考改为训练内参考"),
                               ("oof_fixed", "同时固定后验与参考权重，合并状态适配差异"),
                               ("knn_empirical_gain", "改为全类近邻、训练内参考、均匀邻居权重")]:
        d = delta[name]
        lines.append(f"| {LABELS[name]} | {explanation} | {100*d['normalized_bac_auc_0_8']:+.3f} | {100*d['bac_at_8']:+.3f} | {d['nll_at_8']:+.6f} |")
    lines += ["", "action_gain_analysis.csv 保存每种方法、每个采集步骤的预测分数均值、实际 log-score 收益、负收益比例，以及 nats 评分的 Pearson 相关。它们来自各策略自身所选轨迹；不是同状态下的动作配对比较，相关性也不等于估值校准。", "",
              "| 方法 | 平均实际单步收益 (nats) | 负收益动作比例 (%) |", "|---|---:|---:|"]
    for name in ALL:
        g = summary["action_gain_pooled"][name]
        lines.append(f"| {LABELS[name]} | {g['mean_realized_gain_nats']:.6f} | {100*g['negative_realized_gain_rate']:.3f} |")
    stop = summary["stopping_probe"]
    lines += ["", "## 预定停止探针", "",
              "规则：已采集至少 1 个通道后，首次最大预计收益不大于 0 时停止，否则至 16 通道。使用已经产生的 CCG 轨迹，没有改变主实验。",
              f"平均采集 {stop['budget_mean']:.3f}，中位数 {stop['budget_median']:.3f}，P10/P90 为 {stop['budget_p10']:.3f}/{stop['budget_p90']:.3f}；BAC={100*stop['metrics'][METRIC_KEYS['bac']]:.3f}%，NLL={stop['metrics'][METRIC_KEYS['nll']]:.6f}。与固定 16 通道相比，平均少读 {16-stop['budget_mean']:.3f} 个通道，BAC 差为 {100*(stop['metrics'][METRIC_KEYS['bac']]-ours['bac_at_16']):+.3f} 个百分点。", "",
              "## 运行与来源", "",
              f"选择锁 SHA256：`{summary['selection_lock_sha256']}`。原后验基线复现通过：{summary['baseline_reproduction']['passed']}。源文件哈希与锁内哈希核验通过：{summary['provenance_checks']['lock_artifacts_match']}。", ""]
    for split in ("validation", "test"):
        env, completion = summary["runtime"][split]["environment"], summary["runtime"][split]["completion"]
        peak = env.get("cuda_peak_allocated_bytes")
        peak_text = f"{peak/1024**2:.2f} MiB" if peak is not None else "未记录 GPU 分配峰值"
        lines.append(f"- {split}：{completion['elapsed_seconds']:.3f} 秒；设备 {env['device']}；PyTorch 分配峰值 {peak_text}。逐方法耗时见 summary.json。")
    lines += ["", "原始路径：", "",
              f"- `{summary['experiment_dir']}/validation/`：全部 h/k 候选和验证结果。",
              f"- `{summary['experiment_dir']}/test/`：锁定设置的 9 方法轨迹、指标、bootstrap、停止探针。",
              f"- `{summary['experiment_dir']}/selection_lock_before_test.json`：选参和来源锁。",
              "- 本报告的 source_manifest.json：原始产物的逐文件大小和 SHA256；summary.json：完整机器可读结果；comparison.csv：所有验证候选及测试结果。", "",
              "本记录保留所有预定方法的正负结果。关于论文方法应保留哪些模块、如何解释收益变化，由后续研究分析结合这些对照决定。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    source, out = Path(args.experiment_dir).resolve(), Path(args.output_dir).resolve()
    if out == source or out.is_relative_to(source):
        raise ValueError("Report must use an independent output directory, outside the experiment")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh report output directory")
    for split in ("validation", "test"):
        if read(source / split / "completion.json")["status"] != "completed":
            raise ValueError("Both validation and test must be completed")
    sources = manifest(source)
    all_json = {p.relative_to(source).as_posix(): read(p) for p in sorted(source.rglob("*.json"))}
    lock = all_json["selection_lock_before_test.json"]
    lock_sha = sources["selection_lock_before_test.json"]["sha256"]
    for name, expected in lock["artifact_sha256"].items():
        if sources.get(name, {}).get("sha256") != expected:
            raise ValueError("Locked source hash mismatch: " + name)
    for split in ("validation", "test"):
        for name, expected in all_json[f"{split}/checksums_sha256.json"].items():
            if sources.get(f"{split}/{name}", {}).get("sha256") != expected:
                raise ValueError("Phase result checksum mismatch: " + split + "/" + name)
    if all_json["test/start_receipt.json"]["selection_lock_sha256"] != lock_sha:
        raise ValueError("Test was not started from this selection lock")
    rows, comparisons, all_curves, all_rollouts, consistency = [], {}, {}, {}, []
    for split in ("validation", "test"):
        comparisons[split], all_curves[split], all_rollouts[split] = {}, {}, {}
        original_metrics = {(r["method"], r["budget"]): r for r in all_json[f"{split}/metrics_full.json"]}
        for path in sorted((source / split).glob("*.npz")):
            method = path.stem
            roll = load_rollout(path)
            row, curves = describe(roll, split, method)
            rows.append(row); comparisons[split][method] = row
            all_curves[split][method], all_rollouts[split][method] = curves, roll
            original_name = method
            if split == "validation" and method == "ccg":
                original_name = all_json["validation_candidates.json"]["selected"]["method"]
            for budget, m in curves.items():
                expected = original_metrics[(original_name, budget)]
                for short, key in METRIC_KEYS.items():
                    if abs(m[short] - expected[key]) > 1e-10:
                        raise ValueError(f"Recomputed metric differs: {split}/{method}/{budget}/{key}")
            consistency.append({"split": split, "method": method, "metrics_recomputed_match": True})
        if not set(ALL).issubset(comparisons[split]):
            raise ValueError("Missing a frozen comparison method: " + split)
    out.mkdir(parents=True, exist_ok=True)
    action_rows, pooled = gain_analysis(all_rollouts["test"])
    write_csv(out / "comparison.csv", rows); write_csv(out / "action_gain_analysis.csv", action_rows)
    ours = comparisons["test"]["ccg"]
    differences = {name: {k: ours[k] - comparisons["test"][name][k]
                         for k in ours if k not in ("split", "method", "n")} for name in ALL if name != "ccg"}
    quadrature = all_json["quadrature_audit.json"]
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
               "experiment_dir": str(source), "report_script_sha256": sha(__file__),
               "report_environment": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__},
               "selection_lock_sha256": lock_sha,
               "locked_settings": {"selected_bandwidth": lock["selected_bandwidth"], "selected_knn_k": lock["selected_knn_k"],
                    "kappa": lock["kappa"], "seed": lock["seed"], "quadrature_q": quadrature["selected_q"],
                    "quadrature_passed": quadrature["passed"]},
               "sample_counts": {"train": len(all_json["fold_manifest.json"]["train_original_rows"]),
                    "validation": comparisons["validation"]["ccg"]["n"], "test": ours["n"]},
               "metric_units": {"bac": "fraction", "normalized_bac_auc_0_8": "fraction", "nll": "nats",
                    "differences": "CCG minus comparator; positive BAC/AUC and negative NLL favor CCG"},
               "comparison": comparisons, "ccg_minus_baselines": differences, "action_gain_pooled": pooled,
               "paired_bootstrap": all_json["test/paired_bootstrap.json"],
               "stopping_probe": all_json["test/stopping_probe.json"], "quadrature_audit": quadrature,
               "validation_candidates": all_json["validation_candidates.json"],
               "baseline_reproduction": all_json["test/checks.json"]["prior_baseline_reproduction"],
               "runtime": {s: {"environment": all_json[f"{s}/environment.json"], "completion": all_json[f"{s}/completion.json"],
                               "method_seconds": all_json[f"{s}/timing.json"]} for s in ("validation", "test")},
               "provenance_checks": {"lock_artifacts_match": True, "test_lock_matches": True, "phase_checksums_match": True,
                                     "metrics_recomputed": consistency, "source_unchanged_after_report": True}}
    dump(out / "summary.json", summary)
    plot_results(out, all_curves["test"], comparisons["test"])
    (out / "report_zh.md").write_text(zh_report(summary), encoding="utf-8")
    if manifest(source) != sources:
        raise RuntimeError("Source experiment changed during report generation")
    dump(out / "source_manifest.json", {"source_root": str(source), "file_count": len(sources), "files": sources})
    dump(out / "report_manifest.json", {"generated_utc": summary["generated_utc"], "files": manifest(out),
                                       "report_script_sha256": sha(__file__), "source_unchanged": True})
    print(json.dumps({"status": "completed", "output_dir": str(out), "source_files": len(sources),
                      "comparison_rows": len(rows), "action_gain_rows": len(action_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
