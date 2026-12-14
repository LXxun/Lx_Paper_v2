#!/usr/bin/env python3
"""Summarize only a completed SCM pilot; never fabricate or rerun results.

Dependencies: Python stdlib, NumPy, Matplotlib. All output numbers come from
the supplied frozen run. A missing/incomplete/inconsistent run is an error.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


LABELS = {
    "random": "Random",
    "fixed": "Fixed CMI ranking",
    "single_cmi": "Single-model CMI",
    "ensemble_cmi": "Ensemble CMI",
    "mean_separation": "Mean separation",
    "penalized_cmi": "Penalized CMI (validation-selected)",
}
COLORS = {
    "random": "#777777", "fixed": "#E69F00", "single_cmi": "#56B4E9",
    "ensemble_cmi": "#0072B2", "mean_separation": "#009E73", "penalized_cmi": "#D55E00",
}
MARKERS = {"random": "o", "fixed": "s", "single_cmi": "^", "ensemble_cmi": "D", "mean_separation": "v", "penalized_cmi": "P"}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assert_close(a, b, description, tolerance=1e-10):
    if not np.isfinite(a) or not np.isfinite(b) or abs(a - b) > tolerance:
        raise ValueError(f"{description}: {a} != {b}")


def index_unique(rows, fields, integer_fields=()):
    indexed = {}
    for row in rows:
        key = tuple(int(row[f]) if f in integer_fields else row[f] for f in fields)
        if key in indexed:
            raise ValueError(f"Duplicate result key: {key}")
        indexed[key] = row
    return indexed


def load_and_validate(root):
    names = ["test_metrics.csv", "test_summary.csv", "validation_metrics.csv",
             "primary_comparison.json", "checks.json", "completion.json", "frozen_run_manifest.json"]
    for name in names:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Completed real result file required: {root / name}")
    completion = read_json(root / "completion.json")
    if completion.get("complete") is not True:
        raise ValueError("Run is not complete; refusing to summarize partial results")
    frozen = read_json(root / "frozen_run_manifest.json")
    config = frozen["config"]
    seeds = list(map(int, config["seeds"]))
    scenarios = list(config["scenarios"])
    policies = list(config["policies"])
    budgets = list(map(int, config["budgets"]))
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("This report requires exactly three distinct frozen seeds")
    if set(scenarios) != {"clean", "perturbed"}:
        raise ValueError("Expected clean and perturbed scenarios")
    if budgets != [0, 1, 2, 4, 6, 12] or int(config["primary_auc_max_budget"]) != 6:
        raise ValueError("Expected the frozen 0,1,2,4,6,12 budget protocol")
    if set(policies) != set(LABELS):
        raise ValueError("Unexpected policy set; labels/report need an explicit update")
    if config.get("test_tuning_prohibited") is not True:
        raise ValueError("Frozen protocol must prohibit test tuning")
    metrics = index_unique(read_csv(root / "test_metrics.csv"),
                           ("seed", "scenario", "policy", "budget"), ("seed", "budget"))
    summaries = index_unique(read_csv(root / "test_summary.csv"),
                             ("seed", "scenario", "policy"), ("seed",))
    val_rows = read_csv(root / "validation_metrics.csv")
    validation = {}
    for row in val_rows:
        key = (int(row["seed"]), row["scenario"], float(row["lambda"]))
        if key in validation:
            raise ValueError(f"Duplicate validation key: {key}")
        validation[key] = row
    expected_metrics = {(s, q, p, b) for s in seeds for q in scenarios for p in policies for b in budgets}
    expected_summaries = {(s, q, p) for s in seeds for q in scenarios for p in policies}
    expected_val = {(s, q, float(lam)) for s in seeds for q in scenarios for lam in config["lambda_grid"]}
    if set(metrics) != expected_metrics or set(summaries) != expected_summaries or set(validation) != expected_val:
        raise ValueError("Result rows do not exactly cover the frozen experiment grid")
    primary = read_json(root / "primary_comparison.json")
    checks = read_json(root / "checks.json")
    if set(primary) != set(scenarios):
        raise ValueError("Primary comparison scenarios are incomplete")
    for name in ["split_isolation", "full_evidence_invariance", "selector_has_no_hidden_table_or_labels"]:
        if checks.get(name) is not True:
            raise ValueError(f"Required experiment check did not pass: {name}")
    if any(c.get("passed") is not True for c in checks.get("lambda_zero_equivalence", [])):
        raise ValueError("Lambda-zero equivalence check failed")
    audit = checks.get("quadrature_audit", [])
    if {(int(a["seed"]), a["scenario"]) for a in audit} != {(s, q) for s in seeds for q in scenarios} or len(audit) != len(seeds) * len(scenarios):
        raise ValueError("Numerical audit is incomplete")
    if any(max(float(a["max_abs_D_difference"]), float(a["max_abs_U_difference"])) >= 0.005 for a in audit):
        raise ValueError("Numerical precision gate not met (<0.005 nats required)")
    selected_rows = []
    for seed in seeds:
        for quality in scenarios:
            candidates = [(float(lam), float(validation[(seed, quality, float(lam))]["balanced_accuracy_auc_0_6"]))
                          for lam in config["lambda_grid"]]
            selected = max(candidates, key=lambda pair: (round(pair[1], 12), -pair[0]))[0]
            actual = float(summaries[(seed, quality, "penalized_cmi")]["lambda"])
            assert_close(actual, selected, "Selected lambda does not match validation-only rule")
            for policy in policies:
                values = np.array([float(metrics[(seed, quality, policy, b)]["balanced_accuracy"]) for b in budgets[:-1]])
                axis = np.array(budgets[:-1], dtype=float)
                auc = float(np.sum((values[1:] + values[:-1]) * np.diff(axis) / 2) / 6)
                assert_close(auc, float(summaries[(seed, quality, policy)]["balanced_accuracy_auc_0_6"]), "Recomputed BAC AUC")
                assert_close(float(summaries[(seed, quality, policy)]["full_evidence_max_error"]), 0.0, "Full-evidence invariance", 1e-10)
                for budget in budgets:
                    row = metrics[(seed, quality, policy, budget)]
                    for name in ["balanced_accuracy", "macro_f1"]:
                        value = float(row[name])
                        if not np.isfinite(value) or not 0 <= value <= 1:
                            raise ValueError(f"Invalid {name}: {row}")
                    if not np.isfinite(float(row["nll"])) or float(row["nll"]) < 0:
                        raise ValueError(f"Invalid NLL: {row}")
                    assert_close(float(row["lambda"]), actual if policy == "penalized_cmi" else 0.0, "Metric lambda")
                assert_close(float(metrics[(seed, quality, policy, 12)]["balanced_accuracy"]),
                             float(metrics[(seed, quality, "ensemble_cmi", 12)]["balanced_accuracy"]), "Shared full-evidence BAC")
            candidate_auc = float(summaries[(seed, quality, "penalized_cmi")]["balanced_accuracy_auc_0_6"])
            baseline_auc = float(summaries[(seed, quality, "ensemble_cmi")]["balanced_accuracy_auc_0_6"])
            delta = candidate_auc - baseline_auc
            assert_close(delta, float(primary[quality]["seed_differences"][str(seed)]), "Primary per-seed difference")
            selected_rows.append({"seed": seed, "scenario": quality, "selected_lambda": selected,
                                  "selected_validation_auc": dict(candidates)[selected],
                                  "test_penalized_auc": candidate_auc, "test_ensemble_auc": baseline_auc,
                                  "test_auc_difference": delta})
    for quality in scenarios:
        item = primary[quality]
        if item.get("conditional_on_fixed_trained_models") is not True:
            raise ValueError("Bootstrap conditioning metadata missing")
        if set(item["seed_differences"]) != set(map(str, seeds)):
            raise ValueError("Primary comparison seed set differs from protocol")
        assert_close(float(item["mean_difference"]), float(np.mean(list(item["seed_differences"].values()))), "Mean seed delta")
        lo, hi = item["paired_run_bootstrap_95_percentile_ci"]
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("Invalid bootstrap interval")
    if int(completion["result_rows"]) != len(metrics) or int(completion["scenario_evaluations"]) != len(seeds) * len(scenarios):
        raise ValueError("Completion counts disagree with actual result rows")
    return {"root": root, "names": names, "completion": completion, "frozen": frozen, "config": config,
            "seeds": seeds, "scenarios": scenarios, "policies": policies, "budgets": budgets,
            "metrics": metrics, "summaries": summaries, "validation": validation,
            "primary": primary, "checks": checks, "selected_rows": selected_rows}


def aggregate(data):
    metric_rows, summary_rows = [], []
    for quality in data["scenarios"]:
        for policy in data["policies"]:
            summary = {"scenario": quality, "policy": policy, "seed_count": len(data["seeds"])}
            for field in ["balanced_accuracy_auc_0_6", "selection_seconds", "total_seconds"]:
                values = [float(data["summaries"][(s, quality, policy)][field]) for s in data["seeds"]]
                summary[f"{field}_mean"] = float(np.mean(values))
                summary[f"{field}_std_across_seeds"] = float(np.std(values, ddof=1))
            summary_rows.append(summary)
            for budget in data["budgets"]:
                row = {"scenario": quality, "policy": policy, "budget": budget, "seed_count": len(data["seeds"])}
                row["test_runs_total"] = sum(int(data["metrics"][(s, quality, policy, budget)]["n"]) for s in data["seeds"])
                for field in ["balanced_accuracy", "macro_f1", "nll"]:
                    values = [float(data["metrics"][(s, quality, policy, budget)][field]) for s in data["seeds"]]
                    row[f"{field}_mean"] = float(np.mean(values))
                    row[f"{field}_std_across_seeds"] = float(np.std(values, ddof=1))
                metric_rows.append(row)
    return metric_rows, summary_rows


def make_figure(data, aggregated):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 11,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    index = {(r["scenario"], r["policy"], r["budget"]): r for r in aggregated}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    titles = {"clean": "(a) Clean mechanism prior", "perturbed": "(b) Perturbed mechanism prior"}
    x = np.array([0, 1, 2, 4, 6])
    for axis, quality in zip(axes, ["clean", "perturbed"]):
        for policy in data["policies"]:
            y = [index[(quality, policy, int(b))]["balanced_accuracy_mean"] for b in x]
            axis.plot(x, y, label=LABELS[policy], color=COLORS[policy], marker=MARKERS[policy],
                      markersize=4.8, linewidth=2.1 if policy == "penalized_cmi" else 1.6,
                      linestyle="--" if policy == "random" else "-")
        full = index[(quality, "ensemble_cmi", 12)]["balanced_accuracy_mean"]
        axis.axhline(full, color="#333333", linewidth=0.9, linestyle=(0, (4, 3)), alpha=0.75)
        axis.plot([12], [full], marker="*", markersize=10, color="black",
                  linestyle="None", label="Shared full evidence (12 channels)")
        axis.axvspan(6.25, 11.75, color="#F2F2F2", alpha=0.65, zorder=-1)
        axis.text(9, 0.06, "No intermediate\nbudgets evaluated", ha="center", va="bottom", fontsize=8, color="#666666")
        axis.set_title(titles[quality], loc="left")
        axis.set_xlabel("Observed channels (unit cost per channel)")
        axis.set_xlim(-0.25, 12.5)
        axis.set_xticks([0, 1, 2, 4, 6, 12])
        axis.set_ylim(0, 1.02)
        axis.set_yticks(np.arange(0, 1.01, 0.2))
        axis.grid(axis="y", alpha=0.22, linewidth=0.7)
    axes[0].set_ylabel("Balanced accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=3,
               frameon=False, fontsize=9, columnspacing=1.6)
    fig.suptitle("Controlled dynamic SCM pilot: mean over three independent seeds", fontsize=13, y=0.99)
    fig.text(0.5, 0.005, "Curves stop at budget 6. The isolated budget-12 marker and dashed line are a shared reference, not interpolation.",
             ha="center", va="bottom", fontsize=8, color="#444444")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.32, wspace=0.12)
    paths = [data["root"] / "acquisition_curves.png", data["root"] / "acquisition_curves.pdf"]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(paths[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def report_text(data, aggregated_summaries):
    primary = data["primary"]
    config = data["config"]
    summary_index = {(r["scenario"], r["policy"]): r for r in aggregated_summaries}
    wording = {}
    for quality in data["scenarios"]:
        item = primary[quality]
        all_positive = all(float(v) > 0 for v in item["seed_differences"].values())
        positive_lower = float(item["paired_run_bootstrap_95_percentile_ci"][0]) > 0
        wording[quality] = "在本次受控设置中获得一致改进证据" if all_positive and positive_lower else "未获稳定改进支持"
    perturbed = primary["perturbed"]
    lo, hi = perturbed["paired_run_bootstrap_95_percentile_ci"]
    lines = [
        "# 受控动态 SCM 首轮实验结果", "",
        f"**主比较结论：{wording['perturbed']}。** 扰动机制先验下，验证集选择的惩罚 CMI 相对集成 CMI 的平均归一化 BAC AUC 差为 {float(perturbed['mean_difference']):+.6f}，条件配对 bootstrap 95% 区间为 [{lo:+.6f}, {hi:+.6f}]。", "",
        "该结果只属于本次线性受控预检，不能替代 TEP 主验证或真实工业有效性验证，也不保证方法已形成 SCI 创新贡献。", "",
        "## 冻结协议与统计单位", "",
        f"实验协议：`{config.get('protocol_id', 'recorded in frozen manifest')}`；三个种子为 {', '.join(map(str, data['seeds']))}；场景为 clean/perturbed。12 个可查询通道、4 个候选单节点故障。每类训练/验证/测试运行数为 120/40/80，另有 120 条正常训练轨迹；运行是划分和评测单位，来自同一运行的观测不跨集合。", "",
        "轨迹长 96，故障从 t=32 开始。一次查询读取某通道 t=64–95 的均值，成本为 1。所有策略共享相同的训练所得诊断模型；真机制只服务于数据生成及既定结构对照。模型使用对角高斯似然，未建模全部通道相关性。", "",
        "预算为 0、1、2、4、6、12。主指标是预算 0–6 上平衡准确率的梯形积分，再除以 6；预算 12 仅作共享的全证据参照，不进入主 AUC。主比较预先指定为 perturbed 场景下 penalized CMI 减 ensemble CMI；clean 是机制正确时的辅助对照。", "",
        f"λ 候选集为 {config['lambda_grid']}。每个种子和场景仅按验证集主指标选择 λ；按 12 位舍入后并列时选较小 λ。测试集不参与模型拟合、λ 选择或数值积分阶数选择。本汇总脚本仅读取完成的结果，未再训练或调参。", "",
        "## 三个种子的 λ 与测试主指标", "",
        markdown_table(["场景", "种子", "验证选中 λ", "验证 AUC", "测试惩罚 CMI AUC", "测试集成 CMI AUC", "差值"],
                       [[r['scenario'], r['seed'], f"{r['selected_lambda']:g}", f"{r['selected_validation_auc']:.6f}",
                         f"{r['test_penalized_auc']:.6f}", f"{r['test_ensemble_auc']:.6f}", f"{r['test_auc_difference']:+.6f}"]
                        for r in data["selected_rows"]]), "",
        "λ=0 时惩罚项消失，与集成 CMI 等价；选择 λ=0 不构成惩罚机制有效的证据。", "",
        "## 主比较与区间", "",
        markdown_table(["场景", "平均 ΔAUC", "条件 bootstrap 95% 区间", "三个种子 ΔAUC", "措辞"],
                       [[q, f"{float(primary[q]['mean_difference']):+.6f}",
                         "[" + ", ".join(f"{float(v):+.6f}" for v in primary[q]['paired_run_bootstrap_95_percentile_ci']) + "]",
                         "; ".join(f"{s}: {float(primary[q]['seed_differences'][str(s)]):+.6f}" for s in data['seeds']), wording[q]]
                        for q in ["clean", "perturbed"]]), "",
        f"区间来自 {int(perturbed['repetitions']):,} 次配对测试运行 bootstrap，在每个固定种子/类别内重采样测试运行，再对类别和种子等权平均。它条件于这些固定生成设置、已训练模型和已选 λ，未重采样训练过程、图结构或种子，不能解释为对任意工业机制的总体置信区间。三个种子的结果分别列出，避免把大量同模型测试运行当作大量独立机制实验。", "",
        "文字表述只有在三个种子差值均为正且区间下界为正时使用“获得一致改进证据”，否则使用“未获稳定改进支持”。这只是保守的结果措辞规则，不是新增的显著性检验、事后效果阈值，也不用于筛选或删除结果。", "",
        "## 全部基线", "",
        markdown_table(["策略", "clean AUC：均值 ± 种子间 SD", "perturbed AUC：均值 ± 种子间 SD"],
                       [[LABELS[p]] + [f"{summary_index[(q,p)]['balanced_accuracy_auc_0_6_mean']:.6f} ± {summary_index[(q,p)]['balanced_accuracy_auc_0_6_std_across_seeds']:.6f}"
                                       for q in ["clean", "perturbed"]] for p in data['policies']]), "",
        "![Acquisition curves](acquisition_curves.png)", "",
        "图中曲线是三个种子的等权平均，不显示推断性置信带。曲线只连接预算 0–6 的实际评测点；预算 12 为独立星形点与水平虚线参照，没有连接 6→12 的斜线。CSV 同时保存种子间标准差；这不是置信区间。", "",
        "## 数值门禁、计算设备与完整性", "",
        f"冻结运行记录的计算设备为 **{data['frozen'].get('device', 'not recorded')}**。本轮是 NumPy/SciPy 数值预检，不需要使用 GPU；CPU 结果不能用于声称 GPU 加速性能。统一积分阶数为 Q{int(config['quadrature_nodes'])}，运行内使用更高阶数进行训练状态审计。", "",
        markdown_table(["种子", "场景", "阶次", "更高阶次", "最大 D 差 / nats", "最大 U 差 / nats"],
                       [[a['seed'], a['scenario'], a['nodes'], a['higher_nodes'], f"{float(a['max_abs_D_difference']):.8f}", f"{float(a['max_abs_U_difference']):.8f}"]
                        for a in data['checks']['quadrature_audit']]), "",
        "所有列出的数值差均通过预先设定的 <0.005 nats 门禁。审计使用固定训练状态；未使用验证/测试准确率选择积分阶数。相邻阶次接近只是数值敏感性证据，不是互信息精确值的数学证明，也不保证所有可能后验状态均已审计。", "",
        f"完整运行耗时 {float(data['completion']['elapsed_seconds']):.1f} 秒。选择耗时是共享热缓存条件下前六次查询的实际记录，不是冷启动速度基准。原始运行记录的完成时间为 `{data['completion']['completed_utc']}`。", "",
        "汇总前核对了完整结果网格、验证集 λ 选择规则、逐种子主比较差值、从预算曲线重算的 AUC、全证据一致性和数值门禁；缺失或不一致会中止汇总。", "",
        "## 可以支持与暂不能支持的结论", "",
        "本实验可检验在明确的线性动态系统和人为机制错误下，惩罚模型不确定性的取证策略是否值得继续研究。若未获稳定支持，应保留完整负结果，检查核心假设、似然近似及机制错误设置；不得用测试集反复选择有利设定后继续作为原始主实验。后续调整须新冻结协议并使用独立评测数据。", "",
        "当前结果不能证明真实根因识别、维修有效性、传感器硬件节约或 TEP 跨工况泛化。公开 TEP 主验证尚需单独完成；真实工单只能承担证据范围内的辅助统计和案例分析。", "",
        "## 输出文件", "",
        "- `acquisition_curves.png` / `acquisition_curves.pdf`：英文标注科学图。",
        "- `aggregated_test_metrics.csv`：各预算 BAC、macro-F1、NLL 的三种子均值与标准差。",
        "- `aggregated_test_summary.csv`：AUC 与运行耗时聚合。",
        "- `selected_lambdas.csv`：全部种子/场景的验证选择与测试差值。",
        "- `summary_artifacts_manifest.json`：输入、汇总脚本和输出文件的 SHA256。", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    data = load_and_validate(args.results_dir)
    metric_rows, summary_rows = aggregate(data)
    generated = []
    for name, rows in [("aggregated_test_metrics.csv", metric_rows),
                       ("aggregated_test_summary.csv", summary_rows),
                       ("selected_lambdas.csv", data['selected_rows'])]:
        path = args.results_dir / name
        write_csv(path, rows)
        generated.append(path)
    generated.extend(make_figure(data, metric_rows))
    report = args.results_dir / "results_report.md"
    report.write_text(report_text(data, summary_rows), encoding="utf-8")
    generated.append(report)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "validation_passed": True,
        "source_run_complete": data['completion']['complete'],
        "source_config_sha256": data['frozen']['config_sha256'],
        "input_sha256": {name: sha(args.results_dir / name) for name in data['names']},
        "summarizer_sha256": sha(Path(__file__)),
        "outputs": {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in generated},
        "no_training_or_parameter_selection_performed": True,
        "source_device": data['frozen'].get('device'),
    }
    (args.results_dir / "summary_artifacts_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report), "outputs": [p.name for p in generated],
                      "validation_passed": True}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
