#!/usr/bin/env python3
"""Build the evidence-bound DGR-004 Chinese report from completed artifacts.

No fitting, inference, cohort creation, or manuscript edits are performed.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform

COHORTS = ["development", "evaluation", "fresh"]
METHODS = ["CCG", "Global_OOF", "DGR_original", "DGR_seed_mean"]
LABELS = {"CCG": "CCG", "Global_OOF": "Global OOF", "DGR_original": "旧直接收益回归",
          "DGR_seed_mean": "新回归5seed指标均值"}
METRICS = [("BAC_AUC", "budgets_0_1_2_4_8", "低预算BAC-AUC (%)"),
           ("BAC", "budget_8", "BAC8 (%)"), ("BAC", "budget_16", "BAC16 (%)"),
           ("NLL", "budget_8", "NLL8"), ("NLL", "budget_16", "NLL16"),
           ("candidate_MSE", "decision_t_lt_16", "候选MSE (t<16)"),
           ("selected_realized_gain", "decision_t_lt_16", "所选实际收益 (t<16)")]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(value, message):
    if not value:
        raise ValueError(message)


def number(value):
    result = float(value)
    require(math.isfinite(result), f"Nonfinite report value: {value}")
    return result


def fmt(value, digits=8):
    return f"{number(value):.{digits}g}"


def interval(row, prefix):
    return f"[{fmt(row[f'{prefix}_ci_low'])}, {fmt(row[f'{prefix}_ci_high'])}]"


def find_one(rows, **matches):
    selected = [row for row in rows if all(row.get(key) == value for key, value in matches.items())]
    require(len(selected) == 1, f"Expected one record for {matches}; got {len(selected)}")
    return selected[0]


def span(values):
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def evidence_sentence(row, higher, prefix="seed_source"):
    low, high = number(row[f"{prefix}_ci_low"]), number(row[f"{prefix}_ci_high"])
    difference = number(row["difference"])
    advantage = low > 0 if higher else high < 0
    disadvantage = high < 0 if higher else low > 0
    if advantage:
        status = "区间支持CCG更好"
    elif disadvantage:
        status = "区间支持比较方法更好"
    else:
        status = "区间跨零，差异方向尚未确认"
    return f"差值 {fmt(difference)}，95%区间 {interval(row, prefix)}；{status}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    require(platform.system() == "Linux" and "/lx_project/" in str(root),
            "Reporting and numerical aggregation must execute on the authorized Linux server")
    report_path = root / "README_zh.md"
    table_path = root / "docs" / "training_stability_summary.csv"
    manifest_path = root / "docs" / "summary_report_manifest.json"
    for path in (report_path, table_path, manifest_path):
        require(not path.exists(), f"Preserve existing report artifact: {path}")
    inputs = {}

    def read_json(path):
        path = Path(path).resolve()
        inputs[str(path)] = sha(path)
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def read_csv(path):
        path = Path(path).resolve()
        inputs[str(path)] = sha(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    protocol = read_json(root / "configs" / "protocol.json")
    lock = read_json(root / "training" / "selection_lock.json")
    environment = read_json(root / "training" / "environment.json")
    boundary = read_json(root / "data" / "boundary.json")
    fresh_boundary = read_json(root / "data" / "fresh_boundary.json")
    require(boundary["status"] == "PASS", "Training-source audit is not PASS")
    require(fresh_boundary["status"] == "PASS" and fresh_boundary["independent_sources"] is True,
            "Fresh source-disjoint audit is not PASS")
    require(lock["evaluation_results_used"] is False, "Model-selection lock used evaluation outcomes")
    require(lock["protocol_sha256"] == sha(root / "configs" / "protocol.json"), "Protocol differs from selection lock")
    configuration = lock["selected_config"]
    selected_id = configuration["id"]
    training_rows = []
    training_records = []
    for path in sorted((root / "training" / "runs").glob("*/summary.json")):
        summary = read_json(path)
        curves = read_json(path.with_name("training_curve.json"))
        require(isinstance(curves, list) and len(curves) == summary["epochs"] + 1,
                f"Incomplete training curve: {path}")
        selected_curve = find_one(curves, epoch=summary["best_dev_epoch"])
        require(math.isclose(number(selected_curve["dev_mse"]), number(summary["best_dev_mse"]),
                             rel_tol=1e-12, abs_tol=1e-12), f"Checkpoint/curve mismatch: {path}")
        require(summary["protocol_sha256"] == lock["protocol_sha256"], f"Training protocol differs: {path}")
        last_significant = 0
        significant = number(curves[0]["dev_mse"])
        for row in curves[1:]:
            if number(row["dev_mse"]) < significant * (1 - protocol["training"]["relative_tolerance"]):
                significant = number(row["dev_mse"])
                last_significant = row["epoch"]
        stale = summary["epochs"] - last_significant
        if summary["stop_reason"] == "development_patience":
            require(stale >= protocol["training"]["patience"], f"Patience criterion does not reproduce: {path}")
        best_train_record = min(curves, key=lambda item: number(item["train_mse"]))
        training_rows.append({
            "configuration": summary["config"]["id"], "seed": summary["seed"],
            "selected_configuration": summary["config"]["id"] == selected_id,
            "learning_rate": summary["config"]["lr"], "dropout": summary["config"]["dropout"],
            "epochs_executed": summary["epochs"], "selected_checkpoint_epoch": summary["best_dev_epoch"],
            "epochs_after_selected_checkpoint": summary["epochs"] - summary["best_dev_epoch"],
            "last_significant_development_epoch": last_significant,
            "final_development_patience_counter": stale,
            "stop_reason": summary["stop_reason"], "selected_train_mse": summary["selected_train_mse"],
            "selected_development_mse": summary["best_dev_mse"],
            "best_train_mse": summary["best_train_mse"], "best_train_epoch": best_train_record["epoch"],
            "last_train_mse": summary["last_train_mse"], "last_development_mse": summary["last_dev_mse"],
            "initial_train_mse": summary["initial_train_mse"], "initial_development_mse": summary["initial_dev_mse"],
            "training_seconds": summary["training_seconds"],
            "peak_cuda_allocated_bytes": summary["peak_cuda_allocated_bytes"],
            "checkpoint": summary["checkpoint"], "checkpoint_sha256": summary["sha256"],
            "source_summary": str(path.relative_to(root)),
            "source_curve": str(path.with_name("training_curve.json").relative_to(root))})
        training_records.append(summary)
    expected = {(item["id"], seed) for item in protocol["configurations"] for seed in protocol["seeds"]}
    require({(item["configuration"], item["seed"]) for item in training_rows} == expected and len(training_rows) == len(expected),
            "Training grid is incomplete or duplicated")
    selected_training = [row for row in training_rows if row["selected_configuration"]]
    require(len(selected_training) == 5 and len(training_rows) == 20, "Frozen 4x5 training grid was not completed")
    require({(item["seed"], item["checkpoint_sha256"]) for item in selected_training} ==
            {(item["seed"], item["sha256"]) for item in lock["models"]}, "Selected checkpoint identities differ")

    cohorts = {}
    for cohort in COHORTS:
        directory = root / "analysis" / cohort
        summary = read_json(directory / "summary.json")
        done = read_json(directory / "completion.json")
        require(summary["status"] == done["status"] == "PASS", f"Incomplete analysis: {cohort}")
        require(done["summary_sha256"] == sha(directory / "summary.json"), f"Analysis summary hash differs: {cohort}")
        metrics = read_csv(directory / "metrics.csv")
        pairs = read_csv(directory / "paired_comparisons.csv")
        eval_inputs = read_json(root / "evaluation" / cohort / "inputs.json")
        eval_complete = read_json(root / "evaluation" / cohort / "complete.json")
        require(eval_complete["status"] == "complete", f"Incomplete evaluation: {cohort}")
        cohorts[cohort] = {"summary": summary, "metrics": metrics, "pairs": pairs,
                           "inputs": eval_inputs, "completion": eval_complete}
    old_epochs = {cohorts[c]["inputs"]["checkpoints"]["DGR_original"]["epoch"] for c in COHORTS}
    require(len(old_epochs) == 1, "Original baseline checkpoint epoch differs across cohorts")
    old_epoch = next(iter(old_epochs))
    train_seconds = number(lock["total_seconds"])
    sum_fit_seconds = sum(number(row["training_seconds"]) for row in training_rows)
    patience_count = sum(row["stop_reason"] == "development_patience" for row in training_rows)
    selected_epochs = [row["selected_checkpoint_epoch"] for row in selected_training]
    continued_epochs = [row["epochs_after_selected_checkpoint"] for row in selected_training]

    lines = ["# DGR-004：稳定训练的直接收益回归与完整读取轨迹比较", "",
             "本轮已完成预先固定的4组配置×5个随机种子训练，以及开发选择集、既有独立来源评价队列、新同条件运行确认队列的完整轨迹与共享状态评价。",
             "原有实验产物和 Paper_lx_v8 正文保持不变。本报告只汇总冻结结果；不据评价结果扩展搜索。", "",
             "## 1. 本轮验证的问题和边界", "",
             "验证按固定多配置、多seed训练及开发选择得到的学习式候选收益估计，是否改变CCG的比较结论，以及候选估值差异能否转化为实际读取过程的诊断收益。",
             "诊断器、参考库、训练来源、折外收益标签、原训练权重和合法候选掩码保持冻结。网络输入为已观测值、观测掩码和诊断后验；输出允许有符号收益。",
             "新模型是冻结诊断器的直接收益回归适配基线，不是原版DIME的完整复现。五个seed分别部署；报告的是五个模型指标的均值与SD，未将后验或候选分数做ensemble。", "",
             "|队列|来源数|用途与证据角色|", "|---|---:|---|"]
    cohort_text = {
        "development": "开发选择集；参与逐epoch早停、checkpoint及四组配置选择，轨迹结果作描述性分析。",
        "evaluation": "Run101–120；与训练来源隔离，但此前已用于其他策略评价，本轮是冻结强基线的追加比较。",
        "fresh": "Run141–160；训练、开发和既有评价来源之外的新源运行确认，固定原TEP生成条件与诊断设置；不是新工况或分布转移验证。"}
    for cohort in COHORTS:
        lines.append(f"|{cohort}|{cohorts[cohort]['summary']['n_sources']}|{cohort_text[cohort]}|")
    lines += ["", "来源隔离见 `data/boundary.json`、`data/fresh_boundary.json`；二者均已通过。原评价队列与新确认队列分开报告，不跨队列计算提升。", "",
              "## 2. 固定协议", "",
              f"- 网络：两层隐藏层128/128；Adam；batch={protocol['training']['batch_size']}；weight decay={protocol['training']['weight_decay']}。固定配置为学习率{{0.001,0.0003}}×dropout{{0,0.3}}，5个seed为{protocol['seeds']}。",
              f"- 原训练数组含 {environment['training_states']} 个状态；保持原加权候选MSE目标及尺度 s²={fmt(environment['s2'], 16)}，训练仍包含t=16。模型输出以原始nats尺度评价。",
              f"- 每轮计算完整训练损失及开发t<16候选MSE；最大{protocol['training']['max_epochs']}轮，开发相对改善阈值{protocol['training']['relative_tolerance']}，patience={protocol['training']['patience']}。checkpoint取精确最低开发MSE；配置取五seed最低平均开发MSE。",
              "- 主要终点：CCG减去新回归五seed均值，BAC-AUC在预算[0,1,2,4,8]上梯形积分并除以8；单位%。主要评价队列为fresh。BAC8/16、NLL8/16、0–16完整预算曲线及共享状态指标是辅助终点。",
              "- 每种策略从同一诊断先验出发，在t=0…15自行选证并读取，保存t=0…16诊断结果；动态轨迹允许各策略访问不同状态。BAC按类别等权、类内运行等权；NLL按运行平均。",
              "- 共享状态比较固定预算[0,1,2,4,8,12,16]；旧队列复用原观测掩码，新队列以预设seed=2026112302生成标签无关掩码。各方法共享后验、合法候选和真实收益。主范围t<16；t=16仅单列终端候选估值。候选MSE先对状态内合法候选平均，再对预算、源运行和类别等权。所选候选实际收益采用相同外层权重，不称为oracle regret。",
              "- 2000次类别分层源运行配对bootstrap，seed=2026112303；所有策略和预算共用源索引。并行报告固定五模型的源运行条件区间，以及源运行+模型seed双层区间；双层每次独立重抽5个模型ID。五次训练不是5倍独立评价来源。区间为逐指标95%百分位区间。", "",
              "## 3. 训练稳定性与实际停止行为", "",
              f"20次训练总阶段耗时 **{fmt(train_seconds, 9)}秒**（约{train_seconds:.0f}秒），各fit记录耗时之和{fmt(sum_fit_seconds, 9)}秒；差额包含阶段内选择和记录等开销。",
              f"选定配置为 `{selected_id}`（lr={configuration['lr']}，dropout={configuration['dropout']}）。",
              f"{patience_count}/20次训练由开发patience条件结束。选定配置五模型的checkpoint位于epoch **{span(selected_epochs)}**，此后实际继续训练 **{span(continued_epochs)}** 轮；旧回归采用原保存的epoch **{old_epoch}** checkpoint。",
              "早期选中checkpoint不等于只训练到该轮，也不等于程序提前退出。开发patience停止表示在指定规则下开发误差未继续改善，**不等于梯度收敛、全局最优或学习式方法能力上限已达到**。",
              "本轮确实完成了预设训练长度和选择规则，并观察了后续训练行为；采用开发最优权重与此前训练最优权重的差别需要据此解释。", "",
              "|配置|5seed最低开发MSE均值|SD|选中epoch范围|停止epoch范围|fit耗时总和(s)|", "|---|---:|---:|---|---|---:|"]
    for ranked in lock["ranking"]:
        config_id = ranked["config"]["id"]
        selected_rows = [row for row in training_rows if row["configuration"] == config_id]
        lines.append(f"|{config_id}|{fmt(ranked['mean_development_mse'])}|{fmt(ranked['sd_development_mse'])}|"
                     f"{span([r['selected_checkpoint_epoch'] for r in selected_rows])}|"
                     f"{span([r['epochs_executed'] for r in selected_rows])}|{fmt(sum(r['training_seconds'] for r in selected_rows))}|")
    lines += ["", "选定配置的逐seed训练记录（所有MSE为nats²）：", "",
              "|seed|选中epoch|实际结束epoch|选中训练MSE|开发MSE|全程最低训练MSE|最后训练MSE|最后开发MSE|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in selected_training:
        lines.append(f"|{row['seed']}|{row['selected_checkpoint_epoch']}|{row['epochs_executed']}|{fmt(row['selected_train_mse'])}|"
                     f"{fmt(row['selected_development_mse'])}|{fmt(row['best_train_mse'])}|{fmt(row['last_train_mse'])}|{fmt(row['last_development_mse'])}|")
    lines += ["", "全部20次训练的checkpoint、停止原因、patience计数、损失、运行耗时和显存分配峰值见 `docs/training_stability_summary.csv`；",
              "原始逐轮记录见 `training/runs/*/training_curve.json`，选择与SHA锁定见 `training/selection_lock.json`。", ""]

    for cohort in COHORTS:
        record = cohorts[cohort]
        metrics, pairs = record["metrics"], record["pairs"]
        lines += [f"## 4.{COHORTS.index(cohort)+1}. {cohort}：{cohort_text[cohort]}", "",
                  "|方法|" + "|".join(item[2] for item in METRICS) + "|",
                  "|---|" + "---:|" * len(METRICS)]
        for method in METHODS:
            values = [find_one(metrics, method=method, metric=met, scope=scope) for met, scope, _ in METRICS]
            lines.append("|" + LABELS[method] + "|" + "|".join(fmt(row["value"]) for row in values) + "|")
        sd_values = [find_one(metrics, method="DGR_seed_mean", metric=met, scope=scope) for met, scope, _ in METRICS]
        lines.append("|新回归5seed SD|" + "|".join(fmt(row["between_seed_sd"]) for row in sd_values) + "|")
        lines += ["", "BAC差值使用百分点；NLL和所选收益使用nats；候选MSE使用nats²。下面所有差值均为 **CCG − 比较方法**。", "",
                  "|比较方法|指标|差值|固定模型源运行95%区间|源运行+seed双层95%区间|", "|---|---|---:|---|---|"]
        for comparator in ("DGR_seed_mean", "Global_OOF", "DGR_original"):
            for metric, scope, label in METRICS:
                row = find_one(pairs, left="CCG", right=comparator, metric=metric, scope=scope)
                lines.append(f"|{LABELS[comparator]}|{label}|{fmt(row['difference'])}|{interval(row, 'source')}|{interval(row, 'seed_source')}|")
        lines += ["", "五个新回归模型分别部署的主要终点和辅助指标：", "",
                  "|模型seed|" + "|".join(item[2] for item in METRICS) + "|",
                  "|---|" + "---:|" * len(METRICS)]
        for method in record["summary"]["individual_seed_methods"]:
            values = [find_one(metrics, method=method, metric=met, scope=scope) for met, scope, _ in METRICS]
            lines.append("|" + method.rsplit("_", 1)[1] + "|" + "|".join(fmt(row["value"]) for row in values) + "|")
        lines += ["", "与新回归五seed均值的同队列判读：", ""]
        for metric, scope, label, higher in [
                ("BAC_AUC", "budgets_0_1_2_4_8", "低预算诊断BAC-AUC", True),
                ("candidate_MSE", "decision_t_lt_16", "共享状态候选MSE", False),
                ("selected_realized_gain", "decision_t_lt_16", "共享状态所选实际收益", True)]:
            row = find_one(pairs, left="CCG", right="DGR_seed_mean", metric=metric, scope=scope)
            lines.append(f"- {label}：" + evidence_sentence(row, higher) + "。")
        lines += ["", "完整17个预算点、0–16 BAC/NLL面积、t=16候选估值以及所有逐seed配对结果保存在 "
                  f"`analysis/{cohort}/metrics.csv`、`paired_comparisons.csv`；统计抽样与全精度产物见同目录。", ""]

    fresh_pairs = cohorts["fresh"]["pairs"]
    primary = find_one(fresh_pairs, left="CCG", right="DGR_seed_mean", metric="BAC_AUC", scope="budgets_0_1_2_4_8")
    global_primary = find_one(fresh_pairs, left="CCG", right="Global_OOF", metric="BAC_AUC", scope="budgets_0_1_2_4_8")
    fresh_mse = find_one(fresh_pairs, left="CCG", right="DGR_seed_mean", metric="candidate_MSE", scope="decision_t_lt_16")
    fresh_gain = find_one(fresh_pairs, left="CCG", right="DGR_seed_mean", metric="selected_realized_gain", scope="decision_t_lt_16")
    primary_positive = number(primary["seed_source_ci_low"]) > 0
    mse_positive = number(fresh_mse["seed_source_ci_high"]) < 0
    gain_positive = number(fresh_gain["seed_source_ci_low"]) > 0
    lines += ["## 5. 本轮能够回答什么", "",
              "**主要确认结论：** " + evidence_sentence(primary, True) + "。该结论针对固定设置下的新同条件源运行及预设低预算指标。",
              "**最近结构化比较：** CCG相对Global OOF的低预算BAC-AUC，" + evidence_sentence(global_primary, True, "source") + "。",
              "**收益估值与动作选择分别看：** 候选MSE，" + evidence_sentence(fresh_mse, False) + "；所选候选实际收益，" + evidence_sentence(fresh_gain, True) + "。"]
    if mse_positive and primary_positive:
        lines.append("在本轮新运行上，候选估值与低预算诊断两个层面都得到支持；这两个层面的证据来自不同评价设计，不能据此推导所有预算或所有故障类别均改善。")
    elif mse_positive and not primary_positive:
        lines.append("候选MSE优势在本轮未同时确认为低预算读取过程的诊断优势，因此不能将估值更准直接写成完整诊断过程更好。")
    elif primary_positive and not mse_positive:
        lines.append("低预算诊断结果获得支持，但共享状态候选MSE未确认同方向优势；本轮支持的是最终读取策略表现，不能强行归因于全候选估值全面更准。")
    else:
        lines.append("主要诊断终点与共享状态候选MSE没有同时支持CCG优势；应按上面的逐项证据保留实际优劣，避免用一个辅助指标替代主要问题。")
    if not gain_positive:
        lines.append("共享状态所选收益没有确认CCG高于新回归；这一结论与各自轨迹上的BAC/NLL分别报告。")
    lines += ["", "本轮完成的是有限配置、五seed、开发早停条件下更稳定的学习式比较。它不构成所有学习式方法的最优性比较，也未新增工况、真实数据源、ESS或停止策略实验。",
              "有关CCG何时有效、为何液压数据EIG/kNN更好，以及CCG-G能否获得SCM之外支持，均属于尚未在本轮直接检验的问题。", "",
              "## 6. 实际计算成本与产物", "",
              f"服务器环境：{environment.get('host', '记录未提供主机名')}；GPU={environment.get('device', '无法核实')}；"
              f"PyTorch={environment.get('torch', '无法核实')}；CUDA={environment.get('cuda', '无法核实')}。计算均在服务器lx_project内进行。",
              f"完整20次训练阶段：{fmt(train_seconds, 10)}秒。下表评价耗时为保存的各方法轨迹wall time之和加共享状态wall time，不包含输入准备、模型加载和事后统计/绘图，未用文件时间戳猜测总耗时。", "",
              "|队列|8策略轨迹wall累计(s)|共享状态wall(s)|两阶段累计(s)|峰值CUDA allocated(MiB)|", "|---|---:|---:|---:|---:|"]
    cost_records = []
    for cohort in COHORTS:
        complete = cohorts[cohort]["completion"]
        trajectory = complete["trajectory_metadata"]
        shared = complete["shared_metadata"]
        time_trajectory = sum(number(meta["wall_seconds"]) for meta in trajectory.values())
        time_shared = number(shared["wall_seconds"])
        peak = max([number(meta["peak_allocated_bytes"]) for meta in trajectory.values()] + [number(shared["peak_allocated_bytes"])]) / (1024**2)
        lines.append(f"|{cohort}|{fmt(time_trajectory)}|{fmt(time_shared)}|{fmt(time_trajectory + time_shared)}|{fmt(peak)}|")
        for method, meta in trajectory.items():
            cost_records.append({"cohort": cohort, "method": method, "trajectory_wall_seconds": meta["wall_seconds"],
                                 "trajectory_scoring_seconds": meta["scoring_seconds"],
                                 "shared_scoring_seconds": shared["scoring_seconds"][method]})
    lines += ["", "|队列|策略|轨迹scoring(s)|轨迹wall(s)|共享状态scoring(s)|", "|---|---|---:|---:|---:|"]
    for row in cost_records:
        lines.append(f"|{row['cohort']}|{row['method']}|{fmt(row['trajectory_scoring_seconds'])}|"
                     f"{fmt(row['trajectory_wall_seconds'])}|{fmt(row['shared_scoring_seconds'])}|")
    lines += ["", "上述CUDA allocated是PyTorch已分配显存峰值，不是进程RSS或整个GPU占用。计时来自同一进程内批量源运行×16步的实现记录，不等同逐请求部署延迟。CCG先运行包含reference device cache构建，旧DGR包含首个MLP CUDA调用，后续seed模型处于warm状态；这些数字用于说明本实现代价，不作为严格速度差异的因果结论。", "",
              "产物索引：", "",
              "- 协议：`configs/protocol.json`；训练/源边界：`data/boundary.json`、`data/fresh_boundary.json`。",
              "- 训练：`training/environment.json`、`training/selection_lock.json`、`training/runs/*/summary.json`、`training_curve.json`。",
              "- 完整轨迹与共享状态原始产物：`evaluation/<cohort>/trajectories/*.npz`、`shared_states.npz`、`inputs.json`、`complete.json`。",
              "- 统计：`analysis/<cohort>/metrics.csv`、`paired_comparisons.csv`、`full_precision_results.json`、`bootstrap_draws.npz`、`shared_state_diagnostics.npz`。",
              "- 论文候选图：`analysis/<cohort>/figures/adaptive_bac_nll.pdf`、`paired_low_budget_endpoint.pdf`、`shared_state_gain.pdf`、`training_stability.pdf`；同目录保留SVG/PNG、图数据、图注和哈希。",
              "- 本报告核验及输入SHA：`docs/summary_report_manifest.json`；完整训练稳定性表：`docs/training_stability_summary.csv`。", "",
              "## 7. 复现命令", "", "```bash",
              f"PROJECT=/home/ubuntu/lx_project/industrial_fault_evidence\nEXP={root}",
              'PY="$PROJECT/.venv_torch/bin/python"\nBASE=/home/ubuntu/anaconda3/bin/python',
              '"$PY" -B "$EXP/scripts/train_stable.py" --root "$EXP" --project-root "$PROJECT"',
              'for COHORT in development evaluation fresh; do',
              '  "$PY" -B "$EXP/scripts/evaluate_trajectories.py" --root "$EXP" --project-root "$PROJECT" --cohort "$COHORT"',
              '  "$PY" -B "$EXP/scripts/analyze_results.py" --root "$EXP" --cohort "$COHORT"',
              f'  "$BASE" -B "$EXP/scripts/build_figures.py" --root "$EXP" --cohort "$COHORT" --selected-config {selected_id}',
              'done', '"$PY" -B "$EXP/scripts/summarize_experiment.py" --root "$EXP"', "```", "",
              "数据准备、下载与来源审计的完整顺序见 `docs/commands.sh`。",
              "以上是首次运行流程说明。完成的训练锁、统计目录、图目录和本报告均保留不覆盖；复现应在新的独立实验目录准备同一冻结输入。", ""]
    inputs[str(Path(__file__).resolve())] = sha(__file__)
    require(inputs == {path: sha(path) for path in inputs}, "Input changed while building report")
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(training_rows[0]))
        writer.writeheader()
        writer.writerows(training_rows)
    with report_path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    dump(manifest_path, {"status": "PASS", "experiment": "DGR-004", "created_utc": datetime.now(timezone.utc).isoformat(),
                         "selected_configuration": configuration, "training_runs": len(training_rows),
                         "training_total_seconds": train_seconds, "selected_epoch_range": [min(selected_epochs), max(selected_epochs)],
                         "original_epoch": old_epoch, "patience_stops": patience_count,
                         "evaluation_costs": cost_records, "inputs_sha256": inputs, "inputs_unchanged": True,
                         "outputs_sha256": {str(report_path): sha(report_path), str(table_path): sha(table_path)},
                         "command": f"python {root}/scripts/summarize_experiment.py --root {root}"})
    print(json.dumps({"status": "PASS", "report": str(report_path), "training_table": str(table_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
