"""Build HYD-003 Chinese records from verified server artifacts; no new fit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys


TASKS = ("cooler", "valve", "pump", "accumulator")
TASK_NAMES = {"cooler": "冷却器", "valve": "阀", "pump": "泵", "accumulator": "蓄能器"}
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig", "posterior_mean_separation")
METHOD_NAMES = {"ccg": "CCG", "oof_global": "Global OOF", "knn_empirical_gain": "kNN empirical gain",
                "plugin_eig": "Plug-in EIG", "posterior_mean_separation": "Posterior separation"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--adaptation-root", type=Path, required=True)
    args = parser.parse_args()
    root, source, adaptation = [p.resolve() for p in (args.root, args.source_root, args.adaptation_root)]
    assert platform.system() == "Linux", "All experiment record generation runs on the authorized server."
    assert all(p.is_relative_to("/home/ubuntu/lx_project") for p in (root, source, adaptation))
    assert len({root, source, adaptation}) == 3
    readme_path, completion_path = root / "README.md", root / "completion.json"
    assert not readme_path.exists() and not completion_path.exists(), "Preserve existing records."

    evidence = {
        "protocol": root / "configs/protocol.json",
        "method_adaptation": root / "METHOD_ADAPTATION.md",
        "preparation": root / "results/preparation/summary.json",
        "core_checks": root / "results/core_checks.json",
        "plugin_precision": root / "results/plugin_precision.json",
        "pilot_summary": root / "results/train_pilot_v1/pilot_summary.json",
        "cost_projection": root / "results/train_pilot_v1/cost_projection.json",
        "pilot_verification": root / "results/pilot_verification.json",
        "source_preservation": root / "provenance/source_preservation_before.json",
        "bank_manifest": root / "models/bank_manifest.json",
        "pilot_started": root / "results/train_pilot_v1/started.json"}
    for path in evidence.values():
        assert path.is_file(), path
    protocol = read(evidence["protocol"])
    preparation = read(evidence["preparation"])
    core = read(evidence["core_checks"])
    precision = read(evidence["plugin_precision"])
    summary = read(evidence["pilot_summary"])
    projection = read(evidence["cost_projection"])
    verification = read(evidence["pilot_verification"])
    started = read(evidence["pilot_started"])
    assert all(v["status"] == "PASS" for v in (preparation, core, summary, verification))
    assert summary["validation_test_numeric_arrays_opened"] is False
    assert preparation["validation_test_numeric_arrays_opened"] is False
    assert verification["validation_test_numeric_arrays_opened"] is False
    assert core["validation_test_arrays_loaded"] is False
    assert protocol["validation_test_numeric_reads"] is False
    assert precision["selected_n"] == core["plugin_precision"]["selected_n"]
    assert summary["fixed_settings"]["plugin_q_per_class"] == precision["selected_n"]

    rows = {(row["task"], row["method"]): row for row in summary["method_results"]}
    assert set(rows) == {(t, m) for t in TASKS for m in METHODS}
    primary = ["| 方法 | 冷却器 | 阀 | 泵 | 蓄能器 | 四任务等权均值 |",
               "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        values = [100 * rows[(task, method)]["bac_auc_0_4"] for task in TASKS]
        macro = 100 * summary["four_task_equal_weight_bac_auc_0_4"][method]
        primary.append("| " + METHOD_NAMES[method] + " | " + " | ".join(f"{v:.6f}%" for v in values)
                       + f" | {macro:.6f}% |")
    endpoint = ["| 任务 | 查询数 | 全14通道 BAC | 全14通道 NLL/nats |",
                "|---|---:|---:|---:|"]
    for task in TASKS:
        item = summary["full14_endpoints"][task]
        endpoint.append(f"| {TASK_NAMES[task]} | {item['n_cycles']} | {100*item['bac']:.6f}% | {item['nll_nats']:.10g} |")

    source_counts = verification["original_source_files_preserved"]
    preserved_count = sum(source_counts.values())
    source_description = "、".join(f"{name}：{count}个" for name, count in source_counts.items())
    ridge = [v["numerical_ridge"] for v in core["real_full_endpoint_checks"].values()]
    fold_ridge = [v["max_fold_numerical_ridge"] for v in core["real_full_endpoint_checks"].values()]
    maximum_endpoint_difference = max(v["max_abs_logp_difference_sklearn"] for v in core["real_full_endpoint_checks"].values())
    maximum_full_bank_difference = max(v["full_training_bank_max_abs_logp_difference_sklearn"] for v in core["real_full_endpoint_checks"].values())
    max_chain = max(row["max_sequential_vs_recomputed_posterior_error"] for row in rows.values())
    max_telescope = max(row["max_gain_telescope_error"] for row in rows.values())
    numerical_correction = ("受核查的四个pilot完整模型及其折外模型均无需额外数值ridge。"
                            if max(ridge + fold_ridge) == 0 else
                            f"受核查pilot模型完整协方差最大数值ridge为{max(ridge):.12g}，其折外模型最大为{max(fold_ridge):.12g}；精确值逐模型保留。")
    ccg_global_difference = 100 * (summary["four_task_equal_weight_bac_auc_0_4"]["ccg"] -
                                   summary["four_task_equal_weight_bac_auc_0_4"]["oof_global"])
    shared_count = sum(v["n_states"] for v in summary["shared_state_checks"].values())
    shared_invariance = sum(v["unread_invariance_checks"] for v in summary["shared_state_checks"].values())
    total_seconds = preparation["total_seconds"] + core["elapsed_seconds"] + summary["total_seconds"]
    env = started["environment"]
    future_dev = projection["projected_seconds"]["validation"]
    future_test = projection["projected_seconds"]["test"]
    root_args = f'--root "{root}" --source-root "{source}" --adaptation-root "{adaptation}"'
    audit_args = f'--root "{root}" --source-root "{source}" --diagnostic-root "{adaptation}"'
    py = env["python_executable"]
    numerical_prefix = "OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10"
    text = f'''# HYD-003 固定LDA部分观测与候选收益接口试运行

状态：已完成并通过独立核验。全部拟合、数值检查、策略试运行及记录生成均在4090服务器执行。本轮仅使用原训练来源；422条开发验证与423条最终测试未做数值读取或预测。HYD-001、HYD-002和Paper_lx_v5保持原状，DIME适配未启动。

## 本轮问题与实现

HYD-002支持分段特征R1与收缩LDA的全信息诊断能力。本轮将它接入有限物理通道读取，检验五种选证策略能否共享同一部分观测诊断器和合法候选定义。没有重新选择特征、模型超参数或数据划分。

固定使用14个物理通道，每通道16个统计量：整60秒均值/总体标准差/最小值/最大值，加六个10秒段的均值/总体标准差。读取一个通道同时揭示其16维，成本始终为1。完整模型为均匀先验的共享协方差Gaussian，其均值与协方差来自sklearn LDA(lsqr, shrinkage=auto)。当前后验取已读维度的边缘分布，候选收益取给定已读值的条件分布；不以均值填补未读值，不按掩码重新拟合分类器。

条件均值、Schur补协方差、折外参考与部署模型的关系，以及五种方法的具体适配已在运行前固定，详见[METHOD_ADAPTATION.md](METHOD_ADAPTATION.md)。CCG沿用h=0.5、κ=8，kNN沿用k=40。折外收益使用参考行对应排除模型的条件似然与统一的当前部署后验q。保存的实际候选收益为事后计算的真实类别log-score变化，不称为oracle regret。

## 数据与评价范围

原训练来源共有{summary['training_rows']}条循环、78个代理组，沿用原五个分组折。已准备四个全训练参考库和四个pilot参考库；pilot拟合与参考仅用fold1–4的{summary['pilot_fit_rows']}条循环。每任务查询保持HYD-001原清单的{summary['n_queries_per_task']}条fold0记录，查询循环与代理组均不进入pilot诊断器或参考库。

全部五策略运行0至14通道完整预算曲线。主指标是整数预算0、1、2、3、4上BAC的梯形积分除以4，再对四任务等权平均。该24条/任务平衡小试用于接口与流程核验，不代替422条开发验证，也不产生独立确认结论。没有依照pilot排名继续搜索参数。固定共享状态另含{shared_count}个查询状态，用于统一后验、候选评分与实际收益的核验。

## 低预算BAC-AUC完整结果

下表均为上述训练来源pilot；数值为归一化BAC-AUC的百分数，不是仅预算4的BAC。

{chr(10).join(primary)}

同一小试中，CCG相对Global OOF的四任务平均差值为{ccg_global_difference:+.6f}个百分点。各任务与不同方法的差异完整保留；本轮不计算显著性区间，也不据此宣称外部数据上的稳定领先。具体预算BAC/NLL见`results/train_pilot_v1/budget_metrics.csv`。

## 全信息端点

{chr(10).join(endpoint)}

五策略最终都读完相同14通道，因此每任务的最终后验必须一致。该端点既检查接口，也确认新后端复现HYD-002中同一fold0模型的全信息预测；不能把它解释为选证策略的相对优势。

## 数学与产物核验

- 核心检查{core['n_checks']}项通过，包括独立Gaussian边缘/条件密度、完整LDA预测一致性、条件链式更新、对角特例、折外模型拟合隔离、未读值与候选掩码，以及独立积分比较。
- pilot完整端点相对独立sklearn计算的最大log后验绝对差为{maximum_endpoint_difference:.12g}；四个全训练库对应核验的最大差为{maximum_full_bank_difference:.12g}。{numerical_correction}
- Plug-in EIG选择每类Q={precision['selected_n']}。固定训练审计状态中，Q加倍与独立scramble的最大候选评分差为{core['plugin_precision']['max_abs_difference_nats']:.12g} nats，小于预先固定0.01 nats。Q仅按积分精度确定，不按BAC选择。
- 全路径条件更新与直接重算后验的最大误差为{max_chain:.12g}；累计实际收益的望远镜恒等式最大误差为{max_telescope:.12g}。共享状态完成{shared_invariance}次方法级未读值不变性检查。
- 保存预测与元数据独立复核{verification['checks_passed']}项通过；共享状态全部候选实际收益重算最大差为{verification['max_recomputed_shared_candidate_gain_error']:.12g}。详见`results/pilot_verification.json`。
- 两轮原始实验共{preserved_count}个冻结文件哈希与大小保持一致（{source_description}）。准备和pilot运行前的代码哈希分别保存在`provenance/code_frozen_before_preparation.json`与`provenance/code_frozen_before_pilot.json`。

## 资源、耗时与后续边界

执行主机为`{env['hostname']}`；Python可执行文件`{py}`；NumPy {env['numpy']}、SciPy {env['scipy']}、scikit-learn {env['sklearn']}。现有4090可以计算；本轮小规模线性代数使用服务器CPU两线程，不改驱动或共享环境。

准备八个参数库耗时{preparation['total_seconds']:.6f}秒；核心数值检查{core['elapsed_seconds']:.6f}秒；共享状态与20组任务×策略组合（共480条完整序贯路径）试运行{summary['total_seconds']:.6f}秒；上述阶段合计{total_seconds:.6f}秒。独立产物复核另耗时{verification['total_seconds']:.6f}秒。逐任务/方法实际时间保存在`method_summary.json`。

依据本轮24条/任务路径时间及参考库1030→1360条的成本修正，422条开发验证完整五方法四任务预算曲线预估{future_dev:.2f}秒（{future_dev/60:.2f}分钟），423条测试预估{future_test:.2f}秒（{future_test/60:.2f}分钟）。它们是成本外推，不是已经运行；实际掩码多样性、缓存和后验会改变耗时。

本轮结果确认固定条件LDA后端和五种策略的计算接口可运行。后续开发比较归入独立HYD-004目录，沿用原422条开发验证与预先固定评价指标，一次性比较冻结策略；不把HYD-004数据读写或结论追记成本轮训练小试。本轮没有启动最终测试集评价。

## 复现命令

以下命令在服务器原实验根目录执行，均拒绝覆盖既有模型或结果。复现应在独立的新输出目录先复制脚本、协议及必要provenance，再将`--root`指向该目录；保持source/adaptation输入不变。原运行命令逐阶段保存在对应`started.json`或核查JSON中。

```bash
cd "{root}"
{numerical_prefix} "{py}" -u -B scripts/run_train_pilot.py {root_args} --train-only --prepare-only
{numerical_prefix} "{py}" -u -B scripts/check_lda_core.py {audit_args}
{numerical_prefix} "{py}" -u -B scripts/run_train_pilot.py {root_args} --train-only
{numerical_prefix} "{py}" -u -B scripts/verify_pilot.py {root_args}
"{py}" -u -B scripts/build_record.py {root_args}
```

## 证据索引

- 冻结方法与协议：`METHOD_ADAPTATION.md`、`configs/protocol.json`。
- 模型及原始训练行关系：`models/bank_manifest.json`、`models/*.npz`。
- 拟合记录：`results/preparation/summary.json`、`pilot_query_manifest.json`、`fixed_masks.json`。
- 核心算术与积分精度：`results/core_checks.json`、`results/plugin_precision.json`。
- 主结果：`results/train_pilot_v1/pilot_summary.json`、`method_summary.json`、`budget_metrics.csv`。
- 可重新计算的逐条轨迹：`results/train_pilot_v1/rollout_*.npz`、`shared_state_*.npz`、`full_endpoint_*.npz`。
- 独立产物验证：`results/pilot_verification.json`。
- 原输入保护和脚本冻结：`provenance/source_preservation_before.json`、`provenance/code_frozen_before_*.json`。
'''
    completion = {
        "experiment_id": "HYD-003", "status": "COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Training-source integration pilot only; formal development evaluation is separate HYD-004",
        "source_root": str(source), "adaptation_root": str(adaptation), "root": str(root),
        "validation_test_numeric_arrays_opened": False,
        "paper_modified": False, "dime_started": False,
        "core_checks_passed": core["n_checks"],
        "pilot_verification_checks_passed": verification["checks_passed"],
        "original_source_files_preserved": source_counts,
        "four_task_equal_weight_bac_auc_0_4": summary["four_task_equal_weight_bac_auc_0_4"],
        "full14_endpoints": summary["full14_endpoints"],
        "plugin_q_per_class": precision["selected_n"],
        "preparation_seconds": preparation["total_seconds"],
        "core_check_seconds": core["elapsed_seconds"],
        "pilot_seconds": summary["total_seconds"],
        "verification_seconds": verification["total_seconds"],
        "record_command": [sys.executable, *sys.argv],
        "record_script_sha256": sha(Path(__file__)),
        "evidence": {key: {"path": str(path), "sha256": sha(path)}
                     for key, path in evidence.items()},
        "readme_path": str(readme_path)}
    with readme_path.open("x", encoding="utf-8") as stream:
        stream.write(text)
    completion["readme_sha256"] = sha(readme_path)
    with completion_path.open("x", encoding="utf-8") as stream:
        json.dump(completion, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "COMPLETE", "readme": str(readme_path),
                      "completion": str(completion_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
