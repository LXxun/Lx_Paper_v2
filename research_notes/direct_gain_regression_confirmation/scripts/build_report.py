#!/usr/bin/env python3
"""DGR-003: render evidence-bound records from completed server results only.

No training, inference or new statistical estimation is performed. Values are
read from the audited summary, and existing artifacts are never overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform

METHODS = ["direct_gain_regression", "CCG", "Global_OOF"]
NAMES = {"direct_gain_regression": "直接收益回归", "CCG": "CCG", "Global_OOF": "Global OOF"}
ENGLISH = {"direct_gain_regression": "Direct gain regression", "CCG": "CCG", "Global_OOF": "Global OOF"}
METRICS = {"candidate_mse": "候选MSE/nats²", "candidate_rmse": "候选RMSE/nats", "selected_realized_gain": "所选实际收益/nats"}
PAIRS = [(METHODS[0], METHODS[1]), (METHODS[0], METHODS[2]), (METHODS[1], METHODS[2])]
PRIMARY = "decision_budget_lt16"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def num(value, digits=10, signed=False):
    if value is None or not math.isfinite(value):
        return "NA"
    return format(value, ("+" if signed else "") + "." + str(digits) + "f")


def interval(row, digits=10):
    return "[" + num(row["ci95_low"], digits, True) + ", " + num(row["ci95_high"], digits, True) + "]"


def ci_label(row):
    lower, upper = row["ci95_low"], row["ci95_high"]
    if lower == upper == 0:
        return "恒等零"
    return "不含零" if lower > 0 or upper < 0 else "包含零"


def write_new(path, text):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text.rstrip() + "\n")


def run(root):
    root = root.resolve()
    if platform.system() != "Linux" or "/lx_project/" not in str(root):
        raise RuntimeError("Render the numerical research report only inside the authorized server lx_project")
    input_names = ["evaluation/summary.json", "evaluation/checks.json", "evaluation/completion.json",
                   "audit/boundary.json", "provenance/independent_verification.json",
                   "configs/confirmation_plan.json", "frozen_inputs/masks_frozen.json"]
    source = {name: read(root / name) for name in input_names}
    summary = source["evaluation/summary.json"]
    audit = source["audit/boundary.json"]
    verify = source["provenance/independent_verification.json"]
    config = source["configs/confirmation_plan.json"]
    masks = source["frozen_inputs/masks_frozen.json"]
    checks = source["evaluation/checks.json"]
    for name in input_names[:5]:
        if source[name].get("status") != "PASS":
            raise RuntimeError("Required completed result has not passed: " + name)
    assert all(row["passed"] for row in checks["checks"])
    assert summary["experiment"] == audit["experiment"] == verify["experiment"] == "DGR-003"
    assert summary["method_names"] == METHODS
    metric = {(r["scope"], r["metric"], r["method"]): r for r in summary["metrics"]}
    pair = {(r["scope"], r["metric"], r["method"], r["reference"]): r for r in summary["paired_comparisons"]}
    coverage = {r["scope"]: r for r in summary["coverage"]}

    def value(scope, name, method):
        return metric[scope, name, method]["value"]

    def contrast(scope, name, a=METHODS[0], b=METHODS[1]):
        return pair[scope, name, a, b]

    def metric_table(scopes):
        lines = ["| 范围 | 方法 | 候选MSE/nats² ↓ | 候选RMSE/nats ↓ | 所选实际收益/nats ↑ |",
                 "|---|---|---:|---:|---:|"]
        for scope, label in scopes:
            for method in METHODS:
                fields = [num(value(scope, name, method)) for name in METRICS]
                lines.append("| " + " | ".join([label, NAMES[method], *fields]) + " |")
        return "\n".join(lines)

    def pair_table(scopes, pairs=PAIRS):
        lines = ["| 范围 | 配对比较 | 指标 | 差值 | 配对95%区间 | 区间与零 |",
                 "|---|---|---|---:|---|---|"]
        for scope, label in scopes:
            for name in ["candidate_mse", "selected_realized_gain"]:
                for a, b in pairs:
                    row = contrast(scope, name, a, b)
                    lines.append("| " + " | ".join([label, NAMES[a] + " − " + NAMES[b], METRICS[name],
                        num(row["difference"], signed=True), interval(row), ci_label(row)]) + " |")
        return "\n".join(lines)

    main = [(PRIMARY, "t<16")]
    budgets = [("budget_" + str(b), "t=" + str(b)) for b in summary["budgets"] if b < 16]
    confidence = [("decision_low_confidence_lt0.5", "max(q)<0.5"),
                  ("decision_mid_confidence_0.5_to0.95", "0.5≤max(q)<0.95"),
                  ("decision_high_confidence_ge0.95", "max(q)≥0.95")]
    supplementary = [("budget_eq16", "t=16，仅估值诊断"), ("all_budgets", "全预算估值汇总")]
    direct_ccg = contrast(PRIMARY, "candidate_mse")
    gain_ccg = contrast(PRIMARY, "selected_realized_gain")
    ccg_global = contrast(PRIMARY, "candidate_mse", METHODS[1], METHODS[2])
    ccg_global_gain = contrast(PRIMARY, "selected_realized_gain", METHODS[1], METHODS[2])
    direct_global_gain = contrast(PRIMARY, "selected_realized_gain", METHODS[0], METHODS[2])
    # Interpretation statements below are conditioned on these observed signs.
    assert direct_ccg["ci95_low"] > 0 and gain_ccg["ci95_high"] < 0
    assert ccg_global["ci95_high"] < 0
    assert ccg_global_gain["ci95_low"] <= 0 <= ccg_global_gain["ci95_high"]
    assert direct_global_gain["ci95_low"] <= 0 <= direct_global_gain["ci95_high"]
    relative_lines = []
    for a, b in PAIRS:
        row = contrast(PRIMARY, "candidate_mse", a, b)
        relative_lines.append(f"- {NAMES[a]} − {NAMES[b]}：相对MSE差值 {num(row['relative_difference_percent'], 4, True)}%，"
                              f"95%区间 [{num(row['relative_ci95_low_percent'], 4, True)}%, "
                              f"{num(row['relative_ci95_high_percent'], 4, True)}%]；分母为{NAMES[b]}。")
    coverage_lines = ["| 置信层（均限定t<16） | 状态数 | 源运行数 | 类别数 | 原状态权重质量 | 有效bootstrap数 |",
                      "|---|---:|---:|---:|---:|---:|"]
    for scope, label in confidence:
        row = coverage[scope]
        coverage_lines.append(f"| {label} | {row['n_states']} | {row['n_sources']} | {row['n_classes']} | "
                              f"{num(row['original_weight_mass'])} | {row['valid_bootstrap_draws']} |")
    runtime = summary["runtime"]
    primary_n = summary["n_primary_states"]
    total_n = summary["n_states"]
    t16_n = summary["n_budget16_states"]
    epoch = summary["training_selected_epoch"]
    english = f"""# DGR-003: manuscript-ready result record

On the existing EXP-013 TEP confirmation cohort ({summary['n_sources']} source runs, 28 classes), we added a frozen-diagnoser signed gain regressor inspired by DIME without refitting or confirmation-based selection. The previously selected epoch-{epoch} checkpoint was evaluated against CCG and Global OOF using identical observation masks, diagnostic posteriors, and legal candidates. Over the {primary_n} admissible decision states (t < 16), candidate MSE was {num(value(PRIMARY, 'candidate_mse', METHODS[0]), 5)} for direct regression, {num(value(PRIMARY, 'candidate_mse', METHODS[1]), 5)} for CCG, and {num(value(PRIMARY, 'candidate_mse', METHODS[2]), 5)} for Global OOF (nats squared). The prespecified regressor-minus-CCG MSE difference was {num(direct_ccg['difference'], 5)} nats squared (paired 95% CI: {num(direct_ccg['ci95_low'], 5)} to {num(direct_ccg['ci95_high'], 5)}), corresponding to a {num(direct_ccg['relative_difference_percent'], 2)}% higher error relative to CCG (95% CI: {num(direct_ccg['relative_ci95_low_percent'], 2)}% to {num(direct_ccg['relative_ci95_high_percent'], 2)}%). The corresponding difference in selected realized gain was {num(gain_ccg['difference'], 5)} nats (95% CI: {num(gain_ccg['ci95_low'], 5)} to {num(gain_ccg['ci95_high'], 5)}). Thus, the estimation and single-step selection advantages of CCG over this fixed direct-regression adaptation also appeared on the source-disjoint confirmation cohort.

CCG additionally showed a small candidate-MSE advantage over Global OOF: {num(ccg_global['difference'], 7)} nats squared (CCG minus Global OOF; 95% CI: {num(ccg_global['ci95_low'], 7)} to {num(ccg_global['ci95_high'], 7)}). Its selected-gain difference of {num(ccg_global_gain['difference'], 5)} nats had an interval spanning zero (95% CI: {num(ccg_global_gain['ci95_low'], 5)} to {num(ccg_global_gain['ci95_high'], 5)}). The direct-regression-minus-Global-OOF selected-gain interval also spanned zero ({num(direct_global_gain['difference'], 5)} nats; 95% CI: {num(direct_global_gain['ci95_low'], 5)} to {num(direct_global_gain['ci95_high'], 5)}). These contrasts distinguish improved numerical gain estimation from confirmed candidate-selection improvement.

Intervals used {summary['bootstrap']['resamples']} paired source-run cluster bootstrap samples stratified by fault class. Auxiliary contrasts and budget/confidence analyses were exploratory and were not adjusted for multiple comparisons. This was an additional frozen-baseline evaluation on a previously studied confirmation cohort, not a newly unopened blind test. It tested shared-state candidate estimation and single-step selection; it did not evaluate adaptive acquisition trajectories or BAC. The regression model was a fixed-diagnoser, signed-output adaptation inspired by DIME rather than a replication of the original jointly trained DIME method. The t = 16 states were reported separately as estimator diagnostics because an additional read would exceed the 16-read decision limit.
"""
    commands = """```bash
cd /home/ubuntu/lx_project/industrial_fault_evidence
project=/home/ubuntu/lx_project/industrial_fault_evidence
root="$project/experiments/direct_gain_regression_confirmation_reproduction"
# 先将本轮 scripts/、configs/ 和 docs/ 复制到这个新的独立目录；保留DGR002原始训练来源。
mkdir -p "$root/logs"
set -o pipefail
.venv_torch/bin/python -u -B "$root/scripts/audit_confirmation.py" --root "$root" --project-root "$project" 2>&1 | tee "$root/logs/audit.log"
.venv_torch/bin/python -u -B "$root/scripts/evaluate_confirmation.py" --root "$root" --project-root "$project" 2>&1 | tee "$root/logs/evaluation.log"
.venv_torch/bin/python -u -B "$root/scripts/verify_confirmation.py" --root "$root" --project-root "$project" 2>&1 | tee "$root/logs/verification.log"
/home/ubuntu/anaconda3/bin/python -u -B "$root/scripts/build_figures.py" --root "$root" 2>&1 | tee "$root/logs/figures.log"
/home/ubuntu/anaconda3/bin/python -u -B "$root/scripts/build_report.py" --root "$root" 2>&1 | tee "$root/logs/report.log"
```"""
    report = f"""# DGR-003：既有独立确认队列上的直接收益回归追加评价

已完成EXP-013 Run101–120的{summary['n_sources']}个运行评价。**在相同诊断状态下，CCG的候选估计误差低于冻结的直接收益回归，所选候选的实际收益也更高；两项配对区间均排除零。** 本轮未重新训练、未搜索参数、未改写Paper_lx_v5。所有数值实验和报告生成均在4090服务器的lx_project内完成。

## 固定问题、方法与评价边界

预先固定的问题是：开发队列中CCG相对直接收益回归的估值与选证优势，能否延续到来源独立的确认运行。主要终点为 **t<16的全候选MSE，直接收益回归减CCG的差值**；实际所选收益、Global OOF比较和分层结果均为辅助结果。

直接基线据实命名为 **Frozen-diagnoser signed gain regression (DIME-inspired)**。它参考官方DIME表格网络，使用128/128隐藏层、ReLU及dropout 0.3，输入41个已观测值、41维观察掩码和28类诊断后验，输出41维允许负值的收益。原1157个训练运行的8099个折外状态、候选掩码、Delta标签及样本权重全部保留。它冻结诊断器并直接回归全合法候选收益，区别于原版联合训练DIME；来源和适配记录保留在本目录 `docs/dime_source_audit.md`，官方来源副本在 `../direct_gain_regression_minimal/third_party/DIME/`。

本轮直接读取DGR-002第{epoch}轮最低训练目标检查点；没有重新拟合、使用确认集早停或按确认结果选解。CCG的带宽固定{config['evaluation']['bandwidth']}、κ固定{config['evaluation']['kappa']}。三方法共享冻结的全训练诊断器、参考库、观测掩码、诊断后验、候选集合和离线真实收益。推理只输入已观测值，未读值及真实标签在候选决定冻结后用于离线评价。

预算为{summary['budgets']}。主范围t<16包含{primary_n}状态；t=16单列{t16_n}状态；全预算估值共{total_n}状态。本轮是共享状态上的单步候选比较，不是完整自适应采集轨迹或BAC评价。TEP没有条件oracle，所选指标称为“实际收益”，不称为oracle regret。

## 来源与版本核查

确认队列为原EXP-013的Run101–120：28类，每类20个运行。与1157个训练来源、278个开发来源，以及此前2800个来源的运行标识和随机种子均无交集。{audit['raw_windows_verified']}个原始100×41窗口、时间范围、保存均值与确认数组已逐项核对。原诊断器、嵌套模型及参考库依赖复用DGR-002完整核查，并重新核对全部保护输入哈希。

这组确认运行此前已经报告过其他方法结果。因此本轮准确定位为 **既有独立确认队列上的冻结基线追加评价**，不是首次打开的全新盲测。队列在本轮DGR预测前选定；没有比较多个确认队列后择优报告，也没有与开发结果合并计算提升。

冻结核心代码与当前服务器核心一致：{audit['core_code_identity']['identical']}；实际导入EXP-012冻结版本。模型检查点SHA256为 `{summary['model_checkpoint_sha256']}`。观测掩码以seed {config['evaluation']['mask_seed']}按源运行、预算顺序生成，不读取标签、测量值或方法输出；SHA256为 `{masks['masks_sha256']}`，已独立重建一致。保护的原有输入共{audit['protected_input_count']}个，原DGR实验文件{verify['preserved_prior_experiment_files']}个保持不变。

## 统计协议

先对每状态的合法候选取平均平方误差，再令预算等权、类别内源运行等权、28类等权。RMSE为该聚合MSE的平方根。采用{summary['bootstrap']['resamples']}次按故障类别分层、源运行聚类的配对百分位bootstrap，seed {summary['bootstrap']['seed']}；同一源运行的所有预算一起抽样，所有方法共享抽样。区间条件于冻结模型、参考库和掩码，不在每次重采样中重新训练。相对差值的每次重采样均使用该次对应基线作为分母。

只有“直接收益回归减CCG的t<16候选MSE”是预设主要比较。辅助比较和分预算/置信层分析属于探索性分析，未作多重比较校正。置信层按原状态权重条件化，不在层内重新平衡类别。

## 主表：{summary['n_sources']}个确认运行、t<16

{metric_table(main)}

{pair_table(main)}

{chr(10).join(relative_lines)}

直接收益回归相对CCG的MSE高{num(direct_ccg['relative_difference_percent'], 4)}%，且实际所选收益低{num(-gain_ccg['difference'], 10)} nats。开发结果中的这两项方向在独立来源运行上得到一致支持。CCG相对Global OOF也取得幅度较小的候选MSE改善，但所选实际收益区间包含零。直接回归相对Global OOF的实际收益区间同样包含零，不能把点估计差值写成已确认的选证优势。

这些比较提供“收益估计方式”的实证对照；不能单独将差异归因于上下文、交叉拟合或ESS某一个模块，也不代表相对所有直接回归配置或原版DIME的普遍优势。

## 分预算结果

{metric_table(budgets)}

以下配对差值统一为直接收益回归减CCG。所有方法间的完整分预算比较均保存于 `evaluation/paired_comparisons.csv`。

{pair_table(budgets, [PAIRS[0]])}

估值误差差异主要出现在t=1和t=2。t=8的所选实际收益区间支持CCG；其余单预算的实际收益差异区间包含零，t=0为恒等零。这与聚合范围存在收益差异相容，不能将总体结论改写成每个预算都已确认改善。

## 置信度分层

{chr(10).join(coverage_lines)}

{metric_table(confidence)}

{pair_table(confidence)}

层内类别覆盖及权重质量见上表，三层不能被当作重新平衡的独立数据集。高置信层的基线误差可能很小，因此以绝对MSE差值及区间为主要解释，不用放大的相对百分比替代实际幅度。分层结果描述异质性，不用于本轮修改门控、损失或训练样本。

## t=16与全预算估值诊断

{metric_table(supplementary)}

{pair_table(supplementary)}

t=16状态的下一次读取将超出原16次读取上限，故这里只评价通用候选估值器，不将其混入实际决策范围的主要终点。全预算汇总保持独立列示，不能代替t<16结论。

## 可写入论文的结论

CCG相对本次固定诊断器直接收益回归基线的估值和单步选证优势，在开发集之外的确认运行上得到支持。与Global OOF的差异表现为小幅估值改善，选证增量尚未由本轮区间确认。新增结果补足了一个参数化直接收益估计基线，保持强基线比较和方法适配范围明确。英文段落见 `paper_ready_results.md`，LaTeX主表和配对表见 `tables/`；本轮未将内容自动并入论文。

## 计算资源、耗时和核验

服务器使用{runtime['gpu']}、{runtime['torch']}、CUDA {runtime['cuda_runtime']}、NumPy {runtime['numpy']}，CPU {runtime['cpu_threads']}线程，进程显存上限{num(100 * runtime['cuda_memory_fraction'], 0)}%。未更换共享驱动或环境。

边界核查程序{num(audit['elapsed_seconds'], 6)}秒；确认评分、统计与输出程序{num(summary['elapsed_seconds'], 6)}秒；独立核验{num(verify['elapsed_seconds'], 6)}秒。评价峰值已分配显存{runtime['peak_cuda_allocated_bytes']}字节。以上为程序内部计时，不含SSH/文件传输/解释器启动与人工审查，不作为公平速度基准。

评价{len(checks['checks'])}项检查通过；独立核验{verify['checks_passed']}项检查、{verify['verified_statistical_values']}个统计值、{verify['verified_bootstrap_draws']}次抽样及全部{verify['verified_confirmation_states']}个状态通过。独立公式复算最大绝对残差为{verify['maximum_absolute_residual']:.17g}。核验包含后验与Delta、真实选证收益、候选MSE、每层点值及区间、模型参数锁、输入哈希和既有产物保护。

首次启动边界核查时，tee遇到logs目录尚未创建，未保存该次控制台日志；边界核查本身完成且 `audit/boundary.json` 为PASS。启动说明保留于 `logs/audit_launcher_note.json`。没有因此重复运行或改变数据；下面的复现命令先创建日志目录。

## 路径、产物与复现

本次服务器目录：`{root}`。本机镜像位于 `research_notes/direct_gain_regression_confirmation`；本机仅进行文件编写、校验、归档和图像检查，不运行数值实验。

- `configs/confirmation_plan.json`：评价前冻结的方案；`docs/`：协议与审查记录。
- `audit/boundary.json`：来源、版本、依赖、原始窗口与输入哈希核查。
- `frozen_inputs/masks.npy` 和 `masks_frozen.json`：固定观察状态及生成口径。
- `evaluation/metrics.csv`、`paired_comparisons.csv`、`stratum_coverage.csv`：完整指标、配对区间和分层覆盖。
- `evaluation/shared_states_and_predictions.npz`、`per_state_metrics.npz`、`bootstrap_indices.npz`、`bootstrap_metric_draws.npz`：预测、真实收益与可复算统计。
- `provenance/independent_verification.json`：独立复算与旧产物保护。
- `figures/`：两组科研图及矢量文件/PNG预览，图例位于面板上方。
- `tables/main_results.tex`、`tables/paired_comparisons.tex`：可供论文纳入的原始LaTeX表，不修改论文工程。
- `paper_ready_results.md`：完整英文结果段落；`provenance/report_generation.json`：本报告生成依赖哈希。

复现必须使用新的独立目录，保持本轮原始产物。无需重新训练；原DGR002冻结检查点和所有来源文件继续作为只读输入。将本轮scripts/、configs/和docs/复制到新目录后执行：

{commands}

本轮完成后停止，等待下一轮具体任务。结果为正或负均完整保留，不依据本轮确认结果继续调参。
"""
    tex_main = [r"% DGR-003; values generated from evaluation/summary.json. Requires booktabs.",
                r"\begin{table}[t]", r"\centering", r"\caption{Frozen-model shared-state comparison on the existing 560-run TEP confirmation cohort. The primary decision range is $t<16$ (3360 states).}",
                r"\label{tab:dgr003-main}", r"\begin{tabular}{lrrr}", r"\toprule",
                r"Method & MSE ($\mathrm{nats}^2$)$\downarrow$ & RMSE (nats)$\downarrow$ & Selected gain (nats)$\uparrow$ \\",
                r"\midrule"]
    for method in METHODS:
        tex_main.append(ENGLISH[method] + " & " + " & ".join(num(value(PRIMARY, name, method), 6) for name in METRICS) + r" \\")
    tex_main += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_pairs = [r"% DGR-003; paired source-run cluster bootstrap within class, 2000 draws.",
                 r"\begin{table}[t]", r"\centering", r"\caption{Paired differences on the TEP confirmation decision states ($t<16$). Differences are first method minus second. The direct-regression--CCG MSE contrast is the prespecified primary comparison. Other comparisons are auxiliary.}",
                 r"\label{tab:dgr003-paired}", r"\begin{tabular}{llrrr}", r"\toprule",
                 r"Comparison & Metric & Difference & 95\% lower & 95\% upper \\", r"\midrule"]
    for name, label in [("candidate_mse", r"MSE ($\mathrm{nats}^2$)"), ("selected_realized_gain", "Gain (nats)")]:
        for a, b in PAIRS:
            row = contrast(PRIMARY, name, a, b)
            tex_pairs.append(ENGLISH[a] + " -- " + ENGLISH[b] + " & " + label + " & " + " & ".join(
                num(row[key], 6, True) for key in ["difference", "ci95_low", "ci95_high"]) + r" \\")
    tex_pairs += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    outputs = {"README.md": report, "paper_ready_results.md": english,
               "tables/main_results.tex": "\n".join(tex_main), "tables/paired_comparisons.tex": "\n".join(tex_pairs)}
    metadata_path = root / "provenance/report_generation.json"
    for name in [*outputs, "provenance/report_generation.json"]:
        if (root / name).exists():
            raise FileExistsError("Do not overwrite completed record: " + str(root / name))
    (root / "tables").mkdir(exist_ok=True)
    for name, content in outputs.items():
        write_new(root / name, content)
    metadata = {"status": "PASS", "experiment": "DGR-003", "new_training_or_statistics": False,
                "source": {name: sha(root / name) for name in input_names},
                "outputs": {name: sha(root / name) for name in outputs},
                "script_sha256": sha(__file__), "generated_utc": datetime.now(timezone.utc).isoformat()}
    write_new(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps({"status": "PASS", "outputs": list(outputs)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root)
