"""Assemble the final record from completed outputs; never fit or evaluate models."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


train = read("training/training_metrics.json")
summary = read("evaluation/summary.json")
audit = read("audit/independent_result_verification.json")
protected = read("audit/input_hashes_after.json")
assert audit["status"] == "PASS" and protected["all_unchanged"]
assert audit["new_optimization_count"] == 6
assert summary["n_runs"] == 278 and summary["n_states"] == 1946
assert not summary["fit_selection_used_validation"]
assert not summary["source_label_enters_inference"]
assert not summary["unread_values_enter_inference"]


def metric(method, group="all_budgets", name="candidate_mse"):
    return next(x for x in summary["metrics"] if
                (x["method"], x["stratum"], x["metric"]) == (method, group, name))


def diff(method, reference="A_ccg", group="all_budgets", name="candidate_mse"):
    return next(x for x in summary["comparisons"] if
                (x["method"], x["reference"], x["stratum"], x["metric"]) ==
                (method, reference, group, name))


def ci(x):
    return f'{x["difference"]:.9g} [{x["ci95_low"]:.9g}, {x["ci95_high"]:.9g}]'


labels = {
    "A_ccg": "A CCG",
    "B_global": "B 全局常数",
    "C_confidence": "C 置信度分段",
    "D_saved_gate": "D 原保存门控",
    "E_original_regularization": "E 原正则多初始化",
    "E_zero_regularization": "E 零正则多初始化",
}
lines = [
    "# 状态依赖混合：探索性开发留出实验总记录",
    "",
    "状态：全部固定训练、统一评价、独立复核与记录已完成。本轮到反馈阶段结束；没有修改论文、诊断器、参考库、样本权重、候选增益损失，也没有扩展 ESS 或停止实验。",
    "",
    "## 核心结论",
    "",
    "预设主要比较没有显示可泛化收益。置信度分段混合在训练中降低 MSE 0.04886%，但开发留出 MSE 相对 CCG 增加 0.03000%，配对95%区间为[-0.17791%, 0.27847%]。原正则多初始化未找到实质优于原门控的训练解。去除正则降低训练 MSE 0.31296%，却增加全预算留出误差，增量约99.70%来自预算16层。",
    "",
    "预算16状态之后再选一个候选属于超出原16次读取上限的诊断。仅预算<16的辅助范围，零正则 MSE 增加3.25766%，区间[-0.42703%, 9.61452%]；不能将全预算948.75%的增幅解释为上限内每个预算的选证退化。分段和零正则均未显示所选候选实际增益改善。",
    "",
    "## 环境与边界",
    "",
    "使用本机 EXP-012 冻结快照，CPU计算，没有连接服务器或占用4090。Python3.12.14、NumPy2.5.5、SciPy1.16.3；原快照 NumPy2.3.5。SciPy隔离安装于本目录.deps，没有改共享环境。原初始化α=.5、λ=.01精确复现原保存目标与32次迭代，参数最大差1.78e-15。",
    "",
    "1157条训练来源、8099训练状态与278条开发验证运行的来源和种子交集为空。278个原始窗口、全训练诊断器、5个outer及10个pair参数/排除关系、OOF库与标准化来源均通过核查。278条运行过去参与过h/k超参数开发，因此本轮属于探索性开发留出，不是新增独立确认。",
    "",
    "评价使用1946个方法共享状态，预算0/1/2/4/8/12/16；与标签和测量值无关的掩码种子为2026111817。全部六方法在数值评价前冻结。主要MSE在每状态合法候选内平均，再按原类别/运行/预算权重平均。所有子组仅条件化原权重，不重新平衡。配对区间使用2000次类别分层、源运行聚类bootstrap，种子2026111818，固定训练参数与掩码，不重拟合门控。",
    "",
    "## 完整方法主表",
    "",
    "MSE单位为nats²，差值为方法减对照，负值更好。原正则为λ=.01。",
    "",
    "| 方法 | 训练数据MSE | 训练正则项 | 留出MSE | 对CCG绝对差 [95%区间] | 对CCG相对差% [95%区间] | 对原门控绝对差 [95%区间] | 对原门控相对差% [95%区间] |",
    "|---|---:|---:|---:|---|---|---|---|",
]
for method, label in labels.items():
    a, d, t = diff(method), diff(method, "D_saved_gate"), train[method]
    rel = lambda x: f'{x["relative_difference_percent"]:.9g} [{x["relative_ci95_low_percent"]:.9g}, {x["relative_ci95_high_percent"]:.9g}]'
    lines.append(f'| {label} | {t["data_mse"]:.10g} | {t["regularization_penalty"]:.8g} | {metric(method)["value"]:.10g} | {ci(a)} | {rel(a)} | {ci(d)} | {rel(d)} |')
lines += [
    "",
    "训练误差、归一化误差、正则项、目标和全部α分布见 training/training_metrics.json。六次优化全部收敛；原正则按训练目标选择初始α=.1，零正则选择初始α=.01。原正则对原保存目标的改善仅2.16e-14。不同λ的总目标没有直接比较。",
    "",
    "## 四个问题的回答",
    "",
    "1. 多初始化：在原正则下没有找到实质更好的训练解，三个初始化均回到近乎相同结果。这不支持将原α接近零简单归因于一次初始化失败。",
    "2. 正则作用：去除正则后训练拟合增强，斜率范数增至443.026，形成少数状态的近二值门控。原解末端正则项很小，不代表正则对可达到的解没有约束作用。此处有直接固定对照证据；失稳的唯一原因仍未作因果分解。",
    "3. 留出延续：分段混合的训练改善未延续；原正则与CCG近似等效；零正则的全预算MSE变差，主要集中在预算16和高置信度状态。预算12也出现MSE增加。分层区间属于解释性逐项区间。",
    "4. 收益环节：新增分段与零正则方案的收益仅在训练拟合中出现，没有观察到留出数值估计或共享状态选证的可靠改善。选证使用实际增益，不称TEP条件oracle regret，也没有测完整自适应路径或停止性能。",
    "",
    "已观察：零正则训练α均值.00570343、留出.02365698，留出中位数6.07e-105、P90为4.68e-52、最大1，呈稀疏饱和；总体新增误差集中在预算16。合理推测：对少数训练状态的拟合及训练/部署状态差异可能造成不稳定。未确认：这些因素各自的因果贡献；本轮没有据此继续搜索或改变模型。",
    "",
    "## 原始证据与详细表",
    "",
    "- [冻结协议](protocol.md)：边界、固定六对照、预设终点、权重和bootstrap。",
    "- [训练记录](training/实验记录_中文.md)：六次优化、逐步日志、全部α和训练目标。",
    "- [完整评价报告](evaluation/结果解释_中文.md)：所选实际增益、全部预算和置信度分层、训练/留出α、选择变化。",
    "- [边界与独立复核](audit/边界核查说明.md)：来源追溯、参数依赖与2398项独立复算。",
    "- evaluation/paired_comparisons.csv：所有绝对和相对配对差及区间；bootstrap索引与分布均保留。",
    "- evaluation/shared_states_and_predictions.npz：共享状态、q、H、候选表、Δ、α、评分、选择；per_state_metrics.npz保存逐状态结果。",
    "- training/model_candidates.json、training/fit_lock.json及evaluation/evaluation_start_lock.json：候选冻结及评价哈希链。",
    "- record_manifest.json、completion.json：本轮文件清单、哈希与完成状态。",
    "",
    "独立复核2398项全部通过，467份保护输入和论文文件前后哈希一致。实际增益目标复算最大差3.55e-15 nats，逐状态MSE最大差2.27e-13 nats²，主要比较CI端点差2.76e-16 nats²。",
    "",
    "## 运行命令",
    "",
    "以下是已执行流程的复现命令，训练/评价脚本有拒绝覆盖保护；未来独立复现使用独立工作副本并保留本轮结果。当前无需再次训练或评价。",
    "",
    "```powershell",
    "$env:PYTHONPATH = (Resolve-Path 'Paper_lx_v2/.build/python_libs').Path",
    "$gatePython = 'C:/Users/HONOR/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'",
    "& $gatePython -B research_notes/exploratory_gate_holdout/audit/audit.py",
    "& $gatePython -B research_notes/exploratory_gate_holdout/evaluation/evaluate_holdout.py --prepare-masks",
    "& $gatePython -B research_notes/exploratory_gate_holdout/training/fit_gates.py",
    "& $gatePython -B research_notes/exploratory_gate_holdout/evaluation/evaluate_holdout.py --evaluate --boundary-audit research_notes/exploratory_gate_holdout/audit/train_validation_boundary.json --training-lock research_notes/exploratory_gate_holdout/training/fit_lock.json --candidates research_notes/exploratory_gate_holdout/training/model_candidates.json",
    "& $gatePython -B research_notes/exploratory_gate_holdout/evaluation/summarize_evaluation.py",
    "& $gatePython -B research_notes/exploratory_gate_holdout/audit/check_results.py",
    "& $gatePython -B research_notes/exploratory_gate_holdout/audit/audit.py --mode verify",
    "& $gatePython -B research_notes/exploratory_gate_holdout/build_record.py",
    "```",
    "",
    "训练和评价各自的线程设置、实际日志和环境分别保存在training/environment.json、evaluation/README.md和evaluation/execution.log。本记录汇总脚本仅用标准库读取已有结果，不拟合、不生成新评价状态。",
]
(ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
completion = {
    "status": "complete_stopped_at_feedback",
    "scope": "exploratory_development_holdout",
    "environment": "local_EXP012_frozen_snapshot_CPU",
    "server_connected": False,
    "gpu_used": False,
    "new_optimizer_calls": 6,
    "validation_runs": 278,
    "shared_states": 1946,
    "independent_checks_passed": len(audit["checks"]),
    "protected_files_unchanged": len(protected["files"]),
    "manuscript_modified": False,
    "diagnostic_or_reference_refit": False,
    "stop_or_ess_extended": False,
    "primary_comparison": diff("C_confidence"),
    "training_candidates_sha256": sha(ROOT / "training/model_candidates.json"),
    "protocol_sha256": sha(ROOT / "protocol.md"),
    "report_assembled_utc": datetime.now(timezone.utc).isoformat(),
}
(ROOT / "completion.json").write_text(json.dumps(completion, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
manifest = []
for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or ".deps" in path.parts or "__pycache__" in path.parts or path.name == "record_manifest.json":
        continue
    manifest.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)})
(ROOT / "record_manifest.json").write_text(json.dumps({
    "scope": "all_task_files_excluding_dependency_install_and_self",
    "dependency_versions": read("training/environment.json"),
    "files": manifest,
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"status": completion["status"], "manifest_files": len(manifest), "audit_checks": len(audit["checks"])}, ensure_ascii=False))
