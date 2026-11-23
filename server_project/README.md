# industrial_fault_evidence

当前目标是一篇聚焦预算约束证据选择的 SCI：受控 SCM + 公开 TEP 主验证，真实工单辅助分析。

## 当前已经就绪

- `data/real_workorders/records.jsonl`：64,907条完整清洗主记录（上汽23,325、保隆36,515、商飞5,067）。
- `data/real_workorders/source_rows.jsonl`：84,407条原始行及副本/投影映射。
- `data/real_workorders/clauses.jsonl`：244,196个带精确原文位置的规则候选片段，不是人工金标准。
- `data/real_workorders/quality_flags.jsonl`：与主表对应的质量标记。
- `data/source_workbooks/`：18个直接来源工作簿；原路径与哈希映射见`data/real_workorders/source_asset_map.json`。
- `docs/data_quality/`：本地清洗报告摘录；原清洗数据包文件清单见`docs/transfer_manifest.json`；新实验记录见各 outputs 子目录的 manifest。
- `docs/sci_scope.md`：本篇论文范围及实验边界。

## 在服务器核验和查看统计

在本项目根目录执行（仅需Python标准库）：

```bash
python3 scripts/verify_data.py
python3 scripts/profile_workorders.py
```

输出分别在`outputs/data_verification.json`和`outputs/workorder_profile.json`。
JSONL每行一条记录；原文、原字段与来源保留，缺失事实没有用AI补写。

## 最小实验协议与首轮实验

- 冻结协议：`docs/minimal_protocol_v1.md`；TEP 基线协议：`docs/tep_baseline_protocol_v1.md`。
- 受控实验已完成：3 个种子、2 种结构先验、6 种策略；960 条独立测试运行在两场景中共用。
- 结果报告：`outputs/pilot_v1/scm/results_report.md`；曲线：`outputs/pilot_v1/scm/acquisition_curves.png`。
- 当前受控设置下，机制分歧惩罚未获稳定改进支持；不得把此结果写成方法已有效。
- TEP 28 类 × 60 个运行全部抽取并通过校验：1680 条纳入、0 条排除；train/validation/test 为 1157/278/245，三分区均覆盖28类。CPU 基线与 GPU MLP 三个种子均已完成。
- SCM 与简单 TEP 基线在 CPU 上执行；项目独立环境 `.venv_torch` 已通过真实 CUDA 前向、反向及优化器检查。PyTorch 2.10.0+cu128 当前枚举 1 张 RTX 4090。系统 NVML 查询仍有版本不匹配，但这不等同于 CUDA 不可用；未修改系统驱动。

复现受控实验（使用新输出目录，避免覆盖首轮记录）：

```bash
OPENBLAS_NUM_THREADS=1 python3 scripts/scm_generate.py --output-dir data/scm/pilot_v1
OPENBLAS_NUM_THREADS=1 python3 scripts/run_scm_pilot.py --data-dir data/scm/pilot_v1 --config configs/pilot_v1.json --output-dir outputs/pilot_v1/scm_reproduction
python3 scripts/summarize_scm_pilot.py --results-dir outputs/pilot_v1/scm_reproduction
```

查看 TEP 后台进度：

```bash
cat outputs/pilot_v1/tep_pipeline_status.json
tail -n 20 outputs/pilot_v1/tep_extraction_chunks5.log
```

真实工单不与TEP拼接成假配对多模态样本，不以工单Why或处理文本评价物理因果准确率。

旧预审/AI开发样例和旧代码已经从服务器活动目录移除，本地保留恢复备份。
此数据包用于用户自有服务器上的内部研究，尚未做公开发布脱敏。

## 独立诊断与 GPU 参照实验

- `docs/diagnostic_protocol_v2.md`：960 条新模拟运行，检查机制分歧与均值偏差、实际一步信息增益的关系；没有重新选择惩罚参数。
- `outputs/diagnostic_v2/diagnostic_report_zh.md`：完整诊断结果，数据与数值边界检查均通过。相关性不等于惩罚策略有效。
- `docs/tep_torch_protocol_v1.md`：固定 41 通道 MLP，三个初始化、验证集早停、检查点全部锁定后各评估一次测试集。
- `outputs/next_experiments_status.json`：TEP 完成后接续 GPU 训练的状态；`outputs/tep_mlp_v1.log` 为训练日志。
- `outputs/environment/torch_gpu_check.json`：实际 GPU 计算验证；`requirements.lock.txt` 等环境记录位于同一目录。
- 环境和所有新增数据、代码、日志均在本项目内。没有重启服务器、重载驱动或修改其他项目。

## 本轮已完成结果

综合报告和图表：`outputs/next_experiments_report/report.md`。测试集全41通道 BAC：Gaussian 42.52%，Logistic 34.26%，MLP 39.02% ± 2.09个百分点（3次初始化样本标准差）。后验均值分离策略在4通道预算下 BAC 38.24%，固定Fisher为22.40%；这些是基线结果，不是机制惩罚方法收益。原分歧惩罚仍未获稳定改善支持。
