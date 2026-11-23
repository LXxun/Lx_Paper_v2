# DGR-001：固定诊断器的有符号直接收益回归

本轮已在4090服务器完成训练来源的小规模流程验证。方法命名为 **Frozen-diagnoser signed gain regression (DIME-inspired)**。Paper_lx_v5、EXP-012及已有实验产物保留原状；没有运行278条开发集评价或新确认队列。

## 来源和适配

来源为Gadgil、Covert、Lee的ICLR 2024论文 *Estimating Conditional Mutual Information for Dynamic Feature Selection* 及官方仓库suinleelab/DIME，归档版本 `06ba70f7bcd54dbd8ccd64bed398dfef90d09da5`，Apache-2.0。官方代码只归档核查，未安装或执行。

| 维度 | 官方DIME | 本轮适配 |
|---|---|---|
| 诊断器 | 与价值网络联合更新 | 原诊断器及参考库冻结，仅更新收益网络 |
| 目标 | 所选动作前后交叉熵下降的回归 | EXP-012保存的全部合法候选有符号收益，保持原状态权重 |
| 输出 | 官方ROSMAP配置为softplus；核心实现也支持其他约束 | 线性实数输出，允许负收益 |
| 状态 | 当前策略与探索产生轨迹 | 原固定折外状态与候选掩码；输入增加冻结后验q |

架构参考官方表格网络：128/128隐藏层、ReLU、dropout0.3、Adam lr0.001、batch128。本轮输入110维（41已读值+41掩码+28类后验），输出41候选。无显式L2/weight decay项，仍使用dropout。完整来源核查见 `docs/dime_source_audit.md`。

## 小试结果

每类抽取4个训练来源运行，共112运行、784状态、27328个合法候选。保留所有7个预算及有符号目标，权重只按子集总质量共同归一化。50轮/350个更新步骤，最佳训练检查点为第50轮。完整小试候选MSE从0.3953574785降至0.2809921180，下降28.9271%。最优轮为最后一轮，本轮仅完成固定训练轮数，不宣称达到优化收敛。

以下为**同一训练子集、按原权重归一化的拟合诊断**，不是留出性能。

| 范围 | 方法 | 候选MSE/nats² | 所选候选实际收益/nats |
|---|---|---:|---:|
| t<16，672状态 | 直接收益回归 | 0.3144861975 | 0.5012219038 |
| 同上 | CCG | 0.3568722519 | 0.3761819666 |
| 同上 | Global OOF | 0.3575628716 | 0.3681654557 |
| t=16，112状态 | 直接收益回归 | 0.0800276411 | 0.4050399269 |
| 同上 | CCG | 0.1166328194 | 0.2442408714 |
| 同上 | Global OOF | 0.1178977425 | 0.2142233676 |

t=16为读取上限后的候选估值分析，不纳入16次读取内的实际决策比较。网络在该小试训练集的估值和所选候选收益均表现出拟合能力；能否延续到留出运行需要下一步评价。真实目标含7585个负值，预测含8976个负值，线性输出没有排除负收益。

## 运行、核验与成本

服务器Python为 `/home/ubuntu/lx_project/industrial_fault_evidence/.venv_torch/bin/python`，PyTorch 2.10.0+cu128，RTX4090，cuda:0，CPU两线程，单进程显存上限30%。没有修改驱动或共享环境。

冻结参考前向与数据准备1.279秒；50轮优化实测0.484秒，训练程序内部总计1.067秒；不含SSH、文件传输和解释器启动。准备阶段峰值已分配显存296911872字节，训练阶段70544384字节。小网络运行很短，耗时仅作本机本配置记录，不作为与CCG的速度优越性证据。

准备检查48项、训练检查28项通过，包括外折后验/收益标签逐候选复算、CCG重建、Global CPU/GPU对照、未读输入隔离、非法候选不进入损失、合法argmax及检查点重载一致。独立结果核验607项通过（0.937秒），另见 `provenance/independent_verification.json`。训练曲线、初始/最终/最佳检查点、逐状态预测及选择完整保留。

## 完整开发比较方案（尚未执行）

配置为 `configs/full_development_plan.json`：用完整1157运行/8099状态训练同一网络，不搜索参数，最多200轮；以关闭dropout后的训练目标早停，耐心20轮、相对改善1e-5，选择训练目标最低的检查点。开发集不参与早停。

沿用278开发运行及既有无标签掩码，主评价t<16共1668状态，t=16的278状态单列。主终点为直接回归相对CCG的候选MSE差值；补充Global OOF比较、RMSE、所选候选实际收益和预算分层。按类别分层、来源运行聚类的2000次配对bootstrap给出95%区间。该开发队列过去参与选参，作为探索性开发留出报告。

按350步小试外推，完整训练最多12800步，纯优化约18秒量级；加上完整状态准备、验证状态前向、区间、启动和文件写入，预留单卡2–5分钟。该估计未实际运行验证，不包含程序接通与结果核验的人工时间。数据、标签及网络无已知资源阻碍；完整开发驱动和边界复核仍需在下一轮接通。本轮只准备配置，不冒充已完成留出评价。

## 复现路径与命令

全部服务器产物位于 `/home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_minimal`。本机同名research_notes目录为归档副本，本机没有执行数值实验。

```bash
cd /home/ubuntu/lx_project/industrial_fault_evidence
.venv_torch/bin/python -u -B experiments/direct_gain_regression_minimal/scripts/prepare_training_pilot.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_minimal --project-root /home/ubuntu/lx_project/industrial_fault_evidence
.venv_torch/bin/python -u -B experiments/direct_gain_regression_minimal/scripts/run_pilot.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_minimal
.venv_torch/bin/python -u -B experiments/direct_gain_regression_minimal/scripts/verify_pilot_results.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_minimal --project-root /home/ubuntu/lx_project/industrial_fault_evidence
```

准备和训练脚本拒绝覆盖既有产物。再次复现时将新脚本和配置复制到新的独立实验目录，并相应修改`--root`；不要删除本轮记录。

核心文件：`scripts/data_adapter.py`、`prepare_training_pilot.py`、`direct_gain_model.py`、`run_pilot.py`；训练结果为 `results/training_pilot_v1/summary.json`、`training_curve.json`、`shared_state_comparison.npz`、`shared_state_metrics.json`及`checkpoints/`。原始输入来源、哈希和未改变证明位于 `data/provenance_before.json`、`data/provenance_after.json`与`provenance/`。
