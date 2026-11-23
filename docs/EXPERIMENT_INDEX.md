# CCG / CCG-G 实验索引

本仓库归档论文实验代码、配置、冻结模型、结果、日志、图表和最新论文。服务器来源根为 `/home/ubuntu/lx_project/industrial_fault_evidence`，其项目相对结构保存在 [`server_project/`](../server_project/)。本机说明与探索性诊断保存在 [`research_notes/`](../research_notes/)，最新版论文位于 [`paper/Paper_lx_v9/`](../paper/Paper_lx_v9/)。

大体量模型与二进制结果通过同一私有仓库的 Release 保存；恢复入口见 [`artifacts/README.md`](../artifacts/README.md)。恢复后文件回到清单指定的相对路径。原始/预处理数据集不随本次归档上传；对同时包含结果和观测数据的NPZ，在独立上传副本中排除传感器原值、准备后的输入矩阵、`observed_x`及参考样本观测值，保留后验、候选分数、实际收益、模型参数、统计和bootstrap等计算产物。来源、标签、掩码和分析状态注释按字段语义核查，已保留数组不重新计算。原文件SHA256、上传副本SHA256及排除键以归档字段审计清单为准；服务器原文件不修改。

## 早期实验与方法演化

下表中的 `outputs/` 和 `scripts/` 均位于仓库的 `server_project/` 下。

| 编号 | 实验作用 | 规范代码/结果位置 | 中文记录入口 |
|---|---|---|---|
| EXP-001 | 受控SCM策略比较；固定分歧惩罚的初步检验 | `scripts/run_scm_pilot.py`、`scripts/scm_generate.py`；`outputs/pilot_v1/scm/` | [早期实验记录](../research_notes/sci_experiment_records/README.md) |
| EXP-002 | TEP预算选择、后验分离及全特征参照 | `scripts/tep_baselines.py`、`tep_window_subset.py`、`tep_range_subset.py`；`outputs/pilot_v1/tep/` | 同上 |
| EXP-003 | 独立SCM运行上的分歧、模型偏差与实际收益诊断 | `scripts/diagnose_scm_v2.py`；`outputs/diagnostic_v2/` | 同上 |
| EXP-004 / ENV-001 | 全特征GPU MLP参照、CUDA及环境核查 | `scripts/tep_torch_baseline.py`；`outputs/tep_mlp_v1/`、`outputs/environment/` | 同上 |
| EXP-005 | CCG v1、九方法对照及开发选择 | `scripts/reliability_core.py`、`run_reliability_v1.py`；`outputs/reliability_v1/`、`outputs/reliability_v1_report/` | [CCG v1](../research_notes/reliability_method_v1/README.md) |
| EXP-006 | 新560个TEP运行确认 | `scripts/run_reliability_confirmation.py`；`outputs/reliability_confirmation_v1/tep/` | [EXP-006—008](../research_notes/reliability_confirmation_v1/README.md) |
| EXP-007 | 六个SCM条件下共享状态收益估计与条件oracle比较 | `scripts/validate_shared_state_gain.py`及对应汇总脚本；`outputs/reliability_confirmation_v1/scm/` | 同上 |
| EXP-008 | 相同平均读取成本的停止比较 | `scripts/compare_stopping_matched_cost.py`；`outputs/reliability_confirmation_v1/`中的停止产物 | 同上 |
| EXP-009—011 | 固定类内收益表的类别NLL权重训练、TEP确认与停止诊断 | `scripts/reliability_weight_core.py`、`run_weight_scm_v2.py`、`run_weight_tep_v2.py`；`outputs/reliability_weight_v2/` | [类别权重修正](../research_notes/reliability_weight_v2/README.md) |
| EXP-012 | 用实际候选收益训练CCG-G及开发比较 | `scripts/reliability_decision_core.py`、`run_decision_exp012.py`；`outputs/reliability_decision_exp012/` | [收益监督开发](../research_notes/reliability_decision_exp012/README.md) |
| EXP-013 | 960个新SCM来源及560个TEP运行的冻结确认 | `scripts/run_decision_exp013.py`、`generate_decision_exp013_scm.py`；`outputs/reliability_decision_exp013/` | [CCG-G确认](../research_notes/reliability_confirmation_exp013/README.md) |
| EXP-014 | 状态相关停止校准、同成本与输入扰动 | `scripts/reliability_stopping_core.py`、`run_stopping_exp014.py`；`outputs/reliability_stopping_exp014/` | [停止确认](../research_notes/reliability_stopping_exp014/README.md) |

服务器主脚本的跨实验依赖和旧版本快照同时保留在原有版本目录中。不要用最新同名脚本覆盖一份历史快照后再将其称为原实验版本。

## 探索性诊断

这些分析基于已查看的冻结结果，部分在本机执行，不能仅依靠服务器目录恢复。

| 分析 | 本机归档入口 | 复用的关键依据 |
|---|---|---|
| 门控曲率分解与ESS独立消融 | [exploratory_gate_ess_diagnostic](../research_notes/exploratory_gate_ess_diagnostic/README.md) | EXP-012训练状态/门控参数；EXP-007共享状态、参考库与条件oracle |
| 分段混合、多初始化与正则对照 | [exploratory_gate_holdout](../research_notes/exploratory_gate_holdout/README.md) | 原1157训练来源与278开发来源；原诊断器和参考库依赖不变 |
| `t<16`决策边界与`t=16`估值范围 | [budget_scope_revision](../research_notes/budget_scope_revision/) | 原训练数组与已保存估值结果；不重新训练 |

## 外部液压验证与学习式基线

下表每个实验目录均位于 `server_project/experiments/`，通常含 `scripts/`、`configs/`、`provenance/`、`logs/`及结果目录。大文件恢复前，部分模型/结果目录只会通过清单定位。

| 编号 | 实验目录 | 内容与数据依赖 |
|---|---|---|
| HYD-001 | [hydraulic_external_validation](../server_project/experiments/hydraulic_external_validation/) | UCI数据接入、物理通道定义、冻结分组划分、五方法初试；来源及恢复见本目录`provenance/download.json`和`scripts/download_uci.py` |
| HYD-002 | [hydraulic_diagnostic_adaptation](../server_project/experiments/hydraulic_diagnostic_adaptation/) | 仅训练来源上的诊断表示/后端适配；依赖HYD-001 |
| HYD-003 | [hydraulic_partial_observation](../server_project/experiments/hydraulic_partial_observation/) | 条件Gaussian、成组读取、冻结参考库与五方法接口；依赖HYD-001/002 |
| HYD-004 | [hydraulic_development_validation](../server_project/experiments/hydraulic_development_validation/) | 422循环开发比较及EIG精度核查；依赖HYD-001—003 |
| HYD-005 | [hydraulic_final_test](../server_project/experiments/hydraulic_final_test/) | 423循环最终测试、完整轨迹及配对统计；依赖HYD-001—004 |
| DGR-001 | [direct_gain_regression_minimal](../server_project/experiments/direct_gain_regression_minimal/) | DIME来源核查、冻结诊断器有符号直接收益回归小试；复用EXP-012监督 |
| DGR-002 | [direct_gain_regression_development](../server_project/experiments/direct_gain_regression_development/) | 完整训练及278开发运行评价；检查点、预测与配对统计 |
| DGR-003 | [direct_gain_regression_confirmation](../server_project/experiments/direct_gain_regression_confirmation/) | 复用DGR-002模型，在Run101—120单独来源队列评价；该队列此前用于其他策略评价 |
| DGR-004 | [direct_gain_stability_trajectory](../server_project/experiments/direct_gain_stability_trajectory/) | 4配置×5种子训练、完整读取轨迹、Run141—160新同工况确认；训练历史、选定检查点、轨迹、共享状态和bootstrap |

同名 `research_notes/` 目录保存可读的中文记录。本机DGR-004的旧review bundle仅是审阅子集，不能代替服务器训练检查点与完整二进制结果；本仓库应通过归档清单和Release恢复完整纳入的结果文件。

## 最近两组解释与外推实验

| 编号 | 实验目录 | 作用和依赖 |
|---|---|---|
| MECH-001 | [ccg_applicability_mechanisms](../server_project/experiments/ccg_applicability_mechanisms/) | 探索性诊断模型/参考似然匹配、外层权重、参考支持和误差分解；复用DGR-004、HYD-004/005与EXP-007共享状态 |
| COND-001 | [ccg_condition_confirmation](../server_project/experiments/ccg_condition_confirmation/) | Mode1/50%与Mode2/100%冻结评价；复用原Mode1/100%诊断器、参考库和DGR-004五模型，另保存新来源清单及时间戳对齐记录 |

MECH-001和COND-001本机原review bundle没有NPZ结果，逐状态和完整轨迹产物以本次服务器归档及Release清单为准。模型参数、代码、配置、统计CSV/JSON、图表和执行回执共同构成结果证据，不能只保留论文中的汇总数字。

## 论文入口

- [最新LaTeX工程](../paper/Paper_lx_v9/)：主文件`main.tex`，六章正文与附录。
- [三组实验整合说明](../paper/Paper_lx_v9/修改说明_三组实验整合.md)：正文/附录安排、图表编号、证据与主张对应。
- [复现与数据恢复说明](REPRODUCIBILITY_CN.md)：归档结果恢复、环境与输入重建顺序。

原维修工单与清洗后的记录正文不随本次归档上传；前期数据探索是研究来源，不构成当前论文算法主验证的额外训练集。
