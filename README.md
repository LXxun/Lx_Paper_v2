# CCG / CCG-G：论文、实验代码与结果归档

**论文：Cross-Fitted Contextual Gain for Budgeted Fault Diagnosis**

本私有仓库归档预算受限工业故障诊断研究的代码、冻结配置、训练日志、模型参数、逐运行预测、候选评分、统计区间、科学图和论文。当前稿件为 **Paper_lx_v9**。原始数据集与清洗后的工业业务数据未上传；数据来源和重建方法保留在代码及复现说明中。

## 先看这里

- [最新版论文 PDF](paper/Paper_lx_v9/main.pdf)
- [完整 Overleaf 工程 ZIP](paper/Paper_lx_v9/Overleaf_Paper_lx_v9.zip)（主文件 `main.tex`，XeLaTeX + BibTeX）
- [论文整合与修改说明](paper/Paper_lx_v9/修改说明_三组实验整合.md)
- [完整实验索引](docs/EXPERIMENT_INDEX.md)
- [复现与数据重建说明](docs/REPRODUCIBILITY_CN.md)
- [大型模型与结果附件](https://github.com/LXxun/Lx_Paper_v2/releases/tag/paper-v9-experiment-archive)
- [附件下载、恢复与核验](artifacts/README.md)

## 文件如何组织

| 目录 | 内容 |
|---|---|
| `server_project/scripts/`、`configs/`、`docs/` | 服务器项目的核心算法、协议、运行及研究记录 |
| `server_project/outputs/` | EXP-001—014 等早期实验的冻结结果、模型和报告 |
| `server_project/experiments/` | 液压验证、直接收益回归、稳定训练、机制分析与新工况实验 |
| `research_notes/` | 本机整理的中文研究记录、图表、复算脚本及门控/ESS等诊断结果 |
| `paper/Paper_lx_v9/` | 最新论文源码、PDF、矢量图和论文全精度制表输入 |
| `paper/history/` | 保留的 v2—v8 Overleaf 源码包 |
| `artifacts/` | 私有 Release 附件的完整路径映射、SHA256及恢复说明 |
| `provenance/` | 来源、复制哈希、字段过滤及独立覆盖核查 |

代码、CSV/JSON结果表、日志和图可直接在仓库浏览。NPZ、训练检查点等二进制产物以去重附件保存于**同一私有仓库的 Release**；它们不是仅有下载链接而没有实物的占位文件。按 `artifacts/README.md` 恢复后，会回到代码引用的原相对路径。只下载 GitHub 的普通源码 ZIP 不包含这些附件。

## 研究链条

1. **EXP-001—004**：SCM与TEP最小基线、误差信号诊断、GPU MLP参照。
2. **EXP-005—008**：CCG、独立运行确认、共享状态收益估计与同成本停止。
3. **EXP-009—014**：类别权重修正、候选收益监督CCG-G、新运行确认及停止/扰动评价。
4. **探索性诊断**：近零门控、ESS独立消融、开发留出混合、预算边界。
5. **HYD-001—005**：外部液压数据接入、诊断器适配、开发评价及423循环最终测试。
6. **DGR-001—004**：DIME-inspired冻结诊断器收益回归、小试、开发与单独来源评价、4配置×5种子的稳定训练与完整读取轨迹。
7. **MECH-001、COND-001**：模型匹配与参考支持机制分析、两个新TEP工况的冻结评价。

每组实验的来源、指标、主要比较和结论以原协议及报告为准。不同队列分开报告；开发分析、探索性分析与新运行确认保持原有证据角色。归档本身没有新增训练、推理或统计检验。

## 数据范围与完整性

原服务器项目位于 `/home/ubuntu/lx_project/industrial_fault_evidence`。本仓库是独立上传副本，服务器与本机原始产物保持不变。

混合NPZ中夹带的原始/预处理观测输入（例如 `X`、`raw`、`observed_x`）在上传副本中排除；预测、候选分数、已实现收益、模型参数、标签、掩码、来源编号和bootstrap结果予以保留。每个保留的NPY成员都按原字节核验，不重新计算。原容器哈希、上传哈希与排除字段见：

- [服务器文件来源与字段记录](provenance/server_copy_manifest.json)
- [本机文件来源](provenance/local_copy_manifest.json)
- [本机字段审计](provenance/local_field_audit.json)
- [独立实验覆盖核查](provenance/coverage_audit.json)

统计结果可利用保存的预测和区间复核；重新运行模型拟合或选证流程时，需要按复现说明恢复相应输入和参考库。原始记录中的哈希仍指向原实验产物，过滤副本的哈希另行登记，不冒充原文件。

## 第三方材料

保留原代码的来源和许可证。DIME官方源码归档及Apache-2.0许可证位于相应实验的 `third_party/DIME/`；本项目使用的冻结诊断器直接收益回归是适配基线。TEP与UCI液压数据的官方来源、引用和处理脚本见实验索引与复现说明。本文作者代码尚未另行授予公开开源许可证。
