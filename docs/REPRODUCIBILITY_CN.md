# 结果恢复与实验复现说明

本仓库保存论文代码和计算证据，主服务器来源为 `/home/ubuntu/lx_project/industrial_fault_evidence`。用户本次选择不上传大体量独立数据集；原始文件仍保留在原服务器和本机项目中。恢复已有结果与重新执行实验是两个不同步骤。

## 1. 仓库与Release各保存什么

| 位置 | 内容 |
|---|---|
| `server_project/` | 服务器项目的脚本、配置、协议、执行记录、统计、图表和来源说明，保留原相对目录结构 |
| `research_notes/` | 本机可读实验记录、独立复算和探索性诊断；部分本机分析并不存在对应服务器副本 |
| `paper/Paper_lx_v9/` | 最新论文LaTeX工程、PDF、图表和论文证据索引 |
| `artifacts/` | 私有Release大文件的清单、校验信息与恢复工具；先读本目录README |

模型检查点、逐状态/轨迹数组和bootstrap等大型结果保存在同一私有仓库的Release中。恢复工具按清单放回仓库相对路径。以[artifacts说明](../artifacts/README.md)中的实际资产名称、命令及SHA256为准；仅克隆Git文本树不代表已取得全部大型结果。

本次不上传原始传感器文件、原始工单正文/附件、准备后的数据集、HTTP缓存、虚拟环境、包缓存或重复运输压缩包。对于模型/评价NPZ中混入的原始或准备后输入矩阵、`observed_x`及参考样本观测数组，**仅在独立上传副本中按字段审计排除这些观测值**；预测后验、候选分数、实际收益、模型参数、指标和bootstrap等结果保持原数组内容，不重新训练或计算。来源、标签、掩码及分析状态注释与观测值分开核查。字段审计清单记录原文件SHA256、保留/排除键及上传副本SHA256，原服务器与本机实验文件不改动。

因此，混合NPZ上传副本的文件SHA256可能与原冻结文件不同，这是有记录的字段范围变化，不是重新生成的实验结果。需要被排除输入数组的复核脚本应先重建观测输入或使用用户仍保留的完整本地原件。

## 2. 优先恢复和核查已有证据

1. 按`artifacts/README.md`恢复私有Release资产。恢复工具及清单会说明身份认证、下载位置和校验方式。
2. 对照上传清单SHA256检查实际取得的代码、配置、模型与结果。混合NPZ另查字段审计清单，对照原文件哈希与排除键；不要把审阅ZIP视为完整结果的替代品。
3. 从[实验索引](EXPERIMENT_INDEX.md)进入所需实验，先读取`README`、冻结协议、`completion`与独立核验记录。
4. 优先查看已保存的`metrics.csv`、`paired_comparisons.csv`、全精度JSON及图表数据，再追溯逐运行结果与bootstrap记录。
5. 如需重新汇总，复制脚本和输入到新的独立输出目录。部分校验或汇总脚本还依赖独立数据集或完整旧模型；应先检查脚本参数与输入清单，缺少输入时先完成下一节的数据恢复。

原清单中的绝对路径和历史文件哈希用于说明来源，不是当前机器的路径。将项目根对应到本机`server_project/`，同时保留实验之间的相对结构。部分脚本含Linux、服务器路径或“不得覆盖已完成结果”的保护检查；迁移时调整路径和运行环境，保持训练、评价与统计定义不变。

## 3. 数据来源及输入重建

### TEP

官方来源为DTU *Tennessee Eastman Reference Data* v1：<https://doi.org/10.11583/DTU.13385936.v1>。主要接入代码为：

- `server_project/scripts/tep_range_subset.py`：官方远端文件探查和范围读取。
- `server_project/scripts/tep_window_subset.py`：按冻结故障/Run清单抽取固定观察窗口。
- 各轮保存的来源清单、实际仿真seed、窗口核验和划分记录：确定真正使用了哪些运行，而不仅是请求过哪些Run编号。

原Mode1/100%任务使用IDV1—28、41个测量通道、`[30,35)`小时窗口的100个采样点，并以通道均值构成输入。初始Run1—60的来源划分为训练1157、开发278、测试245；随后Run61—80、81—100、101—120、121—140和141—160承担不同确认/比较角色。恢复时应核对原来源seed与划分，不重新随机划分后沿用旧论文的实验名称。

DGR-004准备与运行次序见 `server_project/experiments/direct_gain_stability_trajectory/docs/commands.sh`。其冻结模型还依赖EXP-012的训练监督和原诊断/参考拟合产物；恢复一个DGR目录不等于已恢复全部依赖。

COND-001使用Mode1/50%与Mode2/100%两个工况，完整接入规则见 `server_project/experiments/ccg_condition_confirmation/docs/PROTOCOL.md`，时间戳对齐及最终提取流程见`scripts/extract_aligned_windows.py`、`run_formal_aligned.sh`与相关provenance。保留元数据阶段的技术排除和选定后窗口排除，不替换被排除来源；不得用未对齐的旧提取版本覆盖最终输入。

恢复脚本可以重新访问官方源并重建实验窗口，但服务器可用性、源版本和库版本可能变化。须将下载/提取后的来源、形状和哈希与保存记录核对，才能继续评价。此仓库不承诺在缺少数据、原依赖环境的情况下直接实现逐字节全流程重跑。

### 液压系统

官方来源为UCI 447 *Condition monitoring of hydraulic systems*：<https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems>，DOI `10.24432/C5CW21`。保存的下载记录注明CC BY 4.0，并包含官方ZIP及各文件SHA256。

接入入口位于 `server_project/experiments/hydraulic_external_validation/`：

- `scripts/download_uci.py`：下载官方原始ZIP，保存取得时间、URL、许可及SHA256。
- `scripts/prepare_data.py`：原始循环审计与分组划分。
- `splits/cycle_manifest.csv`、`segment_manifest.csv`及相关配置：冻结记录、代理组和折分配。
- `provenance/download.json`、`data_audit.json`：原下载与数据核查证据。

最终四任务协议共2205循环，训练1360、开发422、测试423。分组依据是四部件设定保持不变的连续区段等可用代理信息，不是独立设备ID。14个物理通道为读取单位；CE、CP、SE为派生量，不作为额外物理读取通道。最终表示为每通道16个统计特征，依赖HYD-002的表示适配和HYD-003的条件诊断实现，不能只运行HYD-001最初四统计表示后当作最终论文输入。

依赖顺序为HYD-001数据接入/划分 → HYD-002训练内表示与后端适配 → HYD-003部分观测诊断与参考库 → HYD-004开发评价 → HYD-005最终测试。恢复已有冻结模型时无需重新做模型选择；若全流程重新训练，应使用新输出目录并报告新的运行结果。

### 受控SCM与历史工单

SCM的生成机制、种子、参数和观察窗口由 `server_project/scripts/scm_generate.py`、各轮协议和保存配置定义。新确认来源的生成命名空间/种子与训练来源不同；条件oracle仅用于机制评价。若独立模拟输入未随归档上传，应按原冻结配置重建，并核对生成参数与清单。

历史维修工单是用户提供资料，没有本仓库公开下载地址。工单正文、图片附件和完整清洗数据不上传；需要这些资料的早期数据核查脚本须指向用户自己保留的原件。当前SCM、TEP和液压主实验不要求把工单与传感器样本拼接。

## 4. 环境与执行顺序

原实验使用4090服务器，GPU训练和张量计算采用项目隔离环境，部分Gaussian/LDA、积分和统计计算在CPU执行。不同阶段使用不同Python/NumPy/SciPy环境，不能将一个最新环境配置当作全部历史实验的真实配置。以 `server_project/outputs/environment/`、每轮`environment.json`、依赖锁和执行记录为准；虚拟环境目录本身不上传。

新机器复现时：

1. 建立独立环境，按目标实验保存的Python、PyTorch/CUDA及数值库版本安装依赖；确认GPU实际计算可用。
2. 恢复目标实验及其依赖的模型、参考模型参数、配置和结果；参考观测库及其他需要观测值的步骤按上一节重建输入。
3. 阅读该实验原命令和`--root`、`--project-root`等参数，将路径映射到恢复后的项目。部分脚本以自身位置确定根目录，也需保持目录关系。
4. 在新的实验输出目录执行准备、训练（若该轮确实训练）、评分、统计、独立核验和绘图。冻结评价轮应复用规定模型，不能无记录地重新拟合。
5. 保存此次环境、命令、日志和哈希。新跑出的数值属于新运行；原结果继续只读保留。

查阅已有成果不需要新训练。尤其MECH-001和COND-001的原协议不训练诊断器或门控；DGR-004包含20次预设训练，而五个选定模型各自部署，不能在恢复时改成集成策略。

## 5. 第三方归属和论文编译

DIME适配保留官方来源、固定commit `06ba70f7bcd54dbd8ccd64bed398dfef90d09da5`、Apache-2.0许可证和改造说明。入口为 `server_project/experiments/direct_gain_regression_minimal/third_party/DIME/`、`docs/dime_source_audit.md`及同名本机研究记录。本项目对照名称为“固定诊断器的有符号直接收益回归（DIME-inspired）”，不等同原版DIME的完整复现。其他第三方代码/资料继续保留各自的许可及归属文件，本仓库归档不替代这些许可。

论文在 `paper/Paper_lx_v9/` 使用 `main.tex`、XeLaTeX和BibTeX编译，参考文献样式为`unsrtnat`。编译直接使用已保存的最终图表，不需要运行训练或数据下载。图表重新生成时须读取冻结统计，保留源数值和不确定性口径；详见论文目录的README与中文修改说明。
