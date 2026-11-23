# HYD-003 固定LDA部分观测与候选收益接口试运行

状态：已完成并通过独立核验。全部拟合、数值检查、策略试运行及记录生成均在4090服务器执行。本轮仅使用原训练来源；422条开发验证与423条最终测试未做数值读取或预测。HYD-001、HYD-002和Paper_lx_v5保持原状，DIME适配未启动。

## 本轮问题与实现

HYD-002支持分段特征R1与收缩LDA的全信息诊断能力。本轮将它接入有限物理通道读取，检验五种选证策略能否共享同一部分观测诊断器和合法候选定义。没有重新选择特征、模型超参数或数据划分。

固定使用14个物理通道，每通道16个统计量：整60秒均值/总体标准差/最小值/最大值，加六个10秒段的均值/总体标准差。读取一个通道同时揭示其16维，成本始终为1。完整模型为均匀先验的共享协方差Gaussian，其均值与协方差来自sklearn LDA(lsqr, shrinkage=auto)。当前后验取已读维度的边缘分布，候选收益取给定已读值的条件分布；不以均值填补未读值，不按掩码重新拟合分类器。

条件均值、Schur补协方差、折外参考与部署模型的关系，以及五种方法的具体适配已在运行前固定，详见[METHOD_ADAPTATION.md](METHOD_ADAPTATION.md)。CCG沿用h=0.5、κ=8，kNN沿用k=40。折外收益使用参考行对应排除模型的条件似然与统一的当前部署后验q。保存的实际候选收益为事后计算的真实类别log-score变化，不称为oracle regret。

## 数据与评价范围

原训练来源共有1360条循环、78个代理组，沿用原五个分组折。已准备四个全训练参考库和四个pilot参考库；pilot拟合与参考仅用fold1–4的1030条循环。每任务查询保持HYD-001原清单的24条fold0记录，查询循环与代理组均不进入pilot诊断器或参考库。

全部五策略运行0至14通道完整预算曲线。主指标是整数预算0、1、2、3、4上BAC的梯形积分除以4，再对四任务等权平均。该24条/任务平衡小试用于接口与流程核验，不代替422条开发验证，也不产生独立确认结论。没有依照pilot排名继续搜索参数。固定共享状态另含288个查询状态，用于统一后验、候选评分与实际收益的核验。

## 低预算BAC-AUC完整结果

下表均为上述训练来源pilot；数值为归一化BAC-AUC的百分数，不是仅预算4的BAC。

| 方法 | 冷却器 | 阀 | 泵 | 蓄能器 | 四任务等权均值 |
|---|---:|---:|---:|---:|---:|
| CCG | 90.625000% | 90.625000% | 85.937500% | 66.145833% | 83.333333% |
| Global OOF | 90.625000% | 90.625000% | 85.937500% | 61.979167% | 82.291667% |
| kNN empirical gain | 91.666667% | 90.625000% | 88.541667% | 57.812500% | 82.161458% |
| Plug-in EIG | 91.666667% | 90.625000% | 88.541667% | 67.187500% | 84.505208% |
| Posterior separation | 83.333333% | 88.541667% | 73.958333% | 48.437500% | 73.567708% |

同一小试中，CCG相对Global OOF的四任务平均差值为+1.041667个百分点。各任务与不同方法的差异完整保留；本轮不计算显著性区间，也不据此宣称外部数据上的稳定领先。具体预算BAC/NLL见`results/train_pilot_v1/budget_metrics.csv`。

## 全信息端点

| 任务 | 查询数 | 全14通道 BAC | 全14通道 NLL/nats |
|---|---:|---:|---:|
| 冷却器 | 24 | 100.000000% | -0 |
| 阀 | 24 | 100.000000% | -0 |
| 泵 | 24 | 100.000000% | 2.892411495e-10 |
| 蓄能器 | 24 | 95.833333% | 0.07814327558 |

五策略最终都读完相同14通道，因此每任务的最终后验必须一致。该端点既检查接口，也确认新后端复现HYD-002中同一fold0模型的全信息预测；不能把它解释为选证策略的相对优势。

## 数学与产物核验

- 核心检查342项通过，包括独立Gaussian边缘/条件密度、完整LDA预测一致性、条件链式更新、对角特例、折外模型拟合隔离、未读值与候选掩码，以及独立积分比较。
- pilot完整端点相对独立sklearn计算的最大log后验绝对差为8.8220986072e-11；四个全训练库对应核验的最大差为2.59205990005e-11。受核查的四个pilot完整模型及其折外模型均无需额外数值ridge。
- Plug-in EIG选择每类Q=8192。固定训练审计状态中，Q加倍与独立scramble的最大候选评分差为0.00262213065071 nats，小于预先固定0.01 nats。Q仅按积分精度确定，不按BAC选择。
- 全路径条件更新与直接重算后验的最大误差为1.09139364213e-11；累计实际收益的望远镜恒等式最大误差为2.44249065418e-15。共享状态完成120次方法级未读值不变性检查。
- 保存预测与元数据独立复核3559项通过；共享状态全部候选实际收益重算最大差为6.53699316899e-13。详见`results/pilot_verification.json`。
- 两轮原始实验共201个冻结文件哈希与大小保持一致（hydraulic_external_validation：124个、hydraulic_diagnostic_adaptation：77个）。准备和pilot运行前的代码哈希分别保存在`provenance/code_frozen_before_preparation.json`与`provenance/code_frozen_before_pilot.json`。

## 资源、耗时与后续边界

执行主机为`ubuntu`；Python可执行文件`/home/ubuntu/anaconda3/bin/python`；NumPy 2.3.5、SciPy 1.16.3、scikit-learn 1.7.2。现有4090可以计算；本轮小规模线性代数使用服务器CPU两线程，不改驱动或共享环境。

准备八个参数库耗时1.472340秒；核心数值检查3.857150秒；共享状态与20组任务×策略组合（共480条完整序贯路径）试运行50.887502秒；上述阶段合计56.216992秒。独立产物复核另耗时0.529530秒。逐任务/方法实际时间保存在`method_summary.json`。

依据本轮24条/任务路径时间及参考库1030→1360条的成本修正，422条开发验证完整五方法四任务预算曲线预估753.79秒（12.56分钟），423条测试预估755.58秒（12.59分钟）。它们是成本外推，不是已经运行；实际掩码多样性、缓存和后验会改变耗时。

本轮结果确认固定条件LDA后端和五种策略的计算接口可运行。后续开发比较归入独立HYD-004目录，沿用原422条开发验证与预先固定评价指标，一次性比较冻结策略；不把HYD-004数据读写或结论追记成本轮训练小试。本轮没有启动最终测试集评价。

## 复现命令

以下命令在服务器原实验根目录执行，均拒绝覆盖既有模型或结果。复现应在独立的新输出目录先复制脚本、协议及必要provenance，再将`--root`指向该目录；保持source/adaptation输入不变。原运行命令逐阶段保存在对应`started.json`或核查JSON中。

```bash
cd "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "/home/ubuntu/anaconda3/bin/python" -u -B scripts/run_train_pilot.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --adaptation-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation" --train-only --prepare-only
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "/home/ubuntu/anaconda3/bin/python" -u -B scripts/check_lda_core.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --diagnostic-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "/home/ubuntu/anaconda3/bin/python" -u -B scripts/run_train_pilot.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --adaptation-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation" --train-only
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "/home/ubuntu/anaconda3/bin/python" -u -B scripts/verify_pilot.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --adaptation-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation"
"/home/ubuntu/anaconda3/bin/python" -u -B scripts/build_record.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --adaptation-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation"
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
