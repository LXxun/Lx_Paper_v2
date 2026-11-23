# HYD-005 冻结液压最终测试比较

本轮完成原423条最终测试循环、63个冻结代理组、四任务×五策略×0至14通道的统一评价，并保留全部逐条预测、动作、候选评分和配对重采样。复用HYD-003训练拟合模型与参考库、HYD-004冻结方法与评价协议，本轮新增训练次数为0。此前422条开发验证结果独立保留，Paper_lx_v5及已有实验产物保持不变，DIME未启动。

## 主要结论

最终测试队列在预设主要终点支持CCG高于Global OOF：差值+0.7276个百分点，95%区间[+0.0359, +1.4230]。

四任务平均低预算BAC-AUC点估计最高的方法为Plug-in EIG（84.3685%）；这一描述不替代预设CCG与Global OOF的主要检验。所有比较完整报告，没有按照本次测试表现重新选模型、改参数或删去不利任务。

## 固定协议与公平比较

输入为原训练来源确定的R1：14个物理通道，每通道16个统计量。一个通道的全部统计量整组读取，仅计一次成本。四个诊断任务分别为冷却器、阀、泵和蓄能器；各方法共享同一423条记录及冻结分组划分、同一训练标准化器、同一收缩LDA诊断器和合法候选集合。诊断参数及折外参考模型仅由原1360条训练循环拟合，开发与测试数据均不进入拟合或参考库。

部分观测后验取同一完整Gaussian的已读边缘分布，候选似然使用给定已读值的条件Gaussian。CCG带宽0.5、ESS收缩κ=8、kNN的k=40均沿用原值；后验分离使用条件类均值。Plug-in EIG固定每类Q=8192，沿用HYD-004在训练状态完成的精度检查，未按测试表现选择。方法细节沿用`/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation/METHOD_ADAPTATION.md`。

主要终点为整数预算0至4上的BAC梯形面积除以4，再对四任务等权平均；主要对照为CCG减Global OOF。其他方法差值、任务差值、预算4端点和NLL为次要探索性结果。主要终点只评估实际可决策的14通道任务预算范围，不照搬TEP的16次上限。

## 主表：低预算BAC-AUC

| 方法 | 冷却器 | 阀 | 泵 | 蓄能器 | 四任务等权均值 |
|---|---:|---:|---:|---:|---:|
| CCG | 87.2100% | 90.4636% | 89.2018% | 49.3527% | 79.0570% |
| Global OOF | 87.5218% | 90.4636% | 89.2621% | 46.0703% | 78.3295% |
| kNN empirical gain | 91.6667% | 90.4930% | 89.6596% | 59.5212% | 82.8351% |
| Plug-in EIG | 91.6667% | 90.5663% | 90.0979% | 65.1432% | 84.3685% |
| Posterior separation | 91.6100% | 83.4878% | 90.1539% | 49.7916% | 78.7608% |

百分数对应归一化面积，而非预算4单点BAC；精确未舍入数值保存在`report_tables/primary_metrics.csv`和原始summary中。

## CCG相对四个基线的配对差值

| 比较（CCG减基线） | 终点属性 | 差值/百分点 | 配对95%区间/百分点 |
|---|---|---:|---:|
| Global OOF | 预设主要 | +0.7276 | [+0.0359, +1.4230] |
| kNN empirical gain | 探索性次要 | -3.7781 | [-5.7910, -1.7036] |
| Plug-in EIG | 探索性次要 | -5.3115 | [-7.5097, -3.0572] |
| Posterior separation | 探索性次要 | +0.2962 | [-1.1778, +1.9427] |

使用2000次配对代理组百分位bootstrap；所有任务和方法共用抽样，seed=2026111904。若任一任务缺少类别则重抽，本次重抽4次。区间反映固定已拟合模型及本测试组样本的不确定性，不包含重新拟合模型的不确定性；次要探索性比较未作多重比较校正。

## 开发与最终测试结果分别报告

| 方法 | 开发集422条：四任务平均 | 最终测试423条：四任务平均 |
|---|---:|---:|
| CCG | 81.0134% | 79.0570% |
| Global OOF | 80.2791% | 78.3295% |
| kNN empirical gain | 83.3622% | 82.8351% |
| Plug-in EIG | 85.1538% | 84.3685% |
| Posterior separation | 80.4990% | 78.7608% |

两列均为四任务等权低预算BAC-AUC，但对应不同记录与代理组，仅作并排描述，不计算跨队列配对提升。开发队列内部CCG减Global OOF为+0.7343个百分点，95%区间[+0.2450, +1.2925]；最终测试队列内部相应差值为+0.7276个百分点，95%区间[+0.0359, +1.4230]。两队列没有合并、重新选参或按测试表现调整主要对照。各任务精确并排值见`report_tables/development_and_final_test.csv`。

## 预算4端点

每格依次为BAC与NLL（nats）；BAC越高越好，NLL越低越好。该单点不替代低预算积分的主要终点。

| 方法 | 冷却器 BAC / NLL | 阀 BAC / NLL | 泵 BAC / NLL | 蓄能器 BAC / NLL | 四任务均值 BAC / NLL |
|---|---:|---:|---:|---:|---:|
| CCG | 99.77% / 0.02007 | 99.88% / 0.10327 | 97.71% / 0.10774 | 59.98% / 1.2076 | 89.34% / 0.35968 |
| Global OOF | 100.00% / 5.7123e-06 | 99.88% / 0.11396 | 98.19% / 0.096386 | 51.13% / 1.3487 | 87.30% / 0.38975 |
| kNN empirical gain | 100.00% / 3.5876e-06 | 99.88% / 0.020838 | 98.93% / 0.082317 | 72.66% / 0.75466 | 92.87% / 0.21445 |
| Plug-in EIG | 100.00% / 4.3299e-12 | 100.00% / 5.2323e-08 | 98.93% / 0.2672 | 81.64% / 0.56758 | 95.14% / 0.20869 |
| Posterior separation | 100.00% / 1.1568e-11 | 95.16% / 0.26661 | 98.93% / 0.11052 | 66.96% / 0.87435 | 90.26% / 0.31287 |

## 全14通道共同端点

| 任务 | 全14通道 BAC | 全14通道 NLL/nats |
|---|---:|---:|
| 冷却器 | 100.0000% | -0 |
| 阀 | 100.0000% | 8.2917664e-07 |
| 泵 | 99.6337% | 0.09014613 |
| 蓄能器 | 89.8282% | 0.34212683 |

所有策略最终读完相同14个物理通道，后验端点经核查一致。上述结果衡量完整信息下的诊断后端，不是某一种读取策略的额外优势。完整预算曲线见`results/final_test_v1/budget_metrics.csv`。

## 证据核验与解释范围

测试特征从官方原始文件中仅解析冻结测试行，原四统计与旧处理结果对齐；每条原记录只形成一个样本，分段不产生跨集合窗口。训练来源与测试循环/代理组交集均为零，开发与测试来源亦保持分离，保存的四个全训练库及折外模型保持不变。候选评分阶段只接收已读值、掩码、当前后验与训练参考数据，真实类别只用于事后评价。

独立产物核查状态为PASS，共7048项；详见`results/final_test_verification.json`。沿用HYD-004的完整训练库预检165项通过，积分精度最大核查差值为0.00267927162475 nats；本轮未改变积分设置。源文件保护计数按核验报告原样记录为：`{"hydraulic_external_validation": 124, "hydraulic_diagnostic_adaptation": 77, "hydraulic_partial_observation": 70, "hydraulic_development_validation": 89}`。

本轮是固定流程在外部数据的最终留出测试。数据来自单一液压试验台，63个组是连续四部件设定不变的区段代理，而非63台独立设备；因此区间不应解释为跨设备确认。该测试用于检验冻结流程在此前未评价的循环上的表现；不同任务/基线条件下的正负结果都保留，不将总体点估计或单个任务推断扩展为全面领先。

## 资源与实际耗时

全部运算在4090服务器`ubuntu`的`/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_final_test`内执行，当前线性代数使用CPU两线程，无新增训练、无驱动或共享环境改动。NumPy 2.3.5、SciPy 1.16.3；Python可执行文件`/home/ubuntu/anaconda3/bin/python`。

测试特征准备1.165秒，20组策略路径及2000次配对重采样共661.073秒（11.02分钟），其中bootstrap 0.225秒。独立产物核验耗时1.102秒。HYD-004完整训练库预检及积分精度检查曾耗时3.472秒，为复用记录，不计入本轮耗时。逐任务/方法耗时和动作保存于`rollout_*.json`与`rollout_*.npz`。

## 可用于论文的图与表

提供三个7英寸宽矢量PDF及300dpi PNG预览：四任务BAC预算曲线、四任务NLL预算曲线、CCG相对Global OOF的低预算面积配对差值。图例统一置于曲线上方；五方法使用相同线宽、不同颜色/线型/标记。BAC轴完整0–100%，低预算0–4浅色标出；NLL轴采用linthresh=0.1的symlog并在坐标与图注中明示。没有修改数值、截断大误差或隐藏负差值。

英文独立图注见`figures/captions_en.md`；设计与程序排版核查见`figure_design.md`和`figures/plots_manifest.json`。矢量图适合论文排版，PNG用于审阅。所有图均由现有结果生成，未修改Paper_lx_v5。

## 复现命令与文件索引

以下为原服务器命令；所有脚本拒绝覆盖结果，复现须使用独立新输出目录并复制冻结协议/代码与必要provenance，源模型路径保持不变。不能在当前目录反复执行并覆盖本次一次性最终测试评价。

```bash
cd "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_final_test"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "/home/ubuntu/anaconda3/bin/python" -u -B scripts/prepare_test_features.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_final_test" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --adaptation-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation" --backend-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --development-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_development_validation"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "/home/ubuntu/anaconda3/bin/python" -u -B scripts/run_final_test.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_final_test" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --adaptation-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation" --backend-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --development-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_development_validation" --final-test
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "/home/ubuntu/anaconda3/bin/python" -u -B scripts/verify_final_test.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_final_test" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --adaptation-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation" --backend-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --development-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_development_validation"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "/home/ubuntu/anaconda3/bin/python" -u -B scripts/build_record_and_figures.py --root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_final_test" --source-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_external_validation" --adaptation-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_diagnostic_adaptation" --backend-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_partial_observation" --development-root "/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_development_validation"
```

- 冻结配置：`configs/protocol.json`。
- 完整结果：`results/final_test_v1/summary.json`、`budget_metrics.csv`、`rollout_*.npz`。
- 配对区间与全部抽样：`results/final_test_v1/paired_bootstrap.json`、`bootstrap_draws_and_statistics.npz`。
- 独立核验：`results/final_test_verification.json`；复用训练库预检：`/home/ubuntu/lx_project/industrial_fault_evidence/experiments/hydraulic_development_validation/results/full_bank_precision.json`。
- 精确主表、配对差值与端点表：`report_tables/*.csv`。
- 矢量图与预览：`figures/*.pdf`、`figures/*.png`。

本轮完成后停止在最终测试结果反馈，不自动扩展方法、调整参数或修改论文。
