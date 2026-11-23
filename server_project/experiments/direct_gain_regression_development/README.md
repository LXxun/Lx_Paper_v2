# DGR-002：完整直接收益回归训练与278个开发运行评价

本轮已在4090服务器完成1157个原训练运行的全量收益网络训练，以及原278个开发运行的三方法共享状态比较。结果支持：**在这套固定配置及开发队列上，CCG的候选估计误差低于直接收益回归，所选候选的实际收益也更高。** 原训练数据、诊断器、参考库、DGR-001和Paper_lx_v5保持原状，没有开展参数搜索或新确认队列评价。

## 方法与固定协议

直接回归基线名称为 **Frozen-diagnoser signed gain regression (DIME-inspired)**。它参考官方DIME表格网络的128/128隐藏层、ReLU、dropout0.3，输入41个已读值、41维掩码和28类后验，输出41个有符号候选收益。诊断器和参考库冻结；使用原EXP-012折外Delta、候选掩码和training_weight，固定s2=0.4013049101207052。与原版联合训练DIME的差异见 `docs/dime_source_audit.md`。

训练包括全部8099状态，不丢弃高误差状态或t=16。Adam lr0.001、batch128、weight_decay0、seed2026111906。预先固定最多200轮，训练目标相对改善阈值1e-5、耐心20轮；最低精确训练误差检查点与耐心计数分别维护。开发集不用于早停、检查点选择或本轮调参。

比较方法为直接回归、CCG(h=0.5, κ=8)和Global OOF。三者共享诊断器、观测掩码、后验、合法候选及离线实际收益。主范围为t<16（0/1/2/4/8/12），278×6=1668状态；t=16的278状态单列，完整估值汇总共1946状态。

主要终点在运行前固定为 **直接回归减CCG的t<16候选MSE差值**。每状态对合法候选取均值，随后预算、类内运行等权，28类等权。使用2000次按类别分层、源运行聚类的配对百分位bootstrap，seed2026111907；所有方法与预算共享重采样。相对MSE差值以对应基线MSE为分母。辅助和分层结果为探索性分析，未进行多重比较校正。

## 训练与评价边界核查

1157个训练来源与278个开发来源的运行ID、随机种子交集均为空。原始278个100×41窗口、均值、划分和保存数组逐项一致。全训练诊断器、5个外折模型、10个双折排除模型的参数与相应训练来源样本矩吻合；参考库不含开发运行。该核查没有重新拟合或替换模型。

掩码沿用旧冻结文件及其运行顺序，SHA256为 `0acb68eef5c7da9f23f9f7553773281b30887414d6e11961e4d9b0a5ffd9e5da`，并用原种子2026111817独立重建一致。当前服务器核心代码与EXP-012冻结版本一致；本轮明确导入冻结版本。314个边界输入记录了核查前后哈希。

278个开发运行过去参与过超参数开发，因此本轮是**探索性开发留出**。训练状态使用原折外诊断模型，开发状态使用全训练诊断器；数值输入统一为冻结全训练尺度。该模型角色差异已明确保留，没有把旧states随机拆分成新留出。

## 完整训练结果

运行到预设200轮上限，共12800次更新；最低训练目标在第197轮，随后锁定检查点。全预算训练MSE由0.4028625291降到0.2622522250，下降34.9028%。最终第200轮为0.2631521117。终止原因为达到轮数上限，未触发20轮耐心阈值。

| 同一训练队列，t<16 | 候选MSE/nats² | 所选候选实际收益/nats |
|---|---:|---:|
| 直接收益回归 | 0.2961428327 | 0.4667090454 |
| CCG | 0.3735793670 | 0.3648811298 |

这张表反映训练拟合，不与下表跨队列计算配对提升。

## 主表：278个开发运行，t<16

| 方法 | 候选MSE/nats² ↓ | 候选RMSE/nats ↓ | 所选候选实际收益/nats ↑ |
|---|---:|---:|---:|
| 直接收益回归 | 0.4062094806 | 0.6373456523 | 0.2738759844 |
| CCG | 0.3882910333 | 0.6231300292 | 0.3085713990 |
| Global OOF | 0.3886499522 | 0.6234179594 | 0.3143592334 |

| 配对比较 | 指标 | 差值 | 配对95%区间 | 属性 |
|---|---|---:|---|---|
| 直接回归 − CCG | 候选MSE | +0.0179184472 | [+0.0108848439, +0.0253147828] | 预设主要 |
| 直接回归 − Global OOF | 候选MSE | +0.0175595284 | [+0.0105304822, +0.0251066363] | 辅助 |
| 直接回归 − CCG | 所选实际收益 | −0.0346954146 | [−0.0591328091, −0.0100195733] | 辅助 |
| 直接回归 − Global OOF | 所选实际收益 | −0.0404832490 | [−0.0659557832, −0.0153120102] | 辅助 |
| CCG − Global OOF | 候选MSE | −0.0003589188 | [−0.0008137204, +0.0000284860] | 辅助 |
| CCG − Global OOF | 所选实际收益 | −0.0057878344 | [−0.0175031722, +0.0058551498] | 辅助 |

以CCG为分母，直接回归MSE高4.6147%，配对95%区间[2.7812%, 6.7195%]；以Global OOF为分母，高4.5181%，区间[2.6474%, 6.6370%]。这两种百分比的分母不能互换。

直接回归在训练队列中的拟合优势没有延续到开发留出；CCG与Global OOF都在估值和所选候选收益上优于本配置的直接回归。CCG与Global OOF之间的两项区间均包含零，本轮不提供CCG全面优于Global OOF的证据。结果针对当前固定诊断器适配，不是对原版联合训练DIME的直接复现比较。

## 分预算与置信度解释

下表保持“直接回归减CCG”的符号。各层均是同一开发队列内的配对比较。

| t | MSE差值/nats² | 配对95%区间 | 实际收益差值/nats |
|---:|---:|---|---:|
| 0 | −0.000313821 | [−0.000558746, −0.000068217] | 0.000000000 |
| 1 | +0.057497941 | [+0.031072571, +0.086343798] | −0.075801981 |
| 2 | +0.038795024 | [+0.011943239, +0.074916108] | −0.032333082 |
| 4 | +0.008238233 | [+0.003338910, +0.013418473] | −0.032051334 |
| 8 | +0.003075965 | [+0.000371272, +0.006204481] | −0.028021981 |
| 12 | +0.000217341 | [−0.003548383, +0.003838849] | −0.039964111 |

候选估值差异主要出现在t=1、2；t=0直接回归有很小的MSE改善，所选收益相同。t=12估值差异尚未确认。单预算实际收益区间除t=0的恒等零外均跨零，不能把总体收益差异改写成每个预算都已确认的优势；全部区间保存在 `evaluation/paired_comparisons.csv`。

低置信度max(q)<0.5层含1358状态、278运行、28类，直接回归相对CCG的MSE差值+0.017927474，[+0.010201130,+0.026620267]。高置信度max(q)≥0.95层含231状态、83运行、10类，对应差值+0.003148639，[+0.001358591,+0.005413883]。高置信度层的CCG MSE本身很小（0.000421756），故应优先报告绝对误差，避免仅用巨大相对百分比描述。各层采用原状态权重条件化，未另行平衡层内类别。

训练与开发表现差异与模型泛化不足相符，但本轮没有分离有限样本拟合、折外至部署状态差异以及网络优化等原因。保持全部样本、固定网络和预设训练上限，没有看到结果后继续训练或调参。

## t=16与全预算结果

| 范围 | 方法 | 候选MSE/nats² | 所选候选实际收益/nats |
|---|---|---:|---:|
| t=16，278状态 | 直接收益回归 | 0.3518135544 | 0.1615836400 |
| 同上 | CCG | 0.3490783552 | 0.1483593048 |
| 同上 | Global OOF | 0.3493648173 | 0.1498113940 |
| 全预算，1946状态 | 直接收益回归 | 0.3984386340 | 0.2578342209 |
| 同上 | CCG | 0.3826892222 | 0.2856839569 |
| 同上 | Global OOF | 0.3830377900 | 0.2908523992 |

t=16的读取动作将超出原16次上限，因此只作为估值诊断。此层直接回归相对CCG的实际收益差为+0.013224335，区间[−0.073000118,+0.096971264]；正点估计没有确认收益改善，且不替代t<16主要结论。

## 可用于论文的结论与英文记录

可以写入：在冻结诊断器、参考数据、候选标签和观测状态的开发比较中，CCG优于固定的参数化直接收益回归基线；估值与所选实际收益提供一致方向的证据。该结果补充了“收益估计方式”的对照，不能单独归因于上下文、交叉拟合或ESS其中一个模块；也不能扩展为新确认队列或完整自适应轨迹上的BAC结论。

> On the 278-run exploratory TEP development cohort, CCG achieved a candidate MSE of 0.38829, compared with 0.40621 for a frozen-diagnoser signed gain regressor inspired by DIME. Over the admissible decision states (t < 16), the regressor-minus-CCG difference was 0.01792 nats² (paired 95% CI: 0.01088–0.02531), while the difference in selected realized gain was −0.03470 nats (95% CI: −0.05913 to −0.01002). These shared-state results favor CCG over the specified direct-regression adaptation; the corresponding CCG–Global OOF intervals included zero. All models and masks were frozen before evaluation, and the development cohort was kept distinct from independent confirmation results.

## 资源、耗时与核验

训练与评价：RTX4090、cuda:0、PyTorch2.10.0+cu128、NumPy2.3.5、CPU两线程、单进程显存上限30%。绘图使用同服务器base Python和Matplotlib，没有修改共享环境或驱动。

边界核查0.335秒；纯训练15.554秒，训练程序内部总耗时16.841秒；开发评分、统计及输出共2.204秒；独立核验1.114秒。不包含SSH传输、解释器启动和人工代码审查。训练峰值已分配显存86060032字节，评价405106688字节。

训练51项检查、评价18项检查通过；独立核验1169项、819个统计值以及全部2000次配对抽样通过，最大复算残差9.094947017729282e-13。核验包括全部开发后验/Delta闭式复算、候选选择与MSE、检查点恢复、主要及分层区间、早停规则和时间顺序。DGR-001全部48个文件及文件集合保持不变。Paper_lx_v5的126个文件按本机哈希保护。

## 目录与复现

服务器根目录：`/home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_development`。
本机归档：`research_notes/direct_gain_regression_development`；本机没有运行数值实验。

```bash
cd /home/ubuntu/lx_project/industrial_fault_evidence
.venv_torch/bin/python -u -B experiments/direct_gain_regression_development/scripts/audit_boundary.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_development --project-root /home/ubuntu/lx_project/industrial_fault_evidence
.venv_torch/bin/python -u -B experiments/direct_gain_regression_development/scripts/train_full.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_development --project-root /home/ubuntu/lx_project/industrial_fault_evidence
.venv_torch/bin/python -u -B experiments/direct_gain_regression_development/scripts/evaluate_development.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_development --project-root /home/ubuntu/lx_project/industrial_fault_evidence
.venv_torch/bin/python -u -B experiments/direct_gain_regression_development/scripts/verify_development.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_development --project-root /home/ubuntu/lx_project/industrial_fault_evidence
/home/ubuntu/anaconda3/bin/python -u -B experiments/direct_gain_regression_development/scripts/build_figures_v2.py --root /home/ubuntu/lx_project/industrial_fault_evidence/experiments/direct_gain_regression_development
```

脚本拒绝覆盖已完成产物。再次复现时需复制代码、配置、固定输入和必要来源记录到新的独立目录，并调整`--root`；保留本轮记录。

- `configs/full_development_plan.json`、`docs/protocol_frozen_before_run.md`：预先固定方案。
- `audit/boundary.json`、`audit/source_id_mapping.json`：训练/开发依赖与来源。
- `training/fit_lock.json`、`training/checkpoints/`、`training/training_curve.json`：冻结模型、检查点和训练记录。
- `evaluation/metrics.csv`、`evaluation/paired_comparisons.csv`：完整主表、分层与配对统计。
- `evaluation/shared_states_and_predictions.npz`、`bootstrap_indices.npz`、`bootstrap_metric_draws.npz`：原始预测和重采样。
- `provenance/independent_verification.json`：独立复算记录。
- `figures_v2/`：经视觉检查的三组PDF/SVG矢量图与PNG预览，所有图例在上方；图注、数据和绘图来源单独保存。

本轮完成后停止扩展，等待下一轮具体任务。

绘图v1保留于figures/；视觉检查发现配对差图中的方向说明与误差条重叠，v2将说明移至子图标题下方，数值与区间不变。
