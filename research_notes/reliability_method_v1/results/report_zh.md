# 可靠性修正实验记录

生成时间：2026-11-18T06:35:43.557434Z。实验产物：`/home/ubuntu/lx_project/industrial_fault_evidence/outputs/reliability_v1`。

## 实验与锁定配置

在原 TEP 划分上运行：训练 1157、验证 278、测试 245。固定全训练集高斯诊断器；选择器最多自适应获取 16 个通道，41 通道结果通过按升序补齐剩余通道计算。
CCG 带宽 h=0.5，收缩参数 κ=8；kNN 对照 k=40。二者分别根据验证集 BAC AUC0–8 最大、NLL@8 最小、最后参数较大优先的规则选择。全部验证候选保留在 comparison.csv 和原始 validation_candidates.json。
kNN 为 AACO-inspired 的一步经验收益对照，使用全训练高斯、按已观察标准化特征找邻居、邻居均匀加权；不是正式 AACO 复现。

Plug-in EIG 使用每类 Q=128 的确定性分位积分；预定数值审计通过状态为 true。

## 主要测试结果

CCG 的 normalized BAC AUC0–8 为 **35.305%**，BAC@4 为 **40.145%**，BAC@8 为 **45.069%**，NLL@8 为 **1.714145**。
相对原后验选择，AUC 差为 +2.982 个百分点，BAC@8 差为 +4.466 个百分点，NLL@8 差为 -0.100528（NLL 越小越好）。

AUC 高于：Posterior separation、Plug-in EIG、OOF global、Fixed separation、Posterior Fisher、OOF fixed；低于：kNN empirical gain、In-sample contextual；相同：无。

| 方法 | AUC0–8 (%) | BAC@4 (%) | BAC@8 (%) | BAC@16 (%) | NLL@8 | NLL@16 |
|---|---:|---:|---:|---:|---:|---:|
| CCG | 35.305 | 40.145 | 45.069 | 47.440 | 1.714145 | 1.797251 |
| Posterior separation | 32.323 | 38.238 | 40.604 | 42.931 | 1.814673 | 2.015812 |
| Plug-in EIG | 34.017 | 39.980 | 41.611 | 42.134 | 1.846227 | 2.035262 |
| kNN empirical gain | 36.045 | 42.262 | 43.706 | 43.982 | 1.718982 | 1.894678 |
| OOF global | 35.292 | 40.605 | 44.325 | 45.258 | 1.762294 | 1.817800 |
| Fixed separation | 22.837 | 24.073 | 29.391 | 31.779 | 2.384316 | 2.536084 |
| Posterior Fisher | 30.637 | 35.685 | 40.247 | 41.414 | 1.896306 | 2.074577 |
| OOF fixed | 26.123 | 28.002 | 31.603 | 34.863 | 2.160322 | 2.253682 |
| In-sample contextual | 35.501 | 41.365 | 43.088 | 43.696 | 1.733957 | 1.916725 |

AUC 是预算 0、1、2、4、8 的 BAC 梯形积分除以 8；百分数表述仅做显示换算。所有方法的 41 通道终点一致性已由运行程序核验。

![BAC curves](bac_budget_curves.png)

![NLL curves](nll_budget_curves.png)

![All-method AUC](all_methods_auc.png)

## 配对运行重采样

测试集内按故障类固定样本数、有放回重采样 2000 次；下表为 CCG 减对照，AUC 为百分点，NLL 为 nats。区间条件于已冻结的训练、验证划分与模型。

| 对照 | ΔAUC | 95% 区间 | ΔNLL@8 | 95% 区间 |
|---|---:|---|---:|---|
| Posterior separation | +2.982 | [+0.634, +5.344] | -0.100528 | [-0.224517, +0.015119] |
| Plug-in EIG | +1.288 | [-0.529, +3.134] | -0.132082 | [-0.255462, -0.020337] |
| OOF global | +0.013 | [-0.680, +0.686] | -0.048149 | [-0.116251, -0.003790] |
| kNN empirical gain | -0.740 | [-3.319, +1.852] | -0.004837 | [-0.079306, +0.083702] |

## 机制对照与动作收益

| CCG 对照 | 该对照改变的部分 | ΔAUC (百分点) | ΔBAC@8 (百分点) | ΔNLL@8 |
|---|---|---:|---:|---:|
| OOF global | 取消局部已观察上下文加权 | +0.013 | +0.744 | -0.048149 |
| In-sample contextual | 交叉拟合参考改为训练内参考 | -0.196 | +1.981 | -0.019812 |
| OOF fixed | 同时固定后验与参考权重，合并状态适配差异 | +9.182 | +13.467 | -0.446177 |
| kNN empirical gain | 改为全类近邻、训练内参考、均匀邻居权重 | -0.740 | +1.363 | -0.004837 |

action_gain_analysis.csv 保存每种方法、每个采集步骤的预测分数均值、实际 log-score 收益、负收益比例，以及 nats 评分的 Pearson 相关。它们来自各策略自身所选轨迹；不是同状态下的动作配对比较，相关性也不等于估值校准。

| 方法 | 平均实际单步收益 (nats) | 负收益动作比例 (%) |
|---|---:|---:|
| CCG | 0.095935 | 21.709 |
| Posterior separation | 0.082275 | 26.786 |
| Plug-in EIG | 0.081059 | 26.735 |
| kNN empirical gain | 0.089845 | 26.199 |
| OOF global | 0.094650 | 22.679 |
| Fixed separation | 0.049758 | 33.827 |
| Posterior Fisher | 0.078602 | 26.173 |
| OOF fixed | 0.067408 | 27.857 |
| In-sample contextual | 0.088467 | 24.439 |

## 预定停止探针

规则：已采集至少 1 个通道后，首次最大预计收益不大于 0 时停止，否则至 16 通道。使用已经产生的 CCG 轨迹，没有改变主实验。
平均采集 13.016，中位数 12.000，P10/P90 为 10.000/16.000；BAC=47.242%，NLL=1.763752。与固定 16 通道相比，平均少读 2.984 个通道，BAC 差为 -0.198 个百分点。

## 运行与来源

选择锁 SHA256：`b7f5f9b405f2dc5088742d23f23e932c20106cd551c2bbb00dcd22483178eca3`。原后验基线复现通过：True。源文件哈希与锁内哈希核验通过：True。

- validation：11.558 秒；设备 cuda:0；PyTorch 分配峰值 409.75 MiB。逐方法耗时见 summary.json。
- test：6.798 秒；设备 cuda:0；PyTorch 分配峰值 400.00 MiB。逐方法耗时见 summary.json。

原始路径：

- `/home/ubuntu/lx_project/industrial_fault_evidence/outputs/reliability_v1/validation/`：全部 h/k 候选和验证结果。
- `/home/ubuntu/lx_project/industrial_fault_evidence/outputs/reliability_v1/test/`：锁定设置的 9 方法轨迹、指标、bootstrap、停止探针。
- `/home/ubuntu/lx_project/industrial_fault_evidence/outputs/reliability_v1/selection_lock_before_test.json`：选参和来源锁。
- 本报告的 source_manifest.json：原始产物的逐文件大小和 SHA256；summary.json：完整机器可读结果；comparison.csv：所有验证候选及测试结果。

本记录保留所有预定方法的正负结果。关于论文方法应保留哪些模块、如何解释收益变化，由后续研究分析结合这些对照决定。
