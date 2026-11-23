# EXP-014 停止规则：核验原始文献

核验日期：2026-11-18。仅记录与本次停止实验直接相关的原始来源，不将简单阈值、混合或回归本身称为原创。本文件不代替冻结实验协议。

## 1. DIME：收益监督与预算停止的直接近邻

Soham Gadgil, Ian Covert, Su-In Lee. **Estimating Conditional Mutual Information for Dynamic Feature Selection.** ICLR 2024.

[正式论文页面](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9682490bedc064aba8aac1ab3f703507-Abstract-Conference.html)；[正式全文](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf)。

原文 §4.3 及附录算法 1–2 包含固定预算、置信度约束和惩罚式停止。价值网络使用读取前后交叉熵改善的平方误差监督；按估计收益/成本选择特征，在最大比值低于 λ 时停止。附录 C 将估计输出限制在零与当前预测熵之间，并说明贪心停止不保证全局最优。

**可支持：** 应评价预测收益的决策用途；原始收益阈值、置信度停止和成本权衡属于必要对照。**区别：** 本研究冻结诊断器与证据路径，校正所选动作在当前状态下的实际对数评分收益，诊断器可能失配，收益可能为负。不能将条件互信息的非负性或熵上界直接当作该收益的理论保证；不能将正阈值、收益/成本比或熵截断称为新贡献。

## 2. ACO/AACO：非贪心继续获取与条件邻域

Michael Valancius, Maxwell Lennon, Junier Oliva. **Acquisition Conditioned Oracle for Nongreedy Active Feature Acquisition.** ICML 2024, PMLR 235:48957–48975.

[正式论文页面](https://proceedings.mlr.press/v235/valancius24a.html)；[正式全文链接](https://raw.githubusercontent.com/mlresearch/v235/main/assets/valancius24a/valancius24a.pdf)；[作者预印本全文](https://arxiv.org/pdf/2302.13960)。

正式题录由 PMLR 核实；具体目标与邻域构造在可访问的作者预印本 v1（2023-02-27）§3.2–3.3 核实：在当前已观测特征条件下，比较额外特征子集带来的预期损失与成本，最优额外集合为空时停止；AACO 用已观测坐标的近邻近似条件期望，空观测状态使用训练总体。

**可支持：** 多步继续收益可能不同于下一步收益；邻域估计只能依赖已经读取的信息。**区别：** 本次沿固定证据排序研究停止，未实现非贪心子集搜索。已有单步 `knn_empirical_gain` 只是 AACO-inspired 对照，不能称为完整复现。立即收益校准不能据此声称解决全局最优停止。

## 3. CwCF：显式获取成本与终止动作

Jaromír Janisch, Tomáš Pevný, Viliam Lisý. **Classification with Costly Features Using Deep Reinforcement Learning.** AAAI 2019, 33(01):3959–3966.

[正式论文页面](https://ojs.aaai.org/index.php/AAAI/article/view/4287)；[DOI](https://doi.org/10.1609/aaai.v33i01.33013959)；[正式全文](https://cdn.aaai.org/ojs/4287/4287-13-7341-1-10-20190706.pdf)。

该方法将分类建模为可获取特征或直接分类终止的 MDP。每次获取付出加权特征成本；终止的分类结果决定错误损失，使用深度 Q 学习求策略。

**可支持：** 将成本和预测误差联合评价，以及把停止视为决策动作，均是成熟问题设置。**区别：** 本次冻结分类器和两条证据路径，以 NLL/BAC 与平均读取数检验停止校正；没有重新训练 RL 分类策略。简单成本惩罚本身不是本工作的贡献。

## 4. Decision calibration：校准应面向下游动作

Shengjia Zhao, Michael P. Kim, Roshni Sahoo, Tengyu Ma, Stefano Ermon. **Calibrating Predictions to Decisions: A Novel Approach to Multi-Class Calibration.** NeurIPS 2021.

[正式论文页面](https://proceedings.neurips.cc/paper/2021/hash/bbc92a647199b832ec90d7cf57074e9e-Abstract.html)；[正式全文](https://proceedings.neurips.cc/paper/2021/file/bbc92a647199b832ec90d7cf57074e9e-Paper.pdf)。

论文研究概率重校准对下游决策损失的保证，针对受限动作空间的决策者；其损失定义为标签与动作的函数，理论结果含有界损失等假设。

**可支持：** 类别概率校准与动作效用校准应分开评价，仅改善概率 NLL 不足以说明获取或停止决策更好。**区别：** 当前状态相关的实际增益、未界定的高斯对数损失与该文假设不同；对 winner residual 做 ridge 回归是经验动作收益校准，不能直接借用该文的正式保证。

## 对 EXP-014 的直接约束

- 主问题是：在冻结诊断器与证据排序后，用开发集的所选下一步实际收益校正停止分数，能否在独立运行、相同平均读取成本下改善 NLL，并保持 BAC。
- 真正需要验证的是状态依赖校正的增量价值。原始收益阈值、置信度阈值、仅分数的仿射校正、固定预算和开发集 NLL 下凸包都应保留；不能只与未经预算校准的零阈值比较。
- 部署策略使用开发数据锁定的阈值及混合概率；评估集仅按成本匹配的插值另标为成本核算。混合的是逐运行损失/正确概率，不能混合预测分布后重新算 NLL。
- 所有同一运行的状态必须处于同一交叉验证折。所选动作的实际增益由预先固定路径给出，不能以实际增益最大的未读特征替代 winner 标签。
- 独立确认只能支持所考察成本区间与噪声条件下的经验结论；不是全局最优停止定理。
