# 类别权重可靠性修正 v2：定向原文核实

核实日期：2026-11-18。范围限定为五篇直接相关的原始论文：局部概率校准、面向决策的校准、输入依赖的预测混合，以及动态特征获取的实际收益估计。本文不覆盖已有 v1 文献记录，也不把尚未运行的 v2 写成实验结论。

## 本次设计的准确对象

令当前状态为 s=(S,x_S)，固定诊断器的后验为 q_s，固定的类内候选收益表为 μ̂_cj(s;q_s)。v2 只修改外层类别权重：

\[
\widehat G_j(s;r)=\sum_c r_c(s)\widehat\mu_{cj}(s;q_s),\qquad
r(s)=(1-\alpha(s))q_s+\alpha(s)p_{\mathrm{local}}(s).
\]

这里的混合仅给选择器提供辅助概率权重。用于读入新通道后的诊断更新、似然归一化、输出分类概率，以及 μ̂ 的计算，都继续使用原 q_s 与原诊断器。尤其不能把函数里所有 q 都替换成 r，否则同时改变了类内收益目标和诊断器，无法解释“只改外层类别权重”的消融。

**结论：概率混合、输入依赖混合、局部频率校准和决策导向校准均已有明确先例。** 本项目值得检验的是：固定诊断器和类内收益后，能否识别对候选动作有影响的类别权重误差，并在训练数据有限时稳定改善证据排序。简单凸组合本身不构成新颖性；五篇定向核查也不足以支撑“首次提出”的表述。

## W01：局部可靠性不能由总体校准替代

- **题名**：Local Calibration: Metrics and Recalibration
- **作者**：Rachel Luo, Aadyot Bhatnagar, Yu Bai, Shengjia Zhao, Huan Wang, Caiming Xiong, Silvio Savarese, Stefano Ermon, Edward Schmerling, Marco Pavone。
- **出处**：UAI 2022，PMLR 180，1286–1295。
- **来源**：[正式 proceedings](https://proceedings.mlr.press/v180/luo22a.html)；[原文 PDF](https://proceedings.mlr.press/v180/luo22a/luo22a.pdf)。核对正文 §3–4、LoRe 公式与 §5 的决策实验。
- **原文方法**：LCE 在预训练特征空间中用核距离与置信度分箱刻画局部误校准；LoRe 以邻域中的经验正确率重新估计预测置信度。核带宽连接更全局与更局部的估计。
- **能支撑什么**：仅看总体可靠性会遗漏局部差异；邻域大小对应可靠性估计的偏差与样本量权衡。
- **与本设计的区别**：该文主要校准预测类别的标量置信度。我们需要完整类别分布来汇总候选收益；标量置信度改善并不直接保证 28 类权重或动作排序改善。它也没有在动态已读子集上固定类内收益、只替换外层权重。

## W02：局部类别频率对齐已有直接多分类先例

- **题名**：Multiclass Local Calibration with the Jensen-Shannon Distance
- **作者**：Cesare Barbera, Lorenzo Perini, Giovanni De Toni, Andrea Passerini, Andrea Pugnana。
- **出处**：AISTATS 2026，PMLR 300，3538–3546。
- **来源**：[正式 proceedings](https://proceedings.mlr.press/v300/barbera26a.html)；[作者原文 v2](https://arxiv.org/html/2510.26566v2)；[版本记录](https://arxiv.org/abs/2510.26566)。正式年份以 proceedings 为准；v2 修订于 2026-04-21。核对 §4–7，尤其 Fig.1 与 §7 的 LoCal Nets 目标。
- **原文方法**：定义多分类局部校准，并以 Jensen–Shannon 距离使输出概率向核估计的局部类别频率对齐。LoCal Nets 同时学习特征表示和校准后的 logits；局部频率作为监督，而非直接充当最终核分类器。
- **能支撑什么**：不能把“借助局部类别支持修正概率”作为新点；完整类别向量与仅校准最高置信度是不同问题。
- **与本设计的区别**：我们不重塑特征、不改变输出诊断器；邻域只使用当前已经读到的通道，辅助权重只进入证据收益汇总。其局部校准一致性依赖核估计等条件，不能作为小样本、不断变化掩码下的自动保证。

## W03：最接近的目标定位是面向决策的校准

- **题名**：Calibrating Predictions to Decisions: A Novel Approach to Multi-Class Calibration
- **作者**：Shengjia Zhao, Michael P. Kim, Roshni Sahoo, Tengyu Ma, Stefano Ermon。Michael P. Kim 采用原文署名；proceedings 页面简写为 Michael Kim。
- **出处**：NeurIPS 2021，Advances in Neural Information Processing Systems 34。
- **来源**：[正式页面](https://proceedings.neurips.cc/paper/2021/hash/bbc92a647199b832ec90d7cf57074e9e-Abstract.html)；[原文 PDF](https://proceedings.neurips.cc/paper/2021/file/bbc92a647199b832ec90d7cf57074e9e-Paper.pdf)。核对 §2.3、Definition 2/4、§3.3、Algorithm 1 与 Theorem 2.2。
- **原文方法**：要求预测分布与真实结果对一类下游决策者给出一致的期望损失；动作数受限时，可比完整分布校准更易实现。其重校准通过发现并修正违反决策校准的分区完成。
- **能支撑什么**：权重修正应以候选决策及其损失为依据，不能仅以 ECE、TV 或概率 NLL 的改善代替采集有效性证据。
- **不能直接套用的保证**：原文决策规则通过预测概率依赖输入，§3 明确不覆盖直接依赖 X 的一般规则；近似保证也使用有界损失。我们的动作收益表依赖已读状态、固定 q 和候选通道，不能只因动作数为 41 就宣称满足该定理。本文提供目标定位，v2 的改进仍需共享状态 regret 与独立采集实验验证。

## W04：输入依赖的概率混合不是新方法

- **题名**：Bayesian Hierarchical Stacking: Some Models Are (Somewhere) Useful
- **作者**：Yuling Yao, Gregor Pirš, Aki Vehtari, Andrew Gelman。
- **出处**：Bayesian Analysis，2022，17(4)，1043–1071；DOI：10.1214/21-BA1287。
- **来源**：[正式出版页](https://projecteuclid.org/journals/bayesian-analysis/volume-17/issue-4/Bayesian-Hierarchical-Stacking-Some-Models-Are-Somewhere-Useful/10.1214/21-BA1287.full)；[作者机构保存的出版版 PDF](https://acris.aalto.fi/ws/portalfiles/portal/94628015/Bayesian_Hierarchical_Stacking.pdf)；[作者机构书目信息](https://research.aalto.fi/en/publications/bayesian-hierarchical-stacking-some-models-are-somewhere-useful/)。核对 §2、Eq.(6)–(7)、§2.3–2.4 与 §4。
- **原文方法**：通过留一法预测密度学习组合权重；权重可依输入改变，并通过层次建模进行部分池化，以表达不同模型在不同区域的预测优势。
- **能支撑什么**：用折外预测学习全局或状态依赖混合是已有思路；全局混合与输入依赖混合之间的比较是必要对照，不能仅比较原 q 与新门控。
- **与本设计的区别**：该文组合最终预测分布，以预测对数评分为主要目标。我们保持最终诊断器固定，把组合概率放到候选收益的外层积分。若 α(s) 只由类别标签 NLL 训练，它仍属于通用概率组合思想，不能描述成已经直接优化了采集 regret。

## W05：实际损失下降与模型误差的关系已有 AFA 分析

- **题名**：Estimating Conditional Mutual Information for Dynamic Feature Selection
- **作者**：Soham Gadgil, Ian Covert, Su-In Lee。
- **出处**：ICLR 2024。
- **来源**：[正式页面](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9682490bedc064aba8aac1ab3f703507-Abstract-Conference.html)；[原文 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf)。重新核对正文 §4、附录 B 的 Eq.(11)。此前 v1 记录亦收录此文。
- **原文方法**：DIME 用获取特征前后的预测损失差监督价值估计，并支持预算、成本与停止策略。附录分析非最优预测器时，预期损失下降与 CMI 之间包含采集前后 KL 误差差项。
- **能支撑什么**：固定近似诊断器的实际收益与名义信息量应当区分；监督实际损失变化、承认负收益或误差项都不是本项目首创。
- **与本设计的区别**：我们把修正范围缩到固定类内收益表的外层类别权重，以分离概率分配误差与类内收益误差。DIME 并未因此为我们的 r 或 α 提供现成最优性保证；也不能把一个两分布混合器称作 DIME 的完整复现。

## 对 v2 协议的直接建议

以下是本项目据文献与现有结果提出的设计建议，不是引用论文已经证明的结论。

### 1. 用动作收益差解释为什么 TV 改善未必带来更好排序

对两个候选 j、k，固定收益表下，外层权重误差导致的排序差为：

\[
\bigl[\widehat G_j(r)-\widehat G_k(r)\bigr]
-\bigl[\widehat G_j(\pi)-\widehat G_k(\pi)\bigr]
=(r-\pi)^\top(\widehat\mu_j-\widehat\mu_k),
\]

其中 π 是状态的真实条件类别分布，仅在已知 SCM 中可用作评估参照。候选收益差为各类别权重误差赋予不同重要性；TV 缩小并不保证这个内积或最终选择 regret 同步缩小。这是基本代数关系，不应包装成原创理论。

即使使用真实 π，类内收益表仍可能存在估计误差。完整误差可写为：

\[
\widehat G_j(r)-G_j^*
=(r-\pi)^\top\widehat\mu_j
+\pi^\top(\widehat\mu_j-\mu_j^*).
\]

因此，只改外层权重的实验能识别它的作用，但不预设能修复全部失效模式。SCM 的 oracle-π 外层替换应保留原 μ̂；若同时使用 oracle 类内收益，就换成了另一种对照。

### 2. 预先固定最小对照，不把门控与组件变化捆绑

| 对照 | 固定内容 | 主要回答的问题 |
|---|---|---|
| 原 q 外层权重 | 原诊断器、同一 μ̂、同一状态 | v1 的定位基线 |
| 纯邻域 p_local 权重 | 同上 | 是否直接替换已足够 |
| 训练折外数据拟合的常数 α | 同上 | 是否只是一般混合收益 |
| 状态依赖 α(s) | 同上 | 能否识别何时信任哪一分布 |
| 若加入温度等通用概率修正：只修改外层权重 | 同上 | 是否仅是通用后验校准的效果 |
| SCM 的真实 π 权重 | 原诊断器与原 μ̂ 不变 | 外层类别权重的可改善空间；仅作机制参照 |

若状态门控通过 NLL/Brier 等概率目标训练，应如实称为概率可靠性训练；另外评估真实条件收益与 regret，不能据训练目标直接声称决策校准。若加入动作收益监督，应把它与同容量的概率目标门控对照，检验决策相关训练是否带来增量。

### 3. 把折外与状态隔离写清楚

同一运行产生的所有状态必须同属一折。构造目标运行的折外 q、邻域类别支持和训练监督时，参考集合不能包含该运行或从其生成的其他状态；标准化也仅从对应训练折计算。测试时邻域只使用已读通道，不能由完整特征找邻居再隐藏数值。调参、门控拟合与最终确认集合继续分离。

### 4. 区分概率质量、选择质量和整条采集效果

共享状态先比较类分布误差与动作 regret；再在新确认运行上评价 BAC AUC0–8、固定预算 BAC/NLL 与同平均成本停止。概率指标更好、动作排序更好、采集路径更好是三个不同层次。保留 v1 中局部优于全局并不稳定、kNN 在部分受扰图更优的结果，不为新的混合假设重新解释旧数据为已经成功。

## 可用的论文定位

当前适合写成研究假设的是：**在冻结工业诊断器的顺序证据获取中，对候选动作敏感的类别概率误差会影响经验收益汇总；利用折外观测与局部支持，仅修正选择器的类别权重，有望在不改变诊断更新的条件下提高预算内证据质量。**

其中，“局部支持”“概率混合”“输入依赖权重”和“校准面向决策”都已有先例。能否形成方法贡献，要由具体修正规则、对常数混合/纯邻域/通用校准的增量，以及固定收益表的机制证据共同决定。本文没有声称已完成全面新颖性检索。
