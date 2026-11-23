# 可靠性修正证据选择：已核实文献与方法定位

核实日期：2026-11-18。用途：支持当前 SCI 的方法设计与后续写作。本文为定向原文核查，共 7 篇核心论文；不是完整综述，也不把尚未运行的新方法描述为实验结论。所有会议信息以正式 proceedings 为准，技术内容核对原文。

## 设计结论

值得推进的具体目标是：**在固定诊断器上，把“当前模型认为某通道有用”修正为“该通道在当前诊断状态下能够兑现多少预测收益”，并用相同收益尺度决定是否继续采集。**

现有文献已经覆盖动态选特征、损失下降监督、非均匀成本和收益阈值停止。我们的贡献应落在可靠性修正的具体估计方式，以及它在模型误设与少量训练记录下为何改善选择，而不是把这些已有部件重新命名为新方法。

特别相关的是 DIME：它不仅用损失下降监督价值网络，而且分析了非最优诊断器对估值的影响。因而后续论文需要正面比较“直接学习收益”和“利用可靠性结构修正收益”。交叉拟合本身是训练设计；方法贡献来自它支持的状态依赖修正及其证据。

## 核心文献

### L01：直接学习动态选择策略

- **题名**：Learning to Maximize Mutual Information for Dynamic Feature Selection
- **作者**：Ian Covert, Wei Qiu, Mingyu Lu, Nayoon Kim, Nathan White, Su-In Lee（采用论文 PDF 署名；proceedings 展示部分作者的扩展姓名）。
- **会议/年份**：ICML 2023，PMLR 202，6424–6447。
- **原始来源**：[正式页面](https://proceedings.mlr.press/v202/covert23a.html)、[原文 PDF](https://proceedings.mlr.press/v202/covert23a/covert23a.pdf)。
- **已核实方法**：用摊销优化学习顺序选择策略；在最优预测器条件下，把贪心 CMI 选择联系到一步后的预测损失最小化。训练只需已有完整特征和类别标签。
- **与本项目关系**：支持“直接针对诊断收益设计选择器”的路线。它证明状态依赖动态选择已有成熟基础；本项目可研究固定近似诊断器的收益兑现偏差，保持同一诊断器来隔离选择规则收益。

### L02：最接近的收益估计与停止方法

- **题名**：Estimating Conditional Mutual Information for Dynamic Feature Selection
- **作者**：Soham Gadgil, Ian Covert, Su-In Lee。
- **会议/年份**：ICLR 2024。
- **原始来源**：[正式页面](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9682490bedc064aba8aac1ab3f703507-Abstract-Conference.html)、[原文 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf)。
- **已核实方法**：DIME 以采集前后交叉熵差监督价值网络，联合训练可处理任意已观测子集的预测器；使用单位成本收益排序和停止阈值。技术定位见正文第 4 节、附录 B、算法 1–2。
- **关键核实**：附录 B，Eq. (11)，明确给出实际预期损失下降等于 CMI 加采集前预测 KL 误差、减采集后预期 KL 误差。因此这个分解不是我们的首创。
- **与本项目关系**：必须保留“同一收益监督、不加可靠性结构”的直接收益基线。我们的目标是有限数据、固定诊断器下可检验的可靠性校正，不能仅把价值网络换名字。

### L03：显式建模条件依赖的生成式采集

- **题名**：Active Feature Acquisition with Generative Surrogate Models
- **作者**：Yang Li, Junier Oliva。
- **会议/年份**：ICML 2021，PMLR 139，6450–6459。
- **原始来源**：[正式页面](https://proceedings.mlr.press/v139/li21p.html)、[原文 PDF](https://proceedings.mlr.press/v139/li21p/li21p.pdf)。
- **已核实方法**：GSMRL 将条件分布作为采集 MDP 的状态转移模型；生成式代理提供信息增益中间奖励，以及当前预测、未观测特征不确定性等辅助信息。它显式考虑已知特征与候选特征的条件依赖。
- **与本项目关系**：支持增加条件冗余基线，并说明简单相关性去冗余与条件收益有区别。本项目先以 41 通道小样本构造轻量修正，不需要首先训练完整生成式模型和强化学习策略。

### L04：CMI 与最可能类别识别的差异

- **题名**：Stochastic Encodings for Active Feature Acquisition
- **作者**：Alexander Luke Ian Norcliffe, Changhee Lee, Fergus Imrie, Mihaela van der Schaar, Pietro Liò。
- **会议/年份**：ICML 2025，PMLR 267，46784–46814。
- **原始来源**：[正式页面](https://proceedings.mlr.press/v267/norcliffe25a.html)、[作者原文 HTML](https://arxiv.org/html/2508.01957v1)。
- **已核实方法**：SEFA 用随机潜变量编码、监督预测与信息瓶颈正则；在潜空间中按类别后验加权的梯度重要性评估候选通道。原文第 4 节区分贪心采集局限，以及降低 Shannon 熵与识别最可能类别的目标差异。
- **与本项目关系**：NLL 改善与 BAC 改善需要分别报告；不能假设一种收益同时最优。它也是后续强学习基线候选。当前小规模验证可先保持原诊断器，避免同时改变表示和选择器。

### L05：鲁棒信息增益已存在

- **题名**：Robust Expected Information Gain for Optimal Bayesian Experimental Design Using Ambiguity Sets
- **作者**：Jinwoo Go, Tobin Isaac。
- **会议/年份**：UAI 2022，PMLR 180，728–737。
- **原始来源**：[正式页面](https://proceedings.mlr.press/v180/go22a.html)、[原文 PDF](https://proceedings.mlr.press/v180/go22a/go22a.pdf)。
- **已核实方法**：REIG 在先验附近的 KL ambiguity set 内，对 EIG 的仿射松弛取最坏情形；采样实现对应 log-sum-exp 稳定化。该文固定似然，主要处理先验扰动与估计波动。
- **与本项目关系**：为“最大名义收益不等于可靠收益”提供先例。我们的工业诊断重点包括似然/条件独立近似造成的误设；不能直接把任意均值减方差规则称为 REIG，也不能仅以风险惩罚形式主张原创。

### L06：把不确定性投影到最终预测

- **题名**：Prediction-Oriented Bayesian Active Learning
- **作者**：Freddie Bickford Smith, Andreas Kirsch, Sebastian Farquhar, Yarin Gal, Adam Foster, Tom Rainforth。
- **会议/年份**：AISTATS 2023，PMLR 206，7331–7348。
- **原始来源**：[正式页面](https://proceedings.mlr.press/v206/bickfordsmith23a.html)、[原文 PDF](https://proceedings.mlr.press/v206/bickfordsmith23a/bickfordsmith23a.pdf)。
- **已核实方法**：EPIG 以对目标输入预测的信息增益替代仅关于模型参数的信息增益，借助目标输入分布衡量被查询样本的预测相关性。
- **与本项目关系**：它属于训练期标签获取，不是测试期通道获取。可借鉴其目标对齐思想：可靠性应度量候选通道对故障类别区分与预测变化的影响，不应直接使用未经尺度处理的原始信号均值方差。

### L07：模型误设下的信息收益修正

- **题名**：Representative, Informative, and De-Amplifying: Requirements for Robust Bayesian Active Learning under Model Misspecification
- **作者**：Roubing Tang, Sabina J. Sloman, Samuel Kaski。
- **会议/年份**：AISTATS 2026，PMLR 300，3016–3024。
- **原始来源**：[正式页面](https://proceedings.mlr.press/v300/tang26d.html)、[作者 camera-ready v3](https://arxiv.org/html/2506.07805v3)、[版本说明](https://arxiv.org/abs/2506.07805)。
- **已核实方法**：分析模型误设下训练采集的泛化误差；R-IDeA 同时考虑信息性、代表性和误差去放大，并以代理模型构建去放大权重。正式页面与作者 camera-ready 的题名、作者、会议一致。
- **与本项目关系**：说明“更多名义信息可能放大近似误差”是有理论基础的问题。本项目针对单个待诊断实例的逐通道获取；以真实观察的损失收益和状态依赖可靠性控制采集，与该文训练期实验设计不同。

## 建议转化为可检验的方法贡献

下述为本项目设计建议，不是上述论文的实验结论。

1. **以固定诊断器的可兑现收益为目标。** 对训练运行做分组交叉拟合：用其它折拟合诊断器，给留出运行构造状态 s=(S,x_S)，取得候选通道 j 后计算 Δℓ=ℓ(q_s,y)−ℓ(q_{s+j},y)。以此建立预测收益标签，允许真实负收益，不把全部标签截为非负。
2. **修正与状态和候选决策相关的误差。** 输入至少包含当前后验/熵、预算位置、候选名义分离度或信息增益、通道可靠性、与当前候选故障对相关的可靠性、候选与已采集证据的依赖摘要。若使用模型集合，优先采用故障对分离或更新后的类别概率分歧，而非信号量纲上的均值方差。
3. **让校正可解释且能在小数据中学习。** 可先使用正则化的低维残差回归，将名义收益映射到真实收益；与直接收益回归、仅通道固定校正、无状态交互、无条件冗余逐项对照。若名义分数是后验加权均值分离而非 CMI，先学习统一收益尺度，不能直接把该分数称为 nats。
4. **用同一收益尺度支持停止。** 候选收益估值除以通道成本排序，超过验证阶段冻结阈值时采集。若另加不确定性下调项，应区分预测噪声与估计不确定性，并把“均值收益”与“均值减不确定性”单独比较，避免重演固定惩罚无改善的问题。

适合论文的贡献表述是：提出一种面向近似工业诊断器的状态依赖收益校正方法，以交叉拟合得到的真实损失改变量连接名义通道价值、模型可靠性和采集停止；通过受控误设实验说明其作用机制，并在公开 TEP 上评估有限预算的诊断效果。最终是否保留可靠性、冗余、停止三部分，应由各自消融结果决定，而不是提前全部绑定为贡献。

## 最小的文献对应实验

| 实验对照 | 直接回答的问题 | 对应文献 |
|---|---|---|
| 原后验选择 vs 同分数固定排序 | 状态适配本身有多少收益 | L01 |
| 直接预测 Δloss vs 带可靠性修正的 Δloss | 是否超出一般的价值学习 | L02 |
| 固定通道校正 vs 状态依赖校正 | 改善来自识别坏通道，还是依赖当前故障分布 | L02、L06 |
| 无冗余项 vs 条件依赖修正 | 是否减少重复采集 | L03 |
| BAC 与 NLL 同时报送 | 诊断类别与概率质量是否一致改善 | L04 |
| 名义收益 vs 风险修正收益 | 下调不可靠通道是否真的改善，而非仅改变排序 | L05、L07 |
| 固定预算 vs 收益停止，比较相同平均成本 | 停止是否减少低效累积 | L02 |

最优先的外部方法比较是 DIME，其次 SEFA；其余论文主要支撑机制分析和问题定位。当前版本若只实现同监督简化基线，应明确记为 DIME-inspired，而不是正式 DIME 复现。

## 检索记录与范围

检索主题包括 active feature acquisition、model misspecification、conditional mutual information、realized loss reduction、prediction-oriented disagreement、robust expected information gain、conditional redundancy。通过 PMLR、ICLR proceedings、作者 arXiv 原文核实；没有以二手博客或检索摘要作为算法细节的唯一来源。本记录保留直接原文链接和关键章节，不据此次有限检索宣称某一方法“首次”。
