# CCG / CCG-G 近邻文献独立核查

核查日期：2026-11-18。范围限于本轮指定的 Introduction、Related Work、references.bib，以及 `Paper_lx_v3/notes/independent_citation_review_v3.md` 和 `literature_source_ledger.md`。本次重新读取三项原始研究；其余 13 条既有引用未重检、未改写。未修改正文或参考文献，未开展实验。以下为机制归属核查，不构成全领域首创性证明或本项目数值复核。

## 已有工作覆盖什么

| 记录 | 本次直接核实的原文位置与机制 | 对贡献表述的约束 |
|---|---|---|
| `covert2023dynamic` | 出版全文 §4.1–4.2、Eq. (4)–(5)、Theorem 1：从 one-step conditional expected prediction loss 推导 greedy CMI，并以 amortized optimization 学习直接选择策略；理论结论依赖规定的预测器与全局最优条件。 | “根据当前观测估计条件价值”“用预测损失选择下一特征”不是本文独有思想。 |
| `gadgil2024dime` | 出版全文 §4.1、Eq. (2)–(4)：价值网络回归实际增量损失下降；§4.3：预算、置信度和价值阈值停止；Appendix B、Eq. (10)–(11)：非最优预测器使期望损失下降偏离 CMI，偏差为 KL 误差之差。 | 收益监督、预测器误差影响收益解释、价值停止均已有直接先例，不能包装为 CCG-G 首创。 |
| `valancius2024aco` | 官方出版记录核实题名、作者、ICML 2024、PMLR 235:48957–48975；作者预印本 §3.2–3.3、Eq. (3)、(5)：条件期望损失加获取成本，邻居距离只使用已观测坐标，并搜索额外特征子集。 | observed-space neighborhood 和 conditional utility 已被覆盖；单步邻域控制不能等同完整 ACO/AACO 非贪心算法。 |

上述三项归属分别由 [Covert 出版全文](https://proceedings.mlr.press/v202/covert23a/covert23a.pdf)、[DIME 出版全文](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf)、[ACO 作者预印本](https://arxiv.org/pdf/2302.13960) 支持。

## 可保留的具体定位及证据边界

当前 Introduction / Related Work 已明确承认上述先例，总体归属准确。可将 CCG 定位为面向固定诊断更新的一个具体、可拆分估计结构：交叉拟合参考反馈、类条件情境权重、支持度收缩，然后进行类别聚合；将 CCG-G 定位为保持同一诊断更新和类条件收益表、只训练外层类别混合的受限扩展。这个结构使监督目标和状态依赖性的既有消融有明确解释对象，但各组件及其组合是否构成足够强的新颖性，不能只凭三篇文献检索判定。

“冻结预测器”只能描述本研究的实验和设计约束，不能暗示先前方法原则上无法使用预训练/固定预测器。相似地，分类校准与获取决策不同，属于贡献动机而非首次发现。

未做对照的缺口必须留在正文：现有记录没有完整 DIME 网络或 ACO 非贪心搜索的直接比较；既有 one-step kNN 控制只检验邻域估计这一局部思想。因此结果只支持对已实现控制及所报告预算/机制的比较，不能推出相对 DIME、ACO 的全面或跨预算优势。此处“不做新实验”的处理应是收窄主张和明确限制，而不是将相关工作措辞当作补充证据。既有数值、置信区间和预算效应由主任务的实验记录核对负责。

## 原始 URL 与访问说明

- Covert 元数据：[PMLR 官方页面](https://proceedings.mlr.press/v202/covert23a.html)；[出版 PDF](https://proceedings.mlr.press/v202/covert23a/covert23a.pdf)。
- DIME 元数据：[ICLR 官方页面](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9682490bedc064aba8aac1ab3f703507-Abstract-Conference.html)；[出版 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf)。
- ACO 元数据：[PMLR 官方页面](https://proceedings.mlr.press/v235/valancius24a.html)；[官方链接的出版 PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/valancius24a/valancius24a.pdf)；[作者预印本](https://arxiv.org/pdf/2302.13960)。本次官方 PDF 链接因 `application/octet-stream` 无法由网页工具解析，备用 PMLR PDF 路径亦不可访问；机制证据实际读取的是 arXiv v1，公式位置仅指该作者版本，不能谎称本次完整读取出版 PDF。出版元数据依官方页面。

两段可用于正文的英文定位见同目录 `suggested_positioning.tex`。两段为替换/整合用文本，不要求新增章节。
