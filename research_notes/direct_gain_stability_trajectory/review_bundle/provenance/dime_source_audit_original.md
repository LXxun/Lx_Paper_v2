# DIME 原论文与官方实现核查

核查日期：2026-11-19。用途：为固定诊断器的有符号候选收益回归提供来源与适配说明。本文件只核查公开资料；没有在本机执行第三方代码，也没有修改既有论文或实验。

## 来源与版本

- 原论文：Soham Gadgil, Ian Covert, Su-In Lee. *Estimating Conditional Mutual Information for Dynamic Feature Selection*. ICLR 2024。[官方论文主页](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9682490bedc064aba8aac1ab3f703507-Abstract-Conference.html)，[官方完整 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf)。
- 官方仓库：[suinleelab/DIME](https://github.com/suinleelab/DIME)，论文正文第 6 页脚注直接给出该仓库。
- 核查固定版本：[06ba70f7bcd54dbd8ccd64bed398dfef90d09da5](https://github.com/suinleelab/DIME/commit/06ba70f7bcd54dbd8ccd64bed398dfef90d09da5)，提交说明为 Add LICENSE，提交历史列日期 2025-05-15。版本标识已通过 GitHub 提交页核实，不声称它与论文投稿时完全相同。
- 许可证：[Apache-2.0](https://raw.githubusercontent.com/suinleelab/DIME/06ba70f7bcd54dbd8ccd64bed398dfef90d09da5/LICENSE)。归档官方源文件时同时保留许可证和归属，改造代码明确标记修改。

## 四项关键适配

建议本项目使用名称 **Frozen-diagnoser signed gain regression (DIME-inspired)**，中文为“固定诊断器的有符号直接收益回归”。这是针对当前共享诊断器协议的适配，不作为原版 DIME 的完整复现。

| 项目 | 原论文 / 官方实现 | 本轮适配及目的 |
|---|---|---|
| 诊断器是否更新 | 论文 §4.1 式 (2)–(3)、附录 C 联合优化预测器与价值网络；官方核心类的 Adam 包含全部参数，预测器 CE 和价值 MSE 均反传 | 冻结现有诊断器、折外模型与参考库，仅训练收益网络；将对照集中在收益估计方式 |
| 收益目标 | 回归读取动作前后 CE 下降；核心代码对该差值停止梯度，每个轨迹步骤监督实际选中的动作 | 复用 EXP-012 已保存的折外收益标签、原样本权重与合法候选掩码，监督所有合法候选的加权 MSE；标签为固定诊断器的有符号 log-score 改善，不额外声称等于真实 CMI |
| 输出约束 | 附录 C 讨论 unconstrained / softplus / sigmoid × posterior entropy；官方类支持 none / positive / bounded，默认 bounded；ROSMAP 脚本明确选 positive | 输出层使用线性实数输出，允许负收益；合法候选筛选独立于输出符号，不引入原版的非负 CMI 停止策略 |
| 状态采样 | 预测器先用随机特征子集预训练；联合训练从空掩码开始，当前价值策略加 ε 探索生成序列 | 使用已冻结 EXP-012 状态和掩码，不随当前收益网络在线生成训练轨迹；本轮仅训练来源的小子集试运行，完整开发评价另行执行 |

论文 §4.1 的 CMI 解释依赖理想预测器条件，附录 B 式 (11) 单独分析预测器不准确时的差值。固定诊断器适配直接预测现有模型可实现的 log-score 改善，目标含义据此命名。[论文 §4.1、附录 B/C](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf)

## 可直接采用的表格网络配置

官方 ROSMAP 脚本的价值网络是两个 128 维隐藏层，每层 Linear → ReLU → Dropout(0.3)，最后 Linear 输出组数；输入为已掩码数值与组掩码拼接。DataLoader batch size=128，shuffle=True；联合训练学习率 1e-3、最小学习率 1e-6、最多 250 epochs。ROSMAP 配置指定 ε=0.05、衰减 0.2、10 次探索衰减阶段、scheduler patience=5，采用验证平均分类损失保存模型。它还单独预训练预测器，最多 200 epochs。[官方 ROSMAP 固定版本训练脚本](https://raw.githubusercontent.com/suinleelab/DIME/06ba70f7bcd54dbd8ccd64bed398dfef90d09da5/experiments/ROSMAP_dementia/greedy_cmi_estimation_pl.py)

本轮可沿用两层 128 / ReLU / dropout 0.3 / Adam lr=1e-3 / batch=128 的基本配置。输入增加冻结诊断后验 q，因此输入维数是“已观测数值维数 + 掩码维数 + 类别数”。不复用联合训练、ε 调度或验证集分类损失早停；这些在本项目冻结方案中另行明确。固定短小试的 epoch 数属于流程检查配置，不能写成原论文默认值。

## 精确代码位置

以下位置均相对于官方仓库：

| 文件与定位 | 需要核查的语义 | 状态 |
|---|---|---|
| `dime/cmi_estimator.py`，`training_step`；`configure_optimizers` | 空掩码开始；候选价值输出；ε 动作；`delta = loss_without_next_feature - loss_with_next_feature.detach()`；动作 MSE；联合优化 | 已读取固定 commit 源文件 |
| `dime/cmi_estimator.py`，`cmi_scaling` 分支 | bounded = sigmoid × entropy；positive = softplus；none = 原值 | 已读取固定 commit 源文件 |
| `dime/cmi_estimator.py`，`validation_step` / `predict_step` | 验证/推理显式排除已读候选；predict 额外要求最大预测 CMI 非负 | 已读取固定 commit 源文件 |
| `experiments/ROSMAP_dementia/greedy_cmi_estimation_pl.py`，架构与 `CMIEstimator` 构造 | 两层 128、dropout 0.3、lr=1e-3、batch=128、`cmi_scaling='positive'` | 已从官方固定 commit 直链下载并全文读取；设置与先前 main 网页一致，哈希见下 |
| `dime/utils.py`，`MaskLayer` / `MaskLayerGrouped` | 未读值置零，拼接掩码；组内特征共享一次读取 | 已读取 main 网页；服务器应归档固定 commit 文件 |
| `dime/masking_pretrainer.py`，`training_step` | 预测器随机掩码预训练 | 已读取固定 commit 源文件 |

固定版本核心文件：[cmi_estimator.py](https://raw.githubusercontent.com/suinleelab/DIME/06ba70f7bcd54dbd8ccd64bed398dfef90d09da5/dime/cmi_estimator.py)，[masking_pretrainer.py](https://raw.githubusercontent.com/suinleelab/DIME/06ba70f7bcd54dbd8ccd64bed398dfef90d09da5/dime/masking_pretrainer.py)。掩码实现：[utils.py](https://raw.githubusercontent.com/suinleelab/DIME/06ba70f7bcd54dbd8ccd64bed398dfef90d09da5/dime/utils.py)。

官方代码细节与论文伪代码需区分：论文 Algorithm 1 从未读候选选取；此固定版本 `training_step` 没有像 `validation_step` 一样显式减去已读掩码，随机分支从全部索引抽取，因而可重复选取。这里记录实现事实，不据此推断原论文结果有误；本适配严格使用现有合法候选掩码，不复制这一行为。[官方核心实现](https://raw.githubusercontent.com/suinleelab/DIME/06ba70f7bcd54dbd8ccd64bed398dfef90d09da5/dime/cmi_estimator.py)

## 服务器归档建议与核查边界

在本轮独立目录 `third_party/DIME/` 保存以下只读来源文件即可，无需安装或执行第三方工程：`README.md`、`LICENSE`、`dime/cmi_estimator.py`、`dime/masking_pretrainer.py`、`dime/utils.py`、`experiments/ROSMAP_dementia/greedy_cmi_estimation_pl.py`。下载 URL 统一使用上述完整 commit SHA，并记录 URL、SHA-256、字节数与取得时间。官方 PDF 可单独保存于 `references/`。

本审计已确认原论文、仓库、固定 commit、核心优化机制和表格网络设置。服务器文件的实际字节哈希，以及 EXP-012 标签与当前程序的数值一致性，应由本轮来源归档和运行检查结果报告；此文档不提前声称检查已通过。

### 固定版本补充下载核实

服务器已取得 README 与三个核心 Python 文件。因服务器下载 LICENSE 和 ROSMAP 脚本连接超时，本机于本轮使用 `curl.exe -L --fail --connect-timeout 10 --max-time 30` 从上述官方固定 commit 直链下载这两个文件。只下载和阅读，没有执行第三方代码或本机数值实验；文件用于同步回服务器归档。

| 本轮目录下相对路径 | 字节数 | SHA-256 |
|---|---:|---|
| `third_party/DIME/LICENSE` | 11357 | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| `third_party/DIME/experiments/ROSMAP_dementia/greedy_cmi_estimation_pl.py` | 6865 | `72c6272c3f99b700e13da1e2ea7ac333ad15be26c4325b74b16b8f107b72857f` |

已阅读下载后的 ROSMAP 文件，确认网络、优化、输出约束配置与上文记录一致。同步后的服务器哈希由总归档记录复核。
