# Paper_lx_v9：三组实验整合稿

论文题目：**Cross-Fitted Contextual Gain for Budgeted Fault Diagnosis**。

本版本以 `Paper_lx_v8` 为基础，整合已经完成的 DGR-004（稳定学习式基线与完整读取轨迹）、MECH-001（诊断模型匹配、参考支持与误差来源）和 COND-001（新工况冻结评价）。原六章结构、方法定义、原实验数值和全部原对照保留。本轮只进行论文整合、已有结果制表和矢量图排版，没有新训练、推理评价或重采样实验。

## 在 Overleaf 编译

将交付的 `Overleaf_Paper_lx_v9.zip` 上传为新项目，设置主文件为 `main.tex`，编译器为 **XeLaTeX**。参考文献使用 **BibTeX** 和 `unsrtnat`。全部被引用的章节、表格和图片均包含在工程中，无需连接实验服务器或重新生成图表。

本地已有完整 TeX 环境时，可在本目录运行：

```sh
latexmk -xelatex main.tex
```

本轮实际使用缓存资源下的 Tectonic（XeTeX/BibTeX）编译，并检查 PDF、引用与图表。构建产物、预览和缓存不属于 Overleaf 的编译依赖。

## 内容与证据

| 位置 | 内容 |
|---|---|
| `sections/abstract.tex`、`introduction.tex`、`conclusion.tex` | 按三组结果更新研究贡献、关键证据和结论 |
| `sections/experimental_setup.tex` | 稳定基线训练与模型选择、共享状态和轨迹指标、新工况与不确定性口径 |
| `sections/results.tex` | 第 5.2 节强化回归对照；第 5.3 节液压机制解释；第 5.8 节新工况评价；第 5.9 节综合讨论 |
| `sections/appendix_external_validation.tex` | 保留初始单模型回归实验及完整液压补充结果 |
| `sections/appendix_extended_validation.tex` | 附录 F–H：训练稳定性、机制和支持量分析、新工况详细结果 |
| `figure_data/new_experiments/` | 用于新增表格的冻结全精度结果与配置副本 |
| `notes/evidence_map.md` | 证据—主张—论文用途映射 |
| `figure_data/new_experiments/source_manifest.json` | 34 份冻结输入的原位置、工程内位置及 SHA256 |
| `notes/figure_import_manifest.json` | 矢量图来源与组合记录 |
| `figure_data/new_experiments/mech001/paper_figure_formatting/manifest.json` | 正文 Figures 7–8 的排版脚本、冻结输入和成图哈希；同目录保留绘图行与坐标范围 |
| `修改说明_三组实验整合.md` | 中文修改与核对说明 |

主结论区分三个终点：候选数值估计、共享状态下的候选选择、完整读取轨迹上的诊断表现。新 Run141–160 队列支持 CCG 相对稳定回归的候选 MSE 和所选实际收益改善；低预算 BAC-AUC 的区间仍跨零。液压机制分析明确标为探索性。新工况来自同一 TEP 模拟来源，分别报告幅值变化和生产模式变化；没有新增 CCG-G 外部实证。

## 维护脚本与原始产物

- `scripts/build_v9_evidence_tables.py`：读取工程内冻结结果，生成七张新增 LaTeX 表；不拟合模型或重新计算实验区间。
- `scripts/import_v9_figures.py`：导入冻结矢量图并组合稳定基线图；原始图位于研究记录目录。
- `scripts/format_v9_mechanism_figures.py`：从已打包的冻结 CSV 调整正文 Figures 7–8 的字号和面板布局；不计算新统计量或置信区间。若重新生成图片，应在导入脚本之后执行此脚本。原导入 PDF 与原绘图代码归档于 `source_figures/mechanism_original_imports/`。
- `scripts/check_and_render_v9.py`：核对 LaTeX 依赖、标签、引用和原稿文件哈希，并生成 PDF 预览；完整的原稿保护核查需要本地保留的 v8 目录。
- `scripts/package_v9.py`：打包完整编译源文件、最终图表和冻结证据，并核对归档文件哈希。

Overleaf 编译不需要运行上述任何 Python 脚本，包内已经包含最终矢量图。源码包仅包含这五个当前维护脚本；本机工作副本中继承的其他脚本属于早期图表生成记录，不随本次源码包交付。原始服务器实验与冻结输出保持在原有项目目录；本工程中的结果副本用于论文证据追溯，不替代完整的实验档案。本轮本地操作限于论文编译和基于服务器冻结值的图表排版，没有在本地开展新的数值实验。

`notes/v8_before.json` 记录了原稿 225 个文件的初始哈希；`notes/static_checks.json` 记录最近一次核对结果。最终交付的 PDF 和源码包以实际文件为准。
