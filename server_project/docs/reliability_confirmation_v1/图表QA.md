# 图表 QA 简记

检查日期：2026-11-18。对象为 `results/scm/` 中布局 v2 的 9 张 PNG，逐张视觉检查完成。结论：通过，可作为本轮实验记录与后续论文选图素材。

| 图种子 | selection | clean scatter | perturbed scatter |
|---|---|---|---|
| 2026111801 | 通过 | 通过 | 通过 |
| 2026111802 | 通过 | 通过，原左侧裁切已修复 | 通过 |
| 2026111803 | 通过 | 通过 | 通过 |

已确认标题、坐标名称、刻度、方法名称、说明文字和误差线均完整，无相互遮挡。原 `seed_2026111802_clean_gain_scatter.png` 左列两个纵轴标题的裁切已消除。selection 的 clean/perturbed 使用一致横轴范围；散点各方法使用一致范围及同一批 512 个候选，未隐藏极端点。收益与 regret 标明 nats，负收益率明确阈值为 −0.002 nats。PDF/SVG 矢量文件同时保留；本次逐图视觉检查对象为 PNG。

本轮仅修改绘图边距、布局冻结和导出留白。已独立核对两版 8 份科学表、JSON 与实验卡逐字节一致，并核对本文目录的 9 张 PNG 与服务器布局 v2 报告副本哈希一致。原报告和原始实验归档保留。

绘图脚本 SHA256：`f5424189b55e77b7b5cabe1da3e383ab0185c0b4cb2fc2441f3d1fa90f000179`。逐字节核验记录保存在完整快照的 `outputs/reliability_confirmation_v1/logs/scm_layout_v2_verification.json`。

实验卡的核心计数也已复核：CCG 相对后验分离度在 6/6 条件中 regret 更低且配对区间全部为正；相对 plug-in EIG 在 6/6 条件中点估计更好，其中 2 个区间完全为正。上下文与 OOF 的模块差异、kNN 的优势条件均按完整结果保留。六条件 CCG 的负收益率为零，但该事件在本实验中较少，不据此声称独有优势。

后续投稿排版可另补强方法 regret 的局部放大图，使接近零的差异更易阅读；当前保留完整范围的图无需因此修改。最终字号仍应按期刊成稿尺寸复查。

## TEP 与停止图

主任务另已逐张检查 `results/tep/` 下的 `confirmation_bac_budget.png`、`confirmation_nll_budget.png` 与 `confirmation_stopping_cost_performance.png`。三图均通过：图例、坐标与区间标注完整；停止图中的精确等成本对照和收益停止点相邻，符合原始数值，未通过坐标或取整夸大差别。对应 PDF 同时保留。
