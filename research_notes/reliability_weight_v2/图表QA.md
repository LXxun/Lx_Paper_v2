# EXP-009–011 图表检查

日期：2026-11-18。全部五张科学图使用Matplotlib生成，PNG作视觉检查，PDF保留用于论文排版；SCM另有SVG。未改动原实验数组。

| 图 | 核验内容 | 结果 |
|---|---|---|
| `scm_weight_accuracy_and_regret` | 六条件、TV与regret分面、权重图例、坐标与标题 | 通过，无裁切遮挡 |
| `scm_gate_vs_q_paired_regret` | 六条件标签、完整CI端点、零线及q−gate方向 | 通过，正值表示gate改善 |
| `confirmation_v2_bac_budget` | 预算、BAC百分比、五条主要对照曲线的图例与标题 | 通过 |
| `confirmation_v2_nll_budget` | 预算、NLL单位、五条主要对照曲线的图例与标题 | 通过 |
| `confirmation_v2_stopping_cost` | q固定预算线、两停止点、gate固定16退化关系 | 通过，标明点估计 |

SCM与TEP图分别由独立审阅任务检查，主任务另检查停止成本图。TEP预算图显示五条主要对照曲线，十方法的全部指标保存在完整表格中。停止图不将相同的gate固定16和exact-cost混合重复画成多个独立结果；配对区间在表格中报告。

两份手写方法/结论文档经独立核查；结论中两张数据表共66个显示数值、G11–G14差值与CI、新增运行及来源计数均与正式JSON/CSV一致。图表与报告未因结果方向作选择性删改。
