# SCI 类别概率可靠性修正：EXP-009–011

完成日期：2026-11-18。研究主线仍为预算受限工业诊断中的高收益证据选择与有效停止。

本轮保留原诊断器和类内收益表，只修改证据选择时的类别概率权重。方法实现、六条件共享状态实验、第二批560条独立TEP运行、同成本停止比较均已完成。以类别NLL训练的门控提高了SCM类别分布质量，却没有提高TEP诊断表现，并使收益停止读满16通道。当前保留CCG v1为主方法，将本轮作为完整消融和机制分析。

建议先读 [实验结论与下一步](实验结论与下一步.md)，再查看 [方法设计](方法设计.md) 和 [运行前冻结协议](protocol_v2.md)。

| 编号 | 实验 | 完整结果 |
|---|---|---|
| EXP-009 | 固定H的类别权重对照，六个SCM条件 | [共享状态结果与误差分解](results/scm/report_zh.md) |
| EXP-010 | 新增Mode1 Run81–100，共560条运行，十方法比较 | [TEP指标、配对区间与曲线](results/tep/report_zh.md) |
| EXP-011 | 原阈值停止、固定预算及同平均成本比较 | [停止对照表](results/tep/stopping_comparison.csv) |
| 事后诊断 | 沿冻结gate轨迹，在相同状态下比较q与gate收益 | [停止机制诊断](results/stopping_diagnostics/report_zh.md) |

[执行与复现记录](执行与复现记录.md) 记录环境、验证、脚本与归档；[图表QA](图表QA.md) 记录图表检查；[文献核实](literature_verified.md) 说明与局部校准、输入依赖混合、决策校准和特征采集文献的关系。

`results/` 保存读者使用的表格、摘要和科学图。完整训练状态、逐运行轨迹、候选收益、bootstrap抽样、原始数据、源码与日志保存于本地 `outputs/sci_minimal/results/reliability_weight_v2_snapshot/`。对应主归档为同级 `reliability_weight_v2_bundle.zip`。

服务器结果目录：`/home/ubuntu/lx_project/industrial_fault_evidence/outputs/reliability_weight_v2/`。

服务器文档目录：`/home/ubuntu/lx_project/industrial_fault_evidence/docs/reliability_weight_v2/`。

本轮未根据新确认集调参，未替换前序冻结结果；后一版动作收益监督目前仅作为下一步研究设计。前序记录见 [EXP-005](../reliability_method_v1/README.md)、[EXP-006–008](../reliability_confirmation_v1/README.md)。
