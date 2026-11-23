# EXP-012 实验记录

状态：已完成。日期：2026-11-18。主题：保留原类内收益估计，用实际候选证据收益学习辅助类别权重，分别验证收益估计、证据排序与停止判断。

**主要结果：收益估计得到改善，但主策略尚未超过原CCG。** 六个SCM条件的候选RMSE均降低；三个机制受扰动条件相对CCG降低29.42%–52.93%。TEP验证集BAC@8相对NLL门控提高2.31个百分点，达到原CCG的41.69%。门控在TEP几乎退回原权重；13条运行仍多读73次而没有可见的实际诊断增量。这些结果帮助把下一步问题定位到领先候选排序与停止边界。

## 建议阅读顺序

1. [实验结论与论文用途](实验结论与论文用途.md)：关键数字、能支持的论点、仍需解决的问题。
2. [方法设计](方法设计.md)：监督目标、误差分解、双层留出与论文逻辑。
3. [完整复算报告](results/report_zh.md)：八方法、六个机制条件、配对区间、预算曲线和停止比较。
4. [TEP近零门控诊断](TEP近零门控诊断.md)：近零混合仍改变路径和增加读取的逐运行证据。
5. [执行与复现记录](执行与复现记录.md)：环境、测试、数据来源和完整归档。
6. [运行前冻结协议](protocol.md)：预设主规则、数据范围与评价标准。

## 图表与原始数据

- [证据选择和停止动作regret](results/scm_decision_regret.png)
- [相对候选误差与收益水平误差](results/scm_centered_and_level_error.png)
- [TEP预算曲线](results/tep_validation_budget_curves.png)
- [停止的同成本诊断](results/tep_validation_stopping_diagnostic.png)

results保存完整复算表格与图表，PNG/PDF/SVG均提供；大数组、模型、训练状态、候选分数、轨迹、bootstrap分布和来源窗口在 [完整snapshot](../../outputs/sci_minimal/results/reliability_decision_exp012_snapshot)。逐文件路径与SHA256见snapshot中的bundle_manifest.json。

本轮复用SCM共享状态，并使用原TEP验证集278条运行；EXP-013新增独立确认和EXP-014正式停止/鲁棒性实验尚未运行。当前主方法仍保留CCG v1，收益监督权重作为开发候选与机制消融完整记录。
