# SCI 独立确认与机制验证记录：EXP-006–008

完成日期：2026-11-18。研究主线：在预算受限的工业故障诊断中，结合当前诊断状态与模型可靠性，选择少量高收益证据，并避免低效的证据累积。

**三项实验已完成。冻结的 CCG v1 在新增 560 条 TEP 运行上继续优于原后验选择；共享状态实验验证了证据选择收益；停止规则节省约 18.31% 的读取，其同平均成本优势尚未出现。**

建议首先阅读 [实验结论与论文推进](实验结论与论文推进.md)，随后按需要查看：

| 编号 | 实验 | 运行前协议 | 完整结果 |
|---|---|---|---|
| EXP-006 | 新增独立 TEP 运行确认 | [协议](tep_protocol.md) | [九方法、配对区间与曲线](results/tep/report_zh.md) |
| EXP-007 | 共享诊断状态下的收益估计验证 | [协议](scm_protocol.md) | [六条件实验卡](results/scm/实验卡.md) |
| EXP-008 | 同平均读取成本的停止比较 | [协议](stopping_protocol.md) | [验证、旧测试与新确认结果](results/stopping/report_zh.md) |
| EXP-007 后续诊断 | 类别权重与选择损失的关联 | 已有结果的只读分析 | [关联诊断](results/posterior/关联诊断说明.md) |

[执行与复现记录](执行与复现记录.md) 说明运行环境、来源校验、实际执行调整与数值复核；[图表 QA](图表QA.md) 记录12张图的视觉检查。`results/` 保存论文可引用的表格、结果摘要以及 PNG/PDF 图；SCM 图还包含 SVG。`results_copy_manifest.json` 给出每份结果的原始相对路径与 SHA256，`record_manifest.json` 校验本目录内容。

完整原始轨迹、候选收益、bootstrap 抽样、原始 TEP 窗口、源码及日志在本地项目 `outputs/sci_minimal/results/reliability_confirmation_v1_snapshot/`。主归档为同级 `reliability_confirmation_bundle.zip`；补充归档保存后续关联诊断和仅调整布局的 SCM 图。主归档保持原样，补充文件单独记录。

服务器原始结果：`/home/ubuntu/lx_project/industrial_fault_evidence/outputs/reliability_confirmation_v1/`。

服务器文档入口：`/home/ubuntu/lx_project/industrial_fault_evidence/docs/reliability_confirmation_v1/`。同步回执记录在 `sync_receipt.json`。

前期记录继续保留：[EXP-001–004](../sci_experiment_records/README.md)、[EXP-005：CCG v1](../reliability_method_v1/README.md)。本轮没有根据确认集修改模型、参考库、带宽、收缩系数、近邻数量或停止阈值。
