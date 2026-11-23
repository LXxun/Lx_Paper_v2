# SCI 方法推进记录：CCG v1

更新日期：2026-11-18。EXP-005 已完成；记录从研究规则、冻结协议到完整实验结果。

**主要结果：8 通道 BAC 从现有后验选择的 40.60% 提高到 45.07%；收益停止平均读取 13.02 个通道，BAC 为 47.24%。**

建议按下面顺序阅读：

1. [实验结论与下一步](实验结论与下一步.md)：哪些结果支持方法贡献，以及下一轮三项优先实验。
2. [方法设计](方法设计.md)：完整公式、设计理由、论文逻辑与模块对应。
3. [完整实验卡](results/report_zh.md)：全部九种方法、配对区间、停止结果与运行信息。
4. [冻结实验协议](protocol_v1.md)：运行前确定的设置、指标、选参和消融。
5. [文献核实](literature_verified.md)与[邻近方法核查](prior_art_check.md)：DIME、AACO 等已有方法及贡献定位。

`results/` 包含完整比较表、逐步收益表、机器摘要、来源清单以及三组 PNG/PDF 图。验证阶段的全部带宽和邻居数候选也保留。

本地完整原始归档位于项目内 `outputs/sci_minimal/results/reliability_v1/`：`experiment/` 为冻结配置与验证/测试结果，`report/` 为自动复算结果，`scripts/` 为代码，`logs/` 与 `preflight_failure/` 为执行记录。`bundle_manifest.json` 和 `local_verification.json` 记录 101 个文件的来源与校验。

服务器文档入口为 `/home/ubuntu/lx_project/industrial_fault_evidence/docs/reliability_method_v1/`；原始实验在 `outputs/reliability_v1/`，图表在 `outputs/reliability_v1_report/`。文档同步回执见 `sync_receipt.json`。

前一轮 EXP-001–004 与 F01–F05 继续保留在原实验记录目录。后续新增实验使用新编号和独立输出目录，当前记录不覆盖。
