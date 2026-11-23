# SCI 实验记录与论文证据

登记日期：2026-11-18。主题：预算受限的工业故障诊断与证据选择。

本目录记录已经完成的四组实验，以及它们支持的五条研究发现。后续写论文时，以这里的实验编号、原始结果和来源清单为依据；新增实验另增编号，保留本轮记录。

建议先读 [论文论点与证据](论文论点与证据.md)，再查 [SCI 实验记录](SCI实验记录.md)。

| 文件或目录 | 用途 |
|---|---|
| [论文论点与证据.md](论文论点与证据.md) | 五条发现、精确比较、可用于论文的表述和章节位置 |
| [SCI实验记录.md](SCI实验记录.md) | 四组实验的目的、配置、结果、原始位置和后续接续事项 |
| [evidence_index.json](evidence_index.json) | 机器可读的实验登记、计算结果及来源定位 |
| [source_manifest.json](source_manifest.json) | 引用源文件的 SHA256、大小和服务器路径 |
| [register_validation.json](register_validation.json) | 记录生成时的核验结果 |
| tables/ | 11 张原始 CSV 副本和 6 张派生比较表，保留验证集和测试集、全部预设种子 |
| protocols/ | 本轮四份冻结实验协议的字节副本 |
| figures/ | 已完成实验图的 PNG 和 PDF 字节副本 |
| [record_package_manifest.json](record_package_manifest.json) | 本记录包的文件哈希与附件来源 |
| tools/、provenance/ | 登记生成脚本、打包脚本和两份原始归档清单 |

实验编号：EXP-001 为受控 SCM 策略比较；EXP-002 为 TEP 预算基线；EXP-003 为独立 SCM 指标诊断；EXP-004 为 TEP GPU MLP 参照。ENV-001 记录计算环境验证。

本地原始结果根目录：`outputs/sci_minimal/results/server_snapshot/`，相对于当前项目工作目录。服务器原始结果根目录：`/home/ubuntu/lx_project/industrial_fault_evidence/`。登记中的源路径可接到上述对应根目录下；服务器没有本地的 `server_snapshot` 前缀。

本地入口是本目录；服务器副本位于项目内 `docs/experiment_records/`。同步状态以 `sync_receipt.json` 为准。

## 后续使用

写实验设置时查实验卡与协议；写数值结论时查 F01–F05 和对应表；制作投稿图时使用已有 PDF 或从原始表重绘。论文正文中的百分比按两位小数显示，计算和统计使用 JSON/CSV 中的未舍入数值。

本轮 169 个引用源文件均与原始归档清单中的 SHA256 一致，登记前后原始文件未变；核验详情见 `register_validation.json`。冻结协议按原样收录，协议中的计划与实际完成的结果以实验卡对应区分。

更新实验登记的脚本为 `outputs/sci_minimal/scripts/build_experiment_register.py`，本目录 `tools/` 中另有相同副本。脚本参数 `--snapshot-root` 指向本地服务器快照或服务器项目根，`--output-dir` 指向新的记录目录；根目录需要 `bundle_hashes_sha256.json` 和 `outputs/next_experiments_bundle_manifest.json` 两份源清单。对新一轮结果生成新的记录版本，避免覆盖本轮证据。脚本不执行训练。
