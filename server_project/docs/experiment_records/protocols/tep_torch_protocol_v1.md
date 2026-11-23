# TEP 小型 MLP 完整特征参照协议 v1

这一项是更灵活的完整特征容量参照，用来判断同一组 41 维窗口均值下，线性和对角高斯假设是否限制了分类表现。它不是理论表征上限，不是预算选择策略，不验证机制不确定性惩罚，也不扩展论文研究范围。

## 沿用的数据与审核

使用已经冻结的 Mode1、100% 幅度、28 故障类别、每类 Run1–Run60，共 1680 个请求位置。沿用真实 seed 全局划分及固定 `[30,35)` 小时的 41 个测量通道均值；只比较完整特征预算 41。

调用现有 `tep_baselines.load_and_check`，复核完整请求清单、原始运行/seed 映射、seed 不跨区、各 npz 哈希、原始窗口与均值一致性。1680 个请求位置尚未全部交代，或训练缺任一故障类别，就停止实验。已明确隔离的缺窗记录仍遵循原协议，不补样本，不调整划分。

StandardScaler 仅用训练区拟合。RunID、原始 seed、路径、时间、注入元数据、终止状态、未来经济统计都不作为输入。模型随机种子和原始仿真 seed 分开记录。

## 在测试评分前固定的配置

| 项目 | 固定值 |
|---|---|
| 输入与输出 | 41 维输入、28 类 logits |
| 网络 | Linear(41,128) → GELU → Dropout(0.1) → Linear(128,64) → GELU → Dropout(0.1) → Linear(64,28) |
| 参数量 | 15,452，以运行时计数核对 |
| 损失 | 普通、无类别权重的 CrossEntropyLoss |
| 优化器 | AdamW，学习率 0.001，weight decay 0.0001 |
| 批大小 | 128，普通 shuffle，不使用类别均衡采样 |
| 最多轮数 | 100 |
| 早停 | 验证 NLL；连续 15 轮未改善停止；改善须超过 1e-6 |
| 模型随机种子 | 11、23、47，依次训练 |
| 数值方式 | float32，关闭 AMP 和 TF32，不使用学习率调度器 |

采用普通 CE，与既有默认无类别权重 Logistic 参照保持训练权重口径。MLP 没有显式的均匀类别先验；这一点与对角高斯分类器的均匀先验不同，不能隐去。

## 验证选择和测试隔离

训练函数只接收训练与验证张量，没有测试输入参数。每个 seed 仅根据验证 NLL 保存检查点。三个 seed 全部完成检查点选择后，先保存 `selection_lock_before_test.json`，锁定选中轮数、验证 NLL 和检查点 SHA256，然后才执行测试推理。

每个预设 seed 仅执行一次测试集遍历。三个结果全部保留，不按测试表现选择“最佳 seed”。已存在测试选择锁的输出目录禁止静默重跑。失败留下的日志或检查点不作为完成的性能结果。

验证概率直接使用选中轮数保存的 logits；重新计算 NLL 并核对，避免检查点与报告错配。测试 logits、逐运行概率及预测均保存。

## 设备与独立环境

实验解释器的 `sys.prefix` 必须位于当前项目目录内的独立 venv 或 conda 环境；拒绝使用项目外的 base 环境。脚本不安装依赖，不改变驱动，不重启服务器。

默认只使用 `cuda:0`，不启动多卡训练，不静默切换第二张卡或 CPU。三个 seed 串行执行；`torch.set_num_threads(2)`、inter-op threads 1、DataLoader workers 0。CUDA allocator 的每进程上限设为设备总内存的 10%，约对应 24 GB 卡的 2.4 GB；它不是包括 CUDA context/驱动开销在内的进程总显存上限。[PyTorch 内存接口](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)

启动、每个 seed 训练前及测试前读取实际可用显存。低于 512 MiB 时明确阻断；没有抢占其他进程或更换设备的逻辑。

开启 deterministic algorithms、关闭 cuDNN benchmark，设置进程级 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。保存 PyTorch、编译 CUDA、cuDNN、NumPy、sklearn、Python、GPU 型号和可获取的 UUID。固定随机状态不能保证跨软件版本或硬件的逐位一致。[PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## 指标与结果范围

复用现有 `tep_baselines.metrics`：BAC、macro-F1、NLL、每类 recall、类支持数及混淆矩阵。BAC 和主要 macro-F1 在有真实支持的类别上计算，并另报固定 28 类的 macro-F1。缺类必须显示，不能宣称完整的 28 类评估。

同时报告各 seed 和三个 seed 的均值、样本标准差。该标准差描述同一划分上的初始化/训练顺序变化，不是独立数据重复，也不是置信区间。

结果记录训练与验证用时、选中轮数、测试推理用时、实际 CUDA 设备、最大 allocated/reserved 显存和逐运行预测。推理计时是批处理耗时，不解释为工业在线响应延迟。

## 运行与产物

依赖为项目独立环境中的 NumPy、scikit-learn、PyTorch。`tep_baselines.py` 必须与本脚本同目录，以共享审核与指标实现。

```bash
.venv_torch/bin/python scripts/tep_torch_baseline.py \
  --project-root /home/ubuntu/lx_project/industrial_fault_evidence \
  --data-dir data/tep/mode1_minimal_v1 \
  --output-dir outputs/tep_mlp_v1 \
  --device cuda:0
```

`protocol_frozen_before_training.json` 保存配置、输入文件哈希、两份脚本哈希、环境和设备信息。后续产物包括输入审核、训练标准化参数、逐 seed 训练日志、选中检查点、测试前选择锁、逐运行预测、指标表、三个 seed 汇总、执行回执及 SHA256 清单。

纯软件检查可运行：

```bash
python scripts/tep_torch_baseline.py --self-test
```

本地完成语法检查和 11 项控制逻辑检查：早停/平局规则、最小改善、patience 重置、非有限值拒绝、环境边界、三 seed 汇总完整性，以及显存阈值边界。这些检查不需要 PyTorch，不代表已经执行真实 CUDA 前向、反向或 TEP 训练。实际 GPU 结果必须以服务器执行回执为准。
