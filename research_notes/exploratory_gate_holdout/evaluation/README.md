# 共享状态开发留出评价

本目录属于探索性诊断。仅使用 EXP-012 原 278 条开发验证运行，历史上参与过超参数开发，不作为独立确认。底层训练依赖检查见 `../audit/train_validation_boundary.json`，六个候选的训练冻结见 `../training/fit_lock.json`。

## 评价口径

- 278 条运行，每运行 7 个独立随机掩码状态：预算 0、1、2、4、8、12、16。共 1946 个状态。
- 掩码 seed=2026111817，按运行、预算顺序生成，不读取标签、测量值或方法结果。`masks_frozen.json` 记录数值评价前的冻结时间与哈希。
- 诊断、标准化、参考库、OOF 似然保持原冻结版本。所有方法共用 q、H、Gq、GNN、实际增益 Delta、合法未读候选和七特征。
- 每状态候选均匀取 MSE；固定状态权重为 `1/(28*n_class*7)`。全部子组使用该权重条件化，不在子组内重新平衡类别或运行。
- 主要终点为全部七预算的 C_confidence−A_ccg 候选 MSE。单位为 nats²。
- 辅助选证终点为预算小于 16 的六预算“所选候选的实际增益”。单位为 nats；不是条件 oracle regret。预算 16 的选证仅是超出原 16 次读取上限的额外一步诊断。
- 2000 次类别分层、源运行聚类配对 bootstrap，seed=2026111818，保留每源运行全部七状态。所有方法/指标/子组共用抽样索引；区间条件于冻结训练参数和掩码，不重拟合门控。
- MSE 差负值更好，实际增益差正值更好。相对 MSE 差为差值除对照值；每次 bootstrap 采用该次对照分母。分母为零时相对量不可用。

## 文件

- `evaluate_holdout.py`：独立评价脚本；不会调用诊断器或门控训练。
- `masks.npy` / `masks_frozen.json`：固定掩码与先验冻结记录。
- `evaluation_start_lock.json`：开始评价时的边界审计、候选锁、代码与掩码哈希。
- `shared_states_and_predictions.npz`：全部 q、H、特征、预测、alpha、合法候选、实际增益、方法选择。
- `per_state_metrics.npz`：逐运行/预算/方法 MSE 和选中实际增益，以及固定状态权重。
- `metrics.csv` / `paired_comparisons.csv`：总体和全部预定子组的指标、相对 A/D 的配对绝对/相对差及区间。
- `stratum_coverage.csv`：每子组状态/运行/类别覆盖、总体权重份额和有效 bootstrap 数。
- `alpha_distribution.csv`：总体/子组 alpha 加权分布和相对 A 的选择变化权重份额。
- `bootstrap_indices.npz` / `bootstrap_metric_draws.npz`：可复算抽样索引与指标分布。
- `summary.json` / `input_hashes_verified.json` / `execution.log`：汇总、输入前后哈希核验与实际运行日志。

## 原始运行命令

在项目根目录的 PowerShell 中执行。掩码生成与评价各执行一次；脚本拒绝覆盖已冻结掩码或完整评价结果。

```powershell
$env:PYTHONPATH = (Resolve-Path 'Paper_lx_v2/.build/python_libs').Path
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$py = 'C:/Users/HONOR/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
& $py -B research_notes/exploratory_gate_holdout/evaluation/evaluate_holdout.py --prepare-masks
& $py -B research_notes/exploratory_gate_holdout/evaluation/evaluate_holdout.py --evaluate --boundary-audit research_notes/exploratory_gate_holdout/audit/train_validation_boundary.json --training-lock research_notes/exploratory_gate_holdout/training/fit_lock.json --candidates research_notes/exploratory_gate_holdout/training/model_candidates.json
```

独立复算由审计目录脚本执行，读取本轮已保存预测和抽样索引，不生成第二套评价掩码，不重新选择模型。
