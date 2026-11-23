"""Write descriptive ESS report from existing diagnostic outputs only."""
from pathlib import Path
import csv, hashlib, json

P = Path(__file__).resolve().parent
summary = json.loads((P / 'summary.json').read_text(encoding='utf-8'))
execution = json.loads((P / 'execution.json').read_text(encoding='utf-8'))

def fmt(v):
    if v is None: return '无法估计'
    if v == 0: return '0'
    return f'{v:.6g}'

def difference(s, metric, control):
    d = next(r for r in s['comparisons'] if r['metric'] == metric and r['comparison'] == f'context_k8_minus_{control}')
    return f"{fmt(d['difference'])} [{fmt(d['ci_low'])}, {fmt(d['ci_high'])}]"

def label(k):
    return 'G' + str(int(k.split('_')[0][-1])) + (' clean' if k.endswith('_clean') else ' perturbed')

lines = [
    '# EXP-007 ESS 独立消融实验记录（探索性诊断）', '',
    '本轮仅新增 κ=0 评分和已冻结条件下的配对统计，未训练任何模型、未重新生成状态或 oracle、未搜索 κ，也未修改论文或原始代码。结果用于下一轮方法决策；该分析基于已查看过的数据，不能称为新的独立确认。', '',
    '## 环境、版本与输入', '',
    '- 本机冻结快照：`outputs/sci_minimal/results/reliability_confirmation_v1_snapshot`；未连接服务器。',
    '- 直接导入该快照的 `scripts/reliability_core.py`；配置记录的四个相关脚本 SHA256 均一致。',
    '- 每图/条件 320 个共享状态、160 个源运行、4 类；每源保留两个观察状态。全量保留，共 1,920 个 condition-state；clean/perturbed 共享源运行，不能当作两套独立数据。',
    '- 输入为 `scm/seed_*/training_and_models.npz`、`shared_states_{clean,perturbed}.npz`、`independent_state_sources.npz` 及旧配置/审计；五折 OOF 似然、member0 诊断参数、q、候选掩码、oracle 原值直接复用。',
    f"- 本机 CPU / NumPy {execution['numpy']} / float64；评分和 2,000 次 bootstrap 共 {execution['elapsed_seconds']:.2f} 秒；未使用 GPU。",
    f"- {execution['protected_input_count']} 个受保护输入在本次前后 SHA256 完全一致。独立目录保存脚本、结果和重采样索引。", '',
    '## 复算核对', '',
    'Global OOF 和 κ=8 的 NumPy 评分与旧 GPU 评分逐候选最大差值为 7.77156×10⁻¹⁶ nats；六条件均没有选中通道变化，regret 完全一致，RMSE 与旧汇总最大差值 2.77556×10⁻¹⁷。该差异仅为浮点运算顺序。原评分同时保留在新 NPZ 中，见 `reproduction_checks.csv`。', '',
    '## 统计口径', '',
    'h=0.5；比较 Global OOF、context κ=0、context κ=8。RMSE 先计算每状态所有未读候选的平均平方误差，再对状态平均后开方。Selection regret 是最佳 oracle 候选收益减选中候选的 oracle 收益。所有指标单位为 nats；较低较好。全体状态在类间平衡，子组保持原协议状态等权。', '',
    'Bootstrap 种子 2026111816，2,000 次；每图按真实故障类别分别有放回抽取 40 个源运行、保留其两个状态。三个方法、两个模型条件、全部指标/分层共享相应图的抽样索引。先抽取原全体源运行，再筛选预定义 ESS 分层。差值均为 κ=8 减对照，负数有利；95% 区间为逐项 percentile 区间，未作多重校正。', '',
    '## 表 B：全体状态 ESS 消融', '',
    '| 条件 | 指标 | Global OOF | κ=0 | κ=8 | κ8−κ0 [95% CI] | κ8−Global [95% CI] |',
    '|---|---|---:|---:|---:|---|---|',
]
for k, obj in summary.items():
    s = obj['summaries']['all']
    for metric in ('rmse', 'regret'):
        lines.append(f"| {label(k)} | {metric} | " + ' | '.join(fmt(s['methods'][m][metric]) for m in ('global_oof','context_k0','context_k8')) + f" | {difference(s, metric, 'context_k0')} | {difference(s, metric, 'global_oof')} |")
lines += ['',
    'κ=8 相对 κ=0 的独立作用具有条件差异：G2 perturbed 的 RMSE 与 regret 均下降且区间排除零；G1 clean/perturbed 的 regret 上升且区间排除零；G3 clean 的 RMSE 上升且区间排除零。其他全体差值区间包含零。相对 Global OOF，κ=8 在四条件的 RMSE 下降区间排除零，但这不能归因于 ESS，因为该对照同时改变了上下文权重。', '',
    '## 收缩前 ESS 分层', '',
    '类内 ESS_c=1/Σw_ic²，主状态 ESS=Σq_c ESS_c，使用 κ=0 收缩前权重计算，候选无关；固定区间 [0,8)、[8,32)、[32,+∞)。每种方法都使用相同状态归属。空观察状态为均匀参考权重、ESS=120；单列空预算，并保存去掉空预算的高 ESS 结果。最小类 ESS 仅作补充描述，不替换预定义主分层。', '',
    '| 条件 | ESS<8 状态/源运行 | ESS 8–32 状态 | ESS≥32 状态（含64空预算） | ESS<8 κ8−κ0 RMSE [95% CI] | ESS<8 regret差值 | 空bootstrap次数 |',
    '|---|---:|---:|---:|---|---:|---:|',
]
for k, obj in summary.items():
    ss = obj['summaries']; low = ss['ess_lt8']
    lines.append(f"| {label(k)} | {low['states']}/{low['source_runs']} | {ss['ess_8to32']['states']} | {ss['ess_ge32']['states']} | {difference(low,'rmse','context_k0')} | 0 | {low['comparisons'][0]['empty_bootstrap_draws']} |")
lines += ['',
    '**低支持结论：目前没有形成‘ESS 收缩在低支持状态带来稳定收益’的证据。** ESS<8 每条件仅 1–6 个状态，κ=0 与 κ=8 在这些状态选中通道完全相同，regret 差值全为零。RMSE 有正有负；G3 perturbed 只有一个状态，其非空 bootstrap 的退化区间不是总体统计证据。该组 738/2,000 次 bootstrap 为空并如实记录。G1 低 ESS 极小残差平方出现 float64 下溢，因此存储 RMSE=0 只表示数值表示结果，不表示解析误差精确为零。', '',
    '中等 ESS 8–32 中，G2 两条件的 regret 点估计下降但区间触及零；G3 clean 的 RMSE 随 κ=8 增大 0.006177，区间 [0.001983,0.011788]。高 ESS 状态也出现改进与退化，故不能将全体收益概括为低 ESS 保护。完整子组、各预算和去除空预算结果见 `method_metrics.csv`、`paired_differences.csv`、`summary.json`。', '',
    '## Oracle 数值精度核查', '',
    '| 条件 | 幅度轴末次加倍差 | 噪声轴末次加倍差 | MC最大绝对差 | MC最大SE |',
    '|---|---:|---:|---:|---:|',
]
for k, obj in summary.items():
    a = obj['oracle_audit']
    lines.append(f"| {label(k)} | {fmt(a['final_amplitude_max_difference'])} | {fmt(a['final_noise_max_difference'])} | {fmt(a['mc_max_absolute_difference'])} | {fmt(a['mc_max_standard_error'])} |")
lines += ['',
    '原 oracle 实际使用 128×128 GH 节点；末次两轴加倍最大差约 1.40×10⁻⁸ 至 2.68×10⁻⁷ nats，远小于预设 0.002 的验收容差。审计只覆盖每条件四个训练源的 12 个状态；独立 MC 仅核验两个训练状态的两个通道，不能作为所有评价状态的严格误差上界。', '',
    '主要全体效应（约 10⁻⁵–10⁻³）大于这些已审计差值，不能因为容差是 0.002 就全部抹去；但该训练审计也不能直接保证评价状态精度。G1 perturbed 中等 ESS 的 regret差 −3.35×10⁻⁷、靠近零的子组区间端点、空预算 κ8−Global 的约 10⁻¹⁷ 差值，应标记需评价状态精度复核/浮点并列，不解释为可靠提升。空预算三方法在数学上相同。', '',
    '## 可用于后续论文的事实与待验证问题', '',
    '1. 已将上下文匹配与 ESS 收缩分开：上下文有助于部分条件的收益估计；固定 κ=8 的独立收益并不统一，G2 perturbed 支持收益，G1 条件存在选择 regret 代价。',
    '2. 当前最小消融不足以支持‘低支持保护’作为已经证实的机制结论；原因是预定义低 ESS 状态太少且选中候选未改变，而不是已证明所有状态依赖收缩无效。',
    '3. 如下一轮要以低支持收益为方法主张，应独立预定义足够的低支持评价状态，并保持模型与参考库冻结；小差异的有影响候选先作定向 oracle 精度复核。以上仅建议，本轮不执行。', '',
    '## 复现与产物', '',
    'PowerShell 从项目根目录运行：', '',
    '```powershell', execution['command'],
    "& 'C:/Users/HONOR/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -B research_notes/exploratory_gate_ess_diagnostic/ess/render_ess_report.py", '```', '',
    '- `protocol_frozen_before_analysis.md`：评分前写入的探索性协议。',
    '- `run_ess_ablation.py`：全部评分和统计；`execution.json`：环境、命令、运行时长、脚本哈希。',
    '- `g*_scores_states.npz`：逐候选新评分、旧评分、冻结 oracle、q/候选掩码、源行、类 ESS、逐状态指标。',
    '- `bootstrap_indices.npz`、`bootstrap_draws.npz`：2,000 次源/状态重采样索引和全部方法/分层统计值。',
    '- `state_metrics_ess.csv`、`method_metrics.csv`、`paired_differences.csv`、`ess_distribution.csv`、`summary.json`：完整结果。',
    '- `reproduction_checks.csv`、`oracle_precision_audit.csv`：复算与精度核查。',
    '- `input_sha256_before.json`、`input_sha256_after.json`、`output_sha256.json`：输入不变及产物校验。', '',
    '正文与算法未变，原输出未覆盖。全部新增结果均应标注“探索性诊断”。',
]
(P / '实验记录_中文.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
files = [Path(__file__), P / '实验记录_中文.md']
(P / 'report_artifact_sha256.json').write_text(json.dumps({f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, indent=2) + '\n', encoding='utf-8')
print(P / '实验记录_中文.md')
