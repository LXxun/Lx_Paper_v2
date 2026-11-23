"""Build a complete exploratory record from saved outputs; does not run experiments."""
from pathlib import Path
import csv
import json

P = Path(__file__).resolve().parent
def readj(rel): return json.loads((P/rel).read_text(encoding='utf-8'))
def readc(rel): return list(csv.DictReader((P/rel).open(encoding='utf-8-sig')))
def f(x): return f'{float(x):.6g}'
def pct(x): return f'{float(x)*100:.3f}%'
g=readj('gate/summary.json')
strata=readj('gate/strata.json')
ess=readj('ess/summary.json')
verification=readj('audit/independent_result_verification.json')
assert verification['all_passed']
L=['# CCG / CCG-G 门控与 ESS 探索性诊断记录', '',
'完成日期：2026-11-18。本轮复用已查看的本机冻结快照，所有新增结论均为探索性诊断。未连接服务器，未训练诊断器或门控，未改变损失、原算法、论文或停止方案；没有删除任何样本。', '',
'## 当前判断', '',
'1. **近零常数混合主要由少数高曲率状态约束，证据强。** 最高贡献的 1% 状态占 A 的 82.79%，5% 占 99.87%；故障6占 94.53%，max(q)≥0.95 的状态占 99.98%。它们不是被删除的异常点，而是原训练目标的真实组成。',
'2. **七特征存在区分线索，证据中等，泛化尚待验证。** 预算>0 的补充检查中，q 熵和 q/邻域置信度仍有描述性区分度；但各组分布重叠较多，不能把训练中的有益方向当作已验证部署收益。',
'3. **固定 ESS 收缩的独立收益有条件差异，低支持保护尚未获支持。** κ=8 在 G2 perturbed 同时改善 RMSE/regret；在 G1 两条件增加 regret，G3 clean 增加 RMSE。ESS<8 每条件只有1–6个状态，κ=0/8选中候选相同。', '',
'## 环境、版本与复现核查', '',
'本机 CPU、Python3.12.14、NumPy2.5.5、float64；未安装包。原实验使用服务器 Python3.13.9/NumPy2.3.5。14项脚本、2份协议、6项TEP拟合锁对照一致。Global OOF与κ=8的新旧逐候选分数最大差7.77e-16，选中通道全部相同；RMSE与旧汇总差不超过2.78e-17。',
'门控分析约1秒、ESS评分和2000次bootstrap约8.77秒，均不占用4090。独立复算覆盖全部六条件、13种分层、三方法、312行配对区间和936000个bootstrap统计值，全部通过；最终原始文件哈希核查见audit目录。', '',
'## 表 A：门控分层诊断', '',
'定义 d=GNN−Gq，e=Gq−Delta；各状态先按原候选掩码等权平均 a=mean(d²)、b=mean(ed)、c=mean(e²)，再使用原训练权重求和。MSE(α)=Aα²+2Bα+C。A/B列为各层对全局系数的加性贡献；C占比为该层对原q误差的贡献。完整层内系数、正负B分解与原始精度见gate/strata.csv。', '',
f'全局 A={g["A"]:.12g}，B={g["B"]:.12g}，C={g["C"]:.12g}；α*=clip(−B/A,0,1)={g["alpha_constant_clipped"]:.12g}。', '',
'| 分层 | 状态数（占比） | 权重占比 | A贡献 | A占比 | B贡献 | C占比 | 层内最优常数α |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
names={'all':'全体','budget':'预算','fault_id':'故障','max_q':'max(q)'}
for r in strata:
    label=names[r['stratum']] + ('' if r['stratum']=='all' else ' '+r['level'])
    alpha='数值平坦/不可辨识' if r['stratum']=='budget' and r['level']=='0' else f(r['alpha_constant_clipped'])
    L.append(f'| {label} | {r["states"]}（{pct(r["state_share"])}） | {pct(r["weight_share"])} | {f(r["A_global_contribution"])} | {pct(r["A_share"])} | {f(r["B_global_contribution"])} | {pct(r["C_share"])} | {alpha} |')
r=strata[0]
L += ['',f'B的状态级正贡献={f(r["B_positive_state_contribution"])}，负贡献={f(r["B_negative_state_contribution"])}，净值={f(r["B_global_contribution"])}；不能只用净B作贡献百分比。候选级正负贡献另行保存在CSV。', '',
'### 误差集中度（全部样本保留）', '',
'| 排序依据 | 状态比例/数 | 实际训练权重 | 对应总量贡献占比 | 源运行数 |','|---|---:|---:|---:|---:|']
for r in g['concentration']:
    L.append(f'| {r["metric"]} | {pct(r["fraction"])} / {r["states"]} | {pct(r["weight_share"])} | {pct(r["contribution_share"])} | {r["unique_sources"]} |')
L += ['', '曲率最大的候选通道为XMEAS(1)、XMEAS(30)，贡献10.41%和9.56%；前五通道合计约36.32%，因此主要集中在状态/类别，而非一个候选通道。预算12与16合计贡献75.35%的A。', '',
'### 七特征分布与数值核查', '',
'主有益定义为b<0，辅定义为a+2b<0。空预算q与邻域分布数学相同，浮点残差会产生无意义的b符号；故全状态原结果保留，同时展示预算>0的描述性核查。以下AUC是单特征加权秩比较，按较有利方向显示，不是训练分类器或验证集准确率。', '',
'| 七特征 | 全状态方向AUC | 非空状态方向AUC | 非空状态纯邻域更优AUC | 非空方向分组重叠 |','|---|---:|---:|---:|---:|']
features=readc('gate/feature_contrasts.csv'); nonempty=readc('gate/feature_contrasts_nonempty_supplementary.csv')
for x in features[:7]:
    a=next(r for r in nonempty if r['definition'].startswith('negative') and r['feature']==x['feature'])
    b=next(r for r in nonempty if r['definition'].startswith('pure') and r['feature']==x['feature'])
    L.append(f'| {x["feature"]} | {float(x["weighted_auc_best_orientation"]):.3f} | {float(a["weighted_auc_best_orientation"]):.3f} | {float(b["weighted_auc_best_orientation"]):.3f} | {float(a["histogram_overlap"]):.3f} |')
L += ['', '非空状态中方向有益权重占39.29%，纯邻域更优占17.11%。q最大概率的分组均值为0.1746对0.3807；q归一化熵为0.8108对0.6103。保留原定义的全状态权重占比分别为44.77%和25.75%。分位数、效应量与重叠均已存档，未搜索新特征。',
f'训练结果已知时，逐状态事后选择α可将MSE从{g["C"]:.9f}降到{g["realized_state_oracle_remaining_MSE"]:.9f}（减少{100*g["realized_state_oracle_mse_reduction"]/g["C"]:.3f}%）。这只说明观察到的目标并非每个状态都偏好零混合，不能作为可部署方法或泛化收益。',
'原门控优化32步、38次函数调用，以相对目标变化收敛；最终归一化数据项0.845499870323，斜率L2项2.305e-11，梯度无穷范数1.235e-8。训练平均α=9.241889e-6，EXP013全部评分前缀平均α=9.241495e-6。已保存解与常数闭式解基本一致；不能据此断言优化器全局最优或正则完全无影响。', '',
'## 表 B：六条件 ESS 独立消融', '',
'每条件320状态/160源运行。固定q、h=.5、OOF库与oracle，仅更改收缩。2000次按类别分层的源运行聚类bootstrap，两个状态成组；种子2026111816。差值=κ8−对照，负值有利。以下数值统一乘以1000展示（单位10⁻³ nats）。区间为逐项95% percentile区间。', '']
for metric in ('rmse','regret'):
    L += [f'### {metric}', '', '| 条件 | Global OOF | κ0 | κ8 | κ8−κ0 [95%CI] | κ8−Global [95%CI] |','|---|---:|---:|---:|---|---|']
    for key,x in ess.items():
        s=x['summaries']['all'];m=s['methods'];name=key.replace('g202611180','G').replace('_',' ')
        cells=[]
        for control in ('context_k0','global_oof'):
            d=next(r for r in s['comparisons'] if r['metric']==metric and r['comparison']=='context_k8_minus_'+control)
            cells.append(f'{d["difference"]*1000:+.6g} [{d["ci_low"]*1000:.6g}, {d["ci_high"]*1000:.6g}]')
        L.append(f'| {name} | {m["global_oof"][metric]*1000:.6g} | {m["context_k0"][metric]*1000:.6g} | {m["context_k8"][metric]*1000:.6g} | '+ ' | '.join(cells)+' |')
L += ['', '### 收缩前ESS分层', '',
'ESS_s=Σq_c ESS_sc，ESS_sc=1/Σ_i w_ic²；固定[0,8)、[8,32)、[32,+∞)三层，候选无关、三方法共用。所有子组状态等权；抽样来自全体源运行后按原分层筛选。预算0的64状态属于ESS=120，另有单独汇总。', '',
'| 条件 | ESS<8状态/来源 | ESS8–32 | ESS≥32 | 低ESS κ8−κ0 RMSE [95%CI]，nats | 低ESS regret差 | 空抽样次数 |','|---|---:|---:|---:|---|---:|---:|']
for key,x in ess.items():
    ss=x['summaries'];s=ss['ess_lt8'];name=key.replace('g202611180','G').replace('_',' ')
    d=next(r for r in s['comparisons'] if r['metric']=='rmse' and r['comparison']=='context_k8_minus_context_k0')
    L.append(f'| {name} | {s["states"]}/{s["source_runs"]} | {ss["ess_8to32"]["states"]} | {ss["ess_ge32"]["states"]} | {f(d["difference"])} [{f(d["ci_low"])}, {f(d["ci_high"])}] | 0 | {d["empty_bootstrap_draws"]} |')
L += ['', 'G3 perturbed低ESS仅一个状态，非空bootstrap区间退化为单点，不构成总体改善证据。G1低ESS的RMSE=0包含浮点下溢，不能解读为解析误差精确为零。完整中/高ESS、预算和非空预算分层均保存在ess/paired_differences.csv。', '',
'### Oracle精度', '',
'六条件128×128积分，训练审计末次两轴加倍最大差依次为2.33e-8、2.33e-8、4.33e-8、9.13e-8、1.40e-8、2.68e-7 nats，覆盖每条件12个训练状态，不是全评价状态的严格误差界。独立MC仅两个状态×两个候选，标准误约2.72e-4至6.35e-4。主要总体效应大于GH已审计误差；G1 perturbed中ESS regret的−3.35e-7等微小变化及近零端点需要定向精度复核，不据此宣称可靠提升。本轮未重算oracle。', '',
'## 最多两项下一轮建议（尚未执行）', '',
'1. **验证可泛化的状态依赖混合。** 复用EXP012状态，按原outer fold留出源运行，保持原MSE与原候选权重，对预先固定的q置信度分层闭式混合和七特征门控做留出检验。可隔离状态线索、函数形式与优化问题；仅拟合小门控，无需重训诊断器，预计CPU可完成，精确耗时待定。',
'2. **若继续以低支持保护作为方法主张，补足预定义低支持状态。** 保持诊断器/OOF库固定，独立生成足够的低ESS评价状态，并对决定差异的候选做更高精度oracle核验。需要新评价状态及oracle计算，不需要新诊断训练；资源需根据所需状态数和积分成本估计。本轮六条件结果完整保留，不按结果搜索更多κ。', '',
'## 文件与运行命令', '',
'- protocol.md、analysis_addendum.md：原分析协议和追加数值核查说明。',
'- gate/：门控脚本、全部28类/预算/q分层、七特征、集中度、逐状态数组和输入哈希。',
'- ess/：评分脚本、三方法原始评分、oracle、ESS、指标、完整bootstrap索引及分布。',
'- audit/：版本比对、oracle精度、独立复算和原文件未变证明。',
'- gate/README_zh.md、ess/实验记录_中文.md：子任务详细解释。', '',
'以下从项目根目录运行，只写本独立诊断目录：', '',
'```powershell',
"$env:PYTHONPATH = (Resolve-Path 'Paper_lx_v2/.build/python_libs').Path",
"$py = 'C:/Users/HONOR/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'",
'& $py -B research_notes/exploratory_gate_ess_diagnostic/audit/audit_provenance.py',
'& $py -B research_notes/exploratory_gate_ess_diagnostic/gate/analyze_gate.py',
'& $py -B research_notes/exploratory_gate_ess_diagnostic/ess/run_ess_ablation.py',
'& $py -B research_notes/exploratory_gate_ess_diagnostic/audit/check_results.py',
'& $py -B research_notes/exploratory_gate_ess_diagnostic/audit/audit_provenance.py --verify-after',
'& $py -B research_notes/exploratory_gate_ess_diagnostic/build_report.py',
'```', '', '本轮完成后停在反馈阶段。']
(P/'README.md').write_text('\n'.join(L)+'\n',encoding='utf-8')
print('Saved',P/'README.md')
