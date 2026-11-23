#!/usr/bin/env python3
"""Summarize frozen outputs only; no fitting, prediction or model selection."""
from pathlib import Path
import csv, hashlib, json
from datetime import datetime, timezone
import numpy as np

HERE=Path(__file__).resolve().parent
def load_csv(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def f(x):return f'{float(x):.9g}'
def ci(row):return f"{f(row['difference'])} [{f(row['ci95_low'])}, {f(row['ci95_high'])}]"

paths=[HERE/'metrics.csv',HERE/'paired_comparisons.csv',HERE/'alpha_distribution.csv',HERE/'stratum_coverage.csv',
       HERE/'per_state_metrics.npz',HERE.parent/'training/training_metrics.json',HERE/'summary.json']
before={str(p):sha(p) for p in paths}
metrics,paired,alphas,coverage=[load_csv(n) for n in ['metrics.csv','paired_comparisons.csv','alpha_distribution.csv','stratum_coverage.csv']]
training=json.loads((HERE.parent/'training/training_metrics.json').read_text(encoding='utf-8'))
summary=json.loads((HERE/'summary.json').read_text(encoding='utf-8'))
with np.load(HERE/'per_state_metrics.npz',allow_pickle=False) as z:states={k:z[k] for k in z.files}
methods=states['method_names'].tolist(); labels={'A_ccg':'A CCG','B_global':'B 全局常数','C_confidence':'C 置信度分段','D_saved_gate':'D 保存七特征门控','E_original_regularization':'E 原正则多初始化','E_zero_regularization':'E 零正则多初始化'}
def metric(method,scope,metric):return next(r for r in metrics if r['method']==method and r['stratum']==scope and r['metric']==metric)
def comparison(method,scope,metric,ref='A_ccg'):return next(r for r in paired if r['method']==method and r['stratum']==scope and r['metric']==metric and r['reference']==ref)
def alpha(method,scope='all_budgets'):return next(r for r in alphas if r['method']==method and r['stratum']==scope)

changes=[]
for scope,take in [('all_budgets',np.ones_like(states['budget'],bool)),('budget_lt16',states['budget']<16)]:
    for j,name in enumerate(methods):
        for reference in ['A_ccg','D_saved_gate']:
            r=methods.index(reference);changed=(states['chosen'][:,:,j]!=states['chosen'][:,:,r])&take;w=states['fixed_state_weight']
            changes.append({'scope':scope,'method':name,'reference':reference,'changed_states':int(changed.sum()),'changed_sources':int(changed.any(axis=1).sum()),
                            'total_states':int(take.sum()),'total_sources':int(take.any(axis=1).sum()),
                            'changed_state_weight_fraction':float((w*changed).sum()/(w*take).sum())})
write_csv('selection_changes.csv',changes)

contributions=[]
for name in ['C_confidence','E_zero_regularization']:
    total=float(comparison(name,'all_budgets','candidate_mse')['difference'])
    for r in coverage:
        if r['stratum'].startswith('budget_') or r['stratum'].startswith('q_'):
            delta=float(comparison(name,r['stratum'],'candidate_mse')['difference']);mass=float(r['state_weight_mass'])
            contributions.append({'method':name,'stratum':r['stratum'],'stratum_weight_mass':mass,'within_stratum_mse_difference':delta,
                                  'overall_mse_difference_contribution':delta*mass,'signed_share_of_net_overall_difference':delta*mass/total})
write_csv('error_increase_contributions.csv',contributions)

lines=['# 状态依赖混合的探索性开发留出结果','',
'本报告仅整理已经冻结的单次评价输出，不重新拟合、不修改损失、不新增掩码或候选。六个候选均在读取数值验证数据前冻结。原 278 条开发验证运行与训练、诊断参数拟合、参考库和各级交叉拟合来源无交集；但其历史上参与过超参数开发，因此本轮是探索性开发留出，不是独立确认。','',
'主要终点：全部七预算状态的全候选 MSE（nats²）。辅助选证终点：预算小于 16 的六预算“所选候选实际增益”（nats）。下列区间为按类别分层、源运行聚类的 2000 次配对 bootstrap；同一运行的七状态保持成组。','',
'## 完整方法比较','',
'| 方法 | 训练数据MSE | 训练正则项 | 留出候选MSE | 相对A的差 [95%区间] | 相对A变化% | 相对D的差 [95%区间] | 相对D变化% |',
'|---|---:|---:|---:|---|---:|---|---:|']
for name in methods:
    a=comparison(name,'all_budgets','candidate_mse');d=comparison(name,'all_budgets','candidate_mse','D_saved_gate')
    lines.append(f"| {labels[name]} | {f(training[name]['data_mse'])} | {f(training[name]['regularization_penalty'])} | {f(metric(name,'all_budgets','candidate_mse')['value'])} | {ci(a)} | {f(a['relative_difference_percent'])} | {ci(d)} | {f(d['relative_difference_percent'])} |")
lines+=['','完整相对变化的配对区间保存在 paired_comparisons.csv，包括每次 bootstrap 对照分母和有效抽样数。不同正则设置的总目标不用于直接比较优劣。','',
'| 方法 | 所选候选实际增益，预算<16 | 相对A差 [95%区间] | 相对D差 [95%区间] |',
'|---|---:|---|---|']
for name in methods:
    lines.append(f"| {labels[name]} | {f(metric(name,'selection_primary_budget_lt16','selected_actual_gain')['value'])} | {ci(comparison(name,'selection_primary_budget_lt16','selected_actual_gain'))} | {ci(comparison(name,'selection_primary_budget_lt16','selected_actual_gain','D_saved_gate'))} |")
lines+=['','A/B/D/原正则 E 的选证差在约10⁻⁹ nats量级，即使部分 percentile 区间略不含零，也不构成有实际意义的选证改善。','',
'## 预定预算与置信度分层','',
'下表各置信度层包含全部七预算；不是仅限预算<16的辅助主汇总。MSE差为方法减A，负值更好；实际增益差正值更好。预算16后的额外动作仅作诊断，不计为原最大16次读取策略表现。','',
'| 分层 | 状态/源运行/类别 | 总体权重 | C MSE差 [95%区间] | 零正则E MSE差 [95%区间] | C实际增益差 [95%区间] | 零正则E实际增益差 [95%区间] |',
'|---|---|---:|---|---|---|---|']
for r in coverage:
    s=r['stratum']
    if not (s.startswith('budget_') or s.startswith('q_')):continue
    lines.append(f"| {s} | {r['n_states']}/{r['n_sources']}/{r['n_classes']} | {f(r['state_weight_mass'])} | {ci(comparison('C_confidence',s,'candidate_mse'))} | {ci(comparison('E_zero_regularization',s,'candidate_mse'))} | {ci(comparison('C_confidence',s,'selected_actual_gain'))} | {ci(comparison('E_zero_regularization',s,'selected_actual_gain'))} |")
lines+=['','零正则 E 的总体误差增加约99.70%来自预算16层；高置信度层也承担主要误差增加。这是已保存分层结果的加权贡献分解，不是删除该层后的重新选解。预算<16时，其候选MSE差为 '+ci(comparison('E_zero_regularization','selection_primary_budget_lt16','candidate_mse'))+'，相对增加 '+f(comparison('E_zero_regularization','selection_primary_budget_lt16','candidate_mse')['relative_difference_percent'])+'%。','',
'C 的七个预算层 MSE 差区间均覆盖零，低置信度层没有显示留出改善。高置信度层出现约5.92×10⁻⁸ nats²增加，实际幅度极小。零正则 E 在预算12与16、高置信度层的 MSE 增加区间排除零。','',
'## alpha 训练与留出分布','',
'所有分位数按相应原类别/运行/状态权重计算。','',
'| 方法 | 数据 | 加权均值 | P10 | 中位数 | P90 | 最大值 |',
'|---|---|---:|---:|---:|---:|---:|']
for name in methods:
    tr=training[name]['alpha_distribution'];q=tr['weighted_quantiles'];ev=alpha(name)
    lines.append(f"| {labels[name]} | 训练 | {f(tr['weighted_mean'])} | {f(q['0.1'])} | {f(q['0.5'])} | {f(q['0.9'])} | {f(tr['max'])} |")
    lines.append(f"| {labels[name]} | 留出 | {f(ev['weighted_mean'])} | {f(ev['p10'])} | {f(ev['median'])} | {f(ev['p90'])} | {f(ev['max'])} |")
lines+=['','| 方法 | 全七预算改变选择的状态/源运行 | 预算<16改变选择的状态/源运行 | 预算<16改变选择的加权比例 |','|---|---|---|---:|']
for name in methods:
    a=next(r for r in changes if r['method']==name and r['scope']=='all_budgets' and r['reference']=='A_ccg')
    b=next(r for r in changes if r['method']==name and r['scope']=='budget_lt16' and r['reference']=='A_ccg')
    lines.append(f"| {labels[name]} | {a['changed_states']}/{a['changed_sources']} | {b['changed_states']}/{b['changed_sources']} | {f(b['changed_state_weight_fraction'])} |")
lines+=['','## 本轮能回答的问题','',
'1. 原正则的三个初始化都回到与保存门控数值等价的解。本次固定范围内，多初始化没有找到有实质改善的原正则训练解。零正则则获得更低训练数据MSE。',
'2. 去除正则后参数/alpha分布明显变化，训练误差下降，留出候选误差增加，提示正则对这些状态依赖解的拟合与稳定性有实质作用。不能仅因原解末端正则项很小就断定它没有约束作用。',
'3. 置信度分段的训练改善未延续到开发留出；七特征原正则仍与CCG接近，零正则版本在全预算MSE上恶化。预设主要比较未支持可泛化收益。',
'4. 本轮没有观察到可靠的选证增益。原正则门控与CCG数值上近似等效；分段与零正则的收益仅体现在训练拟合。零正则的留出损失尤其集中在预算16、高置信度状态。',
'',
'以上是本次固定候选、固定掩码、278条开发留出运行下的观察。过拟合、训练与部署特征分布差异或稀疏尾部支持均可能解释零正则失稳，但本轮未开展独立因果对照，不能将其中任一原因作为已证实结论。本轮不扩大搜索，不修改论文或算法。','',
'## 运行与数值核查','',
f"主评价耗时 {summary['elapsed_seconds']:.2f} 秒，本机 CPU，线程上限请求为2。冻结旧q状态的实现一致性最大绝对误差 {summary['q_identity_max_abs_error']:.3g}；原CCG评分与共享H外层q评分一致性最大误差 {summary['ccg_scorer_identity_max_abs_error']:.3g}。",
'','命令与输入输出说明见本目录 README.md；独立复算核查见 ../audit。']
(HERE/'结果解释_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
assert before=={str(p):sha(p) for p in paths}
(HERE/'postprocessing_manifest.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(__file__),'input_hashes_unchanged':True,'inputs':before,
    'no_new_fitting_or_evaluation':True,'error_contributions':'descriptive decomposition of prespecified strata; no sample exclusion'},ensure_ascii=False,indent=2),encoding='utf-8')
print('Saved descriptive report and selection/contribution counts from frozen outputs only.')
