#!/usr/bin/env python3
"""Render frozen, previously computed results into manuscript tables.

No fitting, inference, bootstrap or experimental statistic is run here.
Inputs are the copied full-precision server outputs in figure_data/new_experiments.
"""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'figure_data' / 'new_experiments'
OUT = ROOT / 'tables'

def read(path):
    return json.loads((DATA/path).read_text(encoding='utf-8-sig'))

def one(rows, **match):
    selected = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    assert len(selected) == 1, (match, len(selected))
    return selected[0]

def number(x, digits=4, signed=False):
    return f'{float(x):+.{digits}f}' if signed else f'{float(x):.{digits}f}'

def interval(row, prefix='', digits=4):
    return r'$['+number(row[prefix+'ci_low'], digits)+', '+number(row[prefix+'ci_high'], digits)+']$'

def estimate_interval(row, prefix='', digits=4):
    return r'$'+number(row['difference'], digits, True)+r'$ '+interval(row, prefix, digits)

def sci(x):
    v = float(x)
    if abs(v) < 1000:
        return number(v, 2)
    mantissa, exponent = f'{v:.4e}'.split('e')
    return '$'+mantissa+r'\!\times\!10^{'+str(int(exponent))+'}$'

def write(name, text):
    (OUT/name).write_text(text.rstrip()+'\n', encoding='utf-8')

def begin(caption, label, cols):
    return [r'\begin{table}[!htbp]',r'\centering',r'\small',
            r'\setlength{\tabcolsep}{4pt}',r'\caption{'+caption+'}',
            r'\label{'+label+'}',r'\begin{tabular}{@{}'+cols+'@{}}',r'\toprule']

def end(lines, note=None):
    lines += [r'\bottomrule',r'\end{tabular}']
    if note:
        lines += [r'\par\smallskip',r'\begin{minipage}{\linewidth}\footnotesize '+note+r'\end{minipage}']
    lines += [r'\end{table}']
    return '\n'.join(lines)

fresh = read('dgr004/fresh_full_precision_results.json')
evaluation = read('dgr004/evaluation_full_precision_results.json')
mechanisms = read('mech001/evidence_tables.json')
conditions = read('cond001/compact_results.json')
selection = read('dgr004/selection_lock.json')

metrics = [
    ('candidate_MSE','decision_t_lt_16',r'Candidate MSE (nats$^2$)',6),
    ('selected_realized_gain','decision_t_lt_16',r'Selected realized gain (nats)',6),
    ('BAC_AUC','budgets_0_1_2_4_8',r'Low-budget BAC-AUC (\%)',4),
    ('BAC_AUC','all_budgets_0_to_16',r'Full 0--16 BAC-AUC (\%)',4),
]

lines = begin('Stable direct-regression comparison on 560 new same-condition TEP runs (Run141--160). Candidate metrics use the shared decision states $t<16$; BAC-AUC evaluates each policy\'s own acquisition trajectory.', 'tab:stable-gain','lrrr')
lines += [r'Metric & CCG & Global OOF & Stable regression \\',r'\midrule']
for metric, scope, label, digits in metrics:
    vals = [one(fresh['metrics'],method=m,metric=metric,scope=scope)['value'] for m in ['CCG','Global_OOF','DGR_seed_mean']]
    lines.append(label+' & '+' & '.join(number(x,digits) for x in vals)+r' \\')
lines += [r'\midrule',r'\multicolumn{4}{@{}l}{CCG minus stable regression: paired differences and 95\% intervals} \\']
for metric, scope, label, digits in metrics:
    row = one(fresh['paired_comparisons'],left='CCG',right='DGR_seed_mean',metric=metric,scope=scope)
    if metric == 'BAC_AUC':
        label = label.replace(r'(\%)', '(pp)')
    lines.append(label+r' & \multicolumn{3}{r}{'+estimate_interval(row,'seed_source_',digits)+r'} \\')
write('tab_stable_gain.tex',end(lines,r'Stable regression is the mean of five separately deployed models, not an ensemble. Intervals jointly resample class-stratified source runs and model seeds (2,000 replicates). The prespecified primary endpoint is low-budget BAC-AUC; shared-state metrics and full-budget area are auxiliary.'))

lines = begin('Frozen-model transfer to two prespecified TEP conditions. Low-budget BAC-AUC uses budgets $[0,1,2,4,8]$ and is normalized by eight.', 'tab:new-conditions','lrrr')
lines += [r'Condition & Runs & CCG (\%) & Stable regression (\%) \\',r'\midrule']
names = [('mode1_mag50',r'Mode 1, 50\% magnitude'),('mode2_mag100',r'Mode 2, 100\% magnitude')]
for name,label in names:
    d = conditions['conditions'][name]
    vals = [one(d['metrics'],method=m,metric='BAC_AUC',scope='budgets_0_1_2_4_8')['value'] for m in ['CCG','DGR_seed_mean']]
    lines.append(label+' & '+str(d['boundary']['included'])+' & '+' & '.join(number(v) for v in vals)+r' \\')
lines += [r'\midrule',r'\multicolumn{4}{@{}l}{CCG minus stable regression (percentage points; source + seed 95\% CI)} \\']
for name,label in names:
    lines.append(label+r' & \multicolumn{3}{r}{'+estimate_interval(conditions['conditions'][name]['primary'],'seed_source_',5)+r'} \\')
lines += [r'\midrule',r'\multicolumn{4}{@{}l}{Common frozen diagnostic endpoint with all 41 channels} \\',r'Condition & & BAC (\%) & NLL (nats) \\']
for name,label in names:
    d = conditions['conditions'][name]['full_diagnostician_endpoint']
    lines.append(label+' & & '+number(d['BAC_percent'])+' & '+sci(d['NLL_nats'])+r' \\')
write('tab_new_conditions.tex',end(lines,r'All diagnostic parameters, references and five regression checkpoints are frozen from Mode 1 at 100\% magnitude. Conditions are reported separately. The 41-channel endpoint checks diagnostic capacity and is not a budget-matched policy.'))

with (DATA/'dgr004/training_stability_summary.csv').open(encoding='utf-8-sig',newline='') as f:
    training = list(csv.DictReader(f))
lines = begin('Prespecified stability study: four configurations, each with five training seeds. Development MSE uses the 278-run selection set and the decision range $t<16$.', 'tab:stable-training','rrrrrr')
lines += [r'Learning rate & Dropout & Mean MSE & Seed SD & Best epoch & Stop epoch \\',r'\midrule']
for ranking in selection['ranking']:
    cfg = ranking['config']
    rows = [r for r in training if r['configuration']==cfg['id']]
    assert len(rows)==5 and all(r['stop_reason']=='development_patience' for r in rows)
    best = [int(r['selected_checkpoint_epoch']) for r in rows]
    stop = [int(r['epochs_executed']) for r in rows]
    line = (r'$10^{-3}$' if cfg['lr']==.001 else r'$3\times10^{-4}$')+' & '+number(cfg['dropout'],1)
    line += ' & '+number(ranking['mean_development_mse'],8)+' & '+number(ranking['sd_development_mse'],8)
    line += f' & {min(best)}--{max(best)} & {min(stop)}--{max(stop)}'+r' \\'
    lines.append(line)
write('tab_stable_training.tex',end(lines,r'The selected configuration is learning rate $10^{-3}$ and dropout 0.3. All 20 fits reached the development-patience stopping rule. Means and SDs are saved server outputs; epoch ranges summarize the corresponding logged fits. MSE is in nats$^2$.'))

lines = begin(r'Stable-regression contrasts in separate TEP cohorts. Differences are CCG minus the five-model mean, with paired source + model-seed 95\% intervals.', 'tab:stable-cohorts','lrr')
lines += [r'Metric & Run101--120 & Run141--160 \\',r'\midrule']
for metric,scope,label,digits in metrics:
    a=one(evaluation['paired_comparisons'],left='CCG',right='DGR_seed_mean',metric=metric,scope=scope)
    b=one(fresh['paired_comparisons'],left='CCG',right='DGR_seed_mean',metric=metric,scope=scope)
    short={'candidate_MSE':r'MSE (nats$^2$)','selected_realized_gain':'Selected gain (nats)'}.get(metric, 'Low-budget area (pp)' if scope=='budgets_0_1_2_4_8' else 'Full-budget area (pp)')
    lines.append(short+' & $'+number(a['difference'],digits,True)+'$ & $'+number(b['difference'],digits,True)+r'$ \\')
    lines.append(r'95\% CI & '+interval(a,'seed_source_',digits)+' & '+interval(b,'seed_source_',digits)+r' \\')
write('tab_stable_cohorts.tex',end(lines,r'Each cohort contains 560 sources. Run101--120 is a separate source-disjoint evaluation cohort previously used for other policies. Run141--160 is the new same-condition confirmation cohort and supplies the prespecified primary low-budget endpoint. No between-cohort improvement is calculated.'))

probe_specs=[
 ('hydraulic_macro_test','ccg','global','Four-task mean: CCG -- Global OOF'),
 ('hydraulic_macro_test','ccg','eig','Four-task mean: CCG -- EIG'),
 ('hydraulic_macro_test','ccg','knn','Four-task mean: CCG -- kNN'),
 ('hydraulic_macro_test','ccg','ccg_k0',r'Four-task mean: $\kappa=8$ -- $\kappa=0$'),
 ('hydraulic_cooler_test','ccg_deploy','ccg','Cooler: deployment likelihood -- CCG'),
]
lines=begin('Exploratory hydraulic mechanism contrasts on the 423 test cycles, using shared states $t=0,1,2,3$. Each row gives the named left-minus-right contrast.', 'tab:mechanism-probes','lrr')
lines += [r'Contrast & MSE difference (nats$^2$) & Selected gain difference (nats) \\',r'\midrule']
for dataset,left,right,label in probe_specs:
    a=one(mechanisms['primary_pairs'],dataset=dataset,scope='low_budget_t_lt_4',left=left,right=right,metric='candidate_mse')
    b=one(mechanisms['primary_pairs'],dataset=dataset,scope='low_budget_t_lt_4',left=left,right=right,metric='selected_gain')
    lines.append(r'\multicolumn{3}{@{}l}{'+label+r'} \\')
    lines.append('Difference & $'+number(a['difference'],5,True)+'$ & $'+number(b['difference'],6,True)+r'$ \\')
    lines.append(r'95\% CI & '+interval(a,'',5)+' & '+interval(b,'',6)+r' \\')
write('tab_mechanism_probes.tex',end(lines,r'Intervals use 2,000 paired resamples of the 63 proxy groups, synchronized across tasks; four-task means give each task equal weight. The deployment-likelihood probe changes only reference candidate likelihoods, retaining the diagnostic posterior, outer weights, kernel and shrinkage rules. These are shared-state probes, not new adaptive-policy evaluations.'))

lines=begin(r'Reference-support sensitivity with the diagnostic models frozen. The 25\% reference subset uses five prespecified subset seeds; the full reference bank is a single deterministic comparator.', 'tab:reference-support','lrrr')
lines += [r'Dataset/task & Full-bank MSE & 25\% MSE: mean $\pm$ SD & Selected-gain difference \\',r'\midrule']
support_specs=[('tep_fresh','all_states','TEP Run141--160'),('hydraulic_cooler_test','low_budget_t_lt_4','Hydraulic cooler'),('hydraulic_valve_test','low_budget_t_lt_4','Hydraulic valve'),('hydraulic_pump_test','low_budget_t_lt_4','Hydraulic pump'),('hydraulic_accumulator_test','low_budget_t_lt_4','Hydraulic accumulator')]
for dataset,scope,label in support_specs:
    full=one(mechanisms['primary_metrics'],dataset=dataset,scope=scope,method='ccg',metric='candidate_mse')
    sub=one(mechanisms['support_mean_sd'],dataset=dataset,scope=scope,family='ccg',fraction_percent='25',metric='candidate_mse')
    gain=one(mechanisms['support_pairs'],dataset=dataset,scope=scope,left='ccg_reference_25pct_seed_mean',right='ccg',metric='selected_gain')
    lines.append(label+' & '+number(full['value'],4)+' & $'+number(sub['mean'],4)+r'\pm'+number(sub['between_subset_seed_sd'],4)+'$ & $'+number(gain['difference'],6,True)+r'$ \\')
    lines.append(r'95\% CI for gain & & & '+interval(gain,'',6)+r' \\')
cooler50=one(mechanisms['support_mean_sd'],dataset='hydraulic_cooler_test',scope='low_budget_t_lt_4',family='ccg',fraction_percent='50',metric='candidate_mse')
note=r'MSE is in nats$^2$; gain differences are 25\% subset mean minus full-bank CCG, in nats. TEP uses $t<16$; hydraulic tasks use $t<4$. Reference-subset SD describes subset variability, not new diagnostic fits. Cooler behavior is nonmonotone: the 50\% subset MSE is $'+number(cooler50['mean'],4)+r'\pm'+number(cooler50['between_subset_seed_sd'],4)+r'$. Intervals use paired source/group resampling under the saved subset protocol.'
write('tab_reference_support.tex',end(lines,note))

lines=begin('Complete auxiliary acquisition endpoints in the two new TEP conditions. Stable regression averages the metrics of five separately deployed models.', 'tab:condition-details','lrrrrr')
labels={'CCG':'CCG','Global_OOF':'Global OOF','kNN':'kNN empirical gain','Plug_in_EIG':'Plug-in EIG','Posterior_separation':'Posterior separation','CCG_deploy':'Deployment-likelihood CCG','DGR_seed_mean':'Stable regression'}
for i,(name,label) in enumerate(names):
    d=conditions['conditions'][name]
    if i: lines.append(r'\midrule')
    lines += [r'\multicolumn{6}{@{}l}{'+label+', $N='+str(d['boundary']['included'])+r'$} \\',r'Method & Low BAC-AUC & BAC$_8$ & BAC$_{16}$ & NLL$_8$ & NLL$_{16}$ \\',r'\midrule']
    for method,display in labels.items():
        requests=[('BAC_AUC','budgets_0_1_2_4_8'),('BAC','budget_8'),('BAC','budget_16'),('NLL','budget_8'),('NLL','budget_16')]
        vals=[one(d['metrics'],method=method,metric=m,scope=s)['value'] for m,s in requests]
        formatted=[number(v,3) if j<3 else sci(v) for j,v in enumerate(vals)]
        lines.append(display+' & '+' & '.join(formatted)+r' \\')
write('tab_condition_details.tex',end(lines,r'BAC and normalized BAC-AUC are percentages; NLL is in nats. One read acquires one channel. Both conditions use the same Mode 1/100\% diagnostic and reference parameters without target adaptation. Mode 2 retains 557 of 560 preselected sources after three fixed-time-grid exclusions, without replacement. The all-41-channel diagnostic endpoints appear in Table~\ref{tab:new-conditions}.'))

table_names = ['tab_stable_gain.tex', 'tab_new_conditions.tex', 'tab_stable_training.tex',
               'tab_stable_cohorts.tex', 'tab_mechanism_probes.tex', 'tab_reference_support.tex',
               'tab_condition_details.tex']
manifest = read('source_manifest.json')
for item in manifest['files']:
    assert hashlib.sha256((ROOT/item['copy'].replace('\\', '/')).read_bytes()).hexdigest() == item['sha256']
(DATA/'table_manifest.json').write_text(json.dumps({
    'status':'PASS', 'scope':'Formatting frozen outputs only; no new experimental statistics',
    'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'copied_inputs_verified':len(manifest['files']),
    'tables_sha256':{name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in table_names},
    'confidence_intervals':'Saved full-precision intervals are rounded only for display; no resampling performed',
},indent=2)+'\n',encoding='utf-8')
print('Rendered seven tables from frozen full-precision outputs; no experimental recomputation.')
