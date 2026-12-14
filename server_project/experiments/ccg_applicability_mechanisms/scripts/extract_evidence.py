"""Read completed MECH-001 outputs; materialize compact, auditable report tables.

Run on the experiment server only. No model fitting or policy changes.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    out = root / 'docs' / 'evidence_tables.json'
    if out.exists():
        raise FileExistsError(out)
    a = root / 'analysis/mechanisms'
    def rows(name):
        with (a / name).open() as f:
            return list(csv.DictReader(f))
    def primary(x):
        return x['scope'] == ('low_budget_t_lt_4' if x['dataset'].startswith('hydraulic') else 'all_states')
    metrics = rows('metrics.csv')
    pairs = rows('paired_comparisons.csv')
    report = {
        'scope': 'Exploratory; output extraction only; no new selection or training',
        'primary_metrics': [x for x in metrics if primary(x)],
        'primary_pairs': [x for x in pairs if primary(x)],
        'primary_diagnostics': [x for x in rows('state_diagnostics.csv') if primary(x)],
        'support_mean_sd': [x for x in rows('support_mean_sd.csv') if primary(x)],
        'support_pairs': [x for x in rows('support_paired_comparisons.csv') if primary(x)],
        'support_decomposition': [x for x in rows('support_variance_decomposition.csv') if primary(x)],
        'stratum_coverage': [x for x in rows('stratum_coverage.csv') if x['scope'].startswith(('ess_', 'q_'))],
        'ess_ccg_vs_global_and_k0': [x for x in pairs if x['scope'].startswith('ess_') and x['left'] == 'ccg' and x['right'] in ('global','ccg_k0') and x['metric'] in ('candidate_mse','selected_gain')],
        'hydraulic_first_action': [], 'hydraulic_eig_precision': [],
        'runtime': [],
    }
    channels = ['PS1','PS2','PS3','PS4','PS5','PS6','EPS1','FS1','FS2','TS1','TS2','TS3','TS4','VS1']
    for path in sorted((root/'states').glob('*.npz')):
        meta = json.loads(path.with_suffix('.json').read_text())
        report['runtime'].append({'dataset':path.stem,'seconds':meta.get('runtime_seconds'), 'status':meta.get('status')})
        if not path.stem.startswith('hydraulic_'):
            continue
        z = np.load(path)
        i = np.flatnonzero(z['budget']==0)[0]
        report['hydraulic_first_action'].append({'dataset':path.stem,'channels':{str(m):channels[int(np.argmax(z['scores'][i,:,j]))] for j,m in enumerate(z['methods'])}})
        records = meta['eig_precision']['records']
        p = {'dataset':path.stem,'states':len(records),
             'max_abs_higher_q':max(x['maximum_higher_q_absolute_difference'] for x in records),
             'max_abs_new_scramble':max(x['maximum_independent_seed_absolute_difference'] for x in records),
             'higher_q_action_disagreements':sum(x['baseline_action']!=x['higher_q_action'] for x in records),
             'new_scramble_action_disagreements':sum(x['baseline_action']!=x['independent_seed_action'] for x in records),
             't0_actions_stable':all(x['baseline_action']==x['higher_q_action']==x['independent_seed_action'] for x in records if x['budget']==0),
             'disagreement_details':[]}
        for x in records:
            if x['baseline_action']==x['higher_q_action']==x['independent_seed_action']:
                continue
            v=np.asarray(x['baseline_8192']); top=np.sort(v)[-2:]
            p['disagreement_details'].append({'source_id':x['source_id'],'budget':x['budget'],'baseline_max':float(top[-1]),'baseline_top_gap':float(top[-1]-top[-2]) if len(top)>1 else None,
                                             'baseline_action':x['baseline_action'],'higher_q_action':x['higher_q_action'],'independent_seed_action':x['independent_seed_action']})
        report['hydraulic_eig_precision'].append(p)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n',encoding='utf-8')
    lines=['# MECH-001 compact evidence tables','','All results are exploratory. Difference = left minus right; MSE lower, selected gain higher.','']
    columns=['dataset','left','right','metric','difference','ci_low','ci_high']
    lines += ['|'+'|'.join(columns)+'|','|'+'|'.join(['---']*len(columns))+'|']
    for x in report['primary_pairs']:
        if x['metric'] not in ('candidate_mse','centered_error_mse','selected_gain','selection_regret'):
            continue
        lines.append('|'+'|'.join(x[k] for k in columns)+'|')
    (root/'docs/evidence_tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','evidence':str(out),'eig_precision':report['hydraulic_eig_precision'],'runtime':report['runtime']}))


if __name__=='__main__':
    main()
