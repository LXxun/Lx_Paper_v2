"""Exploratory diagnostics of frozen EXP-012 TEP gate; no fitting or source mutation.

Run from any directory with NumPy available: python -B analyze_gate.py.
Outputs are exclusively written beside this script. Definitions are fixed in
protocol.json before reading numerical input arrays. No sample is removed.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SNAP12 = ROOT / 'outputs/sci_minimal/results/reliability_decision_exp012_snapshot'
EXP12 = SNAP12 / 'outputs/reliability_decision_exp012/experiment'
EXP13 = ROOT / 'outputs/sci_minimal/results/reliability_decision_exp013_snapshot/outputs/reliability_decision_exp013/experiment'
TRAIN = EXP12 / 'training/tep'


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csvwrite(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def manifest(paths):
    return [{'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in paths]


def wquantile(x, w, quantiles):
    ix = np.argsort(x, kind='stable')
    x, w = x[ix], w[ix]
    cumulative = np.cumsum(w) / w.sum()
    return x[np.minimum(np.searchsorted(cumulative, quantiles, side='left'), len(x) - 1)]


def weighted_auc(x, group, w):
    """P(feature_positive > feature_negative) + .5 P(tie), exact weighted ranks."""
    ix = np.argsort(x, kind='stable')
    xs, gs, ws = x[ix], group[ix], w[ix]
    starts = np.r_[0, np.flatnonzero(np.diff(xs)) + 1]
    wp = np.add.reduceat(ws * gs, starts)
    wn = np.add.reduceat(ws * ~gs, starts)
    below = np.cumsum(wn) - wn
    return float(np.sum(wp * (below + .5 * wn)) / (wp.sum() * wn.sum()))


def main():
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    protocol = {
        'status': 'exploratory; no retraining, model selection, or held-out outcome evaluation',
        'source': 'local frozen EXP-012 and EXP-013 snapshots; no server connection',
        'preserved': 'all 8099 states, original class/run/state training weights and candidate masks',
        'definitions': {'d': 'GNN-Gq', 'e': 'Gq-Delta', 'a': 'candidate mean d^2',
                        'b': 'candidate mean e*d', 'c': 'candidate mean e^2',
                        'global': 'A=sum(w*a), B=sum(w*b), C=sum(w*c)',
                        'alpha_constant': 'clip(-B/A,0,1); if A=0 objective flat, report null'},
        'strata': {'budget': 'original 0,1,2,4,8,12,16', 'fault': 'labels+1, as original TEP fault_id mapping',
                   'q_max': '[0,.5),[.5,.8),[.8,.95),[.95,1]'},
        'positive_negative_B': 'report both signed state-level and signed candidate-level contributions',
        'concentration': 'top ceil(1%*8099), ceil(5%*8099) independently ranked by weighted a, c, a+2b+c; stable original-index tie-break',
        'beneficial_primary': 'b<0: realized training MSE decreases infinitesimally from alpha=0',
        'beneficial_secondary': 'a+2b<0: pure neighbor has lower realized candidate MSE than q',
        'features': 'seven saved raw features; weighted quantiles, standardized mean differences, exact weighted AUC with ties .5, histogram overlap',
        'overlap_definition': '10 pooled weighted-quantile bins; consolidate tied boundaries; sum min(group-normalized histogram probabilities)',
        'scope_of_features': 'descriptive in-sample associations only; no classifier fit, no p-values, no generalization claim',
        'supplementary_feature_check': 'budget>0 only; added after identifying analytically null budget0 floating-point b signs, not a changed primary population or new evidence',
    }
    dump('protocol.json', protocol)
    input_paths = [TRAIN / x for x in ('states.npz', 'model.json', 'fit_diagnostics.json', 'audit.json')]
    input_paths += [EXP12 / 'configuration_frozen_before_run.json', EXP12 / 'tep/validation/joint_gate.npz',
                    EXP13 / 'tep/confirmation/joint_gate.npz',
                    SNAP12 / 'scripts/reliability_decision_core.py', SNAP12 / 'scripts/run_decision_exp012.py',
                    ROOT / 'outputs/sci_minimal/scripts/reliability_decision_core.py',
                    ROOT / 'outputs/sci_minimal/scripts/run_decision_exp012.py',
                    ROOT / 'research_notes/reliability_decision_exp012/protocol.md']
    before = manifest(input_paths)
    dump('input_manifest_before.json', before)
    with np.load(TRAIN / 'states.npz') as src:
        s = {k: src[k] for k in src.files}
    model = json.loads((TRAIN / 'model.json').read_text(encoding='utf-8'))
    fit = json.loads((TRAIN / 'fit_diagnostics.json').read_text(encoding='utf-8'))
    w, mask = s['training_weight'], s['candidate_mask']
    n, dimensions = mask.shape
    counts = mask.sum(axis=1)
    d, e = np.where(mask, s['GNN'] - s['Gq'], 0.), np.where(mask, s['Gq'] - s['Delta'], 0.)
    a, b, c = (np.sum(v, axis=1) / counts for v in (d*d, e*d, e*e))
    nn = a + 2*b + c
    alpha_state = np.clip(np.divide(-b,a,out=np.zeros(n),where=a>0),0,1)
    realized_state_reduction = -(a*alpha_state**2+2*b*alpha_state)
    A, B, C = (float(w @ v) for v in (a, b, c))
    alpha_opt = float(np.clip(-B / A, 0., 1.)) if A > 0 else None
    z = (s['features_raw'] - model['feature_mean']) / model['feature_scale']
    slopes = np.array(model['gates']['joint_gate']['slopes'])
    logits = model['gates']['joint_gate']['intercept'] + z @ slopes
    alpha = 1 / (1 + np.exp(-logits))
    gate_mse_state = a * alpha**2 + 2*b*alpha + c
    gate_mse = float(w @ gate_mse_state)
    penalty = float(model['slope_l2'] / 2 * (slopes @ slopes))
    candidate_w = w[:, None] / counts[:, None]
    candidate_b = candidate_w * e*d
    denominator_b_abs = float(np.sum(np.abs(w*b)))
    q_conf = s['q'].max(axis=1)
    fault_id = s['labels'] + 1

    def summary(name, level, select):
        ws = float(w[select].sum())
        Ac, Bc, Cc = (float(w[select] @ v[select]) for v in (a, b, c))
        Bpositive = float(np.sum(np.maximum(w[select]*b[select], 0)))
        Bnegative = float(np.sum(np.minimum(w[select]*b[select], 0)))
        bcand = candidate_b[select]
        ans = {'stratum': name, 'level': str(level), 'states': int(select.sum()),
               'state_share': float(select.mean()), 'weight_share': ws,
               'A_global_contribution': Ac, 'A_share': Ac/A if A else None,
               'B_global_contribution': Bc, 'B_positive_state_contribution': Bpositive,
               'B_negative_state_contribution': Bnegative,
               'B_absolute_state_share': (Bpositive-Bnegative)/denominator_b_abs,
               'B_positive_candidate_contribution': float(np.maximum(bcand, 0).sum()),
               'B_negative_candidate_contribution': float(np.minimum(bcand, 0).sum()),
               'C_global_contribution': Cc, 'C_share': Cc/C,
               'neighbor_mse_global_contribution': float(w[select] @ nn[select]),
               'saved_gate_mse_global_contribution': float(w[select] @ gate_mse_state[select]),
               'A_within': Ac/ws if ws else None, 'B_within': Bc/ws if ws else None,
               'C_within': Cc/ws if ws else None,
               'alpha_constant_unclipped': -Bc/Ac if Ac>0 else None,
               'alpha_constant_clipped': float(np.clip(-Bc/Ac, 0, 1)) if Ac>0 else None,
               'flat_objective_A_zero': Ac == 0,
               'numerically_unidentified_empty_budget': name == 'budget' and str(level) == '0',
               'negative_derivative_weight_share_within': float(w[select & (b<0)].sum()/ws) if ws else None,
               'pure_neighbor_better_weight_share_within': float(w[select & (a+2*b<0)].sum()/ws) if ws else None}
        return ans

    rows = [summary('all', 'all', np.ones(n, dtype=bool))]
    for v in np.unique(s['budget']):
        rows.append(summary('budget', int(v), s['budget'] == v))
    for v in np.unique(fault_id):
        rows.append(summary('fault_id', int(v), fault_id == v))
    bins = [0, .5, .8, .95, 1.]
    for k, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        rows.append(summary('max_q', f'[{lo},{hi}{"]" if k==3 else ")"}',
                            (q_conf>=lo) & ((q_conf<=hi) if k==3 else (q_conf<hi))))
    csvwrite('strata.csv', rows)
    dump('strata.json', rows)
    perstate = [{'state_index': i, 'source_row': int(s['source_row'][i]), 'fold_id': int(s['fold_id'][i]),
                 'fault_id': int(fault_id[i]), 'budget': int(s['budget'][i]), 'candidate_count': int(counts[i]),
                 'weight': float(w[i]), 'max_q': float(q_conf[i]), 'a': float(a[i]), 'b': float(b[i]),
                 'c': float(c[i]), 'neighbor_mse': float(nn[i]), 'saved_gate_alpha': float(alpha[i]),
                 'alpha_state_oracle_clipped': float(alpha_state[i]),
                 'realized_maximal_mse_reduction': float(realized_state_reduction[i]),
                 'negative_derivative': bool(b[i]<0), 'pure_neighbor_better': bool(a[i]+2*b[i]<0),
                 **{name: float(s['features_raw'][i,j]) for j,name in enumerate(model['feature_names'])}}
                for i in range(n)]
    csvwrite('per_state.csv', perstate)
    np.savez_compressed(OUT / 'per_state.npz', a=a,b=b,c=c,training_weight=w,source_row=s['source_row'],
                        fault_id=fault_id,budget=s['budget'],max_q=q_conf,features_raw=s['features_raw'],
                        candidate_mask=mask,gate_alpha=alpha,alpha_state_oracle_clipped=alpha_state,
                        realized_maximal_mse_reduction=realized_state_reduction)

    contributions = {'curvature_A': candidate_w*d*d, 'q_error_C': candidate_w*e*e,
                     'neighbor_error': candidate_w*(e+d)**2}
    concentration, concentration_groups, selected_rows, channel_rows = [], [], [], []
    for metric, contributions_array in contributions.items():
        state_contrib = contributions_array.sum(axis=1)
        total = float(state_contrib.sum())
        order = np.argsort(-state_contrib, kind='stable')
        channel_contrib = contributions_array.sum(axis=0)
        channel_order = np.argsort(-channel_contrib, kind='stable')
        for rank, j in enumerate(channel_order, 1):
            channel_rows.append({'metric':metric, 'channel_index_zero_based':int(j),
                                 'channel_name':f'measurement_{j+1}', 'rank':rank,
                                 'contribution':float(channel_contrib[j]), 'share':float(channel_contrib[j]/total)})
        for fraction in (.01, .05):
            k = math.ceil(n*fraction)
            ix = order[:k]
            total_selected = float(state_contrib[ix].sum())
            concentration.append({'metric':metric, 'fraction':fraction, 'states':k,
                                  'unique_sources':int(len(np.unique(s['source_row'][ix]))),
                                  'actual_state_share':k/n,'weight_share':float(w[ix].sum()),
                                  'contribution':total_selected,'contribution_share':total_selected/total,
                                  'smallest_included_state_contribution':float(state_contrib[ix[-1]])})
            for rank,i in enumerate(ix,1):
                selected_rows.append({'metric':metric,'fraction':fraction,'rank':rank,
                                      'state_index':int(i),'source_row':int(s['source_row'][i]),
                                      'fault_id':int(fault_id[i]),'budget':int(s['budget'][i]),
                                      'contribution':float(state_contrib[i]), 'training_weight':float(w[i])})
            for group_name, group_values in [('budget',s['budget']),('fault_id',fault_id)]:
                for v in np.unique(group_values[ix]):
                    part = ix[group_values[ix] == v]
                    concentration_groups.append({'metric':metric,'fraction':fraction,'group':group_name,
                                                 'level':int(v), 'selected_states':int(len(part)),
                                                 'training_weight':float(w[part].sum()),
                                                 'contribution':float(state_contrib[part].sum()),
                                                 'share_of_selected_contribution':float(state_contrib[part].sum()/total_selected),
                                                 'share_of_global_contribution':float(state_contrib[part].sum()/total)})
            selected_channel = contributions_array[ix].sum(axis=0)
            for j in range(dimensions):
                concentration_groups.append({'metric':metric,'fraction':fraction,'group':'candidate_channel',
                                             'level':j+1,'selected_states':int(mask[ix,j].sum()),
                                             'training_weight':float(w[ix][mask[ix,j]].sum()),
                                             'contribution':float(selected_channel[j]),
                                             'share_of_selected_contribution':float(selected_channel[j]/total_selected),
                                             'share_of_global_contribution':float(selected_channel[j]/total)})
    csvwrite('concentration.csv', concentration)
    csvwrite('concentration_by_group.csv', concentration_groups)
    csvwrite('concentration_selected_states.csv', selected_rows)
    csvwrite('candidate_channel_contributions.csv', channel_rows)
    feature_rows, feature_groups, group_summary = [], [], []
    for group_name, group in [('negative_derivative_b_lt_0',b<0), ('pure_neighbor_better_a_plus_2b_lt_0',a+2*b<0)]:
        group_summary.append({'definition':group_name,'positive_states':int(group.sum()),'negative_states':int((~group).sum()),
                              'positive_weight':float(w[group].sum()),'negative_weight':float(w[~group].sum()),
                              'realized_reduction_global_contribution':float(w[group]@realized_state_reduction[group]),
                              'realized_reduction_conditional_mean':float(w[group]@realized_state_reduction[group]/w[group].sum()),
                              'realized_reduction_conditional_p10_median_p90':wquantile(realized_state_reduction[group],w[group],[.1,.5,.9]).tolist()})
        for j,feature in enumerate(model['feature_names']):
            x = s['features_raw'][:,j]
            means, variances = [],[]
            for positive,sel in [(True,group),(False,~group)]:
                wg = w[sel]/w[sel].sum()
                mean = float(wg @ x[sel])
                var = float(wg @ ((x[sel]-mean)**2))
                qs = wquantile(x[sel],w[sel],[.1,.25,.5,.75,.9])
                feature_groups.append({'definition':group_name,'feature':feature,'beneficial':positive,
                                       'mean':mean,'std':math.sqrt(var),'p10':qs[0],'p25':qs[1],
                                       'p50':qs[2],'p75':qs[3],'p90':qs[4]})
                means.append(mean); variances.append(var)
            edges = np.unique(wquantile(x,w,np.arange(.1,1,.1)))
            edges = np.r_[-np.inf,edges,np.inf]
            hp = np.histogram(x[group],bins=edges,weights=w[group])[0]/w[group].sum()
            hn = np.histogram(x[~group],bins=edges,weights=w[~group])[0]/w[~group].sum()
            pooled = math.sqrt(.5*sum(variances))
            auc = weighted_auc(x,group,w)
            feature_rows.append({'definition':group_name,'feature':feature,'mean_beneficial':means[0],
                                 'mean_other':means[1], 'standardized_mean_difference':(means[0]-means[1])/pooled if pooled else None,
                                 'weighted_auc_increasing':auc,'weighted_auc_best_orientation':max(auc,1-auc),
                                 'histogram_overlap':float(np.minimum(hp,hn).sum()),'histogram_bins':len(hp)})
    csvwrite('feature_contrasts.csv', feature_rows)
    csvwrite('feature_group_quantiles.csv', feature_groups)
    dump('beneficial_group_summary.json', group_summary)

    # Supplementary check: exact budget0 is analytically q==pNN; rounding can
    # give a sign to b without an identifiable gain direction. Keep every state
    # in all primary outputs, and show observed-state feature comparisons too.
    supplementary_rows, supplementary_groups = [], []
    observed = s['budget'] > 0
    for group_name,full_group in [('negative_derivative_b_lt_0',b<0), ('pure_neighbor_better_a_plus_2b_lt_0',a+2*b<0)]:
        ww,group = w[observed],full_group[observed]
        supplementary_groups.append({'definition':group_name,'states':int(observed.sum()),'beneficial_states':int(group.sum()),
                                     'beneficial_weight_within_nonempty':float(ww[group].sum()/ww.sum())})
        for j,feature in enumerate(model['feature_names']):
            xx = s['features_raw'][observed,j]
            means,variances,quantiles = [],[],[]
            for sel in [group,~group]:
                wg = ww[sel]/ww[sel].sum()
                mean = float(wg@xx[sel]); var = float(wg@(xx[sel]-mean)**2)
                means.append(mean);variances.append(var)
                quantiles.append(wquantile(xx[sel],ww[sel],[.1,.25,.5,.75,.9]).tolist())
            edges=np.r_[-np.inf,np.unique(wquantile(xx,ww,np.arange(.1,1,.1))),np.inf]
            hp=np.histogram(xx[group],bins=edges,weights=ww[group])[0]/ww[group].sum()
            hn=np.histogram(xx[~group],bins=edges,weights=ww[~group])[0]/ww[~group].sum()
            auc=weighted_auc(xx,group,ww)
            supplementary_rows.append({'scope':'supplementary_budget_gt_0','definition':group_name,'feature':feature,
                                       'mean_beneficial':means[0],'mean_other':means[1],
                                       'standardized_mean_difference':(means[0]-means[1])/math.sqrt(.5*sum(variances)),
                                       'weighted_auc_increasing':auc,'weighted_auc_best_orientation':max(auc,1-auc),
                                       'histogram_overlap':float(np.minimum(hp,hn).sum()),'histogram_bins':len(hp),
                                       'beneficial_p10_p25_median_p75_p90':json.dumps(quantiles[0]),
                                       'other_p10_p25_median_p75_p90':json.dumps(quantiles[1])})
    csvwrite('feature_contrasts_nonempty_supplementary.csv',supplementary_rows)
    dump('beneficial_nonempty_supplementary.json',supplementary_groups)

    distributions = {}
    for name,values,weights in [('training',alpha,w),
                               ('validation',np.load(EXP12/'tep/validation/joint_gate.npz')['mixture_alpha_0_to_15'].reshape(-1),None),
                               ('EXP013_confirmation',np.load(EXP13/'tep/confirmation/joint_gate.npz')['mixture_alpha_0_to_15'].reshape(-1),None)]:
        ww = np.ones(len(values))/len(values) if weights is None else weights
        quantiles = wquantile(values,ww,[0,.1,.5,.9,1])
        distributions[name] = {'states':len(values),'weighted_mean':float(ww@values),'unweighted_mean':float(values.mean()),
                               'min':float(quantiles[0]),'p10':float(quantiles[1]),'median':float(quantiles[2]),
                               'p90':float(quantiles[3]),'max':float(quantiles[4]),'fraction_below_1e_minus_5':float(np.mean(values<1e-5)),
                               'state_scope':'all saved prefixes 0..15, including states after an optional stop' if weights is None else 'all training mask budgets'}
    checks = {}
    def check(name,value,target,atol=1e-10):
        np.testing.assert_allclose(value,target,atol=atol,rtol=1e-10)
        checks[name] = {'value':float(value),'target':float(target),'absolute_error':float(abs(value-target))}
    check('weight_sum',w.sum(),1)
    check('C_matches_saved_q_MSE',C,fit['methods']['q']['candidate_mse'])
    check('neighbor_MSE_matches_saved',float(w@nn),fit['methods']['neighbor']['candidate_mse'])
    check('gate_MSE_matches_saved',gate_mse,fit['methods']['joint_gate']['candidate_mse'])
    check('closed_form_alpha_matches_saved',alpha_opt,model['joint_global_alpha'],1e-14)
    check('A_matches_saved',A,model['optimization']['joint_global']['quadratic_coefficient'])
    check('B_matches_saved',B,model['optimization']['joint_global']['linear_half_coefficient'])
    check('total_objective_matches_saved',gate_mse/model['s2']+penalty,model['optimization']['joint_gate']['final_objective'])
    check('s2_recomputed',float(w@(np.where(mask,s['Delta']**2,0).sum(axis=1)/counts)),model['s2'])
    for family in ['budget','fault_id','max_q']:
        rs = [r for r in rows if r['stratum']==family]
        for field,target in [('weight_share',1),('A_global_contribution',A),('B_global_contribution',B),('C_global_contribution',C)]:
            check(f'{family}_{field}_conservation',sum(r[field] for r in rs),target)
    assert np.array_equal(mask,~s['mask'])
    assert np.array_equal(s['mask'].sum(1),s['budget'])
    for source in np.unique(s['source_row']):
        assert np.array_equal(np.sort(s['budget'][s['source_row']==source]),[0,1,2,4,8,12,16])
    class_weights = [float(w[s['labels']==label].sum()) for label in np.unique(s['labels'])]
    np.testing.assert_allclose(class_weights,1/28)
    for source_name in ['reliability_decision_core.py','run_decision_exp012.py']:
        assert sha(SNAP12/'scripts'/source_name)==sha(ROOT/'outputs/sci_minimal/scripts'/source_name)
    after = manifest(input_paths)
    dump('input_manifest_after.json',after)
    assert before == after, 'An input changed during analysis'
    result = {'exploratory':True,'no_training_performed':True,'n_states':n,'n_sources':int(len(np.unique(s['source_row']))),
              'A':A,'B':B,'C':C,'alpha_constant_unclipped':-B/A,'alpha_constant_clipped':alpha_opt,
              'global_constant_MSE':A*alpha_opt**2+2*B*alpha_opt+C,'saved_gate_MSE':gate_mse,
              'neighbor_MSE':float(w@nn),'saved_gate_normalized_data_loss':gate_mse/model['s2'],
              'realized_state_oracle_mse_reduction':float(w@realized_state_reduction),
              'realized_state_oracle_remaining_MSE':float(C-w@realized_state_reduction),
              'realized_state_oracle_uses_training_outcomes_not_a_deployable_rule':True,
              'slope_L2_penalty':penalty,'slope_L2_norm':float(np.linalg.norm(slopes)),
              'optimization':model['optimization']['joint_gate'],'alpha_distributions':distributions,
              'beneficial_groups':group_summary,'concentration':concentration,
              'near_zero_b_weights':{str(t):float(w[np.abs(b)<=t].sum()) for t in [0.,1e-12,1e-8,1e-6]},
              'budget_zero_numerical_null':{'states':int((~observed).sum()),'max_abs_GNN_minus_Gq':float(np.max(np.abs(d[~observed]))),
                                            'max_abs_q_minus_neighbor':float(np.max(np.abs(s['q'][~observed]-s['r'][~observed]))),
                                            'max_state_realized_reduction':float(np.max(realized_state_reduction[~observed])),
                                            'negative_derivative_state_fraction':float(np.mean(b[~observed]<0)),
                                            'note':'analytic empty-state q and pNN are uniform; formal clipped optimum is numerically unidentified'},
              'checks':checks,'inputs_unchanged':before==after,
              'runtime_seconds':time.perf_counter()-start,'started_utc':started,'finished_utc':datetime.now(timezone.utc).isoformat(),
              'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'executable':sys.executable,'device':'CPU'},
              'script_sha256':sha(Path(__file__).resolve())}
    dump('summary.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
