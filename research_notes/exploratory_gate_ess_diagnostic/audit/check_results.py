"""Independent NumPy verification; imports no analysis/scoring implementation."""
from pathlib import Path
import csv
import hashlib
import json
from datetime import datetime, timezone
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIAG = HERE.parent
SCM = ROOT / 'outputs/sci_minimal/results/reliability_confirmation_v1_snapshot/outputs/reliability_confirmation_v1/scm'
TEP = ROOT / 'outputs/sci_minimal/results/reliability_decision_exp012_snapshot/outputs/reliability_decision_exp012/experiment/training/tep'


def jread(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def csvread(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check_close(a, b, atol=1e-12):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=atol, equal_nan=True)
    a, b = np.asarray(a), np.asarray(b)
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else 0.


def main():
    result = {'started_utc': datetime.now(timezone.utc).isoformat(), 'exploratory': True,
              'no_training': True, 'verification_implementation': 'independent NumPy formulas; no scorer or experiment code imported'}
    gate = DIAG / 'gate'
    z = np.load(TEP / 'states.npz')
    w = z['training_weight']
    mask = z['candidate_mask']
    d = z['GNN'] - z['Gq']
    e = z['Gq'] - z['Delta']
    # Deliberate rowwise evaluation rather than the analysis's vector aggregation.
    a = np.array([np.dot(di[mi], di[mi])/np.sum(mi) for di, mi in zip(d, mask)])
    b = np.array([np.dot(ei[mi], di[mi])/np.sum(mi) for ei, di, mi in zip(e, d, mask)])
    c = np.array([np.dot(ei[mi], ei[mi])/np.sum(mi) for ei, mi in zip(e, mask)])
    A, B, C = [float(np.dot(w, v)) for v in [a, b, c]]
    s = jread(gate / 'summary.json')
    state = np.load(gate / 'per_state.npz')
    errors = {key: check_close(v, state[key]) for key, v in [('a',a),('b',b),('c',c)]}
    for key, v in [('A',A),('B',B),('C',C),('alpha_constant_clipped',np.clip(-B/A,0,1))]:
        errors[key] = check_close(v, s[key])
    strata = csvread(gate / 'strata.csv')
    for dim in ['budget','fault_id','max_q']:
        rows = [r for r in strata if r['stratum'] == dim]
        for key, total in [('weight_share',1),('A_global_contribution',A),('B_global_contribution',B),('C_global_contribution',C)]:
            errors[f'{dim}_{key}_conservation'] = check_close(sum(float(r[key]) for r in rows), total)
    rawvalues = {'curvature_A':a, 'q_error_C':c, 'neighbor_error':a+2*b+c}
    for row in csvread(gate / 'concentration.csv'):
        val = w * rawvalues[row['metric']]
        n = int(row['states'])
        take = np.lexsort((np.arange(len(w)), -val))[:n]
        errors[f"top_{row['metric']}_{row['fraction']}"] = check_close(val[take].sum()/val.sum(),float(row['contribution_share']))
    features = ['budget_fraction','q_entropy_normalized','neighbor_entropy_normalized','q_neighbor_total_variation','max_q','max_neighbor','log1p_mean_squared_neighbor_distance']
    # Independent exact weighted Mann-Whitney probability via unique-value groups.
    auc_checks = 0
    feature_rows = csvread(gate / 'feature_contrasts.csv')
    supplement = gate / 'feature_contrasts_nonempty_supplementary.csv'
    if supplement.is_file():
        feature_rows += csvread(supplement)
    for row in feature_rows:
        if row['feature'] not in features:
            continue
        f = z['features_raw'][:, features.index(row['feature'])]
        grp = b<0 if row['definition']=='negative_derivative_b_lt_0' else a+2*b<0
        ww = w.copy()
        scope = row.get('scope','all')
        if scope == 'supplementary_budget_gt_0':
            ww = ww*(z['budget']>0)
        levels, ix = np.unique(f, return_inverse=True)
        pos = np.bincount(ix, weights=ww*grp, minlength=len(levels))
        neg = np.bincount(ix, weights=ww*(~grp), minlength=len(levels))
        auc = np.dot(pos, np.cumsum(neg)-neg/2)/(pos.sum()*neg.sum())
        # Raw rowwise dot summation may flip the sign of nearly zero b; use
        # saved vector b if this materially changes the exact-label diagnostic.
        prefix=f"{scope}_{row['definition']}_{row['feature']}"
        errors[f"auc_{prefix}"] = check_close(auc,float(row['weighted_auc_increasing']))
        errors[f"means_{prefix}"] = check_close([np.dot(ww*grp,f)/np.sum(ww*grp),np.dot(ww*(~grp),f)/np.sum(ww*(~grp))],
                                                [float(row['mean_beneficial']),float(row['mean_other'])])
        auc_checks += 1
    result['gate'] = {'A':A,'B':B,'C':C,'alpha_optimum':float(np.clip(-B/A,0,1)),
                      'checks':len(errors),'max_absolute_check_error':max(errors.values()),
                      'feature_auc_checks':auc_checks,'passed':True}

    ess = DIAG / 'ess'
    metrows = csvread(ess / 'method_metrics.csv')
    pairrows = csvread(ess / 'paired_differences.csv')
    idx = np.load(ess / 'bootstrap_indices.npz')
    saved_draws = np.load(ess / 'bootstrap_draws.npz')
    ess_results = []
    for graph in [2026111801,2026111802,2026111803]:
        src = np.load(SCM / f'seed_{graph}/independent_state_sources.npz')
        source_idx = idx[f'g{graph}_source_indices']
        state_idx = idx[f'g{graph}_state_indices']
        assert source_idx.shape == (2000,160) and state_idx.shape == (2000,320)
        np.testing.assert_array_equal(src['source_rows'][state_idx],np.repeat(source_idx,2,axis=1))
        for cls in range(4):
            assert np.all(np.sum(src['y'][source_idx]==cls,axis=1)==40)
        for quality in ['clean','perturbed']:
            condition = f'g{graph}_{quality}'
            x = np.load(ess / f'{condition}_scores_states.npz')
            old = np.load(SCM / f'seed_{graph}/shared_states_{quality}.npz')
            for key in ['mask','oracle_gain','logq','source_rows','source_y']:
                np.testing.assert_array_equal(x[key], old[key])
            mask, oracle, logq = x['mask'], x['oracle_gain'], x['logq']
            budget = mask.sum(axis=1)
            essv = x['posterior_weighted_ess']
            error = check_close(essv,(np.exp(logq)*x['class_ess']).sum(axis=1))
            selections = {'all':np.ones(len(mask),bool), 'empty_budget':budget==0, 'nonempty_budget':budget>0,
                          'ess_lt8':essv<8, 'ess_8to32':(essv>=8)&(essv<32), 'ess_ge32':essv>=32,
                          'nonempty_ess_lt8':(budget>0)&(essv<8),
                          'nonempty_ess_8to32':(budget>0)&(essv>=8)&(essv<32),
                          'nonempty_ess_ge32':(budget>0)&(essv>=32)}
            selections.update({f'budget_{t}':budget==t for t in [1,2,4,8]})
            values, new_draws = {}, {}
            for method in ['global_oof','context_k0','context_k8']:
                score = x[f'score_{method}']
                per_mse = np.array([np.mean((ss[~mm]-oo[~mm])**2) for ss,oo,mm in zip(score,oracle,mask)])
                per_regret = np.array([np.max(oo[~mm])-oo[np.argmax(ss)] for ss,oo,mm in zip(score,oracle,mask)])
                error=max(error,check_close(per_mse,x[f'{method}_mse']),check_close(per_regret,x[f'{method}_regret']))
                for stratum, keep in selections.items():
                    draws_keep = keep[state_idx]
                    denom = draws_keep.sum(axis=1)
                    for metric, per in [('rmse',per_mse),('regret',per_regret)]:
                        numerator=np.sum(per[state_idx]*draws_keep,axis=1)
                        arr=np.full(2000,np.nan)
                        np.divide(numerator,denom,out=arr,where=denom>0)
                        val=float(np.mean(per[keep])) if keep.any() else np.nan
                        if metric=='rmse':
                            arr=np.sqrt(arr);val=float(np.sqrt(val))
                        values[stratum,method,metric]=val
                        new_draws[stratum,method,metric]=arr
                        error=max(error,check_close(arr,saved_draws[f'{condition}__{stratum}__{method}__{metric}']))
            countmet=countci=0
            for row in [r for r in metrows if r['condition']==condition]:
                for metric in ['rmse','regret']:
                    error=max(error,check_close(values[row['stratum'],row['method'],metric],float(row[metric])))
                    countmet+=1
            for row in [r for r in pairrows if r['condition']==condition]:
                st, metric = row['stratum'], row['metric']
                control = row['comparison'].replace('context_k8_minus_','')
                delta = values[st,'context_k8',metric]-values[st,control,metric]
                dr = new_draws[st,'context_k8',metric]-new_draws[st,control,metric]
                finite=dr[np.isfinite(dr)]
                ci=np.percentile(finite,[2.5,97.5]) if len(finite) else [np.nan,np.nan]
                error=max(error,check_close([delta,*ci],[float(row[k]) for k in ['difference','ci_low','ci_high']]))
                assert len(finite)==int(row['valid_bootstrap_draws'])
                countci+=1
            ess_results.append({'condition':condition,'metric_values_checked':countmet,'paired_ci_rows_checked':countci,
                                'all_method_stratum_bootstrap_draws_checked':len(new_draws)*2000,
                                'max_absolute_error':error,'passed':True})
    result['ess'] = ess_results
    result['all_passed'] = True
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    result['verified_result_sha256'] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [gate/'summary.json',gate/'strata.csv',gate/'feature_contrasts.csv',ess/'method_metrics.csv',ess/'paired_differences.csv',ess/'bootstrap_indices.npz',ess/'bootstrap_draws.npz']}
    (HERE / 'independent_result_verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
