#!/usr/bin/env python3
"""Exploratory development holdout, frozen shared states; no diagnosis fitting.

Two phases deliberately separate label/value-independent masks from outcome reads.
--prepare-masks may read only source metadata. --evaluate requires the dependency
audit and six-candidate training lock supplied on the command line.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '2')
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.parent
SNAPSHOT = ROOT / 'outputs/sci_minimal/results/reliability_decision_exp012_snapshot'
sys.path.insert(0, str(SNAPSHOT / 'scripts'))
import reliability_core as core
import reliability_weight_core as weight

BUDGETS = np.array([0, 1, 2, 4, 8, 12, 16])
METHODS = ['A_ccg', 'B_global', 'C_confidence', 'D_saved_gate',
           'E_original_regularization', 'E_zero_regularization']
DATA = SNAPSHOT / 'data/tep/mode1_minimal_v1'
BANK = SNAPSHOT / 'outputs/reliability_v1/reference_bank.npz'
OLD_Q = SNAPSHOT / 'outputs/reliability_decision_exp012/experiment/tep/validation/q.npz'
MASK_SEED, BOOTSTRAP_SEED, REPEATS = 2026111817, 2026111818, 2000

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(v) for v in value]
    if isinstance(value, np.ndarray): return safe(value.tolist())
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value

def dump(path, value):
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def csv_write(path, rows):
    if not rows: return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(safe(rows))

class Inputs:
    def __init__(self): self.files = {}
    def add(self, path, role):
        p = Path(path).resolve()
        record = {'path': str(p), 'sha256': sha(p), 'bytes': p.stat().st_size, 'role': role}
        if str(p) in self.files and self.files[str(p)] != record:
            raise RuntimeError('Source changed: ' + str(p))
        self.files[str(p)] = record
        return p
    def npz(self, path, role):
        with np.load(self.add(path, role), allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}
    def json(self, path, role):
        return json.loads(self.add(path, role).read_text(encoding='utf-8-sig'))
    def verify(self):
        for r in list(self.files.values()): self.add(r['path'], r['role'])

def manifest():
    records = [json.loads(s) for s in (DATA / 'run_manifest.jsonl').read_text(encoding='utf-8-sig').splitlines() if s]
    included = [r for r in records if r['status'] == 'included']
    selected = [(i, r) for i, r in enumerate(included) if r['split'] == 'validation']
    assert len(selected) == 278
    return selected

def prepare_masks():
    if (HERE / 'masks_frozen.json').exists():
        raise FileExistsError('Masks already frozen; do not regenerate/select a seed')
    selected = manifest()
    rng = np.random.default_rng(MASK_SEED)
    masks = np.zeros((len(selected), len(BUDGETS), 41), bool)
    for run_index in range(len(selected)):
        for b_index, budget in enumerate(BUDGETS):
            masks[run_index, b_index, rng.choice(41, size=int(budget), replace=False)] = True
    np.testing.assert_array_equal(masks.sum(axis=2), np.broadcast_to(BUDGETS, masks.shape[:2]))
    np.save(HERE / 'masks.npy', masks, allow_pickle=False)
    dump(HERE / 'masks_frozen.json', {
        'frozen_utc': utc(), 'seed': MASK_SEED, 'generator': 'NumPy default_rng; run-major then budget-major sequential choice(41,b,replace=False)',
        'budgets': BUDGETS, 'shape': masks.shape, 'masks_sha256': sha(HERE / 'masks.npy'),
        'manifest_sha256': sha(DATA / 'run_manifest.jsonl'),
        'original_rows': [i for i, _ in selected],
        'run_archive_order': [r['npz_file'] for _, r in selected],
        'outcome_values_opened': False,
        'mask_uses_labels': False, 'mask_uses_measurements': False, 'mask_uses_method_outputs': False,
        'script_sha256': sha(__file__)
    })
    print(json.dumps({'stage': 'masks_frozen', 'n_runs': len(selected), 'n_states': masks.shape[0]*masks.shape[1], 'mask_sha256': sha(HERE/'masks.npy')}), flush=True)

def posterior_from_observed(obs, mask, bank):
    """No labels or unread values are available to this inference function."""
    assert np.isnan(obs[~mask]).all() and np.isfinite(obs[mask]).all()
    ell = core.likelihood_terms(np.nan_to_num(obs), bank['means'], bank['variances'])
    return core.log_softmax(np.where(mask[:, None, :], ell, 0.).sum(axis=2) - np.log(len(bank['means'])))

def alpha_from_candidate(candidate, features, z):
    kind = candidate['kind']
    if kind == 'constant': return np.full(len(features), float(candidate['alpha']))
    if kind in ('piecewise', 'confidence_piecewise'):
        edges = np.asarray(candidate['bin_edges'], float)
        np.testing.assert_array_equal(edges, [0, .5, .8, .95, 1])
        group = np.searchsorted(edges[1:-1], features[:, 4], side='right')
        return np.asarray(candidate['alphas'], float)[group]
    if kind == 'sigmoid':
        return weight._sigmoid(float(candidate['intercept']) + z @ np.asarray(candidate['slopes'], float))
    raise ValueError('Unknown candidate kind ' + str(kind))

def weighted_quantiles(x, w, probs=(0, .1, .5, .9, 1)):
    order = np.argsort(x, kind='stable'); xx, ww = x[order], w[order]
    cum = np.cumsum(ww) / ww.sum()
    return [float(xx[min(np.searchsorted(cum, p, side='left'), len(xx)-1)]) for p in probs]

def grouped_statistics(state_mse, selected_gain, alpha, chosen, maxq, y, source, budget):
    n, k, m = len(y), len(BUDGETS), len(METHODS)
    counts = np.bincount(y, minlength=28)
    assert np.all(counts > 0)
    fixed_w = (1. / (28 * counts[y] * k))[:, None] * np.ones((n, k))
    np.testing.assert_allclose(fixed_w.sum(), 1.)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = [np.flatnonzero(y == c) for c in range(28)]
    indices = np.concatenate([rng.choice(g, size=(REPEATS, len(g)), replace=True) for g in groups], axis=1)
    multiplicities = np.stack([np.bincount(v, minlength=n) for v in indices])
    np.savez_compressed(HERE / 'bootstrap_indices.npz', indices=indices, source_seed=np.asarray(BOOTSTRAP_SEED), class_run_counts=counts)
    state_mse, selected_gain, alpha, chosen = [v.reshape(n, k, m) for v in (state_mse, selected_gain, alpha, chosen)]
    conf = maxq.reshape(n, k)
    conf_id = np.searchsorted([.5, .8, .95], conf, side='right')
    group_masks = {'all_budgets': np.ones((n,k), bool), 'selection_primary_budget_lt16': np.broadcast_to(BUDGETS < 16, (n,k)),
                   'nonempty_budget_gt0': np.broadcast_to(BUDGETS > 0, (n,k))}
    for j, b in enumerate(BUDGETS): group_masks['budget_'+str(b)] = np.broadcast_to(np.arange(k)==j, (n,k))
    for j, label in enumerate(['q_0_0.5', 'q_0.5_0.8', 'q_0.8_0.95', 'q_0.95_1']): group_masks[label] = conf_id == j
    group_masks['low_confidence_lt0.5'] = conf < .5
    group_masks['high_confidence_ge0.95'] = conf >= .95
    metrics, comparisons, coverage, alpha_rows, draws = [], [], [], [], {}
    for name, take in group_masks.items():
        w = fixed_w * take
        mass = float(w.sum()); denom_run = w.sum(axis=1); denom_draw = multiplicities @ denom_run
        valid = denom_draw > 0
        coverage.append({'stratum': name, 'n_states': int(take.sum()), 'n_sources': int(np.any(take,axis=1).sum()),
                         'n_classes': int(np.unique(y[np.any(take,axis=1)]).size), 'state_weight_mass': mass,
                         'represented_budgets': ';'.join(map(str, BUDGETS[np.any(take,axis=0)].tolist())),
                         'empty_bootstrap_draws': int((~valid).sum()), 'valid_bootstrap_draws': int(valid.sum()),
                         'weighting': 'condition original fixed state weights; no re-equalization inside strata'})
        for metric, arr in [('candidate_mse', state_mse), ('selected_actual_gain', selected_gain)]:
            num_run = (w[:,:,None] * arr).sum(axis=1)
            point = num_run.sum(axis=0) / mass if mass else np.full(m, np.nan)
            dist = np.divide(multiplicities @ num_run, denom_draw[:,None], out=np.full((REPEATS,m), np.nan), where=valid[:,None])
            draws[name+'__'+metric] = dist
            for j, method in enumerate(METHODS):
                vals = dist[valid,j]
                lo, hi = np.percentile(vals, [2.5,97.5]) if len(vals) else [np.nan,np.nan]
                metrics.append({'stratum': name, 'metric': metric, 'method': method, 'value': point[j], 'ci95_low': lo, 'ci95_high': hi,
                                'unit': 'nats_squared' if metric=='candidate_mse' else 'nats',
                                'primary_metric_scope': metric=='candidate_mse' and name=='all_budgets',
                                'selected_gain_primary_scope': metric=='selected_actual_gain' and name=='selection_primary_budget_lt16'})
                for reference in ('A_ccg','D_saved_gate'):
                    r = METHODS.index(reference); delta = dist[:,j]-dist[:,r]; ok = np.isfinite(delta)
                    low, high = np.percentile(delta[ok],[2.5,97.5]) if ok.any() else [np.nan,np.nan]
                    row={'stratum':name,'metric':metric,'method':method,'reference':reference,'difference':point[j]-point[r],
                         'ci95_low':low,'ci95_high':high,'valid_bootstrap_draws':int(ok.sum()),
                         'is_prespecified_primary': name=='all_budgets' and metric=='candidate_mse' and method=='C_confidence' and reference=='A_ccg'}
                    if metric=='candidate_mse':
                        relative_ok=ok & np.isfinite(dist[:,r]) & (dist[:,r]!=0)
                        rel=100*delta[relative_ok]/dist[relative_ok,r]
                        rl,rh=np.percentile(rel,[2.5,97.5]) if len(rel) else [np.nan,np.nan]
                        relative_point=100*(point[j]-point[r])/point[r] if np.isfinite(point[r]) and point[r]!=0 else np.nan
                        row.update({'relative_difference_percent':relative_point, 'relative_ci95_low_percent':rl,'relative_ci95_high_percent':rh,
                                    'valid_relative_bootstrap_draws':int(relative_ok.sum())})
                    comparisons.append(row)
        for j, method in enumerate(METHODS):
            aw = w.ravel(); av = alpha[:,:,j].ravel(); takeflat=aw>0
            quantiles=weighted_quantiles(av[takeflat],aw[takeflat]) if takeflat.any() else [np.nan]*5
            alpha_rows.append({'stratum':name,'method':method,'weighted_mean':float(np.sum(w*alpha[:,:,j])/mass) if mass else np.nan,
                               **dict(zip(['min','p10','median','p90','max'],quantiles)),
                               'selected_candidate_differs_from_A_weight_fraction':float(np.sum(w*(chosen[:,:,j]!=chosen[:,:,0]))/mass) if mass else np.nan})
    np.savez_compressed(HERE/'bootstrap_metric_draws.npz', **draws, method_names=np.asarray(METHODS))
    np.savez_compressed(HERE/'per_state_metrics.npz', candidate_mse=state_mse, selected_actual_gain=selected_gain, alpha=alpha,
                        chosen=chosen, fixed_state_weight=fixed_w, y=y, source=source, budget=budget.reshape(n,k), maxq=conf,
                        method_names=np.asarray(METHODS))
    for filename, rows in [('metrics.csv',metrics),('paired_comparisons.csv',comparisons),('stratum_coverage.csv',coverage),('alpha_distribution.csv',alpha_rows)]: csv_write(HERE/filename,rows)
    return {'metrics':metrics,'comparisons':comparisons,'coverage':coverage,'alpha_distribution':alpha_rows,
            'bootstrap_seed':BOOTSTRAP_SEED,'resamples':REPEATS,'bootstrap_refits_gate':False,'conditional_on':'frozen fitted methods and fixed shared masks'}

def evaluate(args):
    started=time.perf_counter()
    if (HERE/'summary.json').exists(): raise FileExistsError('Evaluation already exists; no overwrite or repeated search')
    inputs=Inputs()
    boundary=inputs.json(args.boundary_audit,'dependency_boundary_audit')
    if not (boundary.get('boundary_pass') is True or boundary.get('passed') is True or boundary.get('all_checks_passed') is True):
        raise RuntimeError('Boundary audit does not explicitly pass')
    lock=inputs.json(args.training_lock,'training_candidates_lock')
    candidates_path=Path(args.candidates)
    candidate_file=inputs.json(candidates_path,'frozen_training_candidates')
    expected=lock.get('model_candidates_sha256') or lock.get('candidates_sha256')
    if expected is None:
        for p,digest in lock.get('artifact_sha256',{}).items():
            if Path(p).name==candidates_path.name: expected=digest
    if expected != sha(candidates_path): raise RuntimeError('Candidate hash not bound by training lock')
    freeze=inputs.json(HERE/'masks_frozen.json','mask_freeze')
    inputs.add(HERE/'masks.npy','masks')
    assert freeze['masks_sha256']==sha(HERE/'masks.npy')
    assert freeze['manifest_sha256']==sha(DATA/'run_manifest.jsonl')
    input_scripts=['reliability_core.py','reliability_weight_core.py','reliability_decision_core.py','run_decision_exp012.py']
    for name in input_scripts: inputs.add(SNAPSHOT/'scripts'/name,'frozen_source_code')
    inputs.add(__file__,'new_evaluation_source_code')
    protocol=BASE/'protocol.md'
    if protocol.exists(): inputs.add(protocol,'fixed_protocol')
    dump(HERE/'evaluation_start_lock.json', {'utc':utc(),'boundary_audit_sha256':sha(args.boundary_audit),'training_lock_sha256':sha(args.training_lock),
        'model_candidates_sha256':sha(candidates_path),'masks_sha256':sha(HERE/'masks.npy'),'evaluation_script_sha256':sha(__file__),
        'all_six_candidates_frozen_before_numeric_validation_reads':True,'scope':'exploratory development holdout; not independent confirmation'})
    selected=manifest(); inputs.add(DATA/'run_manifest.jsonl','source_manifest')
    assert [i for i,_ in selected]==freeze['original_rows']
    assert [r['npz_file'] for _,r in selected]==freeze['run_archive_order']
    masks=np.load(HERE/'masks.npy',allow_pickle=False)
    bank=inputs.npz(BANK,'frozen_full_training_bank')
    raw_values=[]
    for i,r in selected:
        p=(DATA/r['npz_file']).resolve()
        assert p.is_relative_to(DATA.resolve())
        raw=inputs.npz(p,'development_validation_raw_window')
        assert sha(p)==r['npz_sha256']
        assert raw['measurements'].shape==(100,41)
        np.testing.assert_array_equal(raw['mean_measurements'],raw['measurements'].mean(axis=0))
        raw_values.append(raw['mean_measurements'])
    x=(np.stack(raw_values)-bank['scaler_mean'])/bank['scaler_scale']
    y=np.array([r['fault_id']-1 for _,r in selected]); seeds=np.array([r['seed'] for _,r in selected])
    assert len(np.unique(seeds))==278
    n,k,d=masks.shape; source=np.repeat(np.arange(n),k); budget=np.tile(BUDGETS,n); mask=masks.reshape(-1,d)
    obs=np.where(mask,x[source],np.nan)
    logq=posterior_from_observed(obs,mask,bank); q=np.exp(logq)
    # All inference objects below see obs/mask only, plus immutable training bank.
    neighbor,neighbor_audit=weight.neighbor_posterior(obs,mask,bank['X'],bank['y'],k=40,return_diagnostics=True)
    features=weight.gate_features(q,neighbor,mask,neighbor_audit['mean_squared_distance'])
    feature_mean=np.asarray(candidate_file['feature_mean']); feature_scale=np.asarray(candidate_file['feature_scale'])
    assert candidate_file['feature_names']==weight.FEATURE_NAMES
    z=(features-feature_mean)/feature_scale
    candidate_map=candidate_file.get('methods',candidate_file.get('candidates'))
    assert set(candidate_map)==set(METHODS)
    alpha=np.column_stack([alpha_from_candidate(candidate_map[name],features,z) for name in METHODS])
    assert np.isfinite(alpha).all() and np.all((alpha>=0)&(alpha<=1))
    H=np.empty((len(source),28,41))
    for start in range(0,len(source),112):
        stop=min(start+112,len(source))
        H[start:stop]=weight.class_conditional_gains(logq[start:stop],obs[start:stop],mask[start:stop],bank,h=.5,kappa=8,device='numpy',batch_size=16)
        print(json.dumps({'stage':'shared_H','states_done':stop,'total':len(source),'seconds':time.perf_counter()-started}),flush=True)
    Gq=np.einsum('bcd,bc->bd',H,q); GNN=np.einsum('bcd,bc->bd',H,neighbor)
    scores=Gq[:,:,None]+(GNN-Gq)[:,:,None]*alpha[:,None,:]
    score_for_select=np.where(mask[:,:,None],-np.inf,scores)
    chosen=np.argmax(score_for_select,axis=1)
    assert not mask[np.arange(len(mask))[:,None],chosen].any()
    # Targets only become available after all six predictions and choices frozen.
    ell=core.likelihood_terms(x[source],bank['means'],bank['variances'])
    Delta=ell[np.arange(len(source)),y[source],:] - core.logsumexp(logq[:,:,None]+ell,axis=1)
    candidate_mask=~mask
    per_state_mse=np.sum(np.where(candidate_mask[:,:,None],(scores-Delta[:,:,None])**2,0.),axis=1)/candidate_mask.sum(axis=1)[:,None]
    selected_gain=Delta[np.arange(len(source))[:,None],chosen]
    # Numerical identity against original CCG scorer, new shared states.
    identity_rows=np.array([0,1,4,6,200,777,1945]); legacy=core.scores(logq[identity_rows],obs[identity_rows],mask[identity_rows],bank,bandwidth=.5,kappa=8,device='cpu')
    valid=~mask[identity_rows]
    ccg_error=float(np.max(np.abs(legacy[valid]-Gq[identity_rows][valid])))
    np.testing.assert_allclose(legacy[valid],Gq[identity_rows][valid],rtol=1e-9,atol=1e-10)
    # Saved sequential q states are used only for posterior implementation audit.
    old=inputs.npz(OLD_Q,'old_development_q_identity_audit')
    np.testing.assert_array_equal(old['original_rows'],[i for i,_ in selected]); np.testing.assert_array_equal(old['ys'],y)
    old_errors=[]
    for row in [0,27,100,200,277]:
        for b in [0,4,8,16]:
            mm=np.zeros((1,41),bool); mm[0,old['paths'][row,:b]]=True
            oo=np.where(mm,x[row:row+1],np.nan)
            lp=posterior_from_observed(oo,mm,bank)
            old_errors.append(float(np.max(np.abs(lp[0]-old['logp_states_0_to_16'][row,b]))))
            np.testing.assert_allclose(lp[0],old['logp_states_0_to_16'][row,b],rtol=1e-9,atol=1e-9)
    np.savez_compressed(HERE/'shared_states_and_predictions.npz', source=source,source_seeds=seeds[source],original_rows=np.asarray([i for i,_ in selected])[source],
        y=y[source],budget=budget,mask=mask,observed=obs,logq=logq,q=q,neighbor=neighbor,H=H,Gq=Gq,GNN=GNN,features_raw=features,features_standardized=z,
        alpha=alpha,scores=scores,candidate_mask=candidate_mask,Delta=Delta,chosen=chosen,selected_actual_gain=selected_gain,candidate_mse=per_state_mse,
        method_names=np.asarray(METHODS),feature_names=np.asarray(weight.FEATURE_NAMES))
    dump(HERE/'source_rows.json',[{'original_row':i,**r} for i,r in selected])
    stats=grouped_statistics(per_state_mse,selected_gain,alpha,chosen,q.max(axis=1),y,source,budget)
    stats.update({'scope':'exploratory development holdout; historical hyperparameter development runs', 'n_runs':n,'n_states':len(source),'n_classes':28,
        'budgets':BUDGETS,'selected_gain_primary_budgets':BUDGETS[BUDGETS<16], 'budget16_selected_gain_scope':'extra action diagnostic beyond original 16-read cap',
        'q_identity_max_abs_error':max(old_errors),'ccg_scorer_identity_max_abs_error':ccg_error,'mask_seed':MASK_SEED,'elapsed_seconds':time.perf_counter()-started,
        'python':sys.version,'numpy':np.__version__,'platform':platform.platform(), 'cpu_threads_requested':2,
        'candidate_weighting':'uniform within each legal candidate set',
        'population_weighting':'w(run,budget)=1/(28*n_class*7); strata condition these fixed weights',
        'fit_selection_used_validation':False,'source_label_enters_inference':False,'unread_values_enter_inference':False})
    inputs.verify(); dump(HERE/'input_hashes_verified.json',{'before_after_identical':True,'n_files':len(inputs.files),'files':list(inputs.files.values()),'verified_utc':utc()})
    dump(HERE/'summary.json',stats)
    print(json.dumps({'stage':'evaluation_complete','seconds':stats['elapsed_seconds'],'n_states':len(source),'q_identity_max_abs_error':max(old_errors),'ccg_scorer_identity_max_abs_error':ccg_error}),flush=True)

def main():
    p=argparse.ArgumentParser(); mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-masks',action='store_true'); mode.add_argument('--evaluate',action='store_true')
    p.add_argument('--boundary-audit');p.add_argument('--training-lock');p.add_argument('--candidates')
    args=p.parse_args()
    if args.prepare_masks: prepare_masks()
    else:
        if not all((args.boundary_audit,args.training_lock,args.candidates)):p.error('evaluation requires --boundary-audit --training-lock --candidates')
        evaluate(args)

if __name__=='__main__':main()
