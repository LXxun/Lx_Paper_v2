"""Outer class-weight correction with frozen CCG conditional gains/diagnosis.

Fits auxiliary class weights on original TRAIN OOF states only. Validation is
used solely to lock a deployment cost mixture, never to select the main rule.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import reliability_core as core
import reliability_weight_core as weight
import run_reliability_v1 as v1
import compare_stopping_matched_cost as stopmod

METHODS = ['q', 'neighbor', 'half', 'global', 'temperature', 'gate']
BACKGROUND = ['posterior_mean_separation', 'knn_empirical_gain', 'oof_global', 'plugin_eig']
SEED = 2026111809
REPEATS = 2000


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def records(p):
    return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x]


def csv_write(p, rows):
    with Path(p).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def new_confirmation(root, sources, out):
    old = records(root/'data/tep/mode1_minimal_v1/run_manifest.jsonl')
    old += records(root/'data/tep/mode1_confirmation_v1/run_manifest.jsonl')
    used_old = {int(r['seed']) for r in old}
    assert len(old) == len(used_old) == 2240
    candidates = []
    for folder in sources:
        protocol = read(folder/'protocol_frozen_before_extraction.json')
        summary = read(folder/'extraction_summary.json')
        rs = records(folder/'run_manifest.jsonl')
        expected = {(f, r) for f in protocol['fault_ids'] for r in protocol['requested_run_ids_per_fault']}
        assert {(int(r['fault_id']), int(r['run_id'])) for r in rs} == expected
        assert len(rs) == len(expected) and summary['all_requested_runs_accounted_for']
        assert protocol['window_zero_based_rows'] == [600,700]
        assert protocol['columns_zero_based'] == list(range(1,42))
        assert protocol['mode'] == 1 and protocol['magnitude_percent'] == 100
        candidates.extend((int(r['fault_id']), int(r['run_id']), folder, r) for r in rs)
    candidates.sort(key=lambda x:x[:2])
    positions = [r[:2] for r in candidates]
    assert len(set(positions)) == len(positions)
    assert {(f,r) for f in range(1,29) for r in range(81,101)}.issubset(set(positions))
    selected, excluded, used = [], [], set()
    counts = np.zeros(28, dtype=int)
    for fault, run, folder, r in candidates:
        assert 1 <= fault <= 28 and 81 <= run <= 200
        seed = int(r['seed']); reason = None
        if seed in used_old: reason = 'overlap_prior_actual_seed'
        elif seed in used: reason = 'duplicate_new_actual_seed'
        elif r['status'] != 'included': reason = r.get('reason','incomplete_window')
        elif counts[fault-1] >= 20: reason = 'beyond_first20_eligible'
        meta = {'fault_id':fault,'run_id':run,'seed':seed,'source_dir':str(folder),
                'source_path':r['source_path'],'partition':'confirmation_v2'}
        if reason:
            excluded.append({**meta,'reason':reason}); continue
        p = folder/r['npz_file']; assert sha(p) == r['npz_sha256']
        z = load(p); raw = z['measurements']; x = z['mean_measurements']
        assert raw.shape == (100,41) and np.isfinite(raw).all()
        np.testing.assert_array_equal(x, raw.mean(axis=0))
        np.testing.assert_allclose(z['time_hours'],np.arange(600,700)*.05,rtol=0,atol=1e-8)
        selected.append(({**meta,'source_npz':str(p),'sha256':sha(p)},x))
        used.add(seed); counts[fault-1] += 1
    audit = {'prior_rows':len(old),'accepted':len(selected),'counts':counts.tolist(),
             'excluded':excluded,'actual_seeds_disjoint_from_all2240':not bool(used&used_old),
             'new_actual_seeds_unique':len(used)==len(selected)}
    dump(out/'input_audit.json',audit)
    if not np.all(counts==20): raise ValueError('Need ascending prespecified replacement runs: '+str(audit))
    dump(out/'source_rows.json',[r for r,x in selected])
    arrays = {'X':np.stack([x for r,x in selected]),'y':np.array([r['fault_id']-1 for r,x in selected]),
              'seed':np.array([r['seed'] for r,x in selected]),'run_id':np.array([r['run_id'] for r,x in selected])}
    np.savez_compressed(out/'confirmation_arrays.npz',**arrays)
    return arrays


def rollout(x, y, ids, bank, model, method, device):
    start = time.perf_counter(); n,d = x.shape; c = len(bank['means'])
    mask = np.zeros((n,d),bool); obs = np.full_like(x,np.nan)
    state = np.full((n,c),-np.log(c)); lp = np.empty((n,17,c)); lp[:,0] = core.log_softmax(state)
    paths = np.full((n,d),-1,np.int16); pred = np.empty((n,16)); actual = np.empty_like(pred)
    masses = np.empty((n,16,c)); alphas = np.full((n,16),np.nan)
    rows = np.arange(n); max_identity_error = 0.
    for t in range(16):
        lq = lp[:,t]
        h = weight.class_conditional_gains(lq,obs,mask,bank,device=device,h=.5,kappa=8)
        choices = weight.outer_weights(lq,obs,mask,bank,model)
        r = choices['weights'][method]
        value = weight.weighted_scores(h,r,mask)
        if method == 'q':
            original = core.scores(lq,obs,mask,bank,bandwidth=.5,kappa=8,device=device)
            error = float(np.max(np.abs(original[~mask]-value[~mask])))
            max_identity_error = max(max_identity_error,error)
            np.testing.assert_allclose(value[~mask],original[~mask],rtol=1e-9,atol=1e-10)
        chosen = np.argmax(value,axis=1)
        assert not mask[rows,chosen].any() and np.isfinite(value[rows,chosen]).all()
        masses[:,t] = r
        if method in choices['alpha']: alphas[:,t] = choices['alpha'][method]
        pred[:,t] = value[rows,chosen]
        read_x = x[rows,chosen]
        mu,var = bank['means'][:,chosen].T,bank['variances'][:,chosen].T
        state += -.5*(np.log(2*np.pi*var)+(read_x[:,None]-mu)**2/var)
        obs[rows,chosen] = read_x; mask[rows,chosen] = True; paths[:,t] = chosen
        lp[:,t+1] = core.log_softmax(state)
        actual[:,t] = lp[rows,t+1,y]-lq[rows,y]
    for i in range(n): paths[i,16:] = np.flatnonzero(~mask[i])
    for t in range(16,d):
        j=paths[:,t]; mu,var=bank['means'][:,j].T,bank['variances'][:,j].T
        state += -.5*(np.log(2*np.pi*var)+(x[rows,j,None]-mu)**2/var)
    full = core.log_softmax(state)
    direct = core.log_softmax(core.likelihood_terms(x,bank['means'],bank['variances']).sum(2)-np.log(c))
    np.testing.assert_allclose(full,direct,rtol=1e-10,atol=1e-9)
    assert np.all(np.sort(paths,axis=1)==np.arange(d))
    return {'logp_states_0_to_16':lp,'logp_full41':full,'paths':paths,'predicted_selected_gains':pred,
            'realized_selected_gains':actual,'maxgain':pred.copy(),'ys':y,'original_rows':ids,
            'auxiliary_class_weights_0_to_15':masses,'mixture_alpha_0_to_15':alphas,
            'gain_unit':np.asarray('nats'),'elapsed_seconds':np.asarray(time.perf_counter()-start),
            'q_identity_max_absolute_error':np.asarray(max_identity_error)}


def samples(y):
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(y==c) for c in np.unique(y)]
    draws = [rng.choice(g,size=(REPEATS,len(g)),replace=True) for g in groups]
    return groups, draws


def paired(rolls):
    y=rolls['gate']['ys']; groups,draws=samples(y)
    def values(r):
        lp=r['logp_states_0_to_16']; correct=(lp.argmax(2)==y[:,None]).astype(float); bs=np.array([0,1,2,4,8])
        return {'auc_0_8':np.trapezoid(correct[:,bs],bs,axis=1)/8,'bac8':correct[:,8],'bac16':correct[:,16],
                'nll8':-lp[np.arange(len(y)),8,y],'nll16':-lp[np.arange(len(y)),16,y]}
    a=values(rolls['gate']); result={}; saved={}
    for method,r in rolls.items():
        if method=='gate': continue
        b=values(r); result[method]={}
        for metric in a:
            diff=a[metric]-b[metric]
            if metric.startswith('nll'):
                pt=float(diff.mean()); ds=sum(diff[s].sum(1) for s in draws)/len(y)
            else:
                pt=float(np.mean([diff[g].mean() for g in groups])); ds=np.stack([diff[s].mean(1) for s in draws]).mean(0)
            result[method][metric]={'difference':pt,'ci95':np.percentile(ds,[2.5,97.5]).tolist()}
            saved[method+'__'+metric]=ds
    return {'seed':SEED,'resamples':REPEATS,'direction':'gate minus comparator','comparisons':result},saved


def stop_values(r):
    y=r['ys']; lp=r['logp_states_0_to_16']; cond=r['maxgain'][:,1:16]<=0
    budget=np.where(cond.any(1),cond.argmax(1)+1,16).astype(int); rows=np.arange(len(y))
    roll={'ys':y,'correct':(lp.argmax(2)==y[:,None]).astype(float),'nll':-lp[rows[:,None],np.arange(17),y[:,None]]}
    value={'bac':roll['correct'][rows,budget],'nll':roll['nll'][rows,budget],'cost':budget.astype(float)}
    return value,roll


def stopping(rolls, cost_lock):
    stopmod.SEED=SEED
    allstops={m:stop_values(rolls[m]) for m in METHODS}; y=rolls['gate']['ys']
    value,gate=allstops['gate']; point=stopmod.point_metrics(value,y)
    indices,edges=stopmod.bootstrap_indices(y); sd=stopmod.sampled_metrics(value,indices,edges)
    exact=stopmod.mixture(point['cost']); policies=[]
    for m,(v,r) in allstops.items(): policies.append((m+'_tau0',m,'tau0',None,v))
    for m in ['gate','q']:
        r=allstops[m][1]
        for b in [12,13,14,16]:
            mix=stopmod.mixture(float(b)); policies.append((m+'_fixed'+str(b),m,'fixed',mix,stopmod.mixed_values(r,mix)))
        for label,mix in [('validation_cost_mix',cost_lock['gate']),('exact_cost_mix',exact)]:
            policies.append((m+'_'+label,m,label,mix,stopmod.mixed_values(r,mix)))
    own=cost_lock['q']
    policies.append(('q_own_validation_cost_mix','q','own_validation_cost_mix',own,stopmod.mixed_values(allstops['q'][1],own)))
    result=[]; distributions={}; per_run={}
    for name,m,kind,spec,vals in policies:
        pt=stopmod.point_metrics(vals,y)
        ds=stopmod.accounting_bootstrap(allstops[m][1],sd['cost'],indices,edges) if kind=='exact_cost_mix' else stopmod.sampled_metrics(vals,indices,edges)
        row={'policy':name,'method':m,'kind':kind,'specification':spec,'point':pt,'gate_minus_policy':{}}
        for metric in ['bac','nll','cost']:
            delta=point[metric]-pt[metric]; dd=sd[metric]-ds[metric]
            if kind=='exact_cost_mix' and metric=='cost':
                np.testing.assert_allclose(delta,0,atol=1e-12); np.testing.assert_allclose(dd,0,atol=1e-12); delta=0.; dd[:]=0.
            row['gate_minus_policy'][metric]={'difference':float(delta),'ci95':np.percentile(dd,[2.5,97.5]).tolist()}
            distributions[name+'__'+metric]=dd; per_run[name+'__'+metric]=vals[metric]
        result.append(row)
    return {'gate_stop':point,'exact_cost_specification':exact,'policies':result,
            'direction':'gate stopping minus comparator; BAC positive and NLL/cost negative favor gate',
            'seed':SEED,'resamples':REPEATS},distributions,per_run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--source-dir',type=Path,action='append',required=True); p.add_argument('--protocol-file',type=Path,required=True)
    p.add_argument('--device',default='cuda:0'); a=p.parse_args(); started=time.perf_counter()
    root=a.project_root.resolve(); out=a.output_dir.resolve(); protocol=a.protocol_file.resolve()
    assert out.is_relative_to(root)
    if out.exists(): raise FileExistsError('Use a new output directory')
    out.mkdir(parents=True)
    old=root/'outputs/reliability_v1'; olddata=root/'data/tep/mode1_minimal_v1'; previous=root/'outputs/reliability_confirmation_v1/tep/confirmation'
    oldlock=read(old/'selection_lock_before_test.json')
    for name,h in oldlock['artifact_sha256'].items(): assert sha(old/name)==h
    assert v1.code_hashes()==oldlock['code_sha256']
    sourcefiles=[old/'reference_bank.npz',old/'plugin_reference_bank.npz',old/'selection_lock_before_test.json',olddata/'baseline_arrays.npz',
                 olddata/'run_manifest.jsonl',root/'data/tep/mode1_confirmation_v1/run_manifest.jsonl',previous/'confirmation_arrays.npz']
    for source in a.source_dir:
        sourcefiles.extend(source/n for n in ['run_manifest.jsonl','extraction_summary.json','protocol_frozen_before_extraction.json'])
    codefiles=[Path(__file__).resolve(),Path(weight.__file__),Path(core.__file__),Path(v1.__file__),Path(stopmod.__file__),protocol]
    fingerprints={str(f.resolve()):sha(f) for f in sourcefiles+codefiles}
    dump(out/'frozen_before_fit.json',{'created_utc':utc(),'primary':'gate','methods':METHODS,'seed':SEED,
                                      'no_method_selection':True,'sha256':fingerprints})
    bank=v1.load_bank(old/'reference_bank.npz'); plugin=v1.load_bank(old/'plugin_reference_bank.npz')
    import torch
    torch.set_num_threads(2)
    if a.device.startswith('cuda'):
        assert torch.cuda.is_available(); torch.cuda.set_per_process_memory_fraction(.3,a.device)
        torch.cuda.reset_peak_memory_stats(a.device)
    model,states=weight.fit_calibrator(bank,bank['fold_ids'],SEED)
    dump(out/'calibration_model.json',model); np.savez_compressed(out/'calibration_states.npz',**states)
    assert all(model['optimization'][m]['success'] for m in ['temperature','global','gate']), 'Calibration optimization must converge before evaluation'
    fitlock={'created_utc':utc(),'method':'gate','calibration_model_sha256':sha(out/'calibration_model.json'),
             'calibration_states_sha256':sha(out/'calibration_states.npz'),'source_and_code_sha256':fingerprints,
             'old_model_and_reference_unchanged':True,'validation_not_used_for_selection':True}
    dump(out/'fit_lock_before_evaluation.json',fitlock)
    raw=load(olddata/'baseline_arrays.npz'); rows=np.arange(len(raw['y']))
    newout=out/'new_data_audit'; newout.mkdir()
    new=new_confirmation(root,[x.resolve() for x in a.source_dir],newout)
    prev=load(previous/'confirmation_arrays.npz')
    datasets={
        'validation':{k:raw[k][raw['split']=='validation'] for k in ['X','y','seed']},
        'old_test':{k:raw[k][raw['split']=='test'] for k in ['X','y','seed']},
        'confirmation_v1':prev,'confirmation_v2':new}
    datasets['validation']['ids']=rows[raw['split']=='validation']; datasets['old_test']['ids']=rows[raw['split']=='test']
    for name in ['confirmation_v1','confirmation_v2']: datasets[name]['ids']=np.arange(len(datasets[name]['y']))
    cost_lock=None; allrows=[]; summaries={}; checks=[]
    for name,data in datasets.items():
        folder=out/name; folder.mkdir(); x=(data['X']-bank['scaler_mean'])/bank['scaler_scale']; rolls={}
        for method in METHODS+BACKGROUND:
            r=rollout(x,data['y'],data['ids'],bank,model,method,a.device) if method in METHODS else v1.rollout(x,data['y'],data['ids'],bank,plugin,method,.5,a.device,knn_k=40)
            r['source_seeds']=data['seed']
            np.savez_compressed(folder/(method+'.npz'),**r); rolls[method]=r
            rs=v1.result_rows(r,name,method); allrows.extend(rs)
            print(json.dumps({'dataset':name,'method':method,**v1.auc_summary(rs),'seconds':float(r['elapsed_seconds'])}),flush=True)
        for method,r in rolls.items(): np.testing.assert_allclose(r['logp_full41'],rolls['q']['logp_full41'],rtol=1e-10,atol=1e-9)
        if name=='validation':
            cost_lock={m:stopmod.mixture(stop_values(rolls[m])[0]['cost'].mean()) for m in METHODS}
            dump(out/'validation_cost_lock_before_test.json',{'created_utc':utc(),'specifications':cost_lock,
                        'role':'deployment cost only; no threshold or acquisition-rule selection'})
        ps,ds=paired(rolls); dump(folder/'paired_bootstrap.json',ps); np.savez_compressed(folder/'paired_bootstrap_draws.npz',**ds)
        ss,ds,vals=stopping(rolls,cost_lock); dump(folder/'stopping_summary.json',ss)
        np.savez_compressed(folder/'stopping_bootstrap_draws.npz',**ds); np.savez_compressed(folder/'stopping_per_run.npz',**vals)
        summaries[name]={m:v1.auc_summary(v1.result_rows(r,name,m)) for m,r in rolls.items()}
        checks.append({'dataset':name,'runs':len(data['y']),'same_full41_endpoint':True,
                       'q_identity_max_absolute_error':float(rolls['q']['q_identity_max_absolute_error'])})
    for f,h in fingerprints.items(): assert sha(f)==h,'Source changed: '+f
    assert sha(out/'calibration_model.json')==fitlock['calibration_model_sha256']
    v1.write_metrics(out,allrows); dump(out/'summary.json',summaries); dump(out/'checks.json',checks)
    dump(out/'environment.json',{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
                                 'device':a.device,'threads':2,'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(a.device) if a.device.startswith('cuda') else None})
    dump(out/'completion.json',{'status':'completed','completed_utc':utc(),'seconds':time.perf_counter()-started,
                              'datasets':{n:len(d['y']) for n,d in datasets.items()},'methods':METHODS+BACKGROUND,'primary':'gate'})
    dump(out/'artifact_sha256.json',{str(f.relative_to(out)).replace('\\','/'):sha(f) for f in sorted(out.rglob('*')) if f.is_file()})


if __name__=='__main__': main()
