#!/usr/bin/env python3
"""Frozen TEP/SCM mechanism diagnostics. Numerical execution is server-only.

Reference-row gains use the ORIGINAL diagnostic logq in their denominator.
Outer-posterior probes change only class mixture weights. The true SCM posterior
is an explicitly labelled retrospective probe; it is never a deployable input.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'2')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, hashlib, importlib.util, json, platform, sys, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch

H, KAPPA, K = .5, 8., 40
SUBSET_SEEDS = [2026112321,2026112322,2026112323,2026112324,2026112325]
DEVICE = 'cuda:0'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
def require(value,message):
    if not value:raise RuntimeError(message)

def make_subsets(labels):
    """Nested subsets, stratified by reference label, fixed source-index tie order."""
    result=[];classes=np.unique(labels)
    for seed in SUBSET_SEEDS:
        rng=np.random.default_rng(seed)
        orders={int(c):rng.permutation(np.flatnonzero(labels==c)) for c in classes}
        previous=set()
        for percent in (25,50):
            rows=np.sort(np.concatenate([orders[int(c)][:max(1,int(np.ceil(len(orders[int(c)])*percent/100)))] for c in classes]))
            require(previous.issubset(set(rows.tolist())),'Reference subsets are not nested')
            previous=set(rows.tolist())
            result.append({'percent':percent,'seed':seed,'rows':rows,
                           'class_counts':np.bincount(labels[rows],minlength=len(classes)).tolist()})
    return result

def class_weights(distance,labels,rows,kappa=KAPPA):
    """Return normalized class-conditional weights before outer mixing."""
    b,n=distance.shape;c=int(labels.max())+1
    contextual=np.zeros((b,n));globalw=np.zeros((b,n));raw=np.zeros((b,n));ess=np.empty((b,c));rho=np.empty((b,c))
    for cls in range(c):
        ix=rows[labels[rows]==cls]
        require(len(ix)>0,'Reference subset misses a class')
        logits=-distance[:,ix]/(2*H*H);logits-=logits.max(axis=1,keepdims=True)
        w=np.exp(logits);w/=w.sum(axis=1,keepdims=True)
        ess[:,cls]=1/np.square(w).sum(axis=1);rho[:,cls]=ess[:,cls]/(ess[:,cls]+kappa)
        contextual[:,ix]=rho[:,cls,None]*w+(1-rho[:,cls,None])/len(ix)
        raw[:,ix]=w;globalw[:,ix]=1/len(ix)
    return contextual,globalw,raw,ess,rho

def neighbor_weights(distance,labels,rows,empty):
    """Exactly the original stable Euclidean kNN rule, t=0 uses all references."""
    b,n=distance.shape;c=int(labels.max())+1;weights=np.zeros((b,n));near=np.empty(b)
    k=min(K,len(rows));r=np.zeros((b,c))
    order=np.argsort(distance[:,rows],axis=1,kind='stable')[:,:k]
    for i in range(b):
        selected=rows if empty[i] else rows[order[i]]
        weights[i,selected]=1/len(selected);r[i]=np.bincount(labels[selected],minlength=c)/len(selected)
        near[i]=0. if empty[i] else distance[i,selected].mean()
    return weights,r,near

def evaluate_cached(logq,observed,mask,bank,knn_center,knn_scale,true_outer=None):
    """All prediction inputs are observed-only; labels below are REFERENCE labels."""
    require(np.isnan(observed[~mask]).all(),'Unread values crossed the scoring boundary')
    require(np.isfinite(observed[mask]).all(),'Nonfinite observed values')
    x,y,ell,mu,var=[np.asarray(bank[k]) for k in ('X','y','oof_terms','means','variances')]
    y=y.astype(np.int64);n,c,d=ell.shape;s=len(logq)
    subsets=make_subsets(y);rows=np.arange(n);methods=['ccg','global','knn','eig','separation','ccg_deploy','global_deploy','ccg_outer_r','ccg_deploy_outer_r','ccg_k0']
    if true_outer is not None:methods+=['ccg_true_outer','ccg_deploy_true_outer']
    support_methods=[f'{method}_f{sub["percent"]}_s{sub["seed"]}' for sub in subsets for method in ['ccg','global','knn']]
    scores=np.full((s,d,len(methods)),-np.inf);supports=np.full((s,d,len(support_methods)),-np.inf)
    ess_all=np.empty((s,c));rho_all=np.empty((s,c));r_all=np.empty((s,c));near_all=np.empty(s)
    subset_ess=np.empty((s,c,len(subsets)));subset_rho=np.empty_like(subset_ess)
    deployment=-.5*(np.log(2*np.pi*var)[None,:,:]+(x[:,None,:]-mu[None,:,:])**2/var[None,:,:])
    ell_t=torch.as_tensor(ell,dtype=torch.float64,device=DEVICE);dep_t=torch.as_tensor(deployment,dtype=torch.float64,device=DEVICE)
    labels_t=torch.as_tensor(y,device=DEVICE);arange=torch.arange(n,device=DEVICE)
    own_oof=ell_t[arange,labels_t];own_dep=dep_t[arange,labels_t]
    ixmap={name:i for i,name in enumerate(methods)}
    start=time.perf_counter()
    for first in range(0,s,8):
        last=min(first+8,s);sl=slice(first,last);m=mask[sl];obs=observed[sl];lq=logq[sl];q=np.exp(lq)
        difference=np.where(m[:,None,:],np.nan_to_num(obs)[:,None,:]-x[None,:,:],0.)
        count=np.maximum(m.sum(axis=1),1)
        distance=(difference**2/var[y][None,:,:]).sum(axis=2)/count[:,None]
        # Center cancels in distances; scaling remains the original fixed train scale.
        euclidean=(difference**2/(knn_scale[None,None,:]**2)).sum(axis=2)/count[:,None]
        cw,gw,raw,ess,rho=class_weights(distance,y,rows)
        nw,r,near=neighbor_weights(euclidean,y,rows,m.sum(axis=1)==0)
        ess_all[sl],rho_all[sl],r_all[sl],near_all[sl]=ess,rho,r,near
        oo_names=['ccg','global','ccg_outer_r','ccg_k0']
        oo_weights=[cw*q[:,y],gw*q[:,y],cw*r[:,y],raw*q[:,y]]
        de_names=['ccg_deploy','global_deploy','ccg_deploy_outer_r','knn']
        de_weights=[cw*q[:,y],gw*q[:,y],cw*r[:,y],nw]
        if true_outer is not None:
            po=true_outer[sl];oo_names+=['ccg_true_outer'];oo_weights+=[cw*po[:,y]]
            de_names+=['ccg_deploy_true_outer'];de_weights+=[cw*po[:,y]]
        # Full and subset scores share exactly these per-reference candidate gains.
        lqt=torch.as_tensor(lq,dtype=torch.float64,device=DEVICE)
        with torch.inference_mode():
            gain_oof=own_oof[None,:,:]-torch.logsumexp(lqt[:,None,:,None]+ell_t[None,:,:,:],dim=2)
            gain_dep=own_dep[None,:,:]-torch.logsumexp(lqt[:,None,:,None]+dep_t[None,:,:,:],dim=2)
            wo=torch.as_tensor(np.stack(oo_weights,axis=1),dtype=torch.float64,device=DEVICE)
            wd=torch.as_tensor(np.stack(de_weights,axis=1),dtype=torch.float64,device=DEVICE)
            so=torch.bmm(wo,gain_oof).cpu().numpy();sd=torch.bmm(wd,gain_dep).cpu().numpy()
        for i,name in enumerate(oo_names):scores[sl,:,ixmap[name]]=so[:,i,:]
        for i,name in enumerate(de_names):scores[sl,:,ixmap[name]]=sd[:,i,:]
        # Separation is a ranking control in standardized signal units, not nats.
        stdmu=(mu-knn_center)/knn_scale
        scores[sl,:,ixmap['separation']]=q@(stdmu**2)-(q@stdmu)**2
        support_oof=[];support_deploy=[]
        for j,sub in enumerate(subsets):
            sc,sg,_,se,sr=class_weights(distance,y,sub['rows'])
            sn,_,_=neighbor_weights(euclidean,y,sub['rows'],m.sum(axis=1)==0)
            subset_ess[sl,:,j],subset_rho[sl,:,j]=se,sr
            support_oof.extend([sc*q[:,y],sg*q[:,y]]);support_deploy.append(sn)
        with torch.inference_mode():
            so=torch.bmm(torch.as_tensor(np.stack(support_oof,axis=1),dtype=torch.float64,device=DEVICE),gain_oof).cpu().numpy()
            sd=torch.bmm(torch.as_tensor(np.stack(support_deploy,axis=1),dtype=torch.float64,device=DEVICE),gain_dep).cpu().numpy()
        for j in range(len(subsets)):
            supports[sl,:,3*j]=so[:,2*j,:];supports[sl,:,3*j+1]=so[:,2*j+1,:];supports[sl,:,3*j+2]=sd[:,j,:]
        if first%256==0:print(json.dumps({'stage':'cached_reference_scoring','states_done':last,'states_total':s}),flush=True)
    scores[mask]= -np.inf;supports[mask]= -np.inf
    return {'scores':scores,'methods':np.asarray(methods),'support_scores':supports,'support_methods':np.asarray(support_methods),
            'class_ess':ess_all,'class_rho':rho_all,'knn_r':r_all,'q_tv_knn':.5*np.abs(np.exp(logq)-r_all).sum(axis=1),
            'knn_mean_squared_distance':near_all,'support_class_ess':subset_ess,'support_class_rho':subset_rho}, {
            'subsets':[dict(percent=z['percent'],seed=z['seed'],rows=z['rows'].tolist(),class_counts=z['class_counts']) for z in subsets],
            'cached_score_seconds':time.perf_counter()-start,'subset_policy':'class-stratified nested ceil(n_class*f); original row order for stable kNN ties',
            'full_reference_count':n,'full_reference_class_counts':np.bincount(y,minlength=c).tolist()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--project-root',required=True,type=Path)
    p.add_argument('--dataset',required=True,choices=['tep','scm']);p.add_argument('--cohort',default='development',choices=['development','fresh'])
    p.add_argument('--seed',type=int,default=2026111801);p.add_argument('--quality',default='clean',choices=['clean','perturbed']);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    root=a.root.resolve();project=a.project_root.resolve()
    require(platform.system()=='Linux' and Path(root).resolve().is_relative_to(Path(__file__).resolve().parents[3]),'All numerical execution must stay on the authorized server')
    require(torch.cuda.is_available(),'CUDA required');torch.set_num_threads(2);torch.set_num_interop_threads(2);torch.cuda.set_per_process_memory_fraction(.3,0)
    torch.use_deterministic_algorithms(True);torch.cuda.reset_peak_memory_stats()
    name=f'tep_{a.cohort}' if a.dataset=='tep' else f'scm_{a.seed}_{a.quality}'
    folder=root/('smoke' if a.smoke else 'states');folder.mkdir(parents=True,exist_ok=True);out=folder/f'{name}.npz';meta_path=out.with_suffix('.json')
    require(not out.exists() and not meta_path.exists(),'Preserve existing output; use a fresh diagnostic root')
    inputs=[Path(__file__).resolve()]
    corepath=project/'outputs/reliability_decision_exp012/experiment/code_frozen_before_run/reliability_core.py'
    require(corepath.exists(),'Frozen core missing');core=import_file('ccg_scope_frozen_core',corepath);inputs.append(corepath)
    comparisons={};extra={};auditmeta={};started=time.perf_counter()
    if a.dataset=='tep':
        oldroot=project/'experiments/direct_gain_stability_trajectory'
        sp=oldroot/'evaluation'/a.cohort/'shared_states.npz';dp=oldroot/'data'/f'cohort_{a.cohort}.npz';bp=project/'outputs/reliability_v1/reference_bank.npz'
        pp=project/'outputs/reliability_v1/plugin_reference_bank.npz';lockp=project/'outputs/reliability_v1/selection_lock_before_test.json'
        inputs += [sp,dp,bp,pp,lockp];old=load(sp);data=load(dp);bank=load(bp);plugin=load(pp)
        keep=np.flatnonzero(old['budget']<16)
        if a.smoke:keep=keep[:24]
        source=old['source'][keep].astype(int);mask=old['mask'][keep];observed=old['observed_x'][keep];logq=old['logq'][keep]
        y=old['y'][keep].astype(int);x=data['X'][source];sourceid=data['seed'][source];truep=None;target=old['Delta'][keep]
        for new,oldname in [('ccg','CCG'),('global','Global_OOF')]:comparisons[new]=old['scores'][keep,:,list(old['method_names'].astype(str)).index(oldname)]
        center=np.zeros(x.shape[1]);scale=np.ones(x.shape[1]);target_kind='realized_log_score_gain'
    else:
        base=project/'outputs/reliability_confirmation_v1/scm'/f'seed_{a.seed}'
        sp=base/f'shared_states_{a.quality}.npz';tp=base/'training_and_models.npz';dp=base/'independent_state_sources.npz';ap=base/f'oracle_audit_{a.quality}.json';ip=base/'integration_lock_before_state_generation.json'
        inputs += [sp,tp,dp,ap,ip];old=load(sp);train=load(tp);data=load(dp)
        bank={'X':train['train_x'],'y':train['train_y'].astype(int),'means':train[f'mu_{a.quality}'][0],
              'variances':train[f'var_{a.quality}'][0],'oof_terms':train[f'oof_terms_{a.quality}']}
        keep=np.arange(len(old['mask']))
        if a.smoke:keep=keep[:24]
        source=old['source_rows'][keep].astype(int);mask=old['mask'][keep];observed=old['observed_x'][keep];logq=old['logq'][keep]
        y=old['source_y'][keep].astype(int);x=data['x'][source];sourceid=source.astype(np.int64)
        truep=old['true_conditional_class_posterior'][keep];target=old['oracle_gain'][keep];target_kind='conditional_oracle_log_score_gain'
        extra['oracle_gain']=target;extra['true_p']=truep;extra['source_seed']=data['run_seeds'][source]
        center=train['comparison_train_mean'];scale=train['comparison_train_scale']
        names={'ccg':'ccg','global':'oof_global','knn':'knn_empirical_gain','eig':'plugin_eig','separation':'posterior_mean_separation','ccg_deploy':'insample_contextual'}
        comparisons={new:old[f'score_{oldname}'][keep] for new,oldname in names.items()}
        auditmeta={'saved_audit':json.loads(ap.read_text()),'integration_lock':json.loads(ip.read_text()),
                   'scope':'Saved oracle audited on training states, not a uniform evaluation error bound',
                   'small_effect_flag_threshold_nats':1e-7,'small_effect_policy':'Effects near 1e-7 require targeted precision review; no precise-improvement claim from bootstrap alone'}
    hashes={str(p):sha(p) for p in inputs};candidate=~mask;budget=mask.sum(axis=1)
    require(np.isfinite(target[candidate]).all(),'Nonfinite frozen target')
    np.testing.assert_allclose(np.exp(logq).sum(axis=1),1,rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.where(mask,x,np.nan),observed,rtol=1e-12,atol=1e-12,equal_nan=True)
    prediction,meta=evaluate_cached(logq,observed,mask,bank,center,scale,truep)
    methodlist=prediction['methods'].tolist();timings={'reference_and_subset_scoring_seconds':meta['cached_score_seconds']}
    if a.dataset=='tep':
        t=time.perf_counter();eig=core.scores(logq,observed,mask,plugin,mode='global',bandwidth=.5,kappa=8,device=DEVICE,batch_size=4,dtype='float64');timings['frozen_plugin_scoring_seconds']=time.perf_counter()-t
    else:eig=comparisons['eig'].copy()
    prediction['scores'][:,:,methodlist.index('eig')]=eig
    require(np.isfinite(prediction['scores'][candidate]).all(),'Nonfinite candidate estimate')
    require(np.isfinite(prediction['support_scores'][candidate]).all(),'Nonfinite subset candidate estimate')
    validations={}
    for method,original in comparisons.items():
        values=prediction['scores'][:,:,methodlist.index(method)]
        error=float(np.max(np.abs(values[candidate]-original[candidate])))
        np.testing.assert_allclose(values[candidate],original[candidate],rtol=1e-8,atol=1e-9,err_msg=f'Original {method} not reproduced')
        validations[method]={'max_abs_score_error':error,'argmax_differences':int(np.sum(np.argmax(values,axis=1)!=np.argmax(original,axis=1)))}
    # Independent frozen-core check, including pre-shrinkage diagnostics.
    ccg,diag=core.scores(logq,observed,mask,bank,mode='contextual',bandwidth=H,kappa=KAPPA,device=DEVICE,batch_size=8,dtype='float64',return_diagnostics=True)
    np.testing.assert_allclose(ccg[candidate],prediction['scores'][:,:,methodlist.index('ccg')][candidate],rtol=1e-8,atol=1e-9)
    np.testing.assert_allclose(diag['class_ess'],prediction['class_ess'],rtol=1e-9,atol=1e-9)
    np.testing.assert_allclose(diag['class_rho'],prediction['class_rho'],rtol=1e-9,atol=1e-9)
    validations['frozen_core_ccg_and_ess']='PASS'
    # Ground-truth-only evaluation begins here; never used by scoring above.
    ell=core.likelihood_terms(x,bank['means'],bank['variances'])
    posterior=core.log_softmax(np.where(mask[:,None,:],ell,0.).sum(axis=2)-np.log(logq.shape[1]))
    np.testing.assert_allclose(posterior,logq,rtol=1e-10,atol=1e-9)
    delta=ell[np.arange(len(y)),y,:]-core.logsumexp(logq[:,:,None]+ell,axis=1)
    delta=np.where(candidate,delta,np.nan)
    if a.dataset=='tep':np.testing.assert_allclose(delta[candidate],target[candidate],rtol=1e-10,atol=1e-9)
    else:extra['realized_Delta']=delta
    correct=(np.argmax(logq,axis=1)==y).astype(float)
    updated_correct=(np.argmax(logq[:,:,None]+ell,axis=1)==y[:,None]).astype(float)
    delta_acc=np.where(candidate,updated_correct-correct[:,None],np.nan)
    z2=np.where(candidate,(x-bank['means'][y])**2/bank['variances'][y],np.nan)
    tail=np.where(candidate,z2>3.841458820694124,np.nan)
    output={'source':source,'source_id':sourceid,'cluster':sourceid,'y':y,'budget':budget,'mask':mask,'observed_x':observed,
            'logq':logq,'Delta':target,'candidate_mask':candidate,'delta_accuracy':delta_acc,
            'mahal_ratio':z2,'mahal_tail':tail,'mahal_ratio_mean':np.nanmean(z2,axis=1),'mahal_tail_mean':np.nanmean(tail,axis=1),
            'posterior_weighted_ess':(np.exp(logq)*prediction['class_ess']).sum(axis=1),**extra,**prediction}
    require(hashes=={str(p):sha(p) for p in inputs},'Input changed during diagnostics')
    np.savez_compressed(out,**output)
    meta.update({'status':'PASS','dataset':a.dataset,'cohort':a.cohort if a.dataset=='tep' else None,'graph_seed':a.seed if a.dataset=='scm' else None,
                 'quality':a.quality if a.dataset=='scm' else None,'states':len(y),'sources':len(np.unique(sourceid)),'budgets':np.unique(budget).tolist(),
                 'target_kind':target_kind,'Delta_meaning':'realized gain on TEP; saved conditional oracle on SCM','realized_Delta_meaning':'SCM realized gain saved separately, not oracle',
                 'diagnostic_target_fixed_for_outer_probes':True,'outer_r':'original global kNN reference-label frequency; t0 uses all rows; q denominator unchanged',
                 'true_outer_probe':'SCM only, retrospective true conditional class posterior; q denominator and class weights unchanged',
                 'mahal_definition':'per-candidate true-class squared z residual; one scalar per measured channel; 95% chi-square(1) tail',
                 'mahal_tail_cutoff':3.841458820694124,'support_full_fraction':'represented once by primary ccg/global/knn, not duplicated among subset scores',
                 'methods':methodlist,'support_methods':prediction['support_methods'].tolist(),'validations':validations,'oracle_precision':auditmeta,
                 'input_sha256':hashes,'output_sha256':sha(out),'timing':timings,'total_seconds':time.perf_counter()-started,
                 'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'torch':torch.__version__,'device':torch.cuda.get_device_name(0),
                 'created_utc':datetime.now(timezone.utc).isoformat(),'analysis_role':'exploratory mechanism diagnosis of previously observed data','smoke':a.smoke})
    dump(meta_path,meta);print(json.dumps({'status':'PASS','output':str(out),'states':len(y),'seconds':meta['total_seconds']}),flush=True)

if __name__=='__main__':main()
