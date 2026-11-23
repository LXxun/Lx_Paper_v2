"""Independent array-level checks, no imports from the fitting/evaluation scripts."""
from pathlib import Path
import json
import hashlib
import argparse
from datetime import datetime
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE.parents[2]
SNAP=ROOT/'outputs/sci_minimal/results/reliability_decision_exp012_snapshot'
EXP=SNAP/'outputs/reliability_decision_exp012/experiment'

def jload(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def nz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sigmoid(x):
    ans=np.empty_like(x); good=x>=0
    ans[good]=1/(1+np.exp(-x[good])); e=np.exp(x[~good]);ans[~good]=e/(1+e)
    return ans
def lse(x,axis):
    mx=x.max(axis=axis,keepdims=True)
    return np.squeeze(mx+np.log(np.exp(x-mx).sum(axis=axis,keepdims=True)),axis=axis)
def alpha(c,features,z):
    if c['kind']=='constant':return np.full(len(features),c['alpha'])
    if c['kind']=='piecewise':return np.asarray(c['alphas'])[np.digitize(features[:,4],[.5,.8,.95],right=False)]
    return sigmoid(c['intercept']+z@np.asarray(c['slopes']))

def main(training_only=False):
    errors={}
    def eq(name,a,b,rtol=1e-9,atol=1e-11):
        aa=np.asarray(a);bb=np.asarray(b)
        np.testing.assert_allclose(aa,bb,rtol=rtol,atol=atol,equal_nan=True,err_msg=name)
        err=np.abs(aa-bb); finite=err[np.isfinite(err)]
        errors[name]=float(finite.max()) if finite.size else 0.
    train=nz(EXP/'training/tep/states.npz')
    cand=jload(BASE/'training/model_candidates.json'); fits=jload(BASE/'training/all_six_fits.json')
    cm=train['candidate_mask'];w=train['training_weight']; count=cm.sum(axis=1)
    x=train['features_raw'];mean=(w[:,None]*x).sum(axis=0);scale=np.sqrt((w[:,None]*(x-mean)**2).sum(axis=0));scale=np.where(scale>1e-12,scale,1)
    eq('training_feature_mean',mean,cand['feature_mean']);eq('training_feature_scale',scale,cand['feature_scale'])
    z=(x-mean)/scale;s2=np.sum(w*np.nansum(train['Delta']**2,axis=1)/count)
    eq('training_s2',s2,cand['s2'])
    d=np.where(cm,train['GNN']-train['Gq'],0);e=np.where(cm,train['Gq']-train['Delta'],0)
    aa=(d*d).sum(axis=1)/count;bb=(d*e).sum(axis=1)/count;cc=(e*e).sum(axis=1)/count
    eq('global_closed_form',cand['candidates']['B_global']['alpha'],np.clip(-w@bb/(w@aa),0,1))
    group=np.digitize(x[:,4],[.5,.8,.95],right=False)
    for g in range(4):
        idx=group==g
        opt=np.clip(-w[idx]@bb[idx]/(w[idx]@aa[idx]),0,1)
        eq('segment_'+str(g)+'_closed_form',opt,cand['candidates']['C_confidence']['alphas'][g])
    train_rows=[]
    for name,c in cand['candidates'].items():
        a=alpha(c,x,z);pred=train['Gq']+a[:,None]*(train['GNN']-train['Gq'])
        mse=float(w@(np.nansum((pred-train['Delta'])**2,axis=1)/count))
        penalty=.5*c.get('slope_l2',0)*np.square(c.get('slopes',[0])).sum()
        eq(name+'_training_mse',mse,cand['training_metrics'][name]['data_mse'])
        eq(name+'_training_penalty',penalty,cand['training_metrics'][name]['regularization_penalty'])
        eq(name+'_training_total',mse/s2+penalty,cand['training_metrics'][name]['total_objective'])
        saved_dist=cand['training_metrics'][name]['alpha_distribution']
        for key,value in [('min',a.min()),('max',a.max()),('weighted_mean',w@a),('unweighted_mean',a.mean()),
                          ('weighted_fraction_below_1e-5',w@(a<1e-5)),('weighted_fraction_above_0.01',w@(a>.01)),
                          ('weighted_fraction_above_0.1',w@(a>.1))]:
            eq(name+'_alpha_'+key,value,saved_dist[key])
        order=np.argsort(a,kind='stable');cdf=np.cumsum(w[order])/w.sum()
        for p,value in saved_dist['weighted_quantiles'].items():
            eq(name+'_alpha_quantile_'+p,a[order][min(np.searchsorted(cdf,float(p),side='left'),len(a)-1)],value)
        train_rows.append({'method':name,'mse':mse,'penalty':float(penalty),'total':float(mse/s2+penalty)})
    assert len(fits)==6 and {(r['lambda'],r['initial_alpha']) for r in fits}=={(l,a) for l in (0,.01) for a in (.01,.1,.5)}
    for fit in fits:
        pars=fit['parameters'];a=sigmoid(pars['intercept']+z@np.asarray(pars['slopes']))
        mse=float(w@(cc+2*a*bb+a*a*aa));reg=.5*fit['lambda']*np.square(pars['slopes']).sum()
        gradfactor=w*2*(aa*a+bb)/s2*a*(1-a)
        grad=np.r_[gradfactor.sum(),z.T@gradfactor+fit['lambda']*np.asarray(pars['slopes'])]
        eq(fit['fit_id']+'_mse',mse,fit['final_metrics']['data_mse'])
        eq(fit['fit_id']+'_total',mse/s2+reg,fit['final_metrics']['total_objective'])
        eq(fit['fit_id']+'_gradient',abs(grad).max(),fit['final_metrics']['gradient_inf_norm'])
    for l,name in [(.01,'E_original_regularization'),(0,'E_zero_regularization')]:
        selected=min([r for r in fits if r['lambda']==l and r['success'] and r['finite']],key=lambda r:r['final_metrics']['total_objective'])
        assert selected['fit_id']==cand['candidates'][name]['selected_fit_id']
    result={'status':'PASS','training':train_rows,'checks':errors,'new_optimization_count':6,
            'fit_selection_uses_training_objective_only':True,'independent_script_imports_training_or_evaluation_code':False}
    if training_only:
        dump(HERE/'independent_training_verification.json',result)
        print(json.dumps({'training_checks':len(errors),'max_absolute_error':max(errors.values())}));return
    st=nz(BASE/'evaluation/shared_states_and_predictions.npz');sm=jload(BASE/'evaluation/summary.json')
    fitlock=jload(BASE/'training/fit_lock.json');evallock=jload(BASE/'evaluation/evaluation_start_lock.json')
    assert datetime.fromisoformat(fitlock['frozen_at_utc'])<datetime.fromisoformat(evallock['utc'])
    assert evallock['training_lock_sha256']==sha(BASE/'training/fit_lock.json')
    assert evallock['model_candidates_sha256']==sha(BASE/'training/model_candidates.json')==fitlock['model_candidates_sha256']
    assert evallock['boundary_audit_sha256']==sha(HERE/'train_validation_boundary.json')
    bank=nz(SNAP/'outputs/reliability_v1/reference_bank.npz');valid=nz(EXP/'tep/validation/validation_arrays.npz')
    methods=st['method_names'].tolist();budgets=np.array([0,1,2,4,8,12,16]);n=278;k=7;m=6
    mask=st['mask']; legal=~mask; source=st['source'];xx=(valid['X']-bank['scaler_mean'])/bank['scaler_scale']
    np.testing.assert_array_equal(st['original_rows'],valid['original_rows'][source]);np.testing.assert_array_equal(st['source_seeds'],valid['seed'][source])
    np.testing.assert_array_equal(st['y'],valid['y'][source]);np.testing.assert_array_equal(st['candidate_mask'],legal)
    eq('observed_coordinates',st['observed'],np.where(mask,xx[source],np.nan))
    terms=-.5*(np.log(2*np.pi*bank['variances'])[None]+(xx[source,None]-bank['means'][None])**2/bank['variances'][None])
    lp=np.where(mask[:,None],terms,0).sum(axis=2);lp-=lse(lp,1)[:,None]
    eq('holdout_diagnostic_logq',lp,st['logq']);eq('holdout_diagnostic_q',np.exp(lp),st['q'])
    delta=terms[np.arange(len(source)),st['y']]-lse(lp[:,:,None]+terms,1)
    eq('all_holdout_actual_gain_targets',delta,st['Delta'])
    zval=(st['features_raw']-mean)/scale
    eq('holdout_trainonly_standardization',zval,st['features_standardized'])
    av=np.column_stack([alpha(cand['candidates'][name],st['features_raw'],zval) for name in methods])
    eq('all_holdout_alphas',av,st['alpha'])
    eq('holdout_Gq',np.einsum('scj,sc->sj',st['H'],st['q']),st['Gq'])
    eq('holdout_GNN',np.einsum('scj,sc->sj',st['H'],st['neighbor']),st['GNN'])
    pred=st['Gq'][:,:,None]+av[:,None,:]*(st['GNN']-st['Gq'])[:,:,None]
    eq('all_holdout_candidate_scores',pred,st['scores'])
    chosen=np.argmax(np.where(legal[:,:,None],pred,-np.inf),axis=1)
    np.testing.assert_array_equal(chosen,st['chosen'])
    mse=np.sum(np.where(legal[:,:,None],(pred-delta[:,:,None])**2,0),axis=1)/legal.sum(axis=1)[:,None]
    gain=delta[np.arange(len(source))[:,None],chosen]
    eq('all_perstate_MSE',mse,st['candidate_mse']);eq('all_selected_actual_gain',gain,st['selected_actual_gain'])
    # One independent fixed-parameter H calculation per covered budget.
    checked=[0,8,16,24,32,40,48]
    ref_y=bank['y'];ell=bank['oof_terms'];trueell=ell[np.arange(len(ref_y)),ref_y]
    for s in checked:
        diff=np.where(mask[s],np.nan_to_num(st['observed'][s])-bank['X'],0)
        distance=(diff**2/bank['variances'][ref_y]).sum(axis=1)/max(mask[s].sum(),1)
        refgain=trueell-lse(lp[s,None,:,None]+ell,1)
        hh=np.zeros((28,41))
        for c in range(28):
            ids=ref_y==c;logits=-distance[ids]/(.5);ww=np.exp(logits-lse(logits,0));ess=1/np.square(ww).sum();rho=ess/(ess+8)
            ww=rho*ww+(1-rho)/ids.sum();hh[c]=ww@refgain[ids]
        hh[:,mask[s]]=0
        eq('independent_frozen_H_state_'+str(s),hh,st['H'][s])
    y=valid['y'];counts=np.bincount(y,minlength=28);fw=np.repeat((1/(28*counts[y]*7))[:,None],7,axis=1)
    ix=nz(BASE/'evaluation/bootstrap_indices.npz')['indices']
    assert ix.shape==(2000,278)
    for b in range(len(ix)):np.testing.assert_array_equal(np.bincount(y[ix[b]],minlength=28),counts)
    # Regenerate fixed masks solely from constants: independent from data values/labels.
    rng=np.random.default_rng(2026111817);expected_mask=np.zeros((278,7,41),bool)
    for i in range(278):
        for j,b in enumerate(budgets):expected_mask[i,j,rng.choice(41,int(b),replace=False)]=True
    np.testing.assert_array_equal(expected_mask,mask.reshape(278,7,41))
    maxq=st['q'].max(axis=1).reshape(n,k);conf=np.digitize(maxq,[.5,.8,.95],right=False)
    groups={'all_budgets':np.ones((n,k),bool),'selection_primary_budget_lt16':np.tile(budgets<16,(n,1)),
            'nonempty_budget_gt0':np.tile(budgets>0,(n,1))}
    groups.update({'budget_'+str(b):np.tile(budgets==b,(n,1)) for b in budgets})
    groups.update({name:conf==i for i,name in enumerate(['q_0_0.5','q_0.5_0.8','q_0.8_0.95','q_0.95_1'])})
    groups['low_confidence_lt0.5']=maxq<.5;groups['high_confidence_ge0.95']=maxq>=.95
    # Calculate per-draw quantities by direct indexed resampling, not stored draws or evaluator aggregation.
    saved_draws=nz(BASE/'evaluation/bootstrap_metric_draws.npz'); points={}; draws={}
    for g,take in groups.items():
        wg=fw*take;denom=wg.sum();drawden=wg[ix].sum(axis=(1,2))
        for metric,arr in [('candidate_mse',mse.reshape(n,k,m)),('selected_actual_gain',gain.reshape(n,k,m))]:
            point=(wg[:,:,None]*arr).sum(axis=(0,1))/denom
            perrun=(wg[:,:,None]*arr).sum(axis=1)
            dist=perrun[ix].sum(axis=1)/drawden[:,None]
            eq(g+'_'+metric+'_bootstrap',dist,saved_draws[g+'__'+metric])
            points[g,metric]=point;draws[g,metric]=dist
    for row in sm['metrics']:
        name=row['stratum'];metric=row['metric'];j=methods.index(row['method']);dist=draws[name,metric][:,j]
        eq(name+metric+row['method']+'_point',points[name,metric][j],row['value'])
        eq(name+metric+row['method']+'_ci',np.nanpercentile(dist,[2.5,97.5]),[row['ci95_low'],row['ci95_high']])
    for row in sm['comparisons']:
        g,metric=row['stratum'],row['metric'];j=methods.index(row['method']);r=methods.index(row['reference']);dist=draws[g,metric]
        diff=dist[:,j]-dist[:,r];p=points[g,metric]
        key=g+metric+row['method']+row['reference']
        eq(key+'_paired_point',p[j]-p[r],row['difference']);eq(key+'_paired_ci',np.nanpercentile(diff,[2.5,97.5]),[row['ci95_low'],row['ci95_high']])
        if metric=='candidate_mse':
            eq(key+'_relative_point',100*(p[j]-p[r])/p[r],row['relative_difference_percent'])
            eq(key+'_relative_ci',np.nanpercentile(100*diff/dist[:,r],[2.5,97.5]),[row['relative_ci95_low_percent'],row['relative_ci95_high_percent']])
    for row in sm['alpha_distribution']:
        g=row['stratum'];j=methods.index(row['method']);wg=fw*groups[g];vals=av[:,j].reshape(n,k)
        eq(g+row['method']+'_alpha_weighted_mean',np.sum(wg*vals)/wg.sum(),row['weighted_mean'])
        active=wg>0;order=np.argsort(vals[active],kind='stable');ordered=vals[active][order];cdf=np.cumsum(wg[active][order])/wg.sum()
        for p,key in [(0,'min'),(.1,'p10'),(.5,'median'),(.9,'p90'),(1,'max')]:
            eq(g+row['method']+'_alpha_'+key,ordered[min(np.searchsorted(cdf,p,side='left'),len(ordered)-1)],row[key])
        frac=np.sum(wg*(chosen[:,j]!=chosen[:,0]).reshape(n,k))/wg.sum()
        eq(g+row['method']+'_choice_change_fraction',frac,row['selected_candidate_differs_from_A_weight_fraction'])
    result.update({'evaluation_runs':278,'evaluation_states':1946,'heldout_all_candidates_recomputed':True,
      'all_2000_bootstrap_draws_recomputed':True,'independent_H_states':checked,
      'all_comparison_CIs_recomputed':True,'all_method_selections_legal':True,
      'all_shared_masks_reproduced_without_labels_or_values':True,
      'candidate_freeze_precedes_numeric_evaluation':True,
      'freeze_utc':fitlock['frozen_at_utc'],'evaluation_open_utc':evallock['utc'],
      'checks':errors,'max_absolute_check_error':max(errors.values()),
      'error_note':'The largest absolute check difference is a relative-CI percentage under severe unregularized high-confidence error; use raw MSE/target check entries for nats^2/nats error.',
      'verified_training_candidates_sha256':sha(BASE/'training/model_candidates.json'),
      'verified_shared_states_sha256':sha(BASE/'evaluation/shared_states_and_predictions.npz')})
    dump(HERE/'independent_result_verification.json',result)
    print(json.dumps({'status':'PASS','checks':len(errors),'max_absolute_error':max(errors.values())}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--training-only',action='store_true');args=p.parse_args()
    main(args.training_only)
