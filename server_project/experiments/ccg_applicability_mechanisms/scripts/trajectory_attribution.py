#!/usr/bin/env python3
"""Read-only attribution of the frozen hydraulic low-budget trajectory gap."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import argparse,csv,hashlib,json,platform,time
from pathlib import Path
import numpy as np
TASKS=['cooler','valve','pump','accumulator']
METHODS=['ccg','oof_global','knn_empirical_gain','plugin_eig','posterior_mean_separation']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvwrite(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--project-root',type=Path,required=True);a=ap.parse_args();root=a.root.resolve();project=a.project_root.resolve()
    assert platform.system()=='Linux' and Path(root).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    protocol=root/'configs/protocol.json';cfg=json.loads(protocol.read_text());out=root/'results';out.mkdir(exist_ok=True)
    assert not(out/'trajectory_attribution.json').exists()
    t0=time.perf_counter();inputs={str(protocol):sha(protocol)};summary=[];stages=[];channels=[];draw_paths=[]
    for cohort,directory,resultdir,datafile in [('development','hydraulic_development_validation','development_v1','validation_temporal.npz'),('test','hydraulic_final_test','final_test_v1','test_temporal.npz')]:
        parent=project/'experiments'/directory;p=parent/'data'/datafile;inputs[str(p)]=sha(p);z=np.load(p);y=z['y'];ids=z['cycle_ids'];g=z['group_ids'];groups,gi=np.unique(g,return_inverse=True);n=len(ids)
        correct=np.empty((n,4,5,15));nll=np.empty_like(correct)
        for ti,task in enumerate(TASKS):
          for mi,method in enumerate(METHODS):
            p=parent/'results'/resultdir/f'rollout_{task}_{method}.npz';inputs[str(p)]=sha(p);tr=np.load(p)
            np.testing.assert_array_equal(tr['cycle_ids'],ids);np.testing.assert_array_equal(tr['y'],y[:,ti]);lq=tr['logp'];correct[:,ti,mi]=(lq.argmax(axis=2)==y[:,ti,None]);nll[:,ti,mi]=-lq[np.arange(n)[:,None],np.arange(15)[None],y[:,ti,None]]
            for b in range(4):
              for ch in range(14):channels.append({'cohort':cohort,'task':task,'method':method,'decision_budget':b,'channel':str(z['physical_channels'][ch]),'count':int((tr['selected_channels'][:,b]==ch).sum()),'fraction':float((tr['selected_channels'][:,b]==ch).mean())})
        rng=np.random.default_rng(cfg['statistics']['seed']);counts=[];proposals=0
        while len(counts)<cfg['statistics']['bootstrap_replicates']:
            count=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)));w=count[gi];proposals+=1
            if all(np.all(np.bincount(y[:,ti],weights=w,minlength=len(np.unique(y[:,ti])))>0) for ti in range(4)):counts.append(count)
        counts=np.asarray(counts);wr=counts[:,gi].astype(float);bac=np.empty((4,5,15));boot=np.empty((len(counts),4,5,5))
        for ti in range(4):
            labels=np.unique(y[:,ti]);bac[ti]=np.mean([correct[y[:,ti]==c,ti].mean(axis=0) for c in labels],axis=0)*100
            boot[:,ti]=0
            for c in labels:
                ix=y[:,ti]==c;boot[:,ti]+=(wr[:,ix]@correct[ix,ti,:,:5].reshape(ix.sum(),-1)).reshape(len(wr),5,5)/wr[:,ix].sum(axis=1)[:,None,None]/len(labels)*100
        aucw=np.array([.5,1,1,1,.5])/4;aucs=bac[:,:,:5]@aucw;bdraw=boot@aucw
        for ti,task in enumerate(TASKS+['macro4']):
            point=aucs[ti] if ti<4 else aucs.mean(axis=0);draw=bdraw[:,ti] if ti<4 else bdraw.mean(axis=1)
            bpoint=bac[ti,:,:5] if ti<4 else bac[:,:,:5].mean(axis=0);bboot=boot[:,ti] if ti<4 else boot.mean(axis=1)
            for mi,method in enumerate(METHODS):
                delta=float(point[mi]-point[0]);ci=np.quantile(draw[:,mi]-draw[:,0],[.025,.975])
                summary.append({'cohort':cohort,'task':task,'method':method,'BAC_AUC':float(point[mi]),'difference_vs_ccg_pp':delta,'ci_low':float(ci[0]),'ci_high':float(ci[1]),'sources':n,'clusters':len(groups)})
                for b in range(5):
                    contribution=(bpoint[mi,b]-bpoint[0,b])*aucw[b];interval=np.quantile((bboot[:,mi,b]-bboot[:,0,b])*aucw[b],[.025,.975])
                    stages.append({'cohort':cohort,'task':task,'method':method,'diagnostic_budget':b,'BAC':float(bpoint[mi,b]),'BAC_difference_vs_ccg_pp':float(bpoint[mi,b]-bpoint[0,b]),'AUC_weight':float(aucw[b]),'AUC_contribution_pp':float(contribution),'ci_low':float(interval[0]),'ci_high':float(interval[1]),'NLL':float(nll[:,ti,mi,b].mean()) if ti<4 else float(nll[:,:,mi,b].mean())})
                assert abs(sum(x['AUC_contribution_pp'] for x in stages if x['cohort']==cohort and x['task']==task and x['method']==method)-delta)<1e-10
        p=out/f'hydraulic_trajectory_bootstrap_{cohort}.npz';np.savez_compressed(p,groups=groups,counts=counts,cycle_ids=ids,group_ids=g,y=y,task_names=np.array(TASKS),methods=np.array(METHODS),bootstrap_bac=boot,bootstrap_auc=bdraw);draw_paths.append(str(p));print(cohort,'complete',n,len(groups),'bootstrap_proposals',proposals,flush=True)
    csvwrite(out/'hydraulic_trajectory_summary.csv',summary);csvwrite(out/'hydraulic_budget_gap_contributions.csv',stages);csvwrite(out/'hydraulic_read_channel_frequencies.csv',channels)
    manifest={'status':'PASS','analysis_kind':'exploratory analysis of already evaluated trajectories','inputs_sha256':inputs,'bootstrap_paths':draw_paths,'seconds':time.perf_counter()-t0,'exact_stage_sum_verified':True,'main_metric':'normalized BAC-AUC t=0,1,2,3,4','interpretation':'Budget contributions locate when gaps appear; do not identify counterfactual effects of one isolated action'}
    assert all(sha(Path(p))==h for p,h in inputs.items());(out/'trajectory_attribution.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest),flush=True)
if __name__=='__main__':main()
