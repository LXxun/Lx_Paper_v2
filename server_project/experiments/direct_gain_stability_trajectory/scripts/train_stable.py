#!/usr/bin/env python3
"""DGR-004 finite stability comparison; execute on the authorized CUDA server."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='2'
import argparse,hashlib,json,platform,random,socket,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from data_adapter import common_network_coordinates,network_features,masked_state_mse
from direct_gain_model import DirectGainRegressor,candidate_mse_torch

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def load(p):
    with np.load(p,allow_pickle=False) as z: return {k:z[k] for k in z.files}
def weights(y):
    c=np.bincount(y); return 1/(len(c)*c[y])
def utc(): return datetime.now(timezone.utc).isoformat()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--project-root',type=Path,required=True);a=ap.parse_args()
    root=a.root.resolve(); project=a.project_root.resolve()
    assert platform.system()=='Linux' and Path(root).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    cfg=json.loads((root/'configs/protocol.json').read_text()); tr=cfg['training']
    assert json.loads((root/'data/boundary.json').read_text())['status']=='PASS'
    assert not (root/'training/selection_lock.json').exists(),'Completed selection is immutable'
    torch.set_num_threads(2);torch.set_num_interop_threads(2);torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available();device='cuda:0';torch.cuda.set_per_process_memory_fraction(.30,0)
    paths={'states':project/'outputs/reliability_decision_exp012/experiment/training/tep/states.npz',
      'nested':project/'outputs/reliability_decision_exp012/experiment/training/tep/nested_arrays.npz',
      'model':project/'outputs/reliability_decision_exp012/experiment/training/tep/model.json',
      'bank':project/'outputs/reliability_v1/reference_bank.npz',
      'dev':project/'experiments/direct_gain_regression_development/evaluation/shared_states_and_predictions.npz'}
    paths.update({name:root/'scripts'/name for name in ['train_stable.py','data_adapter.py','direct_gain_model.py']})
    paths['protocol']=root/'configs/protocol.json'
    hashes={k:sha(p) for k,p in paths.items()};s,n,b,d=(load(paths[k]) for k in ['states','nested','bank','dev'])
    s2=float(json.loads(paths['model'].read_text())['s2'])
    assert s['mask'].shape==(8099,41) and len(np.unique(s['source_row']))==1157
    assert np.array_equal(s['candidate_mask'],~s['mask'])
    assert np.allclose(s['training_weight'].sum(),1)
    x=common_network_coordinates(s['observed_x'],s['mask'],s['fold_id'],n,b)
    f=network_features(x,s['mask'],s['q']); fd=network_features(d['observed_x'],d['mask'],d['q'])
    idx=d['budget']<16; devweights=weights(d['y'][idx]); assert np.isclose(devweights.sum(),1)
    np.testing.assert_allclose(np.dot(s['training_weight'],masked_state_mse(np.zeros_like(s['Delta']),s['Delta'],s['candidate_mask'])),s2,atol=1e-10)
    altered=x.copy();altered[~s['mask']]=123456
    np.testing.assert_array_equal(f,network_features(altered,s['mask'],s['q'],validate_observed=False))
    xt=torch.tensor(f,dtype=torch.float32,device=device);yt=torch.tensor(s['Delta']/np.sqrt(s2),dtype=torch.float32,device=device)
    mt=torch.tensor(s['candidate_mask'],device=device);wt=torch.tensor(s['training_weight'],dtype=torch.float32,device=device)
    xd=torch.tensor(fd[idx],dtype=torch.float32,device=device)
    targetd=d['Delta'][idx];maskd=d['candidate_mask'][idx]
    envpath=root/'training/environment.json'
    if envpath.exists(): assert json.loads(envpath.read_text())['input_sha256']==hashes
    else: dump(envpath,{'utc':utc(),'host':"anonymous",'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),'visible_devices':torch.cuda.device_count(),'threads':2,'input_sha256':hashes,'protocol_sha256':sha(root/'configs/protocol.json'),'unread_isolation_pass':True,'training_states':len(f),'development_states':int(idx.sum()),'s2':s2})
    start=time.perf_counter(); summaries=[]
    for conf in cfg['configurations']:
      for seed in cfg['seeds']:
        out=root/'training/runs'/f"{conf['id']}_seed_{seed}";out.mkdir(parents=True,exist_ok=True)
        if (out/'summary.json').exists():
            previous=json.loads((out/'summary.json').read_text());assert previous['protocol_sha256']==sha(root/'configs/protocol.json') and previous['input_sha256']==hashes
            assert previous['seed']==seed and previous['config']==conf and sha(root/previous['checkpoint'])==previous['sha256']
            summaries.append(previous);continue
        assert not any(out.iterdir()),'Partial run requires explicit diagnosis and archival'
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        rng=np.random.default_rng(seed);model=DirectGainRegressor(width=conf['width'],dropout=conf['dropout']).to(device)
        optim=torch.optim.Adam(model.parameters(),lr=conf['lr'],weight_decay=tr['weight_decay'])
        def assess():
            model.eval()
            with torch.no_grad(): pred=model.gains(xt,s2).cpu().numpy().astype(np.float64); pd=model.gains(xd,s2).cpu().numpy().astype(np.float64)
            return float(np.dot(s['training_weight'],masked_state_mse(pred,s['Delta'],s['candidate_mask']))),float(np.dot(devweights,masked_state_mse(pd,targetd,maskd)))
        def checkpoint(path,epoch,tm,dm):
            torch.save({'model_state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'s2':s2,'epoch':epoch,'train_mse':tm,'dev_mse':dm,'network_configuration':conf,'seed':seed,'input_sha256':hashes},path)
        runstart=time.perf_counter();torch.cuda.reset_peak_memory_stats();tm,dm=assess();besttrain=tm;bestdev=dm;bestepoch=0;significant=dm;lastsignificant=0
        checkpoint(out/'best_development.pt',0,tm,dm);checkpoint(out/'best_training.pt',0,tm,dm)
        curves=[{'epoch':0,'train_mse':tm,'dev_mse':dm,'elapsed_seconds':0.}]
        for epoch in range(1,tr['max_epochs']+1):
            model.train();order=rng.permutation(len(f))
            for st in range(0,len(f),tr['batch_size']):
                ii=torch.as_tensor(order[st:st+tr['batch_size']],device=device);optim.zero_grad(set_to_none=True)
                loss=(wt[ii]*candidate_mse_torch(model(xt[ii]),yt[ii],mt[ii])).sum()*(len(f)/len(ii))
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                loss.backward();optim.step()
            tm,dm=assess();curves.append({'epoch':epoch,'train_mse':tm,'dev_mse':dm,'train_normalized_mse':tm/s2,'regularization_term':0.,'elapsed_seconds':time.perf_counter()-runstart})
            if tm<besttrain: besttrain=tm;checkpoint(out/'best_training.pt',epoch,tm,dm)
            if dm<bestdev: bestdev=dm;bestepoch=epoch;checkpoint(out/'best_development.pt',epoch,tm,dm)
            if dm<significant*(1-tr['relative_tolerance']):significant=dm;lastsignificant=epoch
            if epoch%25==0: print(json.dumps({'config':conf['id'],'seed':seed,'epoch':epoch,'train_mse':tm,'dev_mse':dm,'best_dev_epoch':bestepoch}),flush=True)
            if epoch-lastsignificant>=tr['patience']: break
        checkpoint(out/'last.pt',epoch,tm,dm)
        cp=torch.load(out/'best_development.pt',map_location='cpu',weights_only=True);model.load_state_dict(cp['model_state_dict']);reloadtrain,reloaddev=assess();assert abs(reloaddev-bestdev)<1e-10
        dump(out/'training_curve.json',curves)
        summary={'config':conf,'seed':seed,'epochs':epoch,'stop_reason':'development_patience' if epoch<tr['max_epochs'] else 'max_epochs','best_dev_epoch':bestepoch,'best_dev_mse':bestdev,'best_train_mse':besttrain,'selected_train_mse':reloadtrain,'last_train_mse':tm,'last_dev_mse':dm,'initial_train_mse':curves[0]['train_mse'],'initial_dev_mse':curves[0]['dev_mse'],'training_seconds':time.perf_counter()-runstart,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'checkpoint':str((out/'best_development.pt').relative_to(root)),'sha256':sha(out/'best_development.pt'),'protocol_sha256':sha(root/'configs/protocol.json'),'utc':utc()}
        summary['input_sha256']=hashes
        dump(out/'summary.json',summary);summaries.append(summary);print(json.dumps(summary),flush=True)
    ranking=[{'config':c,'mean_development_mse':float(np.mean([s['best_dev_mse'] for s in summaries if s['config']['id']==c['id']])),'sd_development_mse':float(np.std([s['best_dev_mse'] for s in summaries if s['config']['id']==c['id']],ddof=1))} for c in cfg['configurations']]
    selected=min(ranking,key=lambda x:x['mean_development_mse']);models=[{k:s[k] for k in ['seed','checkpoint','sha256','best_dev_epoch','best_dev_mse']} for s in summaries if s['config']['id']==selected['config']['id']]
    lock={'utc':utc(),'selected_config':selected['config'],'models':models,'ranking':ranking,'selection_data':'278 development sources; t<16 candidate MSE','evaluation_results_used':False,'protocol_sha256':sha(root/'configs/protocol.json'),'input_sha256':hashes,'total_seconds':time.perf_counter()-start}
    assert {k:sha(p) for k,p in paths.items()}==hashes,'Frozen inputs/code changed during training'
    dump(root/'training/selection_lock.json',lock);print(json.dumps(lock),flush=True)

if __name__=='__main__':main()
