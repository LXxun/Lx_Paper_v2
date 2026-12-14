"""HYD-005 deterministic final-test features; no fit, no parameter selection."""
from pathlib import Path
import argparse,json,hashlib,time,platform
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for name in ['root','source-root','adaptation-root','backend-root','development-root']:ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args(); root=a.root.resolve(); source=a.source_root.resolve()
    assert platform.system()=='Linux' and root.is_relative_to(Path(__file__).resolve().parents[3])
    out=root/'data/test_temporal.npz'
    assert not out.exists()
    protocol=json.loads((root/'configs/protocol.json').read_text())
    assert protocol['final_test_evaluation_authorized'] is True
    assert protocol['test_set_numeric_read'] is True
    start=time.perf_counter()
    assert json.loads((a.backend_root/'results/pilot_verification.json').read_text())['status']=='PASS'
    src=source/'data/processed/test.npz'
    lock=json.loads((source/'configs/data_split_lock.json').read_text())
    assert sha(src)==lock['inputs_sha256']['data/processed/test.npz']
    with np.load(src,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    assert d['X'].shape==(423,14,4) and len(np.unique(d['group_ids']))==63
    with np.load(source/'data/processed/train.npz',allow_pickle=False) as z:
        assert not set(d['cycle_ids'])&set(z['cycle_ids'])
        assert not set(d['group_ids'])&set(z['group_ids'])
    with np.load(source/'data/processed/validation.npz',allow_pickle=False) as z:
        assert not set(d['cycle_ids'])&set(z['cycle_ids'])
        assert not set(d['group_ids'])&set(z['group_ids'])
    slots={int(c):i for i,c in enumerate(d['cycle_ids'])}
    x=np.empty((423,14,16));audits=[]
    for j,ch in enumerate(d['physical_channels'].tolist()):
        hz=100 if ch.startswith('PS') or ch=='EPS1' else 10 if ch.startswith('FS') else 1
        seen=set();err=0.
        with (source/'data/raw/uci_original'/f'{ch}.txt').open() as f:
            for cid,line in enumerate(f,1):
                if cid not in slots:continue
                raw=np.fromstring(line,sep=' ');assert raw.shape==(60*hz,) and np.isfinite(raw).all()
                i=slots[cid]; base=np.array([raw.mean(),raw.std(ddof=0),raw.min(),raw.max()])
                np.testing.assert_allclose(base,d['X'][i,j],rtol=1e-12,atol=1e-12)
                err=max(err,float(np.max(np.abs(base-d['X'][i,j]))))
                seg=raw.reshape(6,10*hz)
                x[i,j]=np.r_[base,np.stack([seg.mean(axis=1),seg.std(axis=1,ddof=0)],axis=1).ravel()]
                seen.add(cid)
        assert len(seen)==423
        audits.append({'channel':ch,'rows':423,'base_error':err})
    assert np.isfinite(x).all()
    out.parent.mkdir(exist_ok=True)
    names=['mean','std_ddof0','min','max']+[f'bin{b}_{v}' for b in range(6) for v in ['mean','std_ddof0']]
    np.savez_compressed(out,X=x,statistics=np.array(names),**{k:v for k,v in d.items() if k not in ['X','statistics']})
    result={'status':'PASS','scope':'deterministic frozen featuremap on authorized finaltest rows; nofit',
            'n_cycles':423,'n_groups':63,'shape':list(x.shape),'source_sha256':sha(src),'output_sha256':sha(out),
            'class_counts':{str(t):np.bincount(d['y'][:,j]).tolist() for j,t in enumerate(d['task_names'])},
            'channel_audits':audits,'seconds':time.perf_counter()-start,'final_test_features_prepared':True,'final_test_scored':False}
    (root/'provenance/test_feature_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
