"""Exploratory endpoint check prompted by weak TRAIN-pilot low-budget BAC.

Uses exactly the existing 24 queries/task and fold-0-excluded fitted models.
No training, parameter change, new query sampling, validation or test access.
This post-pilot diagnostic is separate from the frozen formal comparison.
"""
from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
import grouped_acquisition as core

ROOT=Path(__file__).resolve().parents[1]

def main():
    assert platform.system()=='Linux' and Path(ROOT).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    out=ROOT/'results/pilot_full_endpoint_diagnostic.json'
    assert not out.exists()
    start=time.perf_counter()
    with np.load(ROOT/'data/processed/train.npz',allow_pickle=False) as z:
        X,y,ids,folds=[z[k].copy() for k in ['X','y','cycle_ids','fold_ids']]
    pilot=ROOT/'results/train_pilot_v1'
    manifest=json.loads((pilot/'pilot_query_manifest.json').read_text())
    results={}
    for ti,task in enumerate(['cooler','valve','pump','accumulator']):
        chosen=np.array(manifest[task]['training_row_indices'])
        assert np.all(folds[chosen]==0)
        with np.load(ROOT/'models'/f'pilot_excluding_fold0_{task}.npz',allow_pickle=False) as z:
            bank={k:z[k].copy() for k in z.files}
        assert not set(ids[chosen]) & set(bank['source_cycle_ids'])
        z=core.transform(X[chosen],bank)
        logp=core.posterior(z,np.ones((len(chosen),14),dtype=bool),bank)
        target=y[chosen,ti];pred=logp.argmax(axis=1);C=len(bank['means'])
        confusion=np.zeros((C,C),dtype=int)
        np.add.at(confusion,(target,pred),1)
        bac=float(np.mean(np.diag(confusion)/confusion.sum(axis=1)))
        nll=float(-logp[np.arange(len(chosen)),target].mean())
        results[task]={'n_queries':len(chosen),'cycle_ids':ids[chosen].tolist(),'budget':14,
                       'bac':bac,'nll_nats':nll,'confusion_matrix':confusion.tolist(),
                       'model_sha256':hashlib.sha256((ROOT/'models'/f'pilot_excluding_fold0_{task}.npz').read_bytes()).hexdigest()}
    report={'scope':'exploratory training-only endpoint diagnostic after the frozen 0-4 pilot',
            'reason':'Weak low-budget results triggered a fixed-model full-information check.',
            'models_refitted':False,'new_query_samples':False,'validation_or_test_evaluated':False,
            'formal_protocol_changed':False,'results':results,'seconds':time.perf_counter()-start,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:{'bac':v['bac'],'nll':v['nll_nats']} for k,v in results.items()}))

if __name__=='__main__':main()
