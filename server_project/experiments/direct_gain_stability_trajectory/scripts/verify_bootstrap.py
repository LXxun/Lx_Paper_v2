#!/usr/bin/env python3
"""Independently reconstruct the primary paired bootstrap from saved trajectories."""
import argparse,csv,json,hashlib,platform
from pathlib import Path
import numpy as np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--cohort',required=True);a=ap.parse_args();r=a.root.resolve()
    assert platform.system()=='Linux' and Path(r).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    p=r/'analysis'/a.cohort;z=np.load(p/'bootstrap_draws.npz',allow_pickle=False);names=z['method_names'].astype(str).tolist();mi=np.flatnonzero((z['metric_names']=='BAC_AUC')&(z['scopes']=='budgets_0_1_2_4_8')).item()
    ci=names.index('CCG');ai=names.index('DGR_seed_mean');seednames=[f'DGR_seed_{s}' for s in [2026112311,2026112312,2026112313,2026112314,2026112315]]
    n=len(z['y']);y=z['y'];source_weights=1/(28*np.bincount(y)[y]);runs=[];inputs=[p/'bootstrap_draws.npz',p/'paired_comparisons.csv']
    for name in ['CCG']+seednames:
        path=r/'evaluation'/a.cohort/'trajectories'/f'{name}.npz';t=np.load(path,allow_pickle=False);inputs.append(path)
        np.testing.assert_array_equal(t['y'],y);correct=(np.argmax(t['logq'][:,[0,1,2,4,8],:],axis=2)==y[:,None]).astype(float)
        runs.append(correct@np.array([.5,1,1.5,3,2])/8*100)
    runs=np.array(runs).T;conditional=[];double=[]
    for ix,seedix in zip(z['indices'],z['model_seed_indices']):
        assert np.array_equal(np.bincount(y[ix],minlength=28),np.bincount(y,minlength=28))
        means=source_weights[ix]@runs[ix];conditional.append(means[0]-means[1:].mean());double.append(means[0]-means[1:][seedix].mean())
    savedcond=z['conditional_source_draws'][:,ci,mi]-z['conditional_source_draws'][:,ai,mi];saveddouble=z['seed_source_draws'][:,ci,mi]-z['seed_source_draws'][:,ai,mi]
    np.testing.assert_allclose(conditional,savedcond,rtol=0,atol=1e-10);np.testing.assert_allclose(double,saveddouble,rtol=0,atol=1e-10)
    row=next(q for q in csv.DictReader((p/'paired_comparisons.csv').open()) if q['primary_contrast']=='True')
    c=np.percentile(conditional,[2.5,97.5]);d=np.percentile(double,[2.5,97.5]);np.testing.assert_allclose(c,[float(row['source_ci_low']),float(row['source_ci_high'])],rtol=0,atol=1e-10);np.testing.assert_allclose(d,[float(row['seed_source_ci_low']),float(row['seed_source_ci_high'])],rtol=0,atol=1e-10)
    out=r/'verification'/f'{a.cohort}_bootstrap.json';assert not out.exists()
    report={'status':'PASS','cohort':a.cohort,'replicates':len(conditional),'primary':'CCG minus five-seed mean normalized low-budget BAC-AUC','source_ci':c.tolist(),'seed_source_ci':d.tolist(),'maximum_source_draw_error':float(np.max(np.abs(np.array(conditional)-savedcond))),'maximum_seed_source_draw_error':float(np.max(np.abs(np.array(double)-saveddouble))),'inputs_sha256':{str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in inputs}}
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
