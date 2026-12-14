#!/usr/bin/env python3
"""Source identity, frozen dependencies and observed-only input preparation."""
import argparse,hashlib,json,platform
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def records(p):return [json.loads(t) for t in Path(p).read_text().splitlines() if t.strip()]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);ap.add_argument('--project-root',required=True,type=Path);ap.add_argument('--fresh',action='store_true');a=ap.parse_args()
    root=a.root.resolve();p=a.project_root.resolve();assert platform.system()=='Linux' and Path(root).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    b=load(p/'outputs/reliability_v1/reference_bank.npz')
    def save(name,z):
        out=root/'data'/f'cohort_{name}.npz';assert not out.exists()
        np.savez_compressed(out,X=(z['X']-b['scaler_mean'])/b['scaler_scale'],y=z['y'],seed=z['seed'],run_id=z['run_id'],fault_id=z['y']+1)
        return {'path':str(out),'sha256':sha(out),'sources':len(z['y']),'class_counts':np.bincount(z['y'],minlength=28).tolist()}
    manifests=sorted((p/'data/tep').glob('mode1*/run_manifest.jsonl'))
    if a.fresh:
        source=root/'data/fresh_source';fresh=load(source/'baseline_arrays.npz');rec=records(source/'run_manifest.jsonl')
        old=[r for m in manifests for r in records(m)];oldseeds={int(r['seed']) for r in old};oldkeys={(int(r['fault_id']),int(r['run_id'])) for r in old}
        assert len(rec)==560 and {(int(r['fault_id']),int(r['run_id'])) for r in rec}=={(f,r) for f in range(1,29) for r in range(141,161)}
        included=[r for r in rec if r['status']=='included'];seeds=[int(r['seed']) for r in included]
        assert len(set(seeds))==len(seeds) and not(set(seeds)&oldseeds)
        assert not ({(int(r['fault_id']),int(r['run_id'])) for r in included}&oldkeys)
        assert set(fresh['seed'].tolist())==set(seeds) and len(fresh['y'])==len(included)
        assert all(np.bincount(fresh['y'],minlength=28)>0)
        report=save('fresh',fresh)
        report.update(status='PASS',independent_sources=True,requested=560,included=len(included),excluded=[r for r in rec if r['status']!='included'],old_manifest_sha256={str(m):sha(m) for m in manifests},old_numeric_seed_overlap=0,old_fault_run_overlap=0,meaning='new sources; same Mode1/Mag100 condition, not new operating conditions',extractor_split_field='ignored: all eligible prespecified Run141-160 sources are evaluation-only; no model fitting',source_manifest_sha256=sha(source/'run_manifest.jsonl'))
        dump(root/'data/fresh_boundary.json',report);print(json.dumps(report));return
    raw=load(p/'data/tep/mode1_minimal_v1/baseline_arrays.npz');nested=load(p/'outputs/reliability_decision_exp012/experiment/training/tep/nested_arrays.npz')
    mapping=json.loads((p/'experiments/direct_gain_regression_development/audit/source_id_mapping.json').read_text())
    train=sorted((r for r in mapping if r['role']=='training'),key=lambda r:r['within_role_row'])
    tridx=np.array([r['original_row'] for r in train]);assert len(tridx)==1157
    np.testing.assert_allclose(raw['X'][tridx],nested['source_X_native'],rtol=0,atol=1e-12);np.testing.assert_allclose((raw['X'][tridx]-b['scaler_mean'])/b['scaler_scale'],b['X'],atol=1e-12)
    old=load(p/'experiments/direct_gain_regression_development/evaluation/shared_states_and_predictions.npz');first=np.unique(old['source'],return_index=True)[1];vi=old['original_rows'][first]
    assert len(vi)==278 and not set(vi.tolist())&set(tridx.tolist())
    assert not set(raw['seed'][vi].tolist())&set(raw['seed'][tridx].tolist())
    np.testing.assert_array_equal(old['source_seeds'][first],raw['seed'][vi]);np.testing.assert_array_equal(old['y'][first],raw['y'][vi])
    assert np.array_equal(nested['source_y'],raw['y'][tridx])
    for f in range(5):assert np.array_equal(nested['outer_fit_mask'][f],nested['source_fold_ids']!=f)
    for i,(f,g) in enumerate(nested['pair_folds']):assert np.array_equal(nested['pair_fit_mask'][i],(nested['source_fold_ids']!=f)&(nested['source_fold_ids']!=g))
    dev={k:raw[k][vi] for k in ['X','y','seed','run_id']};ev=load(p/'outputs/reliability_decision_exp013/experiment/tep/confirmation/confirmation_arrays.npz')
    assert not set(ev['seed'].tolist())&set(raw['seed'].tolist())
    report={'status':'PASS','training_sources':1157,'development_sources':278,'training_development_seed_overlap':0,'nested_outer_and_pair_fit_masks_verified':True,'training_bank_exactly_reconstructed':True,'development_role':'selection for checkpoints/configurations; previously used for method development','evaluation_role':'previously used source-disjoint Run101-120, secondary','development':save('development',dev),'evaluation':save('evaluation',ev),'frozen_bank_sha256':sha(p/'outputs/reliability_v1/reference_bank.npz'),'original_boundary_report_sha256':sha(p/'experiments/direct_gain_regression_development/audit/boundary.json')}
    dump(root/'data/boundary.json',report);print(json.dumps(report))
if __name__=='__main__':main()
