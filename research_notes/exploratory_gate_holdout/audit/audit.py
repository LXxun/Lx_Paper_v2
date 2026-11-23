"""Read-only provenance audit for the exploratory TEP gate development holdout.

All original inputs are read-only. Writes are confined to this audit directory.
Moment identities verify stored fitted parameters; no diagnosis is fitted or replaced.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SNAP = ROOT / 'outputs/sci_minimal/results/reliability_decision_exp012_snapshot'
EXP = SNAP / 'outputs/reliability_decision_exp012/experiment'
BASE = ROOT / 'outputs/sci_minimal/results/reliability_weight_v2_snapshot/data/tep/mode1_minimal_v1'
OLD = ROOT / 'outputs/sci_minimal/results/reliability_v1/experiment'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2), b''): h.update(b)
    return h.hexdigest()

def jload(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
def nz(p):
    with np.load(p, allow_pickle=False) as z: return {k:z[k] for k in z.files}
def rel(p): return Path(p).relative_to(ROOT).as_posix()
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))

def verify_moments(raw, labels, saved):
    """Verify sample moment identities of already frozen parameters only."""
    center=raw.mean(axis=0)
    scale=np.sqrt(raw.var(axis=0))
    scale=np.where(scale>0,scale,1.)
    # Use stored scaler in Gaussian moment checks, never construct a new bank.
    standardized=(raw-saved['scaler_mean'])/saved['scaler_scale']
    means=np.stack([standardized[labels==c].mean(axis=0) for c in range(28)])
    var=np.stack([standardized[labels==c].var(axis=0) for c in range(28)])
    floor=np.maximum(.01*standardized.var(axis=0),1e-8)
    return {'scaler_mean_max_abs':close(center,saved['scaler_mean']),
            'scaler_scale_max_abs':close(scale,saved['scaler_scale']),
            'means_max_abs':close(means,saved['means']),
            'variances_max_abs':close(np.maximum(var,floor),saved['variances']),
            'variance_floor_max_abs':close(floor,saved['variance_floor'])}

def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    if mode=='verify':
        before=jload(OUT/'input_hashes_before.json')['files']
        after={p:sha(ROOT/p) for p in before}
        changed=[p for p in before if before[p]!=after[p]]
        dump('input_hashes_after.json',{'files':after,'changed_files':changed,'all_unchanged':not changed,
             'utc':datetime.now(timezone.utc).isoformat()})
        assert not changed,changed
        print(json.dumps({'all_unchanged':True,'files':len(after)})); return
    paths=list((EXP/'training/tep').glob('*'))
    paths += [SNAP/'outputs/reliability_v1/reference_bank.npz',SNAP/'outputs/reliability_v1/selection_lock_before_test.json',
              EXP/'tep/validation/validation_arrays.npz',EXP/'fit_lock_before_evaluation.json',
              EXP/'configuration_frozen_before_run.json',EXP/'checks.json',
              SNAP/'data/tep/mode1_minimal_v1/run_manifest.jsonl',BASE/'baseline_arrays.npz',
              BASE/'run_manifest.jsonl',OLD/'fold_manifest.json',OLD/'configuration_frozen_before_validation.json',
              OLD/'validation_candidates.json',SNAP/'docs/reliability_decision_exp012/protocol.md']
    paths += list((SNAP/'scripts').glob('*.py'))
    paths += [ROOT/'outputs/sci_minimal/scripts'/p.name for p in (SNAP/'scripts').glob('*.py')
              if (ROOT/'outputs/sci_minimal/scripts'/p.name).exists()]
    # Sentinel all manuscript source/figures/results, excluding only disposable build caches.
    for manuscript in ('Paper_lx_v2','Paper_lx_v3'):
        paths += [p for p in (ROOT/manuscript).rglob('*') if p.is_file() and '.build' not in p.parts]
    manifest=[json.loads(line) for line in (SNAP/'data/tep/mode1_minimal_v1/run_manifest.jsonl').read_text(encoding='utf-8').splitlines() if line]
    included=[r for r in manifest if r['status']=='included']
    paths += [SNAP/'data/tep/mode1_minimal_v1'/r['npz_file'] for r in included if r['split']=='validation']
    paths=sorted(set(paths))
    assert all(p.exists() for p in paths)
    hashes={rel(p):sha(p) for p in paths}
    dump('input_hashes_before.json',{'files':hashes,'utc':datetime.now(timezone.utc).isoformat()})
    lock=jload(SNAP/'outputs/reliability_v1/selection_lock_before_test.json')
    assert sha(BASE/'baseline_arrays.npz')==lock['input_sha256']['baseline_arrays.npz']
    assert sha(SNAP/'data/tep/mode1_minimal_v1/run_manifest.jsonl')==lock['input_sha256']['run_manifest.jsonl']
    assert sha(BASE/'run_manifest.jsonl')==lock['input_sha256']['run_manifest.jsonl']
    assert sha(SNAP/'outputs/reliability_v1/reference_bank.npz')==lock['artifact_sha256']['reference_bank.npz']
    assert sha(OLD/'fold_manifest.json')==lock['artifact_sha256']['fold_manifest.json']
    b=nz(SNAP/'outputs/reliability_v1/reference_bank.npz'); z=nz(BASE/'baseline_arrays.npz')
    v=nz(EXP/'tep/validation/validation_arrays.npz'); t=nz(EXP/'training/tep/states.npz')
    nested=nz(EXP/'training/tep/nested_arrays.npz'); model=jload(EXP/'training/tep/model.json')
    original_audit=jload(EXP/'training/tep/audit.json'); folds=jload(OLD/'fold_manifest.json')
    tr=np.flatnonzero(z['split']=='train'); va=np.flatnonzero(z['split']=='validation')
    assert len(tr)==1157 and len(va)==278 and len(included)==1680
    assert folds['train_original_rows']==tr.tolist()
    for k in ('X','y','seed'): np.testing.assert_array_equal(v[k],z[k][va])
    np.testing.assert_array_equal(v['original_rows'],va)
    np.testing.assert_array_equal(b['y'],z['y'][tr]); np.testing.assert_array_equal(nested['source_y'],b['y'])
    np.testing.assert_array_equal(nested['source_fold_ids'],b['fold_ids'])
    native_error=close(nested['source_X_native'],z['X'][tr])
    coordinate_error=close(b['X'],(z['X'][tr]-b['scaler_mean'])/b['scaler_scale'])
    np.testing.assert_array_equal(np.array([r['seed'] for r in included]),z['seed'])
    np.testing.assert_array_equal(np.array([r['fault_id']-1 for r in included]),z['y'])
    for indices in (tr,va): assert len(set(map(int,z['seed'][indices])))==len(indices)
    assert not set(map(int,z['seed'][tr]))&set(map(int,v['seed']))
    train_ids={(included[i]['fault_id'],included[i]['run_id']) for i in tr}
    valid_ids={(included[i]['fault_id'],included[i]['run_id']) for i in va}
    assert not train_ids&valid_ids
    fit_checks={'deployment':verify_moments(z['X'][tr],b['y'],b),'outer':[],'pair':[]}
    oof_errors=[]
    for f in range(5):
        take=b['fold_ids']!=f; hold=~take
        np.testing.assert_array_equal(nested['outer_fit_mask'][f],take)
        assert original_audit['outer'][f]['fit_rows']==np.flatnonzero(take).tolist()
        assert original_audit['outer'][f]['query_rows']==np.flatnonzero(hold).tolist()
        assert folds['folds'][f]['fit_indices']==np.flatnonzero(take).tolist()
        assert folds['folds'][f]['heldout_indices']==np.flatnonzero(hold).tolist()
        pars={k:nested['outer_'+k][f] for k in ('scaler_mean','scaler_scale','means','variances','variance_floor')}
        fit_checks['outer'].append({'fold':f,'fit_count':int(take.sum()),'validation_intersection':0,
              **verify_moments(nested['source_X_native'][take],b['y'][take],pars)})
        xx=(nested['source_X_native'][hold]-pars['scaler_mean'])/pars['scaler_scale']
        ell=-.5*(np.log(2*np.pi*pars['variances'])[None]+(xx[:,None]-pars['means'][None])**2/pars['variances'][None])
        oof_errors.append(close(ell-ell[:,:1],b['oof_terms'][hold]-b['oof_terms'][hold,:1]))
    for p,pair in enumerate(nested['pair_folds']):
        take=~np.isin(b['fold_ids'],pair)
        np.testing.assert_array_equal(nested['pair_fit_mask'][p],take)
        assert original_audit['pairs'][p]['fit_rows']==np.flatnonzero(take).tolist()
        pars={k:nested['pair_'+k][p] for k in ('scaler_mean','scaler_scale','means','variances','variance_floor')}
        fit_checks['pair'].append({'excluded_folds':pair.tolist(),'fit_count':int(take.sum()),'validation_intersection':0,
              **verify_moments(nested['source_X_native'][take],b['y'][take],pars)})
    sr=t['source_row']; assert len(sr)==8099
    np.testing.assert_array_equal(np.bincount(sr,minlength=1157),np.full(1157,7))
    np.testing.assert_array_equal(t['labels'],b['y'][sr]); np.testing.assert_array_equal(t['fold_id'],b['fold_ids'][sr])
    np.testing.assert_array_equal(t['candidate_mask'],~t['mask'])
    expected_w=1/(28*np.bincount(b['y'])[t['labels']]*7)
    close(t['training_weight'],expected_w)
    neighbor=t['neighbor_indices']; valid=neighbor>=0
    assert (neighbor[valid]<1157).all()
    assert not (b['fold_ids'][neighbor[valid]]==np.broadcast_to(t['fold_id'][:,None],neighbor.shape)[valid]).any()
    wm=(t['training_weight'][:,None]*t['features_raw']).sum(axis=0)
    ws=np.sqrt((t['training_weight'][:,None]*(t['features_raw']-wm)**2).sum(axis=0));ws=np.where(ws>1e-12,ws,1)
    feature_audit={'mean_max_abs':close(wm,model['feature_mean']),'scale_max_abs':close(ws,model['feature_scale'])}
    raw_max=0.
    for pos in va:
        row=included[pos]; p=SNAP/'data/tep/mode1_minimal_v1'/row['npz_file']
        assert sha(p)==row['npz_sha256']; raw=nz(p)
        assert raw['measurements'].shape==(100,41)
        np.testing.assert_array_equal(raw['measurements'].mean(axis=0),z['X'][pos])
        raw_max=max(raw_max,float(abs(raw['mean_measurements']-z['X'][pos]).max()))
    fit_lock=jload(EXP/'fit_lock_before_evaluation.json')
    for key,digest in fit_lock['artifact_sha256'].items():
        if key.startswith('training/tep/'): assert sha(EXP/key)==digest
    code=[]
    for p in (SNAP/'scripts').glob('*.py'):
        current=ROOT/'outputs/sci_minimal/scripts'/p.name
        if current.exists(): code.append({'name':p.name,'frozen_sha256':sha(p),'current_sha256':sha(current),'identical':sha(p)==sha(current)})
    assert all(x['identical'] for x in code)
    records=[]
    for role,indices in [('training',tr),('development_validation',va)]:
        for source_index,i in enumerate(indices):
            r=included[i]
            records.append({'role':role,'within_role_row':source_index,'original_row':int(i),'fault_id':r['fault_id'],
                'run_id':r['run_id'],'seed':r['seed'],'original_window_sha256':r['npz_sha256'],
                'fold_id':int(b['fold_ids'][source_index]) if role=='training' else None})
    dump('source_id_mapping.json',records)
    result={'status':'PASS','boundary_pass':True,'scope':'Exploratory development holdout, not independent confirmation',
      'train_runs':1157,'training_states':8099,'validation_runs':278,'validation_classes':28,
      'source_id_intersection':[],'seed_intersection':[],
      'source_paths':{'bank':rel(SNAP/'outputs/reliability_v1/reference_bank.npz'),
                      'validation':rel(EXP/'tep/validation/validation_arrays.npz'),'original_arrays':rel(BASE/'baseline_arrays.npz'),
                      'nested':rel(EXP/'training/tep/nested_arrays.npz'),'fold_manifest':rel(OLD/'fold_manifest.json')},
      'exact_original_validation_arrays':True,'native_training_reconstruction_max_abs':native_error,
      'training_bank_coordinate_max_abs':coordinate_error,'validation_raw_window_mean_max_abs':raw_max,
      'frozen_parameter_moment_checks':fit_checks,'oof_class_contrast_max_abs':oof_errors,
      'training_feature_standardization':feature_audit,'all_training_sources_preserved':True,
      'nested_outer_and_inner_exclusion_verified':True,'neighbor_query_fold_exclusion_verified':True,
      'all_fitted_artifact_locks_match':True,'current_and_frozen_code':code,
      'development_reuse':{'previous_validation_use':'Bandwidth h=0.5 and empirical k=40 selected on original278 validation; EXP012 gate trajectory development also used them',
        'evidence':[rel(OLD/'validation_candidates.json'),rel(SNAP/'outputs/reliability_v1/selection_lock_before_test.json'),
                    rel(SNAP/'docs/reliability_decision_exp012/protocol.md')]},
      'diagnostic_dependency_roles':{'training_states':'Each query uses its saved outer-fold-excluded diagnostic/scaler and nested reference likelihoods',
         'development_validation_states':'Uses full1157training-fitted deployment diagnostic/scaler and frozen1157OOF referencebank',
         'interpretation':'Different training-vs-deployment diagnostic fits are the original nested cross-fitting design; validation is absent from both, not a dependency failure'},
      'no_new_diagnostic_fit':True,'moment_check_note':'Only checked fixed saved moments against recorded source rows; no fitter invoked and no model replaced',
      'input_files_hashed':len(hashes),'utc':datetime.now(timezone.utc).isoformat()}
    dump('train_validation_boundary.json',result)
    dump('environment_version.json',{'platform':platform.platform(),'python':sys.version,'executable':sys.executable,
      'numpy':np.__version__,'snapshot':'local EXP012 frozen snapshot','server_connected':False,'gpu_used':False,
      'source_code_comparisons':code,'utc':datetime.now(timezone.utc).isoformat()})
    print(json.dumps({'boundary':'PASS','train_runs':1157,'validation_runs':278,'input_files':len(hashes),
        'max_oof_contrast_error':max(oof_errors),'source_seed_intersections':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['before','verify'],default='before')
    main(p.parse_args().mode)
