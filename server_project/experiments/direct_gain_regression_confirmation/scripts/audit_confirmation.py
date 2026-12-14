#!/usr/bin/env python3
"""DGR-003 source audit and outcome-independent mask freeze; server only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def run(root, project):
    start = time.perf_counter()
    assert platform.system() == 'Linux' and Path(project).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    assert root.is_relative_to(project)
    assert not (root / 'audit/boundary.json').exists(), 'Preserve completed audit'
    for name in ['audit', 'provenance', 'frozen_inputs', 'logs']:
        (root / name).mkdir(exist_ok=True)
    config_path = root / 'configs/confirmation_plan.json'
    config = read(config_path)
    development = project / 'experiments/direct_gain_regression_development'
    previous = [project / 'experiments/direct_gain_regression_minimal', development]
    preserved = [{'path': str(p), 'sha256': sha(p)} for d in previous for p in sorted(d.rglob('*')) if p.is_file()]
    dump(root / 'provenance/preserved_artifacts_before.json', {'files': preserved, 'roots': [str(p) for p in previous]})
    protected = {}

    def protect(path, expected=None):
        p = Path(path).resolve()
        assert p.is_relative_to(project)
        digest = sha(p)
        if expected is not None:
            assert digest == expected, str(p)
        if str(p) in protected:
            assert protected[str(p)]['sha256'] == digest
        protected[str(p)] = {'path': str(p), 'sha256': digest, 'bytes': p.stat().st_size}
        return p

    checks = []

    def check(name, condition, **extra):
        checks.append({'name': name, 'passed': bool(condition), **extra})
        if not condition:
            dump(root / 'audit/checks_failed.json', checks)
            raise AssertionError(name)

    fit = read(protect(development / 'training/fit_lock.json'))
    check('frozen_epoch197_training_only_selection', fit['status'] == 'PASS' and fit['checkpoint']['epoch'] == 197
          and fit['development_numeric_reads'] is False and fit['test_numeric_reads'] is False)
    protect(development / fit['checkpoint']['path'], config['training']['checkpoint_sha256'])
    check('checkpoint_matches_original_fit_lock', config['training']['checkpoint_sha256'] == fit['checkpoint']['sha256'])
    prior_audit = read(protect(development / 'audit/boundary.json'))
    prior_verification = read(protect(development / 'provenance/independent_verification.json'))
    check('previous_fit_dependency_audit_passed', prior_audit['status'] == prior_verification['status'] == 'PASS'
          and prior_audit['nested_outer_and_inner_exclusion_verified'])
    old_inputs = read(protect(development / 'audit/boundary_inputs_before.json'))
    for entry in old_inputs.values():
        protect(entry['path'], entry['sha256'])
    for entry in read(protect(development / 'training/provenance_before.json'))['sources'].values():
        protect(entry['path'], entry['sha256'])
    for category in ['script_sha256', 'config_sha256']:
        for path, digest in fit[category].items():
            protect(development / path, digest)
    for name in ['data_adapter.py', 'direct_gain_model.py']:
        protect(root / 'scripts' / name, fit['script_sha256']['scripts/' + name])
    confirmation_path = protect(project / config['cohort']['arrays'], config['cohort']['array_sha256'])
    manifest_path = protect(project / config['cohort']['manifest'], config['cohort']['manifest_sha256'])
    confirm_dir = confirmation_path.parent
    source_rows = read(protect(confirm_dir / 'source_rows.json', config['cohort']['source_rows_sha256']))
    protect(confirm_dir / 'input_audit.json')
    protect(confirm_dir / 'q.npz')
    data = arrays(confirmation_path)
    baseline = arrays(protect(manifest_path.parent / 'baseline_arrays.npz'))
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line]
    check('all560_expected_sources_included', len(rows) == 560 and all(r['status'] == 'included' for r in rows)
          and {(r['fault_id'], r['run_id']) for r in rows} == {(c, i) for c in range(1,29) for i in range(101,121)})
    check('confirmation_array_shapes', data['X'].shape == (560,41) and np.isfinite(data['X']).all())
    check('original_source_order', np.array_equal(data['original_rows'], np.arange(560))
          and all(s['original_row'] == i and s['npz_file'] == r['npz_file'] and s['partition'] == 'confirmation'
                  for i, (s,r) in enumerate(zip(source_rows, rows))) and len(source_rows) == 560)
    for key in ['X', 'y', 'run_id', 'seed']:
        check('original_baseline_' + key, np.array_equal(data[key], baseline[key]))
    check('manifest_label_run_seed_identity', np.array_equal(data['y'], [r['fault_id']-1 for r in rows])
          and np.array_equal(data['run_id'], [r['run_id'] for r in rows])
          and np.array_equal(data['seed'], [r['seed'] for r in rows]))
    check('class_balance_and_unique_seed', np.array_equal(np.bincount(data['y'], minlength=28), np.full(28,20))
          and len(set(map(int, data['seed']))) == 560)
    old = arrays(protect(confirm_dir / 'prior_run_inventory.npz'))
    old_ids = set(zip(map(int, old['fault_id']), map(int, old['run_id'])))
    ids = {(r['fault_id'],r['run_id']) for r in rows}
    seeds = set(map(int, data['seed']))
    check('disjoint_from_all2800_prior_sources', len(old_ids) == 2800 and not ids & old_ids
          and not seeds & set(map(int, old['seed'])))
    mapping = read(protect(development / 'audit/source_id_mapping.json'))
    overlap = {}
    for role in ['training', 'development_validation']:
        rr = [r for r in mapping if r['role'] == role]
        seed_overlap = sorted(seeds & {r['seed'] for r in rr})
        id_overlap = sorted(ids & {(r['fault_id'],r['run_id']) for r in rr})
        check('no_' + role + '_overlap', not seed_overlap and not id_overlap)
        overlap[role] = {'count': len(rr), 'seed_overlap': seed_overlap, 'source_id_overlap': id_overlap}
    # Prior fit audit establishes all deployment/nested parameters and references
    # originate from the1157 mapped training sources; every input hash above is rechecked.
    check('training_and_reference_dependency_count', overlap['training']['count'] == 1157
          and overlap['development_validation']['count'] == 278 and prior_audit['all_fitted_artifact_locks_match'])
    max_raw_error = 0.
    for i, row in enumerate(rows):
        raw = arrays(protect(manifest_path.parent / row['npz_file'], row['npz_sha256']))
        x, t = raw['measurements'], raw['time_hours']
        assert x.shape == (100,41) and np.isfinite(x).all() and t.shape == (100,)
        assert np.all(t >= 30.) and np.all(t < 35.) and np.all(np.diff(t) > 0.)
        assert hashlib.sha256(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest() == row['measurements_float64_c_order_sha256']
        np.testing.assert_array_equal(x.mean(axis=0), data['X'][i])
        np.testing.assert_array_equal(raw['mean_measurements'], data['X'][i])
        max_raw_error = max(max_raw_error, float(abs(x.mean(axis=0) - data['X'][i]).max()))
    check('560_raw_windows_and_means_verified', True, max_abs_error=max_raw_error)
    core = project / 'outputs/reliability_decision_exp012/experiment/code_frozen_before_run/reliability_core.py'
    protect(core, fit['source_sha256']['frozen_core'])
    current = project / 'scripts/reliability_core.py'
    protect(current)
    code_identity = {'frozen_sha256': sha(core), 'current_sha256': sha(current), 'identical': sha(core)==sha(current), 'uses_frozen': True}
    budgets = config['evaluation']['budgets']
    assert budgets == [0,1,2,4,8,12,16]
    masks = np.zeros((560,7,41), dtype=bool)
    rng = np.random.default_rng(config['evaluation']['mask_seed'])
    for i in range(560):
        for j, b in enumerate(budgets):
            masks[i,j,rng.choice(41, b, replace=False)] = True
    mask_path = root / 'frozen_inputs/masks.npy'
    assert not mask_path.exists()
    np.save(mask_path, masks, allow_pickle=False)
    freeze = {'seed': config['evaluation']['mask_seed'], 'budgets': budgets, 'shape': list(masks.shape),
              'masks_sha256': sha(mask_path), 'manifest_sha256': sha(manifest_path),
              'original_rows': data['original_rows'].tolist(), 'run_archive_order': [r['npz_file'] for r in rows],
              'mask_uses_labels': False, 'mask_uses_measurements': False, 'mask_uses_method_outputs': False,
              'created_utc': datetime.now(timezone.utc).isoformat()}
    dump(root / 'frozen_inputs/masks_frozen.json', freeze)
    protect(mask_path)
    protect(root / 'frozen_inputs/masks_frozen.json')
    protect(config_path)
    scripts = {}
    for p in sorted((root / 'scripts').glob('*.py')):
        protect(p)
        scripts[p.name] = scripts['scripts/' + p.name] = sha(p)
    for entry in protected.values():
        assert sha(entry['path']) == entry['sha256']
    report = {'status':'PASS', 'experiment':'DGR-003', 'boundary_pass':True,
              'cohort': config['scope'], 'n_sources':560, 'n_classes':28,
              'raw_windows_verified':560, 'source_overlaps':overlap,
              'original2800_overlap':0, 'source_dependency_audit_reused_with_all_input_hashes_verified': True,
              'prior_audit_sha256':sha(development/'audit/boundary.json'),
              'mask_sha256':sha(mask_path), 'config_sha256':sha(config_path), 'script_sha256':scripts,
              'protected_inputs':list(protected.values()), 'protected_input_count':len(protected),
              'previous_artifact_count':len(preserved), 'core_code_identity':code_identity,
              'checks':checks, 'new_model_fits':0, 'outcome_performance_computed':False,
              'elapsed_seconds':time.perf_counter()-start, 'argv':sys.argv,
              'completed_utc':datetime.now(timezone.utc).isoformat()}
    dump(root / 'audit/boundary.json', report)
    print(json.dumps({k: report[k] for k in ['status','n_sources','raw_windows_verified','protected_input_count','elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.project_root.resolve())
