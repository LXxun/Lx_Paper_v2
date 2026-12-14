#!/usr/bin/env python3
"""DGR-002 read-only source/development dependency and frozen-mask audit.

Run numerical checks only on the authorized server. Saved sample moments are
verified algebraically; this script never fits or replaces a diagnostic model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
import numpy as np

BUDGETS = [0, 1, 2, 4, 8, 12, 16]
MASK_SEED = 2026111817
MASK_SHA256 = '0acb68eef5c7da9f23f9f7553773281b30887414d6e11961e4d9b0a5ffd9e5da'


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def jload(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding='utf-8')


def nz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def verify_saved_moments(raw, labels, saved):
    """Algebraic checks of frozen parameters, not a new fit or replacement."""
    center = raw.mean(axis=0)
    scale = np.sqrt(raw.var(axis=0))
    scale = np.where(scale > 0, scale, 1.)
    x = (raw - saved['scaler_mean']) / saved['scaler_scale']
    means = np.stack([x[labels == c].mean(axis=0) for c in range(28)])
    variances = np.stack([x[labels == c].var(axis=0) for c in range(28)])
    floor = np.maximum(.01 * x.var(axis=0), 1e-8)
    return {'scaler_mean_max_abs': close(center, saved['scaler_mean']),
            'scaler_scale_max_abs': close(scale, saved['scaler_scale']),
            'means_max_abs': close(means, saved['means']),
            'variances_max_abs': close(np.maximum(variances, floor), saved['variances']),
            'variance_floor_max_abs': close(floor, saved['variance_floor'])}


def audit(root, project):
    started = time.perf_counter()
    out = root / 'audit'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'boundary.json').exists():
        raise FileExistsError('Boundary audit already completed; preserve the original artifact')
    exp = project / 'outputs/reliability_decision_exp012/experiment'
    train = exp / 'training/tep'
    data = project / 'data/tep/mode1_minimal_v1'
    rel = project / 'outputs/reliability_v1'
    pilot = project / 'experiments/direct_gain_regression_minimal'
    paths = {
        'bank': rel / 'reference_bank.npz',
        'selection_lock': rel / 'selection_lock_before_test.json',
        'fold_manifest': rel / 'fold_manifest.json',
        'original_arrays': data / 'baseline_arrays.npz',
        'manifest': data / 'run_manifest.jsonl',
        'validation': exp / 'tep/validation/validation_arrays.npz',
        'training_states': train / 'states.npz',
        'nested': train / 'nested_arrays.npz',
        'original_training_audit': train / 'audit.json',
        'model': train / 'model.json',
        'fit_lock': exp / 'fit_lock_before_evaluation.json',
        'masks': root / 'frozen_inputs/masks.npy',
        'mask_metadata': root / 'frozen_inputs/masks_frozen.json',
        'pilot_source_manifest': pilot / 'provenance/source_inputs_before.json',
        'audit_script': Path(__file__).resolve(),
    }
    for p in sorted((root / 'configs').glob('*.json')):
        paths['new_configuration_' + p.name] = p
    manifest = [json.loads(line) for line in paths['manifest'].read_text(
        encoding='utf-8-sig').splitlines() if line]
    included = [record for record in manifest if record['status'] == 'included']
    for i, row in enumerate(included):
        if row['split'] == 'validation':
            paths['validation_raw_' + str(i)] = data / row['npz_file']
    for p in sorted((exp / 'code_frozen_before_run').glob('*.py')):
        paths['frozen_code_' + p.name] = p
        current = project / 'scripts' / p.name
        if current.exists():
            paths['current_code_' + p.name] = current
    before = {key: {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}
              for key, path in paths.items()}
    dump(out / 'boundary_inputs_before.json', before)

    lock = jload(paths['selection_lock'])
    assert sha(paths['original_arrays']) == lock['input_sha256']['baseline_arrays.npz']
    assert sha(paths['manifest']) == lock['input_sha256']['run_manifest.jsonl']
    assert sha(paths['bank']) == lock['artifact_sha256']['reference_bank.npz']
    assert sha(paths['fold_manifest']) == lock['artifact_sha256']['fold_manifest.json']
    pilot_checks = []
    for record in jload(paths['pilot_source_manifest']):
        path = Path(record['path'])
        actual = sha(path)
        assert actual == record['sha256'], str(path)
        pilot_checks.append({'path': str(path), 'sha256': actual, 'unchanged': True})

    b, z, v, t, nested = [nz(paths[k]) for k in
                          ('bank', 'original_arrays', 'validation', 'training_states', 'nested')]
    original_audit = jload(paths['original_training_audit'])
    folds = jload(paths['fold_manifest'])
    tr = np.flatnonzero(z['split'] == 'train')
    va = np.flatnonzero(z['split'] == 'validation')
    assert len(tr) == 1157 and len(va) == 278 and len(included) == 1680
    np.testing.assert_array_equal(tr, [i for i, row in enumerate(included) if row['split'] == 'train'])
    np.testing.assert_array_equal(va, [i for i, row in enumerate(included) if row['split'] == 'validation'])
    assert folds['train_original_rows'] == tr.tolist()
    for key in ('X', 'y', 'seed'):
        np.testing.assert_array_equal(v[key], z[key][va])
    np.testing.assert_array_equal(v['original_rows'], va)
    np.testing.assert_array_equal(b['y'], z['y'][tr])
    np.testing.assert_array_equal(nested['source_y'], b['y'])
    np.testing.assert_array_equal(nested['source_fold_ids'], b['fold_ids'])
    native_error = close(nested['source_X_native'], z['X'][tr])
    coordinate_error = close(b['X'], (z['X'][tr] - b['scaler_mean']) / b['scaler_scale'])
    np.testing.assert_array_equal(np.array([r['seed'] for r in included]), z['seed'])
    np.testing.assert_array_equal(np.array([r['fault_id'] - 1 for r in included]), z['y'])
    for ix in (tr, va):
        assert len(set(map(int, z['seed'][ix]))) == len(ix)
    seed_intersection = sorted(set(map(int, z['seed'][tr])) & set(map(int, v['seed'])))
    train_ids = {(included[i]['fault_id'], included[i]['run_id']) for i in tr}
    valid_ids = {(included[i]['fault_id'], included[i]['run_id']) for i in va}
    assert not seed_intersection and not train_ids & valid_ids

    fit_checks = {'deployment': verify_saved_moments(z['X'][tr], b['y'], b),
                  'outer': [], 'pair': []}
    oof_errors = []
    for f in range(5):
        take = b['fold_ids'] != f
        hold = ~take
        np.testing.assert_array_equal(nested['outer_fit_mask'][f], take)
        assert original_audit['outer'][f]['fit_rows'] == np.flatnonzero(take).tolist()
        assert original_audit['outer'][f]['query_rows'] == np.flatnonzero(hold).tolist()
        assert folds['folds'][f]['fit_indices'] == np.flatnonzero(take).tolist()
        assert folds['folds'][f]['heldout_indices'] == np.flatnonzero(hold).tolist()
        assert not set(tr[take].tolist()) & set(va.tolist())
        pars = {key: nested['outer_' + key][f] for key in
                ('scaler_mean', 'scaler_scale', 'means', 'variances', 'variance_floor')}
        fit_checks['outer'].append({'fold': f, 'fit_count': int(take.sum()),
            'validation_intersection': 0,
            **verify_saved_moments(nested['source_X_native'][take], b['y'][take], pars)})
        xx = (nested['source_X_native'][hold] - pars['scaler_mean']) / pars['scaler_scale']
        ell = -.5 * (np.log(2 * np.pi * pars['variances'])[None]
                     + (xx[:, None] - pars['means'][None]) ** 2 / pars['variances'][None])
        oof_errors.append(close(ell - ell[:, :1],
                                b['oof_terms'][hold] - b['oof_terms'][hold, :1]))
    assert len(nested['pair_folds']) == 10
    for p, pair in enumerate(nested['pair_folds']):
        take = ~np.isin(b['fold_ids'], pair)
        np.testing.assert_array_equal(nested['pair_fit_mask'][p], take)
        assert original_audit['pairs'][p]['fit_rows'] == np.flatnonzero(take).tolist()
        assert not set(tr[take].tolist()) & set(va.tolist())
        pars = {key: nested['pair_' + key][p] for key in
                ('scaler_mean', 'scaler_scale', 'means', 'variances', 'variance_floor')}
        fit_checks['pair'].append({'excluded_folds': pair.tolist(), 'fit_count': int(take.sum()),
            'validation_intersection': 0,
            **verify_saved_moments(nested['source_X_native'][take], b['y'][take], pars)})
    sr = t['source_row']
    assert len(sr) == 8099
    np.testing.assert_array_equal(np.bincount(sr, minlength=1157), np.full(1157, 7))
    np.testing.assert_array_equal(t['labels'], b['y'][sr])
    np.testing.assert_array_equal(t['fold_id'], b['fold_ids'][sr])
    np.testing.assert_array_equal(t['candidate_mask'], ~t['mask'])
    np.testing.assert_array_equal(t['budget'], t['mask'].sum(axis=1))
    for source in range(1157):
        np.testing.assert_array_equal(t['budget'][sr == source], BUDGETS)
    weight_error = close(t['training_weight'], 1. / (28 * np.bincount(b['y'])[t['labels']] * 7))
    neighbor = t['neighbor_indices']
    valid = neighbor >= 0
    assert (neighbor[valid] < 1157).all()
    assert not (b['fold_ids'][neighbor[valid]] == np.broadcast_to(
        t['fold_id'][:, None], neighbor.shape)[valid]).any()

    raw_max = 0.
    for pos in va:
        row = included[pos]
        path = data / row['npz_file']
        assert sha(path) == row['npz_sha256']
        raw = nz(path)
        assert raw['measurements'].shape == (100, 41)
        np.testing.assert_array_equal(raw['measurements'].mean(axis=0), z['X'][pos])
        raw_max = max(raw_max, float(abs(raw['mean_measurements'] - z['X'][pos]).max()))
    fit_lock = jload(paths['fit_lock'])
    for key, digest in fit_lock['artifact_sha256'].items():
        if key.startswith('training/tep/'):
            assert sha(exp / key) == digest, key

    mask_meta = jload(paths['mask_metadata'])
    assert sha(paths['masks']) == MASK_SHA256 == mask_meta['masks_sha256']
    assert mask_meta['seed'] == MASK_SEED and mask_meta['budgets'] == BUDGETS
    assert mask_meta['manifest_sha256'] == sha(paths['manifest'])
    assert mask_meta['original_rows'] == va.tolist()
    assert mask_meta['run_archive_order'] == [included[i]['npz_file'] for i in va]
    assert not any(mask_meta[key] for key in
                   ('mask_uses_labels', 'mask_uses_measurements', 'mask_uses_method_outputs'))
    masks = np.load(paths['masks'], allow_pickle=False)
    assert masks.shape == (278, 7, 41) and masks.dtype == np.dtype(bool)
    rng = np.random.default_rng(MASK_SEED)
    reconstructed = np.zeros((278, 7, 41), bool)
    for i in range(278):
        for j, budget in enumerate(BUDGETS):
            reconstructed[i, j, rng.choice(41, size=budget, replace=False)] = True
    np.testing.assert_array_equal(masks, reconstructed)
    np.testing.assert_array_equal(masks.sum(axis=2), np.broadcast_to(BUDGETS, (278, 7)))

    mapping = []
    for role, indices in [('training', tr), ('development_validation', va)]:
        for within, original in enumerate(indices):
            r = included[original]
            mapping.append({'role': role, 'within_role_row': within,
                'original_row': int(original), 'fault_id': r['fault_id'], 'run_id': r['run_id'],
                'seed': r['seed'], 'original_window_sha256': r['npz_sha256'],
                'fold_id': int(b['fold_ids'][within]) if role == 'training' else None})
    dump(out / 'source_id_mapping.json', mapping)
    code_checks = []
    for path in sorted((exp / 'code_frozen_before_run').glob('*.py')):
        current = project / 'scripts' / path.name
        code_checks.append({'name': path.name, 'frozen_sha256': sha(path),
            'current_sha256': sha(current) if current.exists() else None,
            'current_identical': sha(current) == sha(path) if current.exists() else None,
            'evaluation_uses_frozen_code': True})
    after = {key: {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}
             for key, path in paths.items()}
    assert before == after
    dump(out / 'boundary_inputs_after.json', {'files': after, 'all_unchanged': True})
    result = {'status': 'PASS', 'boundary_pass': True, 'experiment': 'DGR-002',
        'scope': 'Exploratory development holdout, not independent confirmation',
        'train_runs': 1157, 'training_states': 8099, 'validation_runs': 278,
        'validation_classes': 28, 'source_id_intersection': [], 'seed_intersection': [],
        'source_paths': {key: str(path) for key, path in paths.items()
                         if not key.startswith('validation_raw_')},
        'exact_original_validation_arrays': True,
        'native_training_reconstruction_max_abs': native_error,
        'training_bank_coordinate_max_abs': coordinate_error,
        'training_weight_max_abs': weight_error,
        'validation_raw_windows_verified': 278, 'validation_raw_window_mean_max_abs': raw_max,
        'frozen_parameter_moment_checks': fit_checks, 'oof_class_contrast_max_abs': oof_errors,
        'all_training_sources_preserved': True,
        'nested_outer_and_inner_exclusion_verified': True,
        'neighbor_query_fold_exclusion_verified': True, 'all_fitted_artifact_locks_match': True,
        'pilot_sources_unchanged': pilot_checks, 'current_and_frozen_code': code_checks,
        'mask_audit': {'shape': [278, 7, 41], 'sha256': MASK_SHA256, 'seed': MASK_SEED,
            'budgets': BUDGETS, 'run_order_verified': True,
            'exact_label_and_value_independent_reconstruction': True,
            'primary_t_lt16_states': 1668, 't16_states': 278},
        'development_reuse': 'These original278 runs previously supported bandwidth and other development choices; not new confirmation.',
        'diagnostic_dependency_roles': {
            'training': 'Saved query-fold-excluded diagnostic/scaler and nested reference likelihoods',
            'development': 'Saved full1157training-fitted deployment diagnostic/scaler and frozen OOF referencebank'},
        'no_new_diagnostic_fit': True, 'outcome_performance_computed': False,
        'moment_check_note': 'Algebraic frozen-parameter checks only; no fitter invoked or model replaced.',
        'input_files_hashed': len(before), 'all_inputs_unchanged': True,
        'environment': {'hostname': "anonymous", 'platform': platform.platform(),
                        'python': sys.version, 'numpy': np.__version__, 'executable': sys.executable,
                        'command': sys.argv},
        'elapsed_seconds': time.perf_counter() - started, 'utc': utc()}
    dump(out / 'boundary.json', result)
    print(json.dumps({'boundary': 'PASS', 'train_runs': 1157, 'validation_runs': 278,
        'raw_windows_verified': 278, 'masks_exact': True, 'source_seed_intersections': 0,
        'max_oof_contrast_error': max(oof_errors), 'input_files': len(before)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    args = parser.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    if os.name == 'nt' or not Path(project).resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise RuntimeError('Numerical audit must run on the project directory server')
    if not root.is_relative_to(project) or root == project:
        raise ValueError('Audit outputs must be in an independent experiment directory')
    audit(root, project)


if __name__ == '__main__':
    main()
