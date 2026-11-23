#!/usr/bin/env python3
"""Pre-specified TEP feasibility baselines, with no test-driven tuning.

Input is the output of tep_window_subset.py. Model features are X only.
Run IDs and true seeds are used solely for validation, grouping and reporting.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BUDGETS = [0, 1, 2, 4, 8, 16, 32, 41]
RANDOM_SEEDS = [11, 23, 47]
N_CLASSES = 28
N_FEATURES = 41


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def log_softmax(scores):
    maximum = np.max(scores, axis=1, keepdims=True)
    shifted = scores - maximum
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def metrics(y, logp):
    pred = np.argmax(logp, axis=1)
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    covered = support > 0
    tp = np.diag(cm).astype(float)
    recall = np.divide(tp, support, out=np.zeros(N_CLASSES), where=covered)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(N_CLASSES), where=(support + predicted) > 0)
    return {
        'n': len(y), 'classes_with_truth_support': int(covered.sum()),
        'is_complete_28_class_evaluation': bool(covered.all()),
        'accuracy': float(np.mean(pred == y)),
        'balanced_accuracy_observed_classes': float(recall[covered].mean()),
        'macro_f1_observed_classes': float(f1[covered].mean()),
        'macro_f1_fixed_28_zero_for_unsupported': float(f1.mean()),
        'nll_all_28_classes': float(-logp[np.arange(len(y)), y].mean()),
        'per_class': [{'fault_id': c + 1, 'support': int(support[c]),
                       'predicted_count': int(predicted[c]),
                       'recall': float(recall[c]) if covered[c] else None,
                       'f1': float(f1[c]) if covered[c] else None}
                      for c in range(N_CLASSES)],
        'confusion_matrix': cm.tolist(),
    }


def load_and_check(data_dir):
    data_dir = Path(data_dir)
    manifest_path = data_dir / 'run_manifest.jsonl'
    records = [json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines() if line]
    extraction = json.loads((data_dir / 'extraction_summary.json').read_text(encoding='utf-8'))
    source_protocol = json.loads((data_dir / 'protocol_frozen_before_extraction.json').read_text(encoding='utf-8'))
    if source_protocol['fault_ids'] != list(range(1, 29)) or source_protocol['requested_run_ids_per_fault'] != list(range(1, 61)):
        raise ValueError('This baseline requires the frozen 28 faults x Run1..60 extraction.')
    if len(records) != 1680 or not extraction['all_requested_runs_accounted_for']:
        raise ValueError('Not all 1680 source positions accounted for.')
    if source_protocol['columns_zero_based'] != list(range(1, 42)) or source_protocol['window_zero_based_rows'] != [600, 700]:
        raise ValueError('Unexpected feature/window protocol.')
    keys = [(r['fault_id'], r['run_id']) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate source fault/run IDs.')
    seed_splits = {}
    for r in records:
        if r['seed'] in seed_splits and seed_splits[r['seed']] != r['split']:
            raise ValueError('A true simulator seed crosses partitions.')
        seed_splits[r['seed']] = r['split']
        if f'/IDV{r["fault_id"]}/' not in r['source_path'] or not r['source_path'].endswith(f'/Run{r["run_id"]}'):
            raise ValueError('Source path is inconsistent with fault/run IDs.')
    included = [r for r in records if r['status'] == 'included']
    with np.load(data_dir / 'baseline_arrays.npz', allow_pickle=False) as arrays:
        x = arrays['X'].copy()
        y = arrays['y'].copy()
        seed = arrays['seed'].copy()
        run_id = arrays['run_id'].copy()
        split = arrays['split'].copy()
    if x.shape != (len(included), N_FEATURES) or not np.isfinite(x).all():
        raise ValueError('Invalid X shape or nonfinite features.')
    expected = {'y': [r['fault_id'] - 1 for r in included], 'seed': [r['seed'] for r in included],
                'run_id': [r['run_id'] for r in included], 'split': [r['split'] for r in included]}
    for key, actual in [('y', y), ('seed', seed), ('run_id', run_id), ('split', split)]:
        if not np.array_equal(actual, np.asarray(expected[key])):
            raise ValueError(f'Array/manifest order mismatch for {key}.')
    for i, r in enumerate(included):
        path = data_dir / r['npz_file']
        if sha(path) != r['npz_sha256']:
            raise ValueError(f'Per-run archive hash mismatch: {r["source_path"]}')
        with np.load(path, allow_pickle=False) as original:
            if original['measurements'].shape != (100, 41) or not np.array_equal(original['mean_measurements'], x[i]):
                raise ValueError('Mean feature does not match original window archive.')
            if not np.array_equal(original['measurements'].mean(axis=0), x[i]):
                raise ValueError('Mean feature cannot be reconstructed from archived measurements.')
    train_counts = np.bincount(y[split == 'train'], minlength=N_CLASSES)
    if np.any(train_counts == 0):
        raise ValueError(f'Training is missing fault classes: {(np.flatnonzero(train_counts == 0) + 1).tolist()}')
    if not np.any(split == 'validation') or not np.any(split == 'test'):
        raise ValueError('Validation or test partition has no included data.')
    audit = {'passed': True, 'source_records': len(records), 'included_records': len(included),
             'excluded_records': len(records) - len(included), 'unique_true_seeds': len(seed_splits),
             'seed_cross_split_violations': 0, 'run_array_row_alignment_checked': True,
             'all_per_run_npz_hashes_checked': True, 'means_recomputed_from_raw_windows': True,
             'class_counts': {s: np.bincount(y[split == s], minlength=N_CLASSES).tolist() for s in ['train', 'validation', 'test']},
             'exclusions': dict(Counter(f'fault{r["fault_id"]}/{r["split"]}/{r["reason"]}' for r in records if r['status'] == 'excluded'))}
    return x, y.astype(int), split, included, audit


def fit_gaussian(x, y):
    means = np.stack([x[y == c].mean(axis=0) for c in range(N_CLASSES)])
    raw_vars = np.stack([x[y == c].var(axis=0, ddof=0) for c in range(N_CLASSES)])
    global_var = x.var(axis=0, ddof=0)
    floor = np.maximum(0.01 * global_var, 1e-8)
    variances = np.maximum(raw_vars, floor[None, :])
    between = means.var(axis=0, ddof=0)
    within = variances.mean(axis=0)
    fisher = between / np.maximum(within, 1e-12)
    order = np.argsort(-fisher, kind='stable')
    return means, variances, floor, fisher, order


def likelihood_terms(x, means, variances):
    return -0.5 * (np.log(2 * np.pi * variances)[None, :, :] +
                   (x[:, None, :] - means[None, :, :]) ** 2 / variances[None, :, :])


def evaluate_path(terms, means, policy, fixed_order=None, random_seed=None):
    n, _, d = terms.shape
    selected = np.zeros((n, d), dtype=bool)
    scores = np.full((n, N_CLASSES), -np.log(N_CLASSES), dtype=float)
    paths = np.full((n, d), -1, dtype=np.int16)
    random_paths = None
    if policy == 'random':
        rng = np.random.default_rng(random_seed)
        random_paths = np.stack([rng.permutation(d) for _ in range(n)])
    snapshots = {0: (log_softmax(scores), paths[:, :0].copy())}
    for step in range(d):
        if policy == 'random':
            chosen = random_paths[:, step]
        elif policy == 'fisher_fixed':
            chosen = np.full(n, fixed_order[step], dtype=int)
        elif policy == 'posterior_mean_separation':
            posterior = np.exp(log_softmax(scores))
            posterior_mean = posterior @ means
            separation = posterior @ (means ** 2) - posterior_mean ** 2
            separation[selected] = -np.inf
            chosen = np.argmax(separation, axis=1)
        else:
            raise ValueError(policy)
        if np.any(selected[np.arange(n), chosen]):
            raise ValueError('Policy reacquired an observed feature.')
        selected[np.arange(n), chosen] = True
        paths[:, step] = chosen
        scores += terms[np.arange(n), :, chosen]
        budget = step + 1
        if budget in BUDGETS:
            snapshots[budget] = (log_softmax(scores), paths[:, :budget].copy())
    full = log_softmax(terms.sum(axis=2) - np.log(N_CLASSES))
    if not np.allclose(snapshots[d][0], full, rtol=1e-10, atol=1e-9):
        raise ValueError('All-feature prediction depends on acquisition ordering.')
    return snapshots


def main():
    started = time.time()
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()
    data = Path(args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    input_files = ['baseline_arrays.npz', 'run_manifest.jsonl', 'extraction_summary.json', 'protocol_frozen_before_extraction.json']
    fingerprint = {name: {'sha256': sha(data / name), 'bytes': (data / name).stat().st_size} for name in input_files}
    protocol = {
        'version': 'tep_baselines_v1', 'task': '28-class diagnosis conditional on known fault occurrence',
        'not_a_causal_mechanism_validation': True, 'features': '41 channel means of completed [30,35) h window',
        'budgets': BUDGETS, 'gaussian_class_prior': 'uniform 1/28',
        'scaler': 'sklearn StandardScaler fitted to included TRAIN rows only',
        'gaussian_variance': 'MLE per class/channel; max with 0.01*all-training variance and absolute 1e-8 floor in standardized units',
        'fixed_fisher': 'uniform-class between-mean variance / mean floored within-class variance; stable index ties',
        'dynamic_policy': 'posterior-weighted variance of class means in standardized units; no conditional entropy or causal claim',
        'random_seeds': RANDOM_SEEDS, 'random_paths': 'independent feature permutations for each example; same fixed generator seed per evaluated partition',
        'full_logistic': {'C': 1.0, 'max_iter': 2000, 'solver': 'lbfgs', 'tol': 0.0001,
                          'class_weight': None, 'random_state': 0,
                          'note': 'standard sklearn logistic regression; no explicit class-prior adjustment'},
        'evaluation_partitions': ['validation', 'test'], 'hyperparameter_search': None,
        'metrics': {'BAC': 'mean recall across true-supported classes; report full class coverage separately',
                    'macro_F1': 'macro across true-supported classes; additionally report fixed-28 with absent support assigned zero',
                    'NLL': 'negative log probability of true class among all 28 candidates',
                    'class_recall': 'null if no true examples'},
        'zero_budget_tie_break': 'lowest numeric class ID; report uniform probabilities and resulting deterministic argmax',
        'test_not_used_for_scaler_parameters_ranking_or_tuning': True,
        'input_fingerprint': fingerprint, 'script_sha256': sha(__file__),
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__},
    }
    frozen = out / 'protocol_frozen_before_evaluation.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Existing evaluation protocol/fingerprint differs. Use a fresh output directory.')
    dump(frozen, protocol)
    x, y, partition, rows, audit = load_and_check(data)
    dump(out / 'input_audit.json', audit)
    train = partition == 'train'
    scaler = StandardScaler().fit(x[train])
    train_x = scaler.transform(x[train])
    means, variances, floor, fisher, fixed_order = fit_gaussian(train_x, y[train])
    np.savez_compressed(out / 'train_only_model.npz', scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                        gaussian_means=means, gaussian_variances=variances, variance_floor=floor,
                        fisher_scores=fisher, fisher_order=fixed_order)
    logistic = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', tol=1e-4, class_weight=None, random_state=0)
    with warnings.catch_warnings(record=True) as warning_list:
        warnings.simplefilter('always')
        logistic.fit(train_x, y[train])
    logistic_warnings = [str(w.message) for w in warning_list]
    if not np.array_equal(logistic.classes_, np.arange(N_CLASSES)):
        raise ValueError('Logistic output class ordering mismatch.')
    np.savez_compressed(out / 'logistic_model.npz', coef=logistic.coef_, intercept=logistic.intercept_, classes=logistic.classes_)
    results = []
    with (out / 'predictions.jsonl').open('w', encoding='utf-8') as prediction_file:
        for split in ['validation', 'test']:
            ids = np.flatnonzero(partition == split)
            eval_x = scaler.transform(x[ids])
            eval_y = y[ids]
            terms = likelihood_terms(eval_x, means, variances)
            policies = [(f'random_{s}', 'random', s) for s in RANDOM_SEEDS]
            policies += [('fisher_fixed', 'fisher_fixed', None), ('posterior_mean_separation', 'posterior_mean_separation', None)]
            predictions = []
            for method, policy, seed in policies:
                snapshots = evaluate_path(terms, means, policy, fixed_order, seed)
                for budget, (logp, path) in snapshots.items():
                    predictions.append((method, budget, logp, path))
            predictions.append(('gaussian_full_reference', 41, log_softmax(terms.sum(axis=2) - np.log(N_CLASSES)),
                                np.tile(np.arange(N_FEATURES), (len(ids), 1))))
            predictions.append(('logistic_full_reference', 41, log_softmax(logistic.decision_function(eval_x)),
                                np.tile(np.arange(N_FEATURES), (len(ids), 1))))
            for method, budget, logp, path in predictions:
                result = metrics(eval_y, logp)
                result.update(split=split, method=method, budget=budget)
                results.append(result)
                probabilities = np.exp(logp)
                for j, original_index in enumerate(ids):
                    row = rows[int(original_index)]
                    prediction = {'split': split, 'method': method, 'budget': budget,
                                  'array_row': int(original_index), 'source_path': row['source_path'],
                                  'seed_reference_only': row['seed'], 'run_id_reference_only': row['run_id'],
                                  'true_fault_id': int(eval_y[j]) + 1, 'predicted_fault_id': int(np.argmax(logp[j])) + 1,
                                  'probabilities_fault1_to_28': probabilities[j].tolist(),
                                  'selected_measurement_indices_zero_based': path[j].tolist()}
                    prediction_file.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + '\n')
            print(f'{split}: {len(ids)} examples, {len(predictions)} method-budget evaluations', flush=True)
    flat_keys = ['split', 'method', 'budget', 'n', 'classes_with_truth_support', 'is_complete_28_class_evaluation',
                 'accuracy', 'balanced_accuracy_observed_classes', 'macro_f1_observed_classes',
                 'macro_f1_fixed_28_zero_for_unsupported', 'nll_all_28_classes']
    with (out / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=flat_keys)
        writer.writeheader()
        writer.writerows({k: row[k] for k in flat_keys} for row in results)
    dump(out / 'metrics_full.json', results)
    random_means = []
    for split in ['validation', 'test']:
        for budget in BUDGETS:
            matched = [r for r in results if r['split'] == split and r['budget'] == budget and r['method'].startswith('random_')]
            random_means.append({'split': split, 'budget': budget, 'method': 'random_three_paths_mean',
                                 'number_of_paths': len(matched),
                                 **{metric: float(np.mean([r[metric] for r in matched]))
                                    for metric in ['balanced_accuracy_observed_classes', 'macro_f1_observed_classes', 'nll_all_28_classes']}})
    dump(out / 'random_path_means.json', random_means)
    summary = {'status': 'completed', 'protocol_sha256': sha(frozen),
               'elapsed_seconds': time.time() - started, 'input_audit_passed': True,
               'logistic_iterations': logistic.n_iter_.tolist(), 'logistic_warnings': logistic_warnings,
               'test_results': [{k: r[k] for k in flat_keys} for r in results if r['split'] == 'test'],
               'limitations': ['feasibility baselines only; does not test proposed robust mechanism method',
                               'single Mode1 and single 5-hour mean window; no cross-mode claim',
                               'fixed seed split; no repeated data-split uncertainty estimate',
                               'random-path averaging is not independent dataset replication',
                               'incomplete windows explicitly excluded; selection bias must be quantified',
                               'uniform Gaussian prior and default unweighted logistic training differ and are disclosed']}
    dump(out / 'summary.json', summary)
    hashes = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'checksums_sha256.json'}
    dump(out / 'checksums_sha256.json', hashes)
    print(json.dumps({'status': 'completed', 'elapsed_seconds': summary['elapsed_seconds'],
                      'output_dir': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
