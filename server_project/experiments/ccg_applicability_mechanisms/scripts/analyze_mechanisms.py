#!/usr/bin/env python3
"""Exploratory, paired mechanism analysis of frozen common-state scores.

Numerical execution is restricted to the authorized Linux environment.
This script does not fit a diagnostic model, change a score, or select a method.
All method comparisons share states, source resampling and candidate masks.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '2')
import argparse
import csv
import hashlib
import json
import platform
import re
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

B = 2000
BOOTSTRAP_SEED = 2026112330
METRICS = ['candidate_mse', 'level_error_squared', 'centered_error_mse',
           'signed_candidate_bias', 'selected_gain', 'selected_accuracy_delta_pp',
           'selection_regret']
UNITS = ['nats_squared', 'nats_squared', 'nats_squared', 'nats', 'nats',
         'percentage_points', 'nats']
HIGHER = [False, False, False, None, True, True, False]
BASE_PAIRS = [('ccg', 'global'), ('ccg', 'knn'), ('ccg', 'eig'), ('ccg', 'separation'),
              ('ccg_deploy', 'ccg'), ('global_deploy', 'global'),
              ('ccg_outer_r', 'ccg'), ('ccg_deploy_outer_r', 'ccg_deploy'),
              ('ccg', 'ccg_k0'), ('ccg_true_outer', 'ccg'),
              ('ccg_deploy_true_outer', 'ccg_deploy')]


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        Path(path).write_text('', encoding='utf-8')
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def canonical(name):
    key = str(name).strip().lower().replace(' ', '_').replace('-', '_')
    return {'oof_global': 'global', 'global_oof': 'global', 'knn_empirical_gain': 'knn',
            'knn_gain': 'knn', 'plugin_eig': 'eig', 'plug_in_eig': 'eig',
            'posterior_mean_separation': 'separation', 'posterior_separation': 'separation',
            'ccg_kappa0': 'ccg_k0'}.get(key, key)


def scalar_text(value):
    return str(np.asarray(value).reshape(-1)[0])


def load_dataset(path):
    with np.load(path, allow_pickle=False) as z:
        a = {key: z[key].copy() for key in z.files}
    required = ['source', 'source_id', 'cluster', 'y', 'budget', 'mask', 'logq',
                'Delta', 'candidate_mask', 'methods', 'scores', 'class_ess', 'class_rho']
    require(all(key in a for key in required), f'Missing fields: {path}: {set(required) - a.keys()}')
    n, d = a['mask'].shape
    require(a['candidate_mask'].shape == (n, d) and a['candidate_mask'].dtype == bool,
            f'Candidate mask schema: {path}')
    require(np.array_equal(a['candidate_mask'], ~a['mask']), f'Candidate complement differs: {path}')
    require(a['candidate_mask'].any(axis=1).all(), f'No legal candidate in a state: {path}')
    require(a['scores'].shape[:2] == (n, d), f'Score shape: {path}')
    require(a['Delta'].shape == (n, d), f'Target shape: {path}')
    require(np.isfinite(a['Delta'][a['candidate_mask']]).all(), f'Nonfinite legal target: {path}')
    methods = [canonical(x) for x in a['methods'].astype(str)]
    require(len(set(methods)) == len(methods) == a['scores'].shape[2], f'Method naming mismatch: {path}')
    require('ccg' in methods and np.isfinite(a['scores'][a['candidate_mask']]).all(),
            f'CCG missing or nonfinite legal score: {path}')
    require(a['logq'].shape[0] == n and np.isfinite(np.exp(a['logq'])).all(), f'Posterior schema: {path}')
    np.testing.assert_allclose(np.exp(a['logq']).sum(axis=1), 1., rtol=1e-9, atol=1e-11)
    for key in ['source', 'source_id', 'cluster', 'y', 'budget']:
        require(a[key].shape == (n,), f'State vector shape for {key}: {path}')
    sources, first, inverse = np.unique(a['source_id'], return_index=True, return_inverse=True)
    y, cluster = a['y'][first].astype(np.int64), a['cluster'][first]
    require(np.array_equal(a['y'], y[inverse]), f'A source changes class within a task: {path}')
    require(np.array_equal(a['cluster'], cluster[inverse]), f'A source changes cluster: {path}')
    if not path.stem.startswith('scm_'):
        require(len(set(zip(inverse.tolist(), a['budget'].tolist()))) == n,
                f'Duplicate source/budget states are not pre-specified: {path}')
    else:
        require(np.bincount(inverse).max() <= 2, 'SCM protocol has at most two fixed states per source')
    metadata = json.loads(path.with_suffix('.json').read_text()) if path.with_suffix('.json').exists() else {}
    kind = scalar_text(a.get('target_kind', np.asarray(metadata.get('target_kind', 'oracle_gain' if path.stem.startswith('scm_') else 'realized_gain'))))
    oracle = path.stem.startswith('scm_')
    require(not oracle or 'oracle' in kind.lower(), f'SCM target must explicitly identify oracle: {path}')
    if oracle and 'oracle_gain' in a:
        np.testing.assert_allclose(a['Delta'][a['candidate_mask']], a['oracle_gain'][a['candidate_mask']], rtol=1e-10, atol=1e-10)
    return {'name': path.stem, 'path': path, 'a': a, 'methods': methods, 'sources': sources,
            'first': first, 'inverse': inverse, 'y': y, 'cluster': cluster,
            'target_kind': kind, 'oracle': oracle, 'n_sources': len(sources)}


def dataset_family(name):
    if name.startswith('hydraulic_'):
        return 'hydraulic'
    if name.startswith('tep_'):
        return 'tep'
    if name.startswith('scm_'):
        return 'scm'
    raise ValueError('Unexpected dataset name: ' + name)


def cohort_name(ds):
    return ds['name'].rsplit('_', 1)[1]


def draw_source_counts(ds, rng):
    n = ds['n_sources']
    count = np.zeros((B, n), dtype=np.uint16)
    for label in np.unique(ds['y']):
        idx = np.flatnonzero(ds['y'] == label)
        draws = rng.choice(idx, size=(B, len(idx)), replace=True)
        for b in range(B):
            count[b] += np.bincount(draws[b], minlength=n).astype(np.uint16)
    return count


def draw_hydraulic_counts(datasets, rng):
    """One paired proxy-group draw across all tasks in one cohort."""
    all_groups = np.unique(np.concatenate([ds['cluster'] for ds in datasets]))
    mappings = [np.searchsorted(all_groups, ds['cluster']) for ds in datasets]
    counts = np.empty((B, len(all_groups)), dtype=np.uint16)
    rejected = 0
    b = 0
    while b < B:
        candidate = np.bincount(rng.integers(0, len(all_groups), len(all_groups)), minlength=len(all_groups)).astype(np.uint16)
        valid = all(all(candidate[mp][ds['y'] == c].sum() > 0 for c in np.unique(ds['y']))
                    for ds, mp in zip(datasets, mappings))
        if not valid:
            rejected += 1
            require(rejected < 100000, 'Too many missing-class hydraulic group draws')
            continue
        counts[b] = candidate
        b += 1
    return {ds['name']: counts[:, mp] for ds, mp in zip(datasets, mappings)}, {
        'groups': all_groups, 'group_counts': counts, 'rejected_missing_any_task_class': rejected}


def strata(ds):
    a = ds['a']; q = np.exp(a['logq']); n = len(q)
    out = {'all_states': np.ones(n, bool)}
    if dataset_family(ds['name']) == 'hydraulic':
        out['low_budget_t_lt_4'] = a['budget'] < 4
    elif dataset_family(ds['name']) == 'tep':
        out['decision_t_lt_16'] = a['budget'] < 16
        if np.any(a['budget'] == 16): out['terminal_t_eq_16'] = a['budget'] == 16
    for t in np.unique(a['budget']): out[f'budget_{int(t)}'] = a['budget'] == t
    ess = (q * a['class_ess']).sum(axis=1)
    for low, high, name in [(0, 8, 'ess_lt_8'), (8, 40, 'ess_8_to_40'), (40, np.inf, 'ess_ge_40')]:
        out[name] = (ess >= low) & (ess < high)
    # Prespecified intersections avoid interpreting a late-budget mixture as
    # an ESS effect. All empty/small strata remain in the coverage table.
    for t in np.unique(a['budget']):
        for name in ['ess_lt_8', 'ess_8_to_40', 'ess_ge_40']:
            out[f'budget_{int(t)}__{name}'] = (a['budget'] == t) & out[name]
    confidence = q.max(axis=1)
    for low, high, name in [(0, .5, 'q_lt_05'), (.5, .8, 'q_05_to_08'), (.8, .95, 'q_08_to_095'), (.95, 1.000000000001, 'q_ge_095')]:
        out[name] = (confidence >= low) & (confidence < high)
    correct = q.argmax(axis=1) == a['y']
    out['diagnosis_correct_posthoc'] = correct; out['diagnosis_wrong_posthoc'] = ~correct
    if 'mahal_ratio' in a:
        require(a['mahal_ratio'].shape == a['candidate_mask'].shape, 'Mahalanobis shape mismatch')
        ratio = np.where(a['candidate_mask'], a['mahal_ratio'], 0).sum(axis=1) / a['candidate_mask'].sum(axis=1)
        finite = np.isfinite(ratio)
        for low, high, name in [(0, .5, 'mahal_lt_05'), (.5, 2., 'mahal_05_to_2'), (2., np.inf, 'mahal_ge_2')]:
            out[name] = finite & (ratio >= low) & (ratio < high)
    return out


def score_metrics(ds, scores, methods):
    a = ds['a']; legal = a['candidate_mask']; target = a['Delta']; n, d = legal.shape
    require(scores.shape == (n, d, len(methods)), 'Score array dimension mismatch')
    count = legal.sum(axis=1)
    error = np.where(legal[:, :, None], scores, 0.) - np.where(legal, target, 0.)[:, :, None]
    mean_error = error.sum(axis=1) / count[:, None]
    mse = np.square(error).sum(axis=1) / count[:, None]
    level = np.square(mean_error)
    centered = np.square(np.where(legal[:, :, None], error - mean_error[:, None, :], 0.)).sum(axis=1) / count[:, None]
    np.testing.assert_allclose(mse, level + centered, rtol=2e-12, atol=1e-12)
    choice = np.argmax(np.where(legal[:, :, None], scores, -np.inf), axis=1)
    row = np.arange(n)[:, None]
    gain = target[row, choice]
    accuracy = a['delta_accuracy'][row, choice] * 100. if 'delta_accuracy' in a else np.full_like(gain, np.nan)
    regret = np.max(np.where(legal, target, -np.inf), axis=1)[:, None] - gain if ds['oracle'] else np.full_like(gain, np.nan)
    result = np.stack([mse, level, centered, mean_error, gain, accuracy, regret], axis=2)
    for j, method in enumerate(methods):
        if canonical(method) == 'separation': result[:, j, :4] = np.nan
    return result, choice


def source_average(values, inverse, selected, n_sources):
    """Equal budgets within each retained source; no duplicated state evidence."""
    shape = (n_sources,) + values.shape[1:]
    result = np.zeros(shape, dtype=np.float64)
    n = np.bincount(inverse[selected], minlength=n_sources)
    if selected.any(): np.add.at(result, inverse[selected], values[selected])
    result[n > 0] /= n[n > 0].reshape((-1,) + (1,) * (values.ndim - 1))
    result[n == 0] = np.nan
    return result, n > 0


def macro_mean_and_draws(values, present, y, counts):
    """Class-balanced within-source estimand, paired source counts fixed upstream.

For a subgroup, the class set is its observed nonempty classes. Bootstrap draws
missing any of these classes are NaN, not silently reweighted to fewer classes.
"""
    classes = np.unique(y[present])
    point = np.full(values.shape[1:], np.nan)
    draws = np.full((len(counts),) + values.shape[1:], np.nan)
    if not len(classes): return point, draws
    point = sum(np.mean(values[(y == c) & present], axis=0) for c in classes) / len(classes)
    weights = np.zeros(counts.shape, dtype=np.float64)
    valid = np.ones(len(counts), bool)
    for c in classes:
        mask = (y == c) & present
        denominator = counts[:, mask].sum(axis=1)
        valid &= denominator > 0
        weights[:, mask] = counts[:, mask] / np.maximum(denominator[:, None], 1) / len(classes)
    safe = np.where(present.reshape((-1,) + (1,) * (values.ndim - 1)), values, 0.)
    finite_columns = np.isfinite(safe).all(axis=0)
    flat = np.where(np.isfinite(safe), safe, 0.).reshape(len(y), -1)
    draws = (weights @ flat).reshape((len(counts),) + values.shape[1:])
    draws[:, ~finite_columns] = np.nan
    draws[~valid] = np.nan
    return point, draws


def ci(values):
    values = np.asarray(values)
    good = values[np.isfinite(values)]
    if not len(good): return np.nan, np.nan, 0
    low, high = np.percentile(good, [2.5, 97.5])
    return float(low), float(high), len(good)


def metric_rows(name, scope, methods, point, draws, coverage):
    rows = []
    for j, method in enumerate(methods):
        for k, metric in enumerate(METRICS):
            if not np.isfinite(point[j, k]): continue
            low, high, valid = ci(draws[:, j, k])
            rows.append({'dataset': name, 'scope': scope, 'method': method, 'metric': metric,
                         'value': float(point[j, k]), 'ci_low': low, 'ci_high': high,
                         'valid_bootstraps': valid, 'unit': UNITS[k], **coverage})
    return rows


def paired_rows(name, scope, methods, point, draws, coverage, pairs=BASE_PAIRS):
    rows = []
    for left, right in pairs:
        if left not in methods or right not in methods: continue
        i, j = methods.index(left), methods.index(right)
        for k, metric in enumerate(METRICS):
            delta = point[i, k] - point[j, k]
            if not np.isfinite(delta): continue
            low, high, valid = ci(draws[:, i, k] - draws[:, j, k])
            rows.append({'dataset': name, 'scope': scope, 'left': left, 'right': right,
                         'metric': metric, 'difference': float(delta), 'ci_low': low, 'ci_high': high,
                         'valid_bootstraps': valid, 'unit': UNITS[k], 'higher_is_better': HIGHER[k],
                         'relative_difference_percent': float(delta / abs(point[j, k]) * 100) if abs(point[j, k]) > 1e-15 else np.nan,
                         'scm_difference_below_1e_7': name.startswith('scm_') and abs(delta) < 1e-7,
                         **coverage})
    return rows


def diagnose_states(ds, selected, counts):
    a = ds['a']; q = np.exp(a['logq']); n = len(q); legal = a['candidate_mask']; denom = legal.sum(axis=1)
    correct = q.argmax(axis=1) == a['y']
    values = {
        'diagnostic_nll': -a['logq'][np.arange(n), a['y'].astype(int)],
        'brier_sum_classes': np.square(q).sum(axis=1) - 2*q[np.arange(n), a['y'].astype(int)] + 1,
        'diagnostic_accuracy_percent': correct.astype(float)*100,
        'q_max': q.max(axis=1), 'q_true': q[np.arange(n), a['y'].astype(int)],
        'confidence_accuracy_gap': q.max(axis=1)-correct.astype(float),
        'normalized_entropy': -(q*np.where(np.isfinite(a['logq']),a['logq'],0.)).sum(axis=1)/np.log(q.shape[1]),
        'q_weighted_ess': (q*a['class_ess']).sum(axis=1),
        'q_mass_ess_lt8': (q*(a['class_ess'] < 8)).sum(axis=1),
        'q_weighted_rho': (q*a['class_rho']).sum(axis=1)}
    for field in ['mahal_ratio', 'mahal_tail']:
        if field in a: values[field] = np.where(legal, a[field], 0.).sum(axis=1)/denom
    if 'q_tv_knn' in a: values['q_tv_knn'] = a['q_tv_knn']
    if 'true_p' in a:
        values['q_tv_true_p'] = .5*np.abs(q-a['true_p']).sum(axis=1)
    scalar_names = list(values)
    confidence=q.max(axis=1);bin_index=np.minimum((confidence*10).astype(int),9)
    for b in range(10):
        indicator=(bin_index==b).astype(float)
        values[f'bin_{b}_mass']=indicator
        values[f'bin_{b}_confidence_mass']=confidence*indicator
        values[f'bin_{b}_correct_mass']=correct.astype(float)*indicator
    names = list(values)
    matrix = np.column_stack([values[key] for key in names])
    per_source, present = source_average(matrix, ds['inverse'], selected, ds['n_sources'])
    point, draws = macro_mean_and_draws(per_source, present, ds['y'], counts)
    rows = []
    for name in scalar_names:
        j=names.index(name)
        low, high, valid = ci(draws[:, j])
        rows.append({'diagnostic': name, 'value': float(point[j]), 'ci_low': low,
                     'ci_high': high, 'valid_bootstraps': valid})
    confidence_mass=np.asarray([point[names.index(f'bin_{b}_confidence_mass')] for b in range(10)])
    correct_mass=np.asarray([point[names.index(f'bin_{b}_correct_mass')] for b in range(10)])
    confidence_draw=np.column_stack([draws[:,names.index(f'bin_{b}_confidence_mass')] for b in range(10)])
    correct_draw=np.column_stack([draws[:,names.index(f'bin_{b}_correct_mass')] for b in range(10)])
    ece=float(np.abs(confidence_mass-correct_mass).sum())
    ece_draw=np.abs(confidence_draw-correct_draw).sum(axis=1)
    low,high,valid=ci(ece_draw)
    rows.append({'diagnostic':'ece_10_equal_width_bins','value':ece,'ci_low':low,'ci_high':high,'valid_bootstraps':valid})
    calibration=[]
    for b in range(10):
        index=names.index(f'bin_{b}_mass');mass=point[index];mass_draw=draws[:,index]
        mlo,mhi,mvalid=ci(mass_draw)
        conf=confidence_mass[b]/mass if mass>0 else np.nan
        acc=correct_mass[b]/mass if mass>0 else np.nan
        bd_conf=np.divide(confidence_draw[:,b],mass_draw,out=np.full(len(draws),np.nan),where=mass_draw>0)
        bd_acc=np.divide(correct_draw[:,b],mass_draw,out=np.full(len(draws),np.nan),where=mass_draw>0)
        clo,chi,cvalid=ci(bd_conf);alo,ahi,avalid=ci(bd_acc)
        calibration.append({'bin':b,'lower':b/10,'upper':(b+1)/10,'last_bin_includes_one':b==9,
                            'balanced_state_mass':float(mass),'mass_ci_low':mlo,'mass_ci_high':mhi,
                            'mean_confidence':float(conf),'confidence_ci_low':clo,'confidence_ci_high':chi,
                            'accuracy_fraction':float(acc),'accuracy_ci_low':alo,'accuracy_ci_high':ahi,
                            'valid_mass_bootstraps':mvalid,'valid_conditional_bootstraps':min(cvalid,avalid)})
    return rows,calibration


def support_analysis(ds, counts, scopes, out):
    a = ds['a']
    if 'support_scores' not in a or not a['support_scores'].size:
        return [], [], [], [], None
    methods = a['support_methods'].astype(str).tolist(); scores = a['support_scores']
    require(scores.shape == (*a['candidate_mask'].shape, len(methods)), 'Support score shape mismatch')
    require(np.isfinite(scores[a['candidate_mask']]).all(), 'Nonfinite support scores')
    # The frozen 100% reference is deterministic and represented once, not as
    # five artificial independent subset replicates. Seed 0 is an explicit sentinel.
    for family in ['ccg', 'global', 'knn']:
        if family in ds['methods'] and not any(name.startswith(family+'_f100_') for name in methods):
            scores = np.concatenate([scores, a['scores'][:, :, [ds['methods'].index(family)]]], axis=2)
            methods.append(family+'_f100_s0')
    families = defaultdict(list)
    for j, name in enumerate(methods):
        match = re.fullmatch(r'(.+)_f(\d+)_s(\d+)', name)
        require(match, 'Support method must use <family>_f<percent>_s<seed>: ' + name)
        families[(canonical(match.group(1)), int(match.group(2)))].append(j)
    state_values, _ = score_metrics(ds, scores, methods)
    all_rows, summary_rows, identity_rows, paired = [], [], [], []
    saved = {}
    support_scopes = {key: value for key, value in scopes.items()
                      if key in ['all_states', 'low_budget_t_lt_4', 'decision_t_lt_16'] or key.startswith('budget_') or key.startswith('ess_')}
    for scope, selected in support_scopes.items():
        source_values, present = source_average(state_values, ds['inverse'], selected, ds['n_sources'])
        point, draws = macro_mean_and_draws(source_values, present, ds['y'], counts)
        coverage = {'states': int(selected.sum()), 'sources': int(present.sum()),
                    'clusters': len(np.unique(ds['cluster'][present])), 'classes': len(np.unique(ds['y'][present]))}
        all_rows.extend(metric_rows(ds['name'], scope, methods, point, draws, coverage))
        for (family, fraction), indices in sorted(families.items()):
            # Mean of separately deployed subset policies, never prediction ensembling.
            for k, metric in enumerate(METRICS):
                if not np.isfinite(point[indices, k]).all(): continue
                average = float(point[indices, k].mean()); bootmean = draws[:, indices, k].mean(axis=1)
                low, high, valid = ci(bootmean)
                summary_rows.append({'dataset': ds['name'], 'scope': scope, 'family': family,
                                     'fraction_percent': fraction, 'subset_seeds': len(indices),
                                     'metric': metric, 'mean': average,
                                     'between_subset_seed_sd': float(point[indices, k].std(ddof=1)) if len(indices)>1 else 0.,
                                     'ci_low': low, 'ci_high': high, 'valid_bootstraps': valid,
                                     'unit': UNITS[k], **coverage})
            safe_scores = np.where(a['candidate_mask'][:, :, None], scores[:, :, indices], 0.)
            mean_score = safe_scores.mean(axis=2)
            variance = safe_scores.var(axis=2, ddof=0)
            legal = a['candidate_mask']; denominator = legal.sum(axis=1)
            # Safe masking before subtracting unread entries.
            mean_error = np.where(legal, mean_score, 0.)-np.where(legal, a['Delta'], 0.)
            lhs = state_values[:, indices, 0].mean(axis=1)
            squared_mean = np.square(mean_error).sum(axis=1)/denominator
            fluctuation = np.where(legal, variance, 0.).sum(axis=1)/denominator
            np.testing.assert_allclose(lhs, squared_mean+fluctuation, rtol=1e-10, atol=1e-10)
            matrix = np.column_stack([lhs, squared_mean, fluctuation])
            src, shown = source_average(matrix, ds['inverse'], selected, ds['n_sources'])
            ipoint, idraw = macro_mean_and_draws(src, shown, ds['y'], counts)
            for j, component in enumerate(['mean_subset_mse', 'squared_error_of_mean_prediction', 'reference_subset_variance_ddof0']):
                low, high, valid = ci(idraw[:, j])
                identity_rows.append({'dataset': ds['name'], 'scope': scope, 'family': family,
                                      'fraction_percent': fraction, 'subset_seeds': len(indices),
                                      'component': component, 'value': float(ipoint[j]),
                                      'ci_low': low, 'ci_high': high, 'valid_bootstraps': valid,
                                      'state_identity_max_abs': float(np.max(np.abs(lhs-squared_mean-fluctuation))), **coverage})
            if family in ds['methods']:
                full_state, _ = score_metrics(ds, a['scores'][:, :, [ds['methods'].index(family)]], [family])
                full_source, available = source_average(full_state, ds['inverse'], selected, ds['n_sources'])
                full_point, full_draw = macro_mean_and_draws(full_source, available, ds['y'], counts)
                avg_point = point[indices].mean(axis=0)
                avg_draw = draws[:, indices, :].mean(axis=1)
                pair_point = np.stack([avg_point, full_point[0]])
                pair_draw = np.stack([avg_draw, full_draw[:, 0]], axis=1)
                left = f'{family}_reference_{fraction}pct_seed_mean'
                paired.extend(paired_rows(ds['name'], scope, [left, family], pair_point, pair_draw, coverage, [(left, family)]))
        saved[scope] = source_values
    return all_rows, summary_rows, identity_rows, paired, {'methods': np.asarray(methods), 'scopes': np.asarray(list(saved)),
        'source_metric_values': np.stack(list(saved.values()), axis=1)}


def aggregate_key(ds):
    family = dataset_family(ds['name'])
    if family == 'hydraulic': return 'hydraulic_macro_' + cohort_name(ds), 4
    if family == 'scm': return 'scm_equal_mechanism_' + cohort_name(ds), 3
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--datasets', help='Optional comma-separated stems; default all states/*.npz')
    ap.add_argument('--output', type=Path, help='Default ROOT/analysis/mechanisms; must be new')
    args = ap.parse_args(); root = args.root.resolve()
    require(platform.system() == 'Linux' and Path(root).resolve().is_relative_to(Path(__file__).resolve().parents[3]),
            'Numerical execution must remain on the authorized server')
    out = (args.output or root/'analysis/mechanisms').resolve()
    require(out.is_relative_to(root), 'Output must remain inside the independent experiment root')
    require(not out.exists(), 'Preserve existing analysis outputs: ' + str(out))
    paths = sorted((root/'states').glob('*.npz'))
    if args.datasets:
        wanted = set(args.datasets.split(','));paths=[p for p in paths if p.stem in wanted]
        require({p.stem for p in paths} == wanted, 'Requested dataset is not available')
    require(paths, 'No common-state arrays available')
    start = time.perf_counter(); datasets=[load_dataset(p) for p in paths]
    inputs={str(p):sha(p) for p in paths};inputs[str(Path(__file__).resolve())]=sha(__file__)
    inputs.update({str(p.with_suffix('.json')):sha(p.with_suffix('.json')) for p in paths if p.with_suffix('.json').exists()})
    protocol = root/'configs/protocol.json'
    if protocol.exists(): inputs[str(protocol)]=sha(protocol)
    out.mkdir(parents=True)
    all_counts={};bootstrap_meta={};rng=np.random.default_rng(BOOTSTRAP_SEED)
    hyd_cohorts = sorted({cohort_name(ds) for ds in datasets if dataset_family(ds['name'])=='hydraulic'})
    for name in hyd_cohorts:
        selected=[ds for ds in datasets if dataset_family(ds['name'])=='hydraulic' and cohort_name(ds)==name]
        previous=root/'results'/f'hydraulic_trajectory_bootstrap_{name}.npz'
        if previous.exists():
            with np.load(previous,allow_pickle=False) as z:
                groups=z['groups'].copy();group_counts=z['counts'].copy()
            require(group_counts.shape==(B,len(groups)), 'Reused hydraulic bootstrap has wrong shape')
            require(np.array_equal(groups,np.unique(groups)), 'Reused group order must be sorted and unique')
            require(np.array_equal(groups,np.unique(np.concatenate([ds['cluster'] for ds in selected]))),
                    'Shared states and trajectory bootstrap use different proxy groups')
            mapping={}
            for ds in selected:
                mapped=group_counts[:,np.searchsorted(groups,ds['cluster'])]
                require(all((mapped[:,ds['y']==c].sum(axis=1)>0).all() for c in np.unique(ds['y'])),
                        'Reused bootstrap is missing an original task class')
                mapping[ds['name']]=mapped
            info={'groups':groups,'group_counts':group_counts,'rejected_missing_any_task_class':None}
            inputs[str(previous)]=sha(previous)
        else:
            mapping, info=draw_hydraulic_counts(selected,rng)
        all_counts.update(mapping)
        np.savez_compressed(out/f'hydraulic_{name}_proxy_bootstrap.npz', **{k:v for k,v in info.items() if k!='rejected_missing_any_task_class'})
        bootstrap_meta['hydraulic_'+name]={'groups':len(info['groups']),'tasks':len(selected),'rejected':info['rejected_missing_any_task_class']}
    # SCM clean/perturbed pairs get identical draws if source IDs/classes agree.
    scm_draws={}
    for ds in datasets:
        if ds['name'] in all_counts: continue
        if dataset_family(ds['name'])=='scm':
            mechanism=ds['name'].rsplit('_',1)[0]
            if mechanism in scm_draws:
                prior, counts=scm_draws[mechanism]
                require(np.array_equal(prior['sources'],ds['sources']) and np.array_equal(prior['y'],ds['y']), 'SCM clean/perturbed source alignment differs')
            else:
                counts=draw_source_counts(ds,rng);scm_draws[mechanism]=(ds,counts)
        else: counts=draw_source_counts(ds,rng)
        all_counts[ds['name']]=counts
    rows=[];pairs=[];diagnostics=[];calibration_rows=[];coverage_rows=[];support_rows=[];support_summary=[];identities=[];support_pairs=[];dataset_reports=[]
    aggregates={}
    for ds in datasets:
        name=ds['name'];a=ds['a'];counts=all_counts[name];scopes=strata(ds)
        state_values, choices=score_metrics(ds,a['scores'],ds['methods'])
        saved_source_values=[];saved_present=[];saved_scopes=[]
        for scope, selected in scopes.items():
            source_values,present=source_average(state_values,ds['inverse'],selected,ds['n_sources'])
            point,draws=macro_mean_and_draws(source_values,present,ds['y'],counts)
            coverage={'states':int(selected.sum()),'sources':int(present.sum()),'clusters':len(np.unique(ds['cluster'][present])),
                      'classes':len(np.unique(ds['y'][present]))}
            coverage_rows.append({'dataset':name,'scope':scope,**coverage,
                                  'state_fraction':float(selected.mean()),'source_fraction':float(present.mean())})
            rows.extend(metric_rows(name,scope,ds['methods'],point,draws,coverage))
            pairs.extend(paired_rows(name,scope,ds['methods'],point,draws,coverage))
            if selected.any():
                diagnostic,calibration=diagnose_states(ds,selected,counts)
                diagnostics.extend({'dataset':name,'scope':scope,**d,**coverage} for d in diagnostic)
                calibration_rows.extend({'dataset':name,'scope':scope,**d,**coverage} for d in calibration)
            saved_source_values.append(source_values);saved_present.append(present);saved_scopes.append(scope)
            agkey,expected=aggregate_key(ds)
            if agkey:
                key=(agkey,scope)
                if key not in aggregates:
                    aggregates[key]={'point':np.zeros_like(point),'draws':np.zeros_like(draws),'datasets':[],
                                     'methods':ds['methods'],'expected':expected,'sources':ds['n_sources'],
                                     'clusters':len(np.unique(ds['cluster']))}
                agg=aggregates[key]
                require(agg['methods']==ds['methods'], 'Aggregate methods differ; no silent reordering')
                agg['point']+=point;agg['draws']+=draws;agg['datasets'].append(name)
        np.savez_compressed(out/f'{name}_analysis_arrays.npz', source_id=ds['sources'], y=ds['y'], cluster=ds['cluster'],
                            bootstrap_source_counts=counts,methods=np.asarray(ds['methods']),metrics=np.asarray(METRICS),
                            scopes=np.asarray(saved_scopes),source_metric_values=np.stack(saved_source_values,axis=1),
                            source_present=np.stack(saved_present,axis=1),state_choices=choices)
        sr,ss,identity,sp,sa=support_analysis(ds,counts,scopes,out)
        support_rows.extend(sr);support_summary.extend(ss);identities.extend(identity);support_pairs.extend(sp)
        if sa is not None:np.savez_compressed(out/f'{name}_support_analysis_arrays.npz',**sa)
        dataset_reports.append({'dataset':name,'states':len(a['y']),'sources':ds['n_sources'],'clusters':len(np.unique(ds['cluster'])),
                                'classes':len(np.unique(ds['y'])),'methods':ds['methods'],'target_kind':ds['target_kind'],
                                'source_sha256':inputs[str(ds['path'])]})
        print(json.dumps({'stage':'dataset_complete','dataset':name,'states':len(a['y']),'elapsed_seconds':time.perf_counter()-start}),flush=True)
    aggregate_info=[]
    for (name,scope),agg in aggregates.items():
        if len(agg['datasets'])!=agg['expected']:
            aggregate_info.append({'dataset':name,'scope':scope,'status':'SKIPPED_incomplete_tasks','available':agg['datasets']});continue
        point=agg['point']/agg['expected'];draws=agg['draws']/agg['expected']
        cov={'component_datasets':agg['expected'],'states':'','sources':agg['sources'] if name.startswith('hydraulic') else agg['sources']*agg['expected'],
             'clusters':agg['clusters'] if name.startswith('hydraulic') else agg['clusters']*agg['expected'],'classes':''}
        rows.extend(metric_rows(name,scope,agg['methods'],point,draws,cov));pairs.extend(paired_rows(name,scope,agg['methods'],point,draws,cov))
        if scope in ['all_states','low_budget_t_lt_4'] or scope.startswith('budget_'):
            np.savez_compressed(out/f'{name}_{scope}_bootstrap.npz',point=point,draws=draws,methods=np.asarray(agg['methods']),metrics=np.asarray(METRICS))
        aggregate_info.append({'dataset':name,'scope':scope,'status':'PASS','components':agg['datasets']})
    for filename,data in [('metrics.csv',rows),('paired_comparisons.csv',pairs),('state_diagnostics.csv',diagnostics),('calibration_bins.csv',calibration_rows),('stratum_coverage.csv',coverage_rows),
                          ('support_each_seed.csv',support_rows),('support_mean_sd.csv',support_summary),('support_variance_decomposition.csv',identities),
                          ('support_paired_comparisons.csv',support_pairs)]:write_csv(out/filename,data)
    require(inputs=={p:sha(p) for p in inputs},'Frozen source arrays or analysis script changed during execution')
    summary={'status':'PASS','created_utc':datetime.now(timezone.utc).isoformat(),'analysis_type':'exploratory mechanism diagnosis on previously observed cohorts',
             'bootstrap_replicates':B,'bootstrap_seed':BOOTSTRAP_SEED,'datasets':dataset_reports,'hydraulic_bootstrap':bootstrap_meta,'aggregate_status':aggregate_info,
             'estimand':'legal candidates averaged within state; selected budgets averaged within source; equal nonempty classes; hydraulic aggregate equal four tasks',
             'subgroup_estimand':'class-balanced over classes present in the observed subgroup; bootstrap missing any such class is NaN, counted and retained',
             'mahal_stratum':'mean legal-candidate Mahalanobis-squared / candidate dimension; strata fixed at 0.5 and 2',
             'calibration':'10 equal-width confidence bins; source-then-class-balanced masses; ECE=sum abs(confidence mass-correct mass); not unweighted population ECE',
             'separation_score':'not a gain estimate; no candidate MSE, bias or centered-error metric',
             'scm_precision_note':'absolute paired differences below 1e-7 flagged; larger differences still require original oracle precision context',
             'support_note':'reference retrieval subset intervention with frozen diagnostic; not a training-data-efficiency experiment; variance term is subset sensitivity, mean-error term includes realized outcome noise',
             'elapsed_seconds':time.perf_counter()-start,'input_sha256':inputs}
    dump(out/'summary.json',summary);make_report(out,summary,rows,pairs,support_summary,identities)
    dump(out/'completion.json',{'status':'PASS','summary_sha256':sha(out/'summary.json'),'report_sha256':sha(out/'RESULTS_zh.md')})
    print(json.dumps({'status':'PASS','output':str(out),'seconds':time.perf_counter()-start}),flush=True)


def make_report(out,summary,rows,pairs,support,identities):
    lines=['# CCG适用条件与误差来源：探索性机制分析','',
           '本报告复用冻结诊断器、参考模型和已查看队列。共享状态对照固定输入与候选；不同队列不相互计算提升。',
           '总体指标在状态内对合法候选等权、来源内对所选预算等权，再对类别等权。液压四任务均值用同一代理组抽样；SCM三机制等权，clean/perturbed共享来源抽样。',
           '分层结果是条件关联；OOF/部署、外层权重、κ与参考子库对照是相应单因素评分替换，不自动推及完整读取轨迹。','',
           '|数据|状态|来源|聚类|类别|目标|','|---|---:|---:|---:|---:|---|']
    for d in summary['datasets']:lines.append(f"|{d['dataset']}|{d['states']}|{d['sources']}|{d['clusters']}|{d['classes']}|{d['target_kind']}|")
    lines+=['','## 总体与低预算主要机制对照','',
            '差值始终是左方法减右方法。MSE为nats²；收益/SCM regret为nats；即时诊断变化为百分点。Posterior separation无收益量纲，不计算其候选MSE。',
            '|数据/范围|比较|指标|差值|配对95%区间|有效重采样|','|---|---|---|---:|---|---:|']
    important={'candidate_mse','level_error_squared','centered_error_mse','selected_gain','selected_accuracy_delta_pp','selection_regret'}
    for row in pairs:
        if row['scope'] not in ['all_states','low_budget_t_lt_4','decision_t_lt_16'] or row['metric'] not in important:continue
        if row['dataset'].startswith('hydraulic_') and '_macro_' not in row['dataset'] and row['scope']=='all_states':continue
        flag='；接近数值尺度' if row['scm_difference_below_1e_7'] else ''
        lines.append(f"|{row['dataset']}/{row['scope']}|{row['left']}−{row['right']}|{row['metric']}|{row['difference']:.9g}|[{row['ci_low']:.9g}, {row['ci_high']:.9g}]{flag}|{row['valid_bootstraps']}|")
    lines+=['','## 分层与误差解释口径','',
            '- ESS按收缩前classwise ESS经当前q加权，固定分层<8、[8,40)、≥40；同时报告q落在ESS<8类别上的概率质量及预算×ESS联合分层，避免将预算混合误作独立支持量效应。',
            '- q置信度固定区间[0,.5)、[.5,.8)、[.8,.95)、[.95,1]；正确/错误是事后解释标签，不是推理输入。',
            '- Mahalanobis分层按真实类条件候选创新的维度归一化平方距离在合法候选上的均值；0.5/2阈值固定。它检验生成匹配线索，不能单凭max(q)断言诊断可靠。',
            '- 10-bin ECE和校准曲线使用与主指标相同的来源内预算等权、类间等权口径：ECE为各bin置信度质量与正确率质量之差的绝对值之和。confidence_accuracy_gap为平均置信度减准确率（概率单位），normalized_entropy除以log(C)。这些不是原始循环频率下未加权的总体校准统计。',
            '- 分层按所出现类别均衡；抽样中若某个原分层类别缺失，该重复记NaN。空层和小层的来源/聚类数见stratum_coverage.csv，区间有效次数完整保留。',
            '- candidate_mse = level_error_squared + centered_error_mse逐状态精确验证；前者是共同水平偏差平方，后者是去中心化后的候选误差，不等同排序损失。',
            '- SCM报告条件oracle regret；TEP/液压报告所选候选实际收益与即时BAC变化，不称oracle regret。SCM微小差值须结合原oracle数值精度，不由bootstrap单独认定可靠改善。','',
            '所有分层的原始点估计和配对区间见metrics.csv、paired_comparisons.csv；诊断匹配、ESS、q与kNN分歧见state_diagnostics.csv；10-bin校准曲线与区间见calibration_bins.csv。','',
            '## 参考支持量','',
            '各子库种子的策略独立评分；均值是种子指标平均，不是把候选分数集成后选择。100%全库是确定性一份对照（seed=0仅为存储标识，SD=0），不伪造五次重复。固定诊断器仍利用原完整训练数据，因此这里只讨论参考检索支持量。',
            '精确恒等式mean_r(g_r−Δ)²=(mean_r g_r−Δ)²+Var_r(g_r)已逐状态验证。Var使用ddof=0，表征参考子库随机性；另一项仍含实际结果噪声，不能称纯估计偏差。',
            '每seed结果见support_each_seed.csv，均值/SD见support_mean_sd.csv，相对完整库差值见support_paired_comparisons.csv，误差恒等式各项见support_variance_decomposition.csv。','',
            '## 可复算产物','',
            '- 每数据集analysis_arrays.npz保存来源身份、类别、代理组、所有配对来源抽样计数、分层后的逐来源指标和来源可用掩码。',
            '- Hydraulic代理组抽样单独保存；四任务共用同一抽样。支持子库逐来源指标单独保存，数值均为float64。',
            '- summary.json记录输入SHA、口径、数据覆盖和耗时；原数据、模型与已有论文未由此脚本修改。','']
    (out/'RESULTS_zh.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':main()
