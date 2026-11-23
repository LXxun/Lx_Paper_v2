"""Exploratory EXP-007 ESS ablation; no fitting, simulation or oracle evaluation."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SNAP = ROOT / 'outputs/sci_minimal/results/reliability_confirmation_v1_snapshot'
DATA = SNAP / 'outputs/reliability_confirmation_v1/scm'
SEED, DRAWS = 2026111816, 2000
METHODS = ('global_oof', 'context_k0', 'context_k8')
GRAPHS = (2026111801, 2026111802, 2026111803)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray): return clean(obj.tolist())
    if isinstance(obj, np.generic): return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj

def dump(path, obj):
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def csv_write(path, rows):
    if not rows: return
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def state_metrics(scores, oracle, mask):
    error = np.where(~mask, scores, 0.0) - np.where(~mask, oracle, 0.0)
    mse = np.sum(error * error, axis=1) / np.sum(~mask, axis=1)
    selected = np.argmax(scores, axis=1)
    selected_gain = oracle[np.arange(len(scores)), selected]
    regret = np.nanmax(oracle, axis=1) - selected_gain
    return {'mse': mse, 'regret': regret, 'selected_channel': selected,
            'selected_gain': selected_gain}

def aggregate(values, selected, sampled_states):
    n = int(selected.sum())
    draw_selected = selected[sampled_states]
    counts = draw_selected.sum(axis=1)
    result, draws = {}, {}
    for metric, src, sqrt in [('rmse', 'mse', True), ('regret', 'regret', False)]:
        total = (values[src][sampled_states] * draw_selected).sum(axis=1)
        arr = np.divide(total, counts, out=np.full(DRAWS, np.nan), where=counts > 0)
        if sqrt: arr = np.sqrt(arr)
        result[metric] = (np.sqrt(values[src][selected].mean()) if sqrt else values[src][selected].mean()) if n else np.nan
        draws[metric] = arr
    return result, draws, counts

def main():
    started = time.perf_counter()
    utc = datetime.now(timezone.utc).isoformat()
    inputs = [DATA / 'configuration_frozen_before_run.json',
              DATA / 'protocol_frozen_before_run.md', SNAP / 'scripts/reliability_core.py',
              SNAP / 'scripts/validate_shared_state_gain.py', OUT / 'protocol_frozen_before_analysis.md']
    for graph in GRAPHS:
        p = DATA / f'seed_{graph}'
        inputs += [p / n for n in ('training_and_models.npz', 'independent_state_sources.npz',
                   'fold_manifest.json', 'integration_lock_before_state_generation.json')]
        for quality in ('clean', 'perturbed'):
            inputs += [p / f'{stem}_{quality}{ext}' for stem, ext in
                       [('shared_states', '.npz'), ('summary', '.json'), ('oracle_audit', '.json')]]
    before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    dump(OUT / 'input_sha256_before.json', before)
    cfg = json.loads((DATA / 'configuration_frozen_before_run.json').read_text(encoding='utf-8'))
    frozen_source_checks = {name: sha(SNAP / 'scripts' / name) == digest for name, digest in cfg['source_sha256'].items()}
    assert all(frozen_source_checks.values()), frozen_source_checks
    spec = importlib.util.spec_from_file_location('frozen_ess_core', SNAP / 'scripts/reliability_core.py')
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    rng = np.random.default_rng(SEED)
    metrics_rows, comparison_rows, state_rows, reproduction, audit_rows, dist_rows = [], [], [], [], [], []
    all_results, all_draws, all_samples = {}, {}, {}
    for graph in GRAPHS:
        p = DATA / f'seed_{graph}'
        with np.load(p / 'training_and_models.npz') as z:
            train = {k: z[k] for k in ('train_x', 'train_y', 'mu_clean', 'mu_perturbed',
                                      'var_clean', 'var_perturbed', 'oof_terms_clean', 'oof_terms_perturbed')}
        with np.load(p / 'independent_state_sources.npz') as z: src = {k: z[k] for k in z.files}
        assert len(src['y']) == 160
        assert np.array_equal(np.bincount(src['source_rows']), np.full(160, 2))
        sample_sources = np.concatenate([rng.choice(np.flatnonzero(src['y'] == c), (DRAWS, 40), replace=True)
                                        for c in range(4)], axis=1)
        clusters = np.stack([np.flatnonzero(src['source_rows'] == i) for i in range(160)])
        sample_states = clusters[sample_sources].reshape(DRAWS, 320)
        all_samples[f'g{graph}_source_indices'] = sample_sources
        all_samples[f'g{graph}_state_indices'] = sample_states
        for quality in ('clean', 'perturbed'):
            key = f'g{graph}_{quality}'
            with np.load(p / f'shared_states_{quality}.npz') as z: st = {k: z[k] for k in z.files}
            mask, oracle, logq = st['mask'], st['oracle_gain'], st['logq']
            assert np.array_equal(mask, src['masks']) and np.array_equal(st['source_rows'], src['source_rows'])
            assert np.array_equal(st['source_y'], src['y'][src['source_rows']])
            assert np.isnan(st['observed_x'][~mask]).all()
            bank = {'X': train['train_x'], 'y': train['train_y'],
                    'means': train[f'mu_{quality}'][0], 'variances': train[f'var_{quality}'][0],
                    'oof_terms': train[f'oof_terms_{quality}']}
            old_summary = json.loads((p / f'summary_{quality}.json').read_text(encoding='utf-8'))
            scores, values = {}, {}
            for method, mode, kappa in [('global_oof', 'global', 8), ('context_k8', 'contextual', 8), ('context_k0', 'contextual', 0)]:
                score, diag = core.scores(logq, st['observed_x'], mask, bank, mode=mode,
                                         bandwidth=.5, kappa=kappa, device='numpy', dtype='float64', return_diagnostics=True)
                scores[method] = score; values[method] = state_metrics(score, oracle, mask)
                if method != 'context_k0':
                    saved_name = 'oof_global' if method == 'global_oof' else 'ccg'
                    saved = state_metrics(st[f'score_{saved_name}'], oracle, mask)
                    score_diff = float(np.max(np.abs(score[~mask] - st[f'score_{saved_name}'][~mask])))
                    assert score_diff < 1e-10, (key, method, score_diff)
                    result = {'condition': key, 'method': method, 'max_abs_score_difference': score_diff,
                              'argmax_changed_states': int(np.sum(values[method]['selected_channel'] != saved['selected_channel'])),
                              'max_abs_state_regret_difference': float(np.max(np.abs(values[method]['regret'] - saved['regret']))),
                              'regret_difference_from_saved_npz': float(values[method]['regret'].mean() - saved['regret'].mean()),
                              'rmse_difference_from_saved_npz': float(np.sqrt(values[method]['mse'].mean()) - np.sqrt(saved['mse'].mean())),
                              'saved_npz_regret_minus_old_summary': float(saved['regret'].mean() - old_summary['all']['methods'][saved_name]['mean_selection_regret']),
                              'saved_npz_rmse_minus_old_summary': float(np.sqrt(saved['mse'].mean()) - old_summary['all']['methods'][saved_name]['state_equal_weight_candidate_rmse'])}
                    reproduction.append(result)
                if method == 'context_k0': ess, class_ess = diag['posterior_weighted_ess'], diag['class_ess']
            budget = mask.sum(axis=1)
            strata = {'all': np.ones(len(mask), bool), 'empty_budget': budget == 0,
                      'nonempty_budget': budget > 0, 'ess_lt8': ess < 8,
                      'ess_8to32': (ess >= 8) & (ess < 32), 'ess_ge32': ess >= 32,
                      'nonempty_ess_lt8': (budget > 0) & (ess < 8),
                      'nonempty_ess_8to32': (budget > 0) & (ess >= 8) & (ess < 32),
                      'nonempty_ess_ge32': (budget > 0) & (ess >= 32)}
            strata.update({f'budget_{b}': budget == b for b in (1, 2, 4, 8)})
            condition_result = {}
            for label, selected in strata.items():
                metric, draws = {}, {}
                for method in METHODS:
                    metric[method], draws[method], counts = aggregate(values[method], selected, sample_states)
                    metrics_rows.append({'condition': key, 'graph': graph, 'quality': quality, 'stratum': label,
                                         'states': int(selected.sum()), 'source_runs': len(np.unique(st['source_rows'][selected])),
                                         'method': method, **metric[method], 'valid_bootstrap_draws': int(np.sum(counts > 0)),
                                         'empty_bootstrap_draws': int(np.sum(counts == 0))})
                    for m in ('rmse', 'regret'): all_draws[f'{key}__{label}__{method}__{m}'] = draws[method][m]
                comparison = []
                for control in ('context_k0', 'global_oof'):
                    for m in ('rmse', 'regret'):
                        paired = draws['context_k8'][m] - draws[control][m]
                        finite = paired[np.isfinite(paired)]
                        ci = np.percentile(finite, [2.5, 97.5]) if len(finite) else [np.nan, np.nan]
                        row = {'condition': key, 'stratum': label, 'states': int(selected.sum()), 'metric': m,
                               'comparison': f'context_k8_minus_{control}',
                               'difference': metric['context_k8'][m] - metric[control][m],
                               'ci_low': ci[0], 'ci_high': ci[1], 'valid_bootstrap_draws': len(finite),
                               'empty_bootstrap_draws': DRAWS - len(finite)}
                        comparison_rows.append(row); comparison.append(row)
                condition_result[label] = {'states': int(selected.sum()), 'methods': metric, 'comparisons': comparison,
                                           'source_runs': len(np.unique(st['source_rows'][selected])),
                                           'class_state_counts': np.bincount(st['source_y'][selected], minlength=4)}
            for i in range(len(mask)):
                base = {'condition': key, 'state': i, 'source_run': int(st['source_rows'][i]),
                        'class': int(st['source_y'][i]), 'budget': int(budget[i]),
                        'q_confidence': float(np.exp(logq[i]).max()), 'posterior_weighted_ess': float(ess[i]),
                        'minimum_class_ess': float(class_ess[i].min())}
                base.update({f'ess_class_{c}': float(class_ess[i, c]) for c in range(4)})
                for method in METHODS:
                    base.update({f'{method}_{m}': values[method][m][i].item() for m in values[method]})
                state_rows.append(base)
            for label, selected in [('all', np.ones(len(mask), bool)), ('empty_budget', budget == 0), ('nonempty_budget', budget > 0)]:
                for quantity, arr in [('posterior_weighted_ess', ess), ('minimum_class_ess', class_ess.min(axis=1))]:
                    qtls = np.quantile(arr[selected], [0, .1, .25, .5, .75, .9, 1])
                    dist_rows.append({'condition': key, 'subset': label, 'quantity': quantity, 'n': int(selected.sum()),
                                      **dict(zip(('min','p10','p25','median','p75','p90','max'), qtls))})
            np.savez_compressed(OUT / f'{key}_scores_states.npz', **{f'score_{m}': scores[m] for m in METHODS},
                                saved_score_global=st['score_oof_global'], saved_score_k8=st['score_ccg'],
                                oracle_gain=oracle, mask=mask, logq=logq, source_rows=st['source_rows'],
                                source_y=st['source_y'], class_ess=class_ess, posterior_weighted_ess=ess,
                                **{f'{m}_{f}': values[m][f] for m in METHODS for f in values[m]})
            audit = json.loads((p / f'oracle_audit_{quality}.json').read_text(encoding='utf-8'))
            final = [r for r in audit['comparisons'] if r.get('stage') == 'final_coordinate_check']
            axis_errors = {a: [r['max_absolute_gain_difference'] for r in final if r['axis'] == a][-1] for a in ('amplitude','noise')}
            mc = [r for check in audit['independent_random_importance_checks'] for r in check['channels']]
            audit_row = {'condition': key, 'training_audit_states': len(audit['source_training_rows']),
                         'amplitude_nodes': audit['selected_amplitude_nodes'], 'noise_nodes': audit['selected_noise_nodes'],
                         'final_amplitude_max_difference': axis_errors['amplitude'], 'final_noise_max_difference': axis_errors['noise'],
                         'max_final_axis_difference': max(axis_errors.values()),
                         'mc_max_absolute_difference': max(r['absolute_difference'] for r in mc),
                         'mc_max_standard_error': max(r['standard_error'] for r in mc),
                         'mc_min_ess': min(r['effective_sample_size'] for r in audit['independent_random_importance_checks']),
                         'mc_max_ess': max(r['effective_sample_size'] for r in audit['independent_random_importance_checks']),
                         'mc_channels_checked': len(mc), 'all_checks_passed': audit['passed']}
            audit_rows.append(audit_row)
            all_results[key] = {'summaries': condition_result, 'oracle_audit': audit_row}
            print(key, json.dumps(clean(condition_result['all']), ensure_ascii=False), flush=True)
    after = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    assert before == after, 'Protected input file changed during analysis'
    dump(OUT / 'input_sha256_after.json', after)
    np.savez_compressed(OUT / 'bootstrap_indices.npz', **all_samples)
    np.savez_compressed(OUT / 'bootstrap_draws.npz', **all_draws)
    for name, rows in [('method_metrics.csv', metrics_rows), ('paired_differences.csv', comparison_rows),
                       ('state_metrics_ess.csv', state_rows), ('reproduction_checks.csv', reproduction),
                       ('oracle_precision_audit.csv', audit_rows), ('ess_distribution.csv', dist_rows)]:
        csv_write(OUT / name, rows)
    dump(OUT / 'summary.json', all_results)
    execution = {'started_utc': utc, 'elapsed_seconds': time.perf_counter() - started,
                 'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                 'processor': platform.processor(), 'device': 'local CPU NumPy float64; no GPU or server',
                 'bootstrap_seed': SEED, 'draws': DRAWS, 'exploratory': True,
                 'frozen_source_hash_checks': frozen_source_checks, 'protected_input_count': len(inputs),
                 'all_input_hashes_unchanged': before == after, 'script_sha256': sha(Path(__file__)),
                 'command': "$env:PYTHONPATH='Paper_lx_v2/.build/python_libs'; & 'C:/Users/HONOR/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -B research_notes/exploratory_gate_ess_diagnostic/ess/run_ess_ablation.py",
                 'notes': 'All method scores share the frozen CPU implementation; original GPU-saved scores are preserved for reproduction diagnostics. Source clusters are sampled within class, then filtered by fixed strata.'}
    dump(OUT / 'execution.json', execution)
    dump(OUT / 'output_sha256.json', {f.name: sha(f) for f in OUT.iterdir() if f.is_file() and f.name != 'output_sha256.json'})
    print('Completed', execution['elapsed_seconds'], 'seconds', flush=True)

if __name__ == '__main__': main()
