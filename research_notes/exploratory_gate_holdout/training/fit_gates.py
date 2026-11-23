"""Six preregistered EXP-012 training-only gate optimizations; no validation reads.

Outputs are confined to this script's directory. A completed fit lock prevents
accidental overwriting. All original training rows, weights, masks, features,
and target scaling are preserved. No diagnostic or reference model is fitted.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone

OUT = Path(__file__).resolve().parent
TASK = OUT.parent
ROOT = TASK.parents[1]
SNAP = ROOT / 'outputs/sci_minimal/results/reliability_decision_exp012_snapshot'
TRAIN = SNAP / 'outputs/reliability_decision_exp012/experiment/training/tep'
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
sys.path.insert(0, str(TASK / '.deps'))
sys.path.insert(0, str(SNAP / 'scripts'))
import numpy as np
import scipy
from scipy.optimize import minimize
import reliability_decision_core as original
import reliability_weight_core as original_weight

EXPECTED_PROTOCOL_SHA256 = 'aaf569de1c338f41efa84038630feed2e502c18aa9d7ef8833816d97e5b63021'
OPTIONS = {'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-8, 'maxls': 40}
INITIAL_ALPHAS = [.01, .1, .5]
LAMBDAS = [.01, 0.]
EDGES = [0., .5, .8, .95, 1.]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def alpha_stats(alpha, weights):
    ix = np.argsort(alpha, kind='stable')
    cw = np.cumsum(weights[ix]) / weights.sum()
    levels = [.01, .05, .1, .25, .5, .75, .9, .95, .99]
    quantiles = alpha[ix[np.minimum(np.searchsorted(cw, levels), len(ix) - 1)]]
    return {'min': float(alpha.min()), 'max': float(alpha.max()),
            'weighted_mean': float(weights @ alpha / weights.sum()),
            'unweighted_mean': float(alpha.mean()),
            'weighted_quantiles': dict(zip(map(str, levels), map(float, quantiles))),
            'weighted_fraction_below_1e-5': float(weights[alpha < 1e-5].sum() / weights.sum()),
            'weighted_fraction_above_0.01': float(weights[alpha > .01].sum() / weights.sum()),
            'weighted_fraction_above_0.1': float(weights[alpha > .1].sum() / weights.sum())}


def gate_alpha(theta, features):
    return original_weight._sigmoid(theta[0] + features @ theta[1:])


def main():
    if (OUT / 'fit_lock.json').exists() or (OUT / 'optimizer_run_started.json').exists():
        raise RuntimeError('Fit already executed or begun. Preserve all artifacts; no automatic rerun.')
    started = datetime.now(timezone.utc).isoformat()
    start_time = time.perf_counter()
    protocol = TASK / 'protocol.md'
    if sha(protocol) != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError('Protocol differs from the pre-fit frozen specification')
    if scipy.__version__ != '1.16.3':
        raise RuntimeError('The six fixed optimizations require SciPy 1.16.3')
    input_paths = [TRAIN / 'states.npz', TRAIN / 'model.json', TRAIN / 'fit_diagnostics.json',
                   SNAP / 'scripts/reliability_decision_core.py',
                   SNAP / 'scripts/reliability_weight_core.py',
                   SNAP / 'scripts/reliability_core.py', protocol, Path(__file__)]
    manifest = [{'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in input_paths]
    dump('inputs_before.json', manifest)
    saved = json.loads((TRAIN / 'model.json').read_text(encoding='utf-8'))
    with np.load(TRAIN / 'states.npz') as f:
        states = {k: f[k] for k in f.files}
    components = original.loss_components(states)
    coefficients = components['joint']
    weights = states['training_weight']
    raw = states['features_raw']
    mean = np.asarray(saved['feature_mean'])
    scale = np.asarray(saved['feature_scale'])
    recomputed_mean = np.sum(weights[:, None] * raw, axis=0)
    recomputed_scale = np.sqrt(np.sum(weights[:, None] * (raw - recomputed_mean)**2, axis=0))
    recomputed_scale = np.where(recomputed_scale > 1e-12, recomputed_scale, 1.)
    features = (raw - mean) / scale
    s2 = float(saved['s2'])
    assert np.allclose(mean, recomputed_mean, rtol=0, atol=1e-14)
    assert np.allclose(scale, recomputed_scale, rtol=0, atol=1e-14)
    assert np.isclose(s2, components['s2'], rtol=0, atol=1e-14)
    assert states['candidate_mask'].dtype == bool
    assert np.array_equal(states['candidate_mask'], ~states['mask'])
    assert len(raw) == 8099 and len(np.unique(states['source_row'])) == 1157
    assert np.array_equal(np.unique(states['budget']), [0, 1, 2, 4, 8, 12, 16])
    q_max = states['q'].max(axis=1)
    assert np.allclose(raw[:, 4], q_max, rtol=0, atol=1e-15)
    valid = states['candidate_mask']
    count = valid.sum(axis=1)
    diff = np.where(valid, states['GNN'] - states['Gq'], 0.)
    error = np.where(valid, states['Gq'] - states['Delta'], 0.)
    direct_coefficients = np.column_stack([(diff**2).sum(axis=1)/count,
                                          (diff*error).sum(axis=1)/count,
                                          (error**2).sum(axis=1)/count])
    abc = weights @ coefficients
    global_alpha = float(np.clip(-abc[1] / abc[0], 0, 1)) if abc[0] > 0 else .5
    candidates = {
        'A_ccg': {'kind': 'constant', 'alpha': 0.},
        'B_global': {'kind': 'constant', 'alpha': global_alpha,
                     'quadratic_coefficients': abc.tolist()},
    }
    segments = np.searchsorted(np.asarray(EDGES)[1:-1], q_max, side='right')
    segment_rows, segment_alphas = [], []
    for i in range(4):
        rows = segments == i
        abc_segment = weights[rows] @ coefficients[rows]
        if not rows.any():
            value, reason = global_alpha, 'empty_segment_fallback_global'
        elif abc_segment[0] > 0:
            value, reason = float(np.clip(-abc_segment[1]/abc_segment[0], 0, 1)), 'clipped_closed_form'
        else:
            value, reason = global_alpha, 'flat_objective_global_is_also_optimal'
        segment_alphas.append(value)
        segment_rows.append({'segment': i, 'left': EDGES[i], 'right': EDGES[i+1],
                             'count': int(rows.sum()), 'training_weight_mass': float(weights[rows].sum()),
                             'A': float(abc_segment[0]), 'B': float(abc_segment[1]), 'C': float(abc_segment[2]),
                             'alpha': value, 'solution': reason})
    candidates['C_confidence'] = {'kind': 'piecewise', 'feature_name': 'max_q', 'feature_index': 4,
                                 'bin_edges': EDGES, 'alphas': segment_alphas,
                                 'interval_rule': 'left inclusive, right exclusive; final interval includes 1',
                                 'segments': segment_rows}
    candidates['D_saved_gate'] = {'kind': 'sigmoid', **saved['gates']['joint_gate'],
                                 'slope_l2': .01, 'source': 'original_saved_EXP012_joint_gate'}

    def metrics(theta, lam):
        alpha = gate_alpha(theta, features)
        mse = float(weights @ (coefficients[:, 0]*alpha**2 + 2*coefficients[:, 1]*alpha + coefficients[:, 2]))
        objective, grad = original.decision_objective(theta, features, coefficients, weights, s2, lam)
        penalty = float(.5*lam*np.sum(theta[1:]**2))
        return {'data_mse': mse, 'normalized_data_mse': mse/s2, 'regularization_penalty': penalty,
                'total_objective': objective, 'gradient_inf_norm': float(np.max(np.abs(grad))),
                'intercept': float(theta[0]), 'slope_l2_norm': float(np.linalg.norm(theta[1:])),
                'alpha_min': float(alpha.min()), 'alpha_weighted_mean': float(weights @ alpha),
                'alpha_max': float(alpha.max())}

    gradient_checks = []
    # These are finite-difference checks only; none is an optimizer call.
    for lam in LAMBDAS:
        for initial_alpha in INITIAL_ALPHAS:
            theta = np.r_[np.log(initial_alpha/(1-initial_alpha)), np.zeros(7)]
            value, analytical = original.decision_objective(theta, features, coefficients, weights, s2, lam)
            numeric = np.empty(8)
            step = 1e-5
            for i in range(8):
                perturb = np.zeros(8)
                perturb[i] = step
                f1 = original.decision_objective(theta+perturb, features, coefficients, weights, s2, lam)[0]
                f0 = original.decision_objective(theta-perturb, features, coefficients, weights, s2, lam)[0]
                numeric[i] = (f1-f0)/(2*step)
            discrepancy = np.abs(numeric-analytical)
            gradient_checks.append({'lambda': lam, 'initial_alpha': initial_alpha,
                                    'max_absolute_error': float(discrepancy.max()),
                                    'max_scaled_error': float(np.max(discrepancy/(1+np.abs(analytical)))),
                                    'analytic': analytical.tolist(), 'finite_difference': numeric.tolist()})
    assert max(c['max_scaled_error'] for c in gradient_checks) < 1e-6
    saved_theta = np.r_[saved['gates']['joint_gate']['intercept'], saved['gates']['joint_gate']['slopes']]
    saved_metrics = metrics(saved_theta, .01)
    checks = {'state_count': len(raw), 'source_count': len(np.unique(states['source_row'])),
              'training_weight_sum': float(weights.sum()), 's2': s2,
              'mean_recompute_max_abs': float(np.max(np.abs(mean-recomputed_mean))),
              'scale_recompute_max_abs': float(np.max(np.abs(scale-recomputed_scale))),
              's2_recompute_absolute_error': abs(s2-components['s2']),
              'candidate_masks_all_preserved': True, 'all_training_states_preserved': True,
              'coefficient_original_vs_direct_max_abs': np.max(np.abs(coefficients-direct_coefficients),axis=0).tolist(),
              'gradient_checks': gradient_checks, 'saved_gate_metrics_recomputed': saved_metrics,
              'saved_gate_objective_recompute_error': saved_metrics['total_objective']-saved['optimization']['joint_gate']['final_objective']}
    dump('pre_fit_checks.json', checks)
    config = {'status': 'exploratory development holdout, training-only stage',
              'initial_alphas': INITIAL_ALPHAS, 'lambdas': LAMBDAS, 'initial_slopes': [0.]*7,
              'options': OPTIONS, 'loss': 'original EXP012 candidate MSE / saved s2 + lambda * slope_norm_squared / 2',
              'selection': 'within each lambda, lowest finite successful optimizer total_objective; ties use initial order',
              'feature_mean': mean.tolist(), 'feature_scale': scale.tolist(),
              'feature_names': saved['feature_names'], 's2': s2,
              'protocol_sha256': sha(protocol), 'training_input_manifest': manifest}
    dump('configuration_frozen_before_fit.json', config)
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        np.show_config()
    environment = {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
                   'scipy': scipy.__version__, 'numpy_path': np.__file__, 'scipy_path': scipy.__file__,
                   'numpy_config': buffer.getvalue(), 'original_numpy': '2.3.5',
                   'numpy_version_difference': np.__version__ != '2.3.5',
                   'original_scipy': '1.16.3', 'original_optimizer_source': original.__file__,
                   'thread_environment': {k: os.environ[k] for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']}}
    dump('environment.json', environment)
    dump('optimizer_run_started.json', {'started_utc': started, 'planned_optimizer_calls': 6,
                                      'configuration_sha256': sha(OUT/'configuration_frozen_before_fit.json')})
    fits, alpha_arrays = [], {}
    for lam in LAMBDAS:
        for initial_alpha in INITIAL_ALPHAS:
            name = f'lambda_{lam:g}_init_{initial_alpha:g}'
            theta0 = np.r_[np.log(initial_alpha/(1-initial_alpha)), np.zeros(7)]
            iteration_rows = [{'iteration': 0, **metrics(theta0, lam)}]
            evaluation_rows = []
            fit_started = time.perf_counter()

            def objective(theta):
                value, gradient = original.decision_objective(theta, features, coefficients, weights, s2, lam)
                evaluation_rows.append({'evaluation': len(evaluation_rows)+1, **metrics(theta, lam)})
                return value, gradient

            def callback(theta):
                iteration_rows.append({'iteration': len(iteration_rows), **metrics(theta, lam)})

            result = minimize(objective, theta0, method='L-BFGS-B', jac=True, callback=callback, options=OPTIONS)
            final = metrics(result.x, lam)
            alpha = gate_alpha(result.x, features)
            finite = bool(np.isfinite(result.fun) and np.isfinite(result.x).all() and np.isfinite(alpha).all())
            record = {'fit_id': name, 'lambda': lam, 'initial_alpha': initial_alpha,
                      'initial_slopes': [0.]*7, 'success': bool(result.success), 'finite': finite,
                      'eligible_for_selection': bool(result.success and finite),
                      'message': str(result.message), 'status': int(result.status),
                      'iterations': int(result.nit), 'function_evaluations': int(result.nfev),
                      'gradient_evaluations': int(result.njev), 'options': OPTIONS,
                      'initial_metrics': metrics(theta0, lam), 'final_metrics': final,
                      'parameters': {'intercept': float(result.x[0]), 'slopes': result.x[1:].tolist()},
                      'alpha_distribution': alpha_stats(alpha, weights),
                      'runtime_seconds': time.perf_counter()-fit_started}
            fits.append(record)
            alpha_arrays[name] = alpha
            write_csv(name+'_iterations.csv', iteration_rows)
            write_csv(name+'_evaluations.csv', evaluation_rows)
            dump(name+'.json', record)
            print(json.dumps({'fit': name, 'success': record['success'], 'iterations': record['iterations'],
                              'data_mse': final['data_mse'], 'objective': final['total_objective']}, ensure_ascii=False), flush=True)
        available = [r for r in fits if r['lambda'] == lam and r['eligible_for_selection']]
        selected_name = 'E_original_regularization' if lam == .01 else 'E_zero_regularization'
        if available:
            selected = min(available, key=lambda r: r['final_metrics']['total_objective'])
            candidates[selected_name] = {'kind': 'sigmoid', **selected['parameters'], 'slope_l2': lam,
                                         'selected_fit_id': selected['fit_id'], 'selection_success': True,
                                         'selection_criterion': 'minimum training objective among successful finite fixed initializations'}
        else:
            candidates[selected_name] = {'kind': 'failed', 'slope_l2': lam, 'selection_success': False,
                                         'reason': 'No finite converged solution among the three fixed initializations'}
    candidate_metrics, table_rows = {}, []
    for name, candidate in candidates.items():
        if candidate['kind'] == 'constant':
            alpha = np.full(len(raw), candidate['alpha'])
            penalty, convergence = 0., 'fixed' if name == 'A_ccg' else 'closed_form'
        elif candidate['kind'] == 'piecewise':
            alpha = np.asarray(candidate['alphas'])[segments]
            penalty, convergence = 0., 'closed_form'
        elif candidate['kind'] == 'sigmoid':
            theta = np.r_[candidate['intercept'], candidate['slopes']]
            alpha = gate_alpha(theta, features)
            penalty = float(.5*candidate['slope_l2']*np.sum(theta[1:]**2))
            convergence = 'saved_converged' if name == 'D_saved_gate' else 'converged'
        else:
            continue
        state_mse = (coefficients[:,0]*alpha**2 + 2*coefficients[:,1]*alpha + coefficients[:,2])
        candidate_mse = float(weights @ state_mse)
        direct_mse = float(weights @ (((error+alpha[:,None]*diff)**2).sum(axis=1)/count))
        result = {'data_mse': candidate_mse, 'normalized_data_mse': candidate_mse/s2,
                  'regularization_penalty': penalty, 'total_objective': candidate_mse/s2+penalty,
                  'convergence': convergence, 'alpha_distribution': alpha_stats(alpha, weights),
                  'direct_mse': direct_mse, 'direct_quadratic_absolute_error': abs(candidate_mse-direct_mse)}
        candidate_metrics[name] = result
        table_rows.append({'method': name, 'data_mse': candidate_mse, 'normalized_data_mse': candidate_mse/s2,
                           'regularization_penalty': penalty, 'total_objective': candidate_mse/s2+penalty,
                           'convergence': convergence, 'alpha_min': float(alpha.min()),
                           'alpha_weighted_mean': float(weights@alpha), 'alpha_max': float(alpha.max()),
                           'selected_fit_id': candidate.get('selected_fit_id','')})
        alpha_arrays[name] = alpha
    same_start = [r for r in fits if r['lambda'] == .01 and r['initial_alpha'] == .5][0]
    same_theta = np.r_[same_start['parameters']['intercept'], same_start['parameters']['slopes']]
    checks['original_start_reproduction'] = {
        'fit_id': same_start['fit_id'], 'original_iterations': saved['optimization']['joint_gate']['iterations'],
        'new_iterations': same_start['iterations'], 'parameter_max_abs_difference': float(np.max(np.abs(same_theta-saved_theta))),
        'objective_difference': same_start['final_metrics']['total_objective']-saved_metrics['total_objective'],
        'data_mse_difference': same_start['final_metrics']['data_mse']-saved_metrics['data_mse'],
        'alpha_weighted_mean_difference': same_start['alpha_distribution']['weighted_mean']-float(weights@gate_alpha(saved_theta,features))}
    checks['all_six_fit_records_saved'] = len(fits) == 6
    checks['no_validation_arrays_read'] = True
    checks['candidate_direct_mse_max_absolute_error'] = max(v['direct_quadratic_absolute_error'] for v in candidate_metrics.values())
    dump('fit_checks.json', checks)
    dump('all_six_fits.json', fits)
    write_csv('training_comparison.csv', table_rows)
    write_csv('confidence_segments.csv', segment_rows)
    dump('training_metrics.json', candidate_metrics)
    np.savez_compressed(OUT/'training_alphas.npz', **alpha_arrays)
    model = {'schema': 'exploratory_gate_holdout_candidates_v1', 'status': 'frozen before validation evaluation',
             'training_only': True, 'feature_names': saved['feature_names'], 'feature_mean': mean.tolist(),
             'feature_scale': scale.tolist(), 's2': s2, 'candidates': candidates,
             'source_saved_model': {'path': str(TRAIN/'model.json'), 'sha256': sha(TRAIN/'model.json')},
             'training_metrics': candidate_metrics, 'protocol_sha256': sha(protocol)}
    dump('model_candidates.json', model)
    after = [{'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in input_paths]
    assert after == manifest
    dump('inputs_after.json', after)
    output_manifest = [{'path': str(p), 'sha256': sha(p)} for p in sorted(OUT.iterdir()) if p.is_file()]
    lock = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'started_utc': started,
            'runtime_seconds': time.perf_counter()-start_time, 'fit_count': len(fits),
            'validation_accessed': False, 'input_hashes_unchanged': True,
            'model_candidates_sha256': sha(OUT/'model_candidates.json'),
            'configuration_sha256': sha(OUT/'configuration_frozen_before_fit.json'),
            'protocol_sha256': sha(protocol), 'output_manifest': output_manifest}
    with (OUT/'fit_lock.json').open('x', encoding='utf-8') as f:
        json.dump(lock, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({'finished': True, 'fit_lock': str(OUT/'fit_lock.json'),
                      'runtime_seconds': lock['runtime_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
