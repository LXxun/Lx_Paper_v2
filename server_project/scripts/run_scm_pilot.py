"""Frozen exploratory acquisition comparison. Never fits or tunes on test data."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from acquisition_core import GaussianCommittee


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def balanced_mean(y, values):
    return float(np.mean([np.mean(values[y == c]) for c in np.unique(y)]))


def metrics(y, probabilities):
    pred = probabilities.argmax(1)
    f1 = []
    for c in range(probabilities.shape[1]):
        tp = np.sum((y == c) & (pred == c))
        fp = np.sum((y != c) & (pred == c))
        fn = np.sum((y == c) & (pred != c))
        f1.append(float(2 * tp / max(2 * tp + fp + fn, 1)))
    return {'balanced_accuracy': balanced_mean(y, pred == y),
            'macro_f1': float(np.mean(f1)),
            'nll': float(-np.log(np.maximum(probabilities[np.arange(len(y)), y], 1e-300)).mean())}


class Selector:
    """Only receives model posterior and observed mask; no sample table or labels."""
    def __init__(self, committee, policy, lam, nodes, n, seed):
        self.model = committee
        self.policy = policy
        self.lam = lam
        self.nodes = nodes
        self.single = GaussianCommittee(committee.mu[:1], committee.var[:1])
        rng = np.random.default_rng(seed)
        self.random_priority = rng.random((n, committee.D))
        self.fixed = None
        self.min_d = float('inf')
        self.min_u = float('inf')

    def choose(self, state, observed):
        if self.policy == 'random':
            score = self.random_priority.copy()
        elif self.policy == 'fixed':
            if self.fixed is None:
                self.fixed = self.model.utilities(self.model.initial(1), self.nodes)[0][0]
            score = np.broadcast_to(self.fixed, observed.shape).copy()
        elif self.policy == 'single_cmi':
            score = self.single.utilities(state[:, :1, :], self.nodes)[0]
        elif self.policy == 'mean_separation':
            # Cheap class-mean separation / component noise; not model disagreement.
            p = np.exp(state)
            py = p.sum(1)
            conditional = p / np.maximum(py[:, None, :], 1e-300)
            means_y = np.einsum('nmc,mcd->ncd', conditional, self.model.mu)
            mean_all = np.einsum('nc,ncd->nd', py, means_y)
            between = np.einsum('nc,ncd->nd', py, (means_y - mean_all[:, None, :]) ** 2)
            noise = np.einsum('nmc,mcd->nd', p, self.model.var)
            score = between / noise
        elif self.policy in {'ensemble_cmi', 'penalized_cmi'}:
            d, u, _ = self.model.utilities(state, self.nodes)
            self.min_d = min(self.min_d, float(d.min()))
            self.min_u = min(self.min_u, float(u.min()))
            score = d if self.policy == 'ensemble_cmi' else d - self.lam * u
        else:
            raise ValueError(f'Unknown acquisition policy: {self.policy}')
        score[observed] = -np.inf
        chosen = score.argmax(1)
        assert not observed[np.arange(len(observed)), chosen].any()
        return chosen


def canonical_full(model, x):
    state = model.initial(len(x))
    for j in range(model.D):
        state = model.observe(state, np.full(len(x), j, dtype=int), x[:, j])
    return model.predict(state)


def acquire(model, x, policy, lam, config, random_seed, full_reference):
    n = len(x)
    state = model.initial(n)
    observed = np.zeros((n, model.D), dtype=bool)
    budgets = config['budgets']
    probabilities = {0: model.predict(state)}
    selector = Selector(model, policy, lam, config['quadrature_nodes'], n, random_seed)
    choices = []
    select_seconds = 0.0
    started = time.perf_counter()
    for k in range(1, config['primary_auc_max_budget'] + 1):
        tick = time.perf_counter()
        chosen = selector.choose(state, observed)
        select_seconds += time.perf_counter() - tick
        values = x[np.arange(n), chosen]  # The only reveal of an unobserved value.
        state = model.observe(state, chosen, values)
        observed[np.arange(n), chosen] = True
        choices.append(chosen.copy())
        if k in budgets:
            probabilities[k] = model.predict(state)
    # Finish each policy in its own order, check full-evidence order invariance.
    for k in range(config['primary_auc_max_budget'], model.D):
        chosen = (~observed).argmax(1)
        state = model.observe(state, chosen, x[np.arange(n), chosen])
        observed[np.arange(n), chosen] = True
    full = model.predict(state)
    error = float(np.max(np.abs(full - full_reference)))
    assert error < 1e-10, error
    probabilities[model.D] = full
    assert observed.all()
    return {'probabilities': np.stack([probabilities[b] for b in budgets]),
            'choices': np.stack(choices, axis=1),
            'selection_seconds': select_seconds,
            'total_seconds': time.perf_counter() - started,
            'full_evidence_max_error': error,
            'minimum_numeric_D': None if not np.isfinite(selector.min_d) else selector.min_d,
            'minimum_numeric_U': None if not np.isfinite(selector.min_u) else selector.min_u}


def per_run_auc(y, probabilities, budgets, maximum):
    take = [i for i, b in enumerate(budgets) if b <= maximum]
    correct = (probabilities[take].argmax(2) == y[None, :]).astype(float)
    b = np.array(budgets)[take]
    return np.sum((correct[1:] + correct[:-1]) * np.diff(b)[:, None] / 2, axis=0) / maximum


def result_rows(seed, scenario, policy, lam, y, result, config):
    rows = []
    for i, b in enumerate(config['budgets']):
        row = {'seed': seed, 'scenario': scenario, 'policy': policy, 'lambda': lam,
               'budget': b, 'n': len(y), 'mean_queries': b,
               **metrics(y, result['probabilities'][i])}
        rows.append(row)
    return rows


def write_csv(path, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(records, config):
    rng = np.random.default_rng(config['bootstrap_seed'])
    report = {}
    for scenario in config['scenarios']:
        values = [r for r in records if r['scenario'] == scenario]
        seed_means = [balanced_mean(r['y'], r['delta']) for r in values]
        samples = np.empty(config['bootstrap_repetitions'])
        for rep in range(len(samples)):
            replicate_seeds = []
            for r in values:
                by_class = []
                for c in np.unique(r['y']):
                    ids = np.flatnonzero(r['y'] == c)
                    chosen = rng.choice(ids, len(ids), replace=True)
                    by_class.append(float(r['delta'][chosen].mean()))
                replicate_seeds.append(np.mean(by_class))
            samples[rep] = np.mean(replicate_seeds)
        report[scenario] = {
            'comparison': 'penalized_cmi minus ensemble_cmi',
            'metric': 'balanced_accuracy_auc_0_6',
            'seed_differences': dict(zip([str(r['seed']) for r in values], seed_means)),
            'mean_difference': float(np.mean(seed_means)),
            'paired_run_bootstrap_95_percentile_ci': np.quantile(samples, [0.025, 0.975]).tolist(),
            'conditional_on_fixed_trained_models': True,
            'repetitions': config['bootstrap_repetitions']}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'frozen_run_manifest.json').exists():
        raise RuntimeError('Use a new empty output directory; do not overwrite a frozen experiment')
    frozen = {'started_utc': stamp(), 'config': config, 'config_sha256': sha(args.config),
              'python': platform.python_version(), 'numpy': np.__version__,
              'platform': platform.platform(), 'device': 'CPU',
              'scripts_sha256': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
              'data_sha256': {str(s): sha(args.data_dir / f'seed_{s}.npz') for s in config['seeds']}}
    dump(out / 'frozen_run_manifest.json', frozen)
    all_rows, summaries, validation_rows, comparisons = [], [], [], []
    checks = {'split_isolation': True, 'full_evidence_invariance': True,
              'selector_has_no_hidden_table_or_labels': True, 'lambda_zero_equivalence': [],
              'timing_scope': 'actual selection time for first six queries; warm shared cache; not cold-start speed benchmark',
              'quadrature_audit': []}
    started = time.perf_counter()
    for seed in config['seeds']:
        with np.load(args.data_dir / f'seed_{seed}.npz', allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        a, b, c = [set(data[f'{s}_run_ids'].tolist()) for s in ['train', 'val', 'test']]
        assert not (a & b or a & c or b & c)
        yval, ytest = data['val_y'].astype(int), data['test_y'].astype(int)
        for scenario in config['scenarios']:
            model = GaussianCommittee(data[f'mu_{scenario}'], data[f'var_{scenario}'])
            # Numerical audit uses a prespecified 2 TRAIN runs/class, never test.
            audit_ids = np.concatenate([np.flatnonzero(data['train_y'] == c)[:2]
                                        for c in range(model.C)])
            audit_state = model.initial(8)
            audit_state = model.observe(audit_state, np.zeros(8, dtype=int), data['train_x'][audit_ids, 0])
            d11, u11, _ = model.utilities(audit_state, config['quadrature_nodes'])
            higher_nodes = config['quadrature_nodes'] * 2 - 1
            d21, u21, _ = model.utilities(audit_state, higher_nodes)
            low_scores, high_scores = d11.copy(), d21.copy()
            low_scores[:, 0] = high_scores[:, 0] = -np.inf
            audit = {'seed': seed, 'scenario': scenario,
                     'nodes': config['quadrature_nodes'], 'higher_nodes': higher_nodes,
                     'max_abs_D_difference': float(np.abs(d11-d21).max()),
                     'max_abs_U_difference': float(np.abs(u11-u21).max()),
                     'argmax_D_agreement': float(np.mean(low_scores.argmax(1) == high_scores.argmax(1))),
                     'min_D': float(d11.min()), 'min_U': float(u11.min())}
            checks['quadrature_audit'].append(audit)
            dump(out / 'checks_in_progress.json', checks)
            if max(audit['max_abs_D_difference'], audit['max_abs_U_difference']) > 0.005:
                raise RuntimeError('Numerical audit >0.005 nats; stop before this scenario validation/test')
            val_full = canonical_full(model, data['val_x'])
            candidates = []
            for lam in config['lambda_grid']:
                res = acquire(model, data['val_x'], 'penalized_cmi', lam, config, seed * 100 + 17, val_full)
                auc = balanced_mean(yval, per_run_auc(yval, res['probabilities'], config['budgets'], 6))
                candidates.append((lam, auc))
                validation_rows.append({'seed': seed, 'scenario': scenario, 'lambda': lam,
                                        'balanced_accuracy_auc_0_6': auc,
                                        'selection_seconds': res['selection_seconds']})
                print(json.dumps({'phase':'validation','seed':seed,'scenario':scenario,'lambda':lam,'auc':auc}), flush=True)
            # Rounded tie handling only protects floating-point equality.
            selected = max(candidates, key=lambda p: (round(p[1], 12), -p[0]))[0]
            dump(out / f'selected_seed_{seed}_{scenario}.json',
                 {'selected_before_test_utc': stamp(), 'lambda': selected, 'validation_grid': candidates})
            test_full = canonical_full(model, data['test_x'])
            results = {}
            ensemble_outputs = None
            for policy in config['policies']:
                lam = selected if policy == 'penalized_cmi' else 0.0
                res = acquire(model, data['test_x'], policy, lam, config, seed * 100 + 29, test_full)
                auc_per_run = per_run_auc(ytest, res['probabilities'], config['budgets'], 6)
                results[policy] = auc_per_run
                if policy == 'ensemble_cmi':
                    ensemble_outputs = (res['choices'].copy(), res['probabilities'].copy())
                if policy == 'penalized_cmi' and selected == 0:
                    assert ensemble_outputs is not None
                    equivalent = (np.array_equal(res['choices'], ensemble_outputs[0])
                                  and np.allclose(res['probabilities'], ensemble_outputs[1], atol=1e-13, rtol=0))
                    assert equivalent
                    checks['lambda_zero_equivalence'].append({'seed':seed,'scenario':scenario,'passed':equivalent})
                np.savez_compressed(out / f'pred_seed_{seed}_{scenario}_{policy}.npz',
                                    run_ids=data['test_run_ids'], y=ytest,
                                    budgets=np.array(config['budgets']), probabilities=res['probabilities'],
                                    selected_channels=res['choices'], per_run_auc=auc_per_run)
                all_rows.extend(result_rows(seed, scenario, policy, lam, ytest, res, config))
                summary = {'seed':seed, 'scenario':scenario, 'policy':policy, 'lambda':lam,
                           'balanced_accuracy_auc_0_6':balanced_mean(ytest, auc_per_run),
                           **{k:v for k,v in res.items() if k not in ['probabilities','choices']}}
                summaries.append(summary)
                print(json.dumps({'phase':'test',**summary}), flush=True)
                write_csv(out / 'test_metrics.csv', all_rows)
                write_csv(out / 'test_summary.csv', summaries)
                write_csv(out / 'validation_metrics.csv', validation_rows)
            comparisons.append({'seed': seed, 'scenario': scenario, 'y': ytest,
                                'delta': results['penalized_cmi'] - results['ensemble_cmi']})
    report = bootstrap(comparisons, config)
    dump(out / 'primary_comparison.json', report)
    dump(out / 'checks.json', checks)
    dump(out / 'completion.json', {'completed_utc': stamp(), 'elapsed_seconds': time.perf_counter()-started,
                                  'complete': True, 'test_runs_total': sum(len(r['y']) for r in comparisons)//2,
                                  'scenario_evaluations': len(comparisons), 'result_rows': len(all_rows)})
    print(json.dumps({'phase': 'complete', 'primary': report}), flush=True)


if __name__ == '__main__':
    main()
