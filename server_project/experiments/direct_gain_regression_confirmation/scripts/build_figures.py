#!/usr/bin/env python3
"""Render DGR-003 figures from frozen confirmation results; server only."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BUDGETS = [0, 1, 2, 4, 8, 12]
METHODS = ['direct_gain_regression', 'CCG', 'Global_OOF']
LABELS = {'direct_gain_regression': 'Direct gain regression', 'CCG': 'CCG',
          'Global_OOF': 'Global OOF'}
STYLES = {'direct_gain_regression': ('#0072B2', 'o', '-'),
          'CCG': ('#D55E00', 's', '--'), 'Global_OOF': ('#009E73', '^', '-.')}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                   allow_nan=False) + '\n', encoding='utf-8')


def load_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def one(rows, **match):
    selected = [row for row in rows if all(row.get(k) == v for k, v in match.items())]
    if len(selected) != 1:
        raise ValueError(f'Expected one row for {match}, found {len(selected)}')
    return selected[0]


def scalar(row, key):
    value = float(row[key])
    if not np.isfinite(value):
        raise ValueError(f'Nonfinite figure value: {key}')
    return value


def style_axes(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#555555')
    ax.tick_params(direction='out', length=3, width=.65, colors='#333333')
    ax.grid(axis='y', color='#E5E5E5', linewidth=.55, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xticks(BUDGETS)
    ax.set_xlim(-.35, 12.35)
    ax.set_xlabel('Observed channels, $t$')


def export(fig, folder, stem):
    paths = []
    for extension in ('pdf', 'svg', 'png'):
        path = folder / (stem + '.' + extension)
        fig.savefig(path, dpi=300, facecolor='white')
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if platform.system() != 'Linux' or not root.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise RuntimeError('Figure preparation must run on the authorized server')
    folder = root / 'figures'
    if folder.exists():
        raise FileExistsError('Figure products already exist; preserve the original output')
    inputs = {'metrics': root / 'evaluation/metrics.csv',
              'comparisons': root / 'evaluation/paired_comparisons.csv',
              'evaluation_summary': root / 'evaluation/summary.json',
              'evaluation_completion': root / 'evaluation/completion.json',
              'plot_script': Path(__file__).resolve()}
    before = {key: {'path': str(path), 'sha256': sha(path)} for key, path in inputs.items()}
    assert load_json(inputs['evaluation_completion'])['status'] == 'PASS'
    evaluation = load_json(inputs['evaluation_summary'])
    assert evaluation['status'] == 'PASS' and evaluation['experiment'] == 'DGR-003'
    assert evaluation['n_sources'] == 560
    metrics = load_csv(inputs['metrics'])
    comparisons = load_csv(inputs['comparisons'])
    folder.mkdir()
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'mathtext.fontset': 'dejavuserif', 'font.size': 9., 'axes.labelsize': 9.,
        'axes.titlesize': 9.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'legend.fontsize': 9., 'axes.linewidth': .7, 'lines.linewidth': 1.35,
        'lines.markersize': 4.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.transparent': False})
    artifacts, export_values = [], []
    panels = [('candidate_mse', '(a) Candidate estimation', 'Candidate MSE (nats$^2$)'),
              ('selected_realized_gain', '(b) Candidate selection', 'Selected realized gain (nats)')]
    fig, axes = plt.subplots(1, 2, figsize=(7., 2.9))
    fig.subplots_adjust(left=.10, right=.98, bottom=.21, top=.76, wspace=.36)
    handles = []
    for ax, (metric, title, ylabel) in zip(axes, panels):
        for method in METHODS:
            rows = [one(metrics, scope=f'budget_{b}', metric=metric, method=method) for b in BUDGETS]
            value = np.array([scalar(row, 'value') for row in rows])
            low = np.array([scalar(row, 'ci95_low') for row in rows])
            high = np.array([scalar(row, 'ci95_high') for row in rows])
            assert np.all(low <= high)
            color, marker, line = STYLES[method]
            ax.fill_between(BUDGETS, low, high, color=color, alpha=.10, linewidth=0, zorder=1)
            handle, = ax.plot(BUDGETS, value, color=color, marker=marker, linestyle=line,
                              label=LABELS[method], zorder=3)
            if ax is axes[0]:
                handles.append(handle)
            export_values.extend({'figure': 'confirmation_budget_curves', 'metric': metric,
                'method': method, 'budget': b, 'value': float(v), 'ci95_low': float(lo),
                'ci95_high': float(hi)} for b, v, lo, hi in zip(BUDGETS, value, low, high))
        style_axes(ax)
        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        if metric == 'candidate_mse':
            ax.set_ylim(bottom=0.)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .99),
               ncol=3, frameon=False, columnspacing=1.4, handlelength=2.3)
    artifacts += export(fig, folder, 'confirmation_budget_curves')

    fig, axes = plt.subplots(1, 2, figsize=(7., 2.9))
    fig.subplots_adjust(left=.10, right=.98, bottom=.21, top=.76, wspace=.36)
    handles = []
    for ax, (metric, title, ylabel) in zip(axes, panels):
        ax.axhline(0., color='#555555', linewidth=.8, linestyle=':', zorder=2)
        for j, baseline in enumerate(('CCG', 'Global_OOF')):
            rows = [one(comparisons, scope=f'budget_{b}', metric=metric,
                        method='direct_gain_regression', reference=baseline) for b in BUDGETS]
            value = np.array([scalar(row, 'difference') for row in rows])
            low = np.array([scalar(row, 'ci95_low') for row in rows])
            high = np.array([scalar(row, 'ci95_high') for row in rows])
            assert np.all(low <= high)
            color, marker, _ = STYLES[baseline]
            x = np.asarray(BUDGETS, float) + (-.08 if j == 0 else .08)
            ax.vlines(x, low, high, colors=color, linewidth=1., zorder=2)
            ax.hlines(low, x - .055, x + .055, colors=color, linewidth=1., zorder=2)
            ax.hlines(high, x - .055, x + .055, colors=color, linewidth=1., zorder=2)
            handle, = ax.plot(x, value, color=color, marker=marker, linestyle='none',
                              label='Regression − ' + LABELS[baseline], zorder=3)
            if ax is axes[0]:
                handles.append(handle)
            export_values.extend({'figure': 'paired_budget_differences', 'metric': metric,
                'reference': baseline, 'budget': b, 'difference': float(v), 'ci95_low': float(lo),
                'ci95_high': float(hi)} for b, v, lo, hi in zip(BUDGETS, value, low, high))
        style_axes(ax)
        ax.set_ylabel('Δ MSE (nats$^2$)' if metric == 'candidate_mse' else 'Δ selected gain (nats)')
        direction = 'Negative favors regression' if metric == 'candidate_mse' else 'Positive favors regression'
        ax.set_title(title + '\n' + direction, pad=8)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .99),
               ncol=2, frameon=False, columnspacing=2., handlelength=1.4)
    artifacts += export(fig, folder, 'paired_budget_differences')

    primary = {}
    for metric in ('candidate_mse', 'selected_realized_gain'):
        for baseline in ('CCG', 'Global_OOF'):
            row = one(comparisons, scope='decision_budget_lt16', metric=metric,
                      method='direct_gain_regression', reference=baseline)
            primary[metric + '__' + baseline] = {key: scalar(row, key) for key in
                ('difference', 'ci95_low', 'ci95_high')}

    def interval(metric, baseline):
        r = primary[metric + '__' + baseline]
        return f"{r['difference']:+.5g} (95% CI [{r['ci95_low']:+.5g}, {r['ci95_high']:+.5g}])"

    summary_sentence = ('Across t < 16, direct gain regression minus CCG is '
        + interval('candidate_mse', 'CCG') + ' nats squared in candidate mean squared error (MSE) and '
        + interval('selected_realized_gain', 'CCG') + ' nats in selected realized gain. ')
    captions = {
        'confirmation_budget_curves': summary_sentence
            + 'Three frozen methods share label-independent observation masks on 560 TEP EXP-013 '
            'confirmation runs (Run101–120; 28 fault classes); CCG denotes cross-fitted contextual gain, '
            'and Global OOF denotes global out-of-fold gain. '
            'Points use equal class and within-class run weights, with legal candidates averaged within each '
            'state; shading gives pointwise 95% percentile intervals from 2000 class-stratified source-run '
            'bootstrap samples. This adds a frozen baseline to a previously evaluated confirmation cohort, '
            'using shared states rather than acquisition trajectories; t = 16 is tabulated separately as '
            'an estimator diagnostic and is not plotted as an admissible next-reading state.',
        'paired_budget_differences': summary_sentence
            + 'Each plotted point is regression minus the named baseline on the same confirmation states; '
            'vertical bars show paired, class-stratified source-run bootstrap 95% intervals. '
            'Negative MSE differences and positive realized-gain differences favor regression, while small '
            'horizontal offsets distinguish contrasts at the same labeled integer budgets. '
            'Intervals are pointwise and conditional on the frozen models and masks; budget-wise comparisons '
            'are auxiliary analyses, without multiplicity adjustment.'}
    dump(folder / 'figure_values.json', {'experiment': 'DGR-003', 'n_sources': 560,
         'budget_points': export_values, 'primary_contrasts': primary})
    dump(folder / 'captions.json', captions)
    audit_path = root / 'docs/figure_design_audit.md'
    if not audit_path.exists():
        raise FileNotFoundError('The independent figure design audit must accompany the plot script')
    after = {key: {'path': str(path), 'sha256': sha(path)} for key, path in inputs.items()}
    assert before == after
    manifest = {'status': 'PASS', 'experiment': 'DGR-003', 'n_sources': 560,
        'source_hashes_before': before, 'source_hashes_after': after,
        'all_sources_unchanged': True, 'budgets_plotted': BUDGETS,
        'artifact_sha256': {str(p.relative_to(root)): sha(p) for p in
                            artifacts + [folder / 'figure_values.json', folder / 'captions.json']},
        'design_audit_sha256': sha(audit_path), 'canvas_inches': [7., 2.9],
        'png_dpi': 300, 'minimum_text_points': 8.5,
        'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'argv': sys.argv,
        'utc': datetime.now(timezone.utc).isoformat(),
        'visual_qa': 'PNG previews generated; root agent must inspect them before delivery.'}
    dump(folder / 'render_manifest.json', manifest)
    print(json.dumps({'status': 'PASS', 'figures': [str(p) for p in artifacts],
                      'captions': str(folder / 'captions.json'), 'sources_unchanged': True}), flush=True)


if __name__ == '__main__':
    main()
