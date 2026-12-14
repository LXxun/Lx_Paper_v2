#!/usr/bin/env python3
"""Render DGR-002 scientific figures from frozen result files, on server only."""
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
from matplotlib.lines import Line2D

BUDGETS = [0, 1, 2, 4, 8, 12]
METHODS = ['direct_gain_regression', 'CCG', 'Global_OOF']
LABELS = {'direct_gain_regression': 'Direct gain regression', 'CCG': 'CCG',
          'Global_OOF': 'Global OOF'}
# Okabe-Ito: distinguish methods in grayscale through markers and line styles.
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


def style_axes(ax, *, budget=False):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#555555')
    ax.tick_params(direction='out', length=3, width=.65, colors='#333333')
    ax.grid(axis='y', color='#E5E5E5', linewidth=.55, zorder=0)
    ax.set_axisbelow(True)
    if budget:
        ax.set_xticks(BUDGETS)
        ax.set_xlim(-.35, 12.35)
        ax.set_xlabel('Observed channels, $t$')


def export(fig, folder, stem):
    paths = []
    for extension in ('pdf', 'svg', 'png'):
        path = folder / (stem + '.' + extension)
        # A fixed 7-inch canvas retains the declared final font sizes.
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
        raise RuntimeError('Numerical figure preparation must run on the authorized server')
    folder = root / 'figures_v2'
    if folder.exists():
        raise FileExistsError('Figure products already exist; preserve the original output')
    inputs = {'metrics': root / 'evaluation/metrics.csv',
              'comparisons': root / 'evaluation/paired_comparisons.csv',
              'evaluation_summary': root / 'evaluation/summary.json',
              'evaluation_completion': root / 'evaluation/completion.json',
              'training_curve': root / 'training/training_curve.json',
              'training_summary': root / 'training/summary.json',
              'plot_script': Path(__file__).resolve()}
    before = {key: {'path': str(path), 'sha256': sha(path)} for key, path in inputs.items()}
    assert load_json(inputs['evaluation_completion'])['status'] == 'PASS'
    evaluation = load_json(inputs['evaluation_summary'])
    assert evaluation['status'] == 'PASS' and evaluation['n_sources'] == 278
    metrics = load_csv(inputs['metrics'])
    comparisons = load_csv(inputs['comparisons'])
    history = load_json(inputs['training_curve'])
    training = load_json(inputs['training_summary'])
    assert training['status'] == 'PASS'
    folder.mkdir()
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'mathtext.fontset': 'dejavuserif', 'font.size': 9., 'axes.labelsize': 9.,
        'axes.titlesize': 9.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'legend.fontsize': 9., 'axes.linewidth': .7, 'lines.linewidth': 1.35,
        'lines.markersize': 4.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.transparent': False})
    artifacts = []
    export_values = []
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
            export_values.extend({'figure': 'development_budget_curves', 'metric': metric,
                'method': method, 'budget': b, 'value': float(v), 'ci95_low': float(lo),
                'ci95_high': float(hi)} for b, v, lo, hi in zip(BUDGETS, value, low, high))
        style_axes(ax, budget=True)
        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        if metric == 'candidate_mse':
            ax.set_ylim(bottom=0.)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .99),
               ncol=3, frameon=False, columnspacing=1.4, handlelength=2.3)
    artifacts += export(fig, folder, 'development_budget_curves')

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
        style_axes(ax, budget=True)
        ax.set_title(title, pad=8)
        ax.set_ylabel('Δ MSE (nats$^2$)' if metric == 'candidate_mse' else 'Δ selected gain (nats)')
        direction = 'Negative favors regression' if metric == 'candidate_mse' else 'Positive favors regression'
        ax.set_title(title + '\n' + direction, pad=8)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .99),
               ncol=2, frameon=False, columnspacing=2., handlelength=1.4)
    artifacts += export(fig, folder, 'paired_budget_differences')

    epochs = np.array([int(row['epoch']) for row in history])
    losses = np.array([float(row['weighted_mse_nats2']) for row in history])
    assert np.isfinite(losses).all() and len(epochs) == training['epochs_completed'] + 1
    best_epoch = int(training['best_epoch'])
    best_position = int(np.flatnonzero(epochs == best_epoch)[0])
    np.testing.assert_allclose(losses[best_position], training['best_weighted_mse_nats2'], rtol=1e-12)
    assert best_position == int(np.argmin(losses))
    fig, ax = plt.subplots(figsize=(7., 2.85))
    fig.subplots_adjust(left=.11, right=.98, bottom=.20, top=.79)
    ax.plot(epochs, losses, color=STYLES['direct_gain_regression'][0], label='Dropout-off training MSE')
    ax.plot([best_epoch], [losses[best_position]], marker='o', linestyle='none', markersize=5.5,
            color='#D55E00', label=f'Best checkpoint: epoch {best_epoch}')
    ax.axvline(best_epoch, color='#D55E00', linestyle=':', linewidth=.8, alpha=.8)
    style_axes(ax)
    ax.set_xlabel('Training epoch')
    ax.set_ylabel('Weighted training MSE (nats$^2$)')
    ax.set_ylim(bottom=0.)
    ax.set_xlim(0., max(epochs.max(), 1))
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.54, .99),
               ncol=2, frameon=False, columnspacing=2., handlelength=2.4)
    artifacts += export(fig, folder, 'training_objective')

    primary = {}
    for metric in ('candidate_mse', 'selected_realized_gain'):
        for baseline in ('CCG', 'Global_OOF'):
            row = one(comparisons, scope='decision_budget_lt16', metric=metric,
                      method='direct_gain_regression', reference=baseline)
            primary[metric + '__' + baseline] = {key: scalar(row, key) for key in
                ('difference', 'ci95_low', 'ci95_high')}
    def sentence(metric, baseline):
        r = primary[metric + '__' + baseline]
        return f"{r['difference']:+.5g} (95% CI [{r['ci95_low']:+.5g}, {r['ci95_high']:+.5g}])"
    captions = {
        'development_budget_curves':
            'For t < 16, the class-balanced difference between direct gain regression and CCG is '
            + sentence('candidate_mse', 'CCG') + ' nats squared in candidate MSE and '
            + sentence('selected_realized_gain', 'CCG') + ' nats in selected realized gain. '
            'Panels compare three methods on shared, label-independent observation masks from the original '
            '278 TEP development runs. Points use equal class weights and mean legal-candidate error within each '
            'state. Shading gives pointwise 95% percentile intervals from 2000 class-stratified source-run '
            'bootstrap samples. These are fixed shared-state comparisons, not acquisition trajectories; '
            'the development cohort has previously informed hyperparameter choices. The t = 16 estimator '
            'diagnostic remains separately tabulated and is not plotted as an admissible next-reading state.',
        'paired_budget_differences':
            'Paired differences localize changes in estimation and candidate selection by observation budget. '
            'Each point is direct gain regression minus the named baseline on identical development states; '
            'vertical bars show paired 95% source-run-cluster bootstrap intervals stratified by fault class. '
            'Negative MSE differences and positive realized-gain differences favor regression. Small horizontal '
            'offsets separate the two contrasts; all represent the labeled integer budgets. Intervals are '
            'pointwise, with no adjustment for the exploratory budget-wise comparisons.',
        'training_objective':
            f'The training-only selection rule chose epoch {best_epoch} from {training["epochs_completed"]} '
            f'completed epochs, with weighted training MSE {losses[best_position]:.6g} nats squared. '
            'The curve evaluates the full original 8099-state training set with dropout disabled, using '
            'the original state weights and legal-candidate means; optimization used dropout 0.3. '
            'The checkpoint is the minimum observed full training objective. Development data did not '
            'participate in training or checkpoint selection.'}
    dump(folder / 'figure_values.json', {'budget_points': export_values, 'primary_contrasts': primary})
    dump(folder / 'captions.json', captions)
    audit_text = '''# DGR-002 figure design audit

Type: experimental-results figures. Reproducible Matplotlib plots use saved, frozen results.

## Design

- The shared-state budget comparison uses two panels: candidate MSE and selected realized gain.
- A separate paired-difference figure exposes the paired uncertainty rather than comparing overlapping marginal intervals.
- The training curve marks the checkpoint chosen solely by the training objective.
- The decision plots include t = 0, 1, 2, 4, 8, 12; t = 16 remains a separate estimator diagnostic in result tables.
- Every legend is above the panels. No legend is placed below the horizontal axis.
- Canvas width is 7 inches; minimum text size is 8 pt at that size. Serif text, Okabe-Ito colors, and distinct markers/styles support print and color-vision accessibility.
- Method line widths, marker sizes and interval opacity are identical. There are no three-dimensional effects, pictograms or decorative backgrounds.
- PDF and SVG are vector outputs; PNG is a 300-dpi inspection preview. Values and captions are also saved independently.

## Integrity and interpretation

- Candidate MSE is lower-is-better; realized selected gain is higher-is-better. Paired differences are regression minus the named reference.
- Raw units are retained. MSE and training-loss plots include zero; signed-difference plots show an explicit zero reference. Confidence intervals are not truncated.
- Numerical captions are generated from actual saved contrasts. Exploratory development status, fixed shared states and pointwise intervals are explicit.
- Source hashes are checked before and after plotting; no model, prediction or result file is modified.
- Human visual inspection of exported PNGs is required to confirm no clipping or overlap; this script cannot certify appearance from source alone.

## Captions

'''
    for name, caption in captions.items():
        audit_text += f'### {name}\n\n{caption}\n\n'
    docs = root / 'docs'
    docs.mkdir(exist_ok=True)
    audit_path = docs / 'figure_design_audit_v2.md'
    if audit_path.exists():
        raise FileExistsError('Figure design audit already exists; preserve original')
    audit_path.write_text(audit_text, encoding='utf-8')
    after = {key: {'path': str(path), 'sha256': sha(path)} for key, path in inputs.items()}
    assert before == after
    manifest = {'status': 'PASS', 'source_hashes_before': before, 'source_hashes_after': after,
        'all_sources_unchanged': True, 'artifact_sha256': {str(p.relative_to(root)): sha(p) for p in artifacts},
        'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'argv': sys.argv,
        'utc': datetime.now(timezone.utc).isoformat(),
        'visual_qa': 'PNG previews generated; root agent must inspect them before delivery.'}
    dump(folder / 'render_manifest.json', manifest)
    print(json.dumps({'status': 'PASS', 'figures': [str(p) for p in artifacts],
                      'captions': str(folder / 'captions.json'), 'sources_unchanged': True}), flush=True)


if __name__ == '__main__':
    main()
