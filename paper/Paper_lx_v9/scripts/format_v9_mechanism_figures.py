#!/usr/bin/env python3
"""Paper-size layout of two mechanism figures; frozen values only, no experiment.

Reproduce: python scripts/format_v9_mechanism_figures.py (from Paper_lx_v9).
The original research script and imported PDFs are preserved in source_figures.
No fitting, scoring, resampling, inference, or confidence-interval computation.
"""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'figure_data/new_experiments/mech001'
FIGURES = ROOT / 'figures'
ARCHIVE = ROOT / 'source_figures/mechanism_original_imports'
PREVIEW = ROOT / '.build/preview'
META = DATA / 'paper_figure_formatting'
TASKS = ['cooler', 'valve', 'pump', 'accumulator']
TASK_LABELS = {'cooler': 'Cooler', 'valve': 'Valve', 'pump': 'Pump',
               'accumulator': 'Accumulator', 'macro4': 'Four-task mean'}
PANELS = [(f'hydraulic_{t}_test', TASK_LABELS[t], 'low_budget_t_lt_4') for t in TASKS]
PANELS += [('tep_fresh', 'TEP: Run141–160', 'decision_t_lt_16')]
CONTROLS = [('ccg_deploy', 'ccg'), ('ccg_outer_r', 'ccg'),
            ('ccg_deploy_outer_r', 'ccg_deploy')]
STEMS = ['fig_hydraulic_budget_gap_attribution', 'fig_controlled_selection_changes']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def get(rows, **match):
    found = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in match.items())]
    if len(found) != 1:
        raise ValueError(f'Expected one frozen row for {match}; got {len(found)}')
    return found[0]

def val(row, key):
    x = float(row[key])
    if not np.isfinite(x):
        raise ValueError(f'Nonfinite frozen value {key}')
    return x

def plot_interval(ax, x, row, marker_size=4.2):
    point, lo, hi = [val(row, k) for k in ('difference', 'ci_low', 'ci_high')]
    if lo > hi:
        raise ValueError('Reversed interval')
    color = '#0072B2'
    ax.plot([x, x], [lo, hi], color=color, lw=1.05, zorder=3)
    for endpoint in [lo, hi]:
        ax.plot([x-.035, x+.035], [endpoint, endpoint], color=color, lw=1.05)
    ax.plot(x, point, 'o', color=color, markersize=marker_size, zorder=4)

def finish(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E8E8E8', linewidth=.6, zorder=0)
    ax.tick_params(direction='out', width=.65)
    ax.set_axisbelow(True)

def export(fig, stem):
    # Fixed physical canvas; do not bbox-tight rescale text on inclusion.
    fig.savefig(FIGURES / f'{stem}.pdf')
    fig.savefig(FIGURES / f'{stem}.svg')
    fig.savefig(PREVIEW / f'{stem}_paper.png', dpi=180)
    plt.close(fig)

def verify_original_limits(archived_script, contributions, trajectory, pairs, bounds):
    """Replay only original plot artists, then compare limits; no statistical work."""
    spec = importlib.util.spec_from_file_location('original_mechanism_plot', archived_script)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    checks = []
    # Preserve the old two-panel canvas and its artist order for this audit.
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.6), sharey=True)
    for pi, (cohort, ax) in enumerate(zip(['development', 'test'], axes)):
        for ti, task in enumerate(TASKS + ['macro4']):
            if ti % 2 == 0:
                ax.axhspan(2*ti-.48, 2*ti+1.48)
            for mi, method in enumerate(['plugin_eig', 'knn_empirical_gain']):
                y = 2*ti + mi
                positive = negative = 0.
                for b in range(1, 5):
                    row = original.get(contributions, cohort=cohort, task=task, method=method, diagnostic_budget=b)
                    v = original.val(row, 'AUC_contribution_pp')
                    ax.barh(y, v, left=positive if v >= 0 else negative, height=.64)
                    if v >= 0:
                        positive += v
                    else:
                        negative += v
                row = original.get(trajectory, cohort=cohort, task=task, method=method)
                point, lo, hi = [original.val(row, k) for k in ['difference_vs_ccg_pp', 'ci_low', 'ci_high']]
                ax.plot([lo, hi], [y, y])
                ax.plot([lo, lo], [y-.1, y+.1])
                ax.plot([hi, hi], [y-.1, y+.1])
                ax.plot(point, y, 'o')
        ax.axvline(0)
        ax.set_ylim(9.55, -.55)
        expected = bounds[STEMS[0]][pi]
        assert np.array_equal(ax.get_xlim(), expected['xlim'])
        assert np.array_equal(ax.get_ylim(), expected['ylim'])
        checks.append({'figure': STEMS[0], 'panel': cohort, 'original_axis_limits_equal': True})
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.1))
    for pi, (dataset, title, scope) in enumerate(PANELS):
        ax = axes.ravel()[pi]
        for ci, (left, right) in enumerate(CONTROLS):
            row = original.get(pairs, dataset=dataset, scope=scope, left=left, right=right, metric='selected_gain')
            original.error(ax, ci, row, marker='o', color='#0072B2', offset=0.)
        ax.axhline(0)
        original.finish(ax)
        ax.set_xlim(-.4, 2.4)
        expected = bounds[STEMS[1]][pi]
        assert np.array_equal(ax.get_xlim(), expected['xlim'])
        assert np.array_equal(ax.get_ylim(), expected['ylim'])
        checks.append({'figure': STEMS[1], 'panel': dataset, 'original_axis_limits_equal': True})
    plt.close(fig)
    return checks

def main():
    for folder in [ARCHIVE, PREVIEW, META]:
        folder.mkdir(parents=True, exist_ok=True)
    for stem in STEMS:
        original = FIGURES / f'{stem}.pdf'
        archived = ARCHIVE / original.name
        if not archived.exists():
            shutil.copy2(original, archived)
    script_source = ROOT.parent / 'research_notes/ccg_applicability_mechanisms/scripts/build_figures.py'
    archived_script = ARCHIVE / 'build_figures_original.py'
    if script_source.exists() and not archived_script.exists():
        shutil.copy2(script_source, archived_script)
    inputs = [DATA / n for n in ['hydraulic_budget_gap_contributions.csv',
                                'hydraulic_trajectory_summary.csv', 'paired_comparisons.csv']]
    hashes = {p.name: sha(p) for p in inputs}
    contributions, trajectory, pairs = [read_csv(p) for p in inputs]
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'font.size': 8.5, 'axes.titlesize': 9.2, 'axes.labelsize': 8.6,
                         'xtick.labelsize': 8.3, 'ytick.labelsize': 8.3,
                         'legend.fontsize': 8.3, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'svg.fonttype': 'none', 'axes.linewidth': .65,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white',
                         'mathtext.fontset': 'dejavuserif'})
    used = {}
    bounds = {}

    # Preserve the original horizontal signed stacks, task/method order and CIs.
    # Full-width vertical panels replace the small side-by-side panels.
    fig, axes = plt.subplots(2, 1, figsize=(6.45, 6.4))
    colors = ['#56B4E9', '#0072B2', '#009E73', '#E69F00']
    used[STEMS[0]] = []
    bounds[STEMS[0]] = []
    for pi, (cohort, ax) in enumerate(zip(['development', 'test'], axes)):
        labels = []
        for ti, task in enumerate(TASKS + ['macro4']):
            if ti % 2 == 0:
                ax.axhspan(2*ti-.48, 2*ti+1.48, color='#F6F6F6', zorder=0)
            for mi, (method, label) in enumerate([('plugin_eig', 'EIG'), ('knn_empirical_gain', 'kNN')]):
                y = 2*ti + mi
                labels.append(f'{TASK_LABELS[task]} · {label}')
                positive = negative = total = 0.
                zero = get(contributions, cohort=cohort, task=task, method=method, diagnostic_budget=0)
                if abs(val(zero, 'AUC_contribution_pp')) >= 1e-10:
                    raise ValueError('Nonzero budget-zero contribution')
                for b, color in zip(range(1, 5), colors):
                    row = get(contributions, cohort=cohort, task=task, method=method, diagnostic_budget=b)
                    value = val(row, 'AUC_contribution_pp')
                    used[STEMS[0]].append(dict(row))
                    ax.barh(y, value, left=positive if value >= 0 else negative,
                            height=.64, color=color, edgecolor='white', linewidth=.3, zorder=2)
                    if value >= 0:
                        positive += value
                    else:
                        negative += value
                    total += value
                row = get(trajectory, cohort=cohort, task=task, method=method)
                point, lo, hi = [val(row, k) for k in ('difference_vs_ccg_pp', 'ci_low', 'ci_high')]
                used[STEMS[0]].append(dict(row))
                if abs(total-point) >= 1e-9:
                    raise ValueError('Frozen components do not sum to frozen total')
                ax.plot([lo, hi], [y, y], color='#222222', lw=.9, zorder=5)
                for endpoint in [lo, hi]:
                    ax.plot([endpoint, endpoint], [y-.10, y+.10], color='#222222', lw=.9, zorder=5)
                ax.plot(point, y, 'o', color='#222222', markersize=3.2, zorder=6)
        n = get(trajectory, cohort=cohort, task='macro4', method='ccg')['sources']
        ax.set_title(f'({chr(97+pi)}) {cohort.capitalize()} cycles (n = {n})', pad=7)
        ax.axvline(0, color='#555555', ls='--', lw=.8)
        ax.set_yticks(np.arange(10), labels)
        ax.set_ylim(9.55, -.55)
        ax.set_xlabel('Low-budget BAC-AUC difference (percentage points)\nPositive favors EIG or kNN over CCG', labelpad=4)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', color='#E8E8E8', lw=.6, zorder=0)
        ax.set_axisbelow(True)
        bounds[STEMS[0]].append({'cohort': cohort, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim())})
    fig.legend(handles=[Patch(facecolor=c, label=f'Budget {b}') for b, c in zip(range(1, 5), colors)],
               loc='upper center', bbox_to_anchor=(.60, .998), ncol=4, frameon=False,
               columnspacing=1.2, handlelength=1.5)
    fig.legend(handles=[Line2D([0], [0], color='#222222', marker='o', markersize=3.2,
                              lw=.9, label='Total difference and paired 95% interval')],
               loc='upper center', bbox_to_anchor=(.60, .964), frameon=False)
    fig.subplots_adjust(top=.885, bottom=.085, left=.275, right=.98, hspace=.50)
    export(fig, STEMS[0])

    # All 15 point estimates and CIs are unchanged. A/B/C are decoded in panel 6.
    fig, axes = plt.subplots(3, 2, figsize=(6.45, 6.6))
    axes = axes.ravel()
    used[STEMS[1]] = []
    bounds[STEMS[1]] = []
    for pi, (dataset, title, scope) in enumerate(PANELS):
        ax = axes[pi]
        for ci, (left, right) in enumerate(CONTROLS):
            row = get(pairs, dataset=dataset, scope=scope, left=left, right=right, metric='selected_gain')
            used[STEMS[1]].append(dict(row))
            plot_interval(ax, ci, row)
        ax.axhline(0, color='#555555', lw=.8, ls='--')
        finish(ax)
        ax.set_xticks(range(3), ['A', 'B', 'C'])
        ax.set_xlim(-.4, 2.4)
        ax.set_title(f'({chr(97+pi)}) {title}', pad=7)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2), useMathText=True)
        bounds[STEMS[1]].append({'dataset': dataset, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim())})
    axes[-1].axis('off')
    axes[-1].text(0, .98, 'Scoring replacements', weight='bold', va='top', fontsize=9.0)
    axes[-1].text(0, .84,
                 'A  Likelihood: OOF → deployment\n'
                 'B  Outer q → r; OOF reference\n'
                 'C  Outer q → r; deploy reference\n\n'
                 'Shared states; frozen diagnostic.\n'
                 'Hydraulic: budgets 0–3; TEP: t < 16.\n'
                 'Paired 95% bootstrap intervals.\n'
                 'q in the gain denominator is fixed.',
                 va='top', fontsize=8.3, linespacing=1.5)
    fig.supylabel('Selected actual gain change (nats)\nPositive favors replacement', x=.015, fontsize=9.0)
    fig.legend(handles=[Line2D([0], [0], color='#0072B2', marker='o', markersize=4.2,
                              ls='none', label='Selected actual gain')],
               loc='upper center', bbox_to_anchor=(.54, .998), frameon=False)
    fig.subplots_adjust(top=.915, bottom=.055, left=.15, right=.985, wspace=.42, hspace=.55)
    export(fig, STEMS[1])

    if hashes != {p.name: sha(p) for p in inputs}:
        raise ValueError('Frozen input changed during formatting')
    axis_checks = verify_original_limits(archived_script, contributions, trajectory, pairs, bounds)
    (META / 'plotted_rows.json').write_text(json.dumps(used, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    (META / 'axis_limits.json').write_text(json.dumps(bounds, indent=2)+'\n', encoding='utf-8')
    manifest = {
        'status': 'PASS', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'operation': 'Manuscript-only typography/layout from frozen rows; no new statistics or experiments',
        'original_script': str(archived_script.relative_to(ROOT)),
        'original_script_sha256': sha(archived_script),
        'script_sha256': sha(Path(__file__)), 'input_sha256': hashes,
        'original_imported_pdf_sha256': {s: sha(ARCHIVE / f'{s}.pdf') for s in STEMS},
        'output_sha256': {f'{s}.{ext}': sha(FIGURES / f'{s}.{ext}') for s in STEMS for ext in ['pdf', 'svg']},
        'font_sizes_pt': {'ticks': 8.3, 'legend': 8.3, 'axis_labels': 8.6, 'titles': 9.2},
        'physical_width_inches': 6.45, 'final_scale_note': 'Included at manuscript linewidth, approx. 466 pt',
        'layout': {STEMS[0]: '2 rows x 1 column, height 6.4 in', STEMS[1]: '3 rows x 2 columns, height 6.6 in'},
        'preserved': ['all point estimates', 'all confidence intervals', 'signed contributions',
                      'original colors', 'task order', 'panel-specific autoscaled axis limits', 'zero references'],
        'numpy_version': np.__version__, 'matplotlib_version': matplotlib.__version__,
        'original_artist_replay_axis_checks': axis_checks,
        'plotted_frozen_rows': {stem: len(rows) for stem, rows in used.items()},
    }
    (META / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'figures': STEMS, 'width_in': 6.45}))

if __name__ == '__main__':
    main()
