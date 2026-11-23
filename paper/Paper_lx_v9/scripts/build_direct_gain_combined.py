#!/usr/bin/env python3
"""Combine frozen DGR-003 plots, without recomputing any experiment/statistic.

Derived from figure_data/original_build_figures.py (Matplotlib 3.10.6).
Run from any directory: python scripts/build_direct_gain_combined.py
Dependencies: numpy, matplotlib==3.10.6.  Optional local dependencies are read
from .build/plot_deps.  The original experimental plotting script is preserved
as provenance; this script changes only panel layout, titles, and font sizes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.build/plot_deps').is_dir():
    sys.path.insert(0, str(ROOT / '.build/plot_deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = ROOT / 'figure_data'
spec = importlib.util.spec_from_file_location('frozen_plot', DATA / 'original_build_figures.py')
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
BUDGETS, METHODS, LABELS, STYLES = source.BUDGETS, source.METHODS, source.LABELS, source.STYLES
METRICS = ('candidate_mse', 'selected_realized_gain')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_series(metrics, pairs):
    series = {}
    for metric in METRICS:
        for method in METHODS:
            rows = [source.one(metrics, scope=f'budget_{b}', metric=metric, method=method)
                    for b in BUDGETS]
            series[('absolute', metric, method)] = tuple(
                np.array([source.scalar(row, key) for row in rows])
                for key in ('value', 'ci95_low', 'ci95_high'))
        for baseline in ('CCG', 'Global_OOF'):
            rows = [source.one(pairs, scope=f'budget_{b}', metric=metric,
                               method='direct_gain_regression', reference=baseline)
                    for b in BUDGETS]
            series[('paired', metric, baseline)] = tuple(
                np.array([source.scalar(row, key) for row in rows])
                for key in ('difference', 'ci95_low', 'ci95_high'))
    return series


def draw_absolute(ax, metric, series):
    handles = []
    for method in METHODS:
        value, low, high = series[('absolute', metric, method)]
        color, marker, line = STYLES[method]
        ax.fill_between(BUDGETS, low, high, color=color, alpha=.10, linewidth=0, zorder=1)
        handle, = ax.plot(BUDGETS, value, color=color, marker=marker, linestyle=line,
                          label=LABELS[method], zorder=3)
        handles.append(handle)
    source.style_axes(ax)
    if metric == 'candidate_mse':
        ax.set_ylim(bottom=0.)
    return handles


def draw_paired(ax, metric, series):
    handles = []
    ax.axhline(0., color='#555555', linewidth=.8, linestyle=':', zorder=2)
    for j, baseline in enumerate(('CCG', 'Global_OOF')):
        value, low, high = series[('paired', metric, baseline)]
        color, marker, _ = STYLES[baseline]
        x = np.asarray(BUDGETS, float) + (-.08 if j == 0 else .08)
        ax.vlines(x, low, high, colors=color, linewidth=1., zorder=2)
        ax.hlines(low, x - .055, x + .055, colors=color, linewidth=1., zorder=2)
        ax.hlines(high, x - .055, x + .055, colors=color, linewidth=1., zorder=2)
        handle, = ax.plot(x, value, color=color, marker=marker, linestyle='none',
                          label='Regression − ' + LABELS[baseline], zorder=3)
        handles.append(handle)
    source.style_axes(ax)
    return handles


def original_svg_ylimits(path):
    """Read numeric tick geometry from original vector SVG, never a screenshot."""
    root = ET.parse(path).getroot()
    ns = {'s': 'http://www.w3.org/2000/svg'}
    results = []
    for axis in root.findall('.//s:g', ns):
        if not re.fullmatch(r'axes_\d+', axis.get('id', '')):
            continue
        patch = axis.find('./s:g/s:path', ns)
        coordinates = list(map(float, re.findall(r'-?\d+(?:\.\d+)?', patch.get('d'))))
        y_bottom, y_top = max(coordinates[1::2]), min(coordinates[1::2])
        ticks = []
        for group in axis.findall('.//s:g', ns):
            if not group.get('id', '').startswith('ytick_'):
                continue
            use = group.find('.//s:use', ns)
            txt = group.find('.//s:text', ns)
            if use is None or txt is None:
                continue
            label = ''.join(txt.itertext()).replace('−', '-').strip()
            ticks.append((float(use.get('y')), float(label)))
        (y1, v1), (y2, v2) = ticks[:2]
        slope = (v2 - v1) / (y2 - y1)
        results.append([v1 + slope * (y_bottom - y1), v1 + slope * (y_top - y1)])
    return results


def main():
    inputs = sorted(p for p in DATA.iterdir() if p.is_file())
    input_hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    metrics = source.load_csv(DATA / 'direct_gain_metrics.csv')
    pairs = source.load_csv(DATA / 'direct_gain_paired_comparisons.csv')
    original_values = source.load_json(DATA / 'direct_gain_original_figure_values.json')
    series = load_series(metrics, pairs)
    checked = 0
    for row in original_values['budget_points']:
        kind = 'absolute' if row['figure'] == 'confirmation_budget_curves' else 'paired'
        key = (kind, row['metric'], row['method' if kind == 'absolute' else 'reference'])
        i = BUDGETS.index(row['budget'])
        for values, name in zip(series[key],
                                ('value' if kind == 'absolute' else 'difference',
                                 'ci95_low', 'ci95_high')):
            assert float(values[i]) == row[name], (key, i, name)
            checked += 1

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'mathtext.fontset': 'dejavuserif', 'font.size': 9.5, 'axes.labelsize': 9.5,
        'axes.titlesize': 9.5, 'xtick.labelsize': 9., 'ytick.labelsize': 9.,
        'legend.fontsize': 9.3, 'axes.linewidth': .7, 'lines.linewidth': 1.35,
        'lines.markersize': 4.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.transparent': False})

    # Recover exact limits from the original drawing operations and defaults.
    original_limits = []
    for draw in (draw_absolute, draw_paired):
        temp, axes = plt.subplots(1, 2, figsize=(7., 2.9))
        temp.subplots_adjust(left=.10, right=.98, bottom=.21, top=.76, wspace=.36)
        for ax, metric in zip(axes, METRICS):
            draw(ax, metric, series)
            original_limits.append(list(ax.get_ylim()))
        plt.close(temp)
    svg_limits = (original_svg_ylimits(DATA / 'original_confirmation_budget_curves.svg')
                  + original_svg_ylimits(DATA / 'original_paired_budget_differences.svg'))
    assert np.allclose(original_limits, svg_limits, rtol=0., atol=5e-8), (original_limits, svg_limits)

    fig = plt.figure(figsize=(6.47, 5.65))
    positions = [(.105, .615, .370, .255), (.620, .615, .370, .255),
                 (.105, .090, .370, .255), (.620, .090, .370, .255)]
    axes = [fig.add_axes(pos) for pos in positions]
    titles = ['(a) Candidate estimation\nLower is better',
              '(b) Candidate selection\nHigher is better',
              '(c) Paired estimation difference\nNegative favors regression',
              '(d) Paired selection difference\nPositive favors regression']
    ylabels = ['Candidate MSE (nats$^2$)', 'Selected realized gain (nats)',
               'Δ MSE (nats$^2$)', 'Δ selected gain (nats)']
    row_handles = []
    for index, (ax, metric, title, ylabel) in enumerate(zip(
            axes, METRICS * 2, titles, ylabels)):
        handles = (draw_absolute if index < 2 else draw_paired)(ax, metric, series)
        ax.set_ylim(original_limits[index])
        ax.set_ylabel(ylabel, labelpad=4.)
        ax.set_title(title, pad=7., linespacing=1.35)
        if index in (0, 2):
            row_handles.append(handles)
    legends = [fig.legend(handles=row_handles[0], loc='upper center',
                          bbox_to_anchor=(.545, .995), ncol=3, frameon=False,
                          columnspacing=1.2, handlelength=2.3),
               fig.legend(handles=row_handles[1], loc='upper center',
                          bbox_to_anchor=(.545, .470), ncol=2, frameon=False,
                          columnspacing=2., handlelength=1.4)]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = []
    for ax in axes:
        box = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        bounds.append([box.x0, box.y0, box.x1, box.y1])
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= 1 and box.y1 <= 1
    for legend in legends:
        box = legend.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= 1 and box.y1 <= 1
    # The vertical space between rows contains their shared legends, never data.
    for legend, row in zip(legends, (axes[:2], axes[2:])):
        lb = legend.get_window_extent(renderer)
        assert all(not lb.overlaps(ax.get_tightbbox(renderer)) for ax in row)
    out = ROOT / 'figures/fig_direct_gain_combined'
    outputs = []
    for ext in ('pdf', 'svg', 'png'):
        path = out.with_suffix('.' + ext)
        fig.savefig(path, dpi=300, facecolor='white')
        outputs.append(path)
    plt.close(fig)
    assert input_hashes == {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    audit = {
        'status': 'PASS', 'operation': 'layout-only combination of frozen DGR-003 figures',
        'original_figures': ['Paper_lx_v6 Figure 12', 'Paper_lx_v6 Figure 4'],
        'cohort': 'a separate, source-disjoint TEP evaluation cohort',
        'n_sources': 560, 'scope': 'shared states at t in [0, 1, 2, 4, 8, 12]',
        'data_values_and_ci_endpoints_compared_exactly': checked,
        'source_script': 'figure_data/original_build_figures.py',
        'source_hashes_before_and_after_identical': input_hashes,
        'panel_order': ['absolute candidate MSE', 'absolute selected gain',
                        'regression minus baselines MSE', 'regression minus baselines selected gain'],
        'original_limits_recovered_from_plot_operations': original_limits,
        'original_limits_independently_from_vector_svg_ticks': svg_limits,
        'combined_limits_exactly_equal_original_plot_limits': True,
        'color_line_marker_and_ci_styles_unchanged': STYLES,
        'paired_offsets': [-.08, .08], 'budgets': BUDGETS,
        'canvas_inches': [6.47, 5.65], 'minimum_font_points': 9.,
        'panel_tightbounds_in_figure_coordinates': bounds,
        'shared_legends_above_rows_and_nonoverlapping': True,
        'outputs_sha256': {str(p.relative_to(ROOT)): sha(p) for p in outputs},
        'matplotlib': matplotlib.__version__, 'numpy': np.__version__,
        'reproduction_command': 'python scripts/build_direct_gain_combined.py',
        'visual_qa': 'Generated PNG preview; inspect in final manuscript as well.'}
    (ROOT / 'notes/combined_figure_audit.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checked_scalars': checked,
                      'ylimits': original_limits, 'files': [str(p) for p in outputs]}))


if __name__ == '__main__':
    main()
