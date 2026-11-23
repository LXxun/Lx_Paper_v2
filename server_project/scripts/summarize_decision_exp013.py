#!/usr/bin/env python3
"""Read-only independent-run confirmation report for frozen EXP-012 rules.

Pure NumPy statistical checks reuse the independently written EXP-012 report,
never an experiment driver. No fitting, parameter choice or new resampling is
performed. New report outputs must be disjoint from frozen input directories.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import summarize_decision_exp012 as base

METHODS, SCM_METHODS, PRIMARY = base.METHODS, base.SCM_METHODS, base.PRIMARY
LABELS, COLORS, METRIC_MAP = base.LABELS, base.COLORS, base.METRIC_MAP
GRAPH_SEEDS = (2026111801, 2026111802, 2026111803)
BOOTSTRAP_SEED = 2026111813
sha, read, load, dump, close, tree = base.sha, base.read, base.load, base.dump, base.close, base.tree


def seed_from(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1, dtype=np.uint64)[0])


def audit_scm_sources(source_arrays, graph_seed, previous_seeds):
    """Reconstruct the preregistered IDs/masks and verify full-window means."""
    x, labels, seeds = source_arrays['x'], source_arrays['y'], source_arrays['run_seeds']
    rows, masks = source_arrays['source_rows'], source_arrays['masks']
    trajectories = source_arrays['trajectories']
    if x.shape != (320, 12) or trajectories.shape != (320, 96, 12) or masks.shape != (640, 12):
        raise ValueError('New SCM source dimensions differ from the fixed design')
    if masks.dtype != bool or not np.isfinite(trajectories).all() or not np.isfinite(x).all():
        raise ValueError('Invalid new SCM trajectories or masks')
    np.testing.assert_array_equal(labels, np.repeat(np.arange(4), 80))
    np.testing.assert_array_equal(rows, np.repeat(np.arange(320), 2))
    np.testing.assert_array_equal(x, trajectories[:, 64:].mean(axis=1))
    expected_seeds = np.array([seed_from(graph_seed, 1301, cls, run) for cls in range(4) for run in range(80)], dtype=np.uint64)
    np.testing.assert_array_equal(seeds, expected_seeds)
    expected_mask_seeds = np.array([seed_from(graph_seed, 1302, row, slot) for row in range(320) for slot in (0, 1)], dtype=np.uint64)
    np.testing.assert_array_equal(source_arrays['mask_seeds'], expected_mask_seeds)
    expected_masks = np.zeros_like(masks)
    budgets = np.array([0, 1, 2, 4, 8])
    for i, (row, mask_seed) in enumerate(zip(rows, expected_mask_seeds)):
        count = budgets[(row + 2*(i % 2)) % 5]
        chosen = np.random.default_rng(int(mask_seed)).choice(12, size=count, replace=False)
        expected_masks[i, chosen] = True
    np.testing.assert_array_equal(masks, expected_masks)
    np.testing.assert_array_equal(np.unique(masks.sum(axis=1), return_counts=True)[1], 128)
    unique = set(map(int, seeds))
    if len(unique) != 320 or unique & set(map(int, previous_seeds)):
        raise ValueError('SCM new seeds duplicate old or same-cohort seeds')
    amplitudes = source_arrays['amplitudes']
    if amplitudes.shape != (320,) or not np.isfinite(amplitudes).all() or np.any(amplitudes <= 0):
        raise ValueError('Invalid stored SCM amplitudes')
    return {'graph_seed': graph_seed, 'source_runs': 320, 'states': 640, 'class_counts': [80]*4,
            'budget_counts': {str(b): 128 for b in budgets}, 'seed_namespaces': {'trajectory': 1301, 'mask': 1302},
            'old_source_seed_overlap': 0, 'window_means_exact': True, 'masks_reconstructed_from_frozen_seeds': True}


def audit_scm_observations(arrays, source_arrays):
    for state_key, source_key in (('source_rows', 'source_rows'), ('mask', 'masks')):
        np.testing.assert_array_equal(arrays[state_key], source_arrays[source_key])
    rows, mask, observed = arrays['source_rows'], arrays['mask'], arrays['observed_x']
    np.testing.assert_array_equal(arrays['source_y'], source_arrays['y'][rows])
    np.testing.assert_array_equal(observed[mask], source_arrays['x'][rows][mask])
    if not np.isnan(observed[~mask]).all():
        raise ValueError('Hidden SCM channel values entered observed-state storage')


def tep_validate(roll, method):
    """Check the frozen confirmation trajectory without calling its producer."""
    labels, lp, paths = roll['ys'], roll['logp_states_0_to_16'], roll['paths']
    n = len(labels)
    if not 28 <= n <= 560 or lp.shape != (n, 17, 28) or paths.shape != (n, 41):
        raise ValueError('Invalid number or dimensions of included TEP confirmation runs')
    np.testing.assert_array_equal(np.unique(labels), np.arange(28))
    counts = np.bincount(labels, minlength=28)
    if np.any((counts < 1) | (counts > 20)):
        raise ValueError('Each TEP class must contain 1..20 included requests without replacement')
    np.testing.assert_array_equal(np.sort(paths, axis=1), np.broadcast_to(np.arange(41), (n, 41)))
    close(np.exp(lp).sum(axis=2), 1, 'TEP diagnostic probability normalization')
    close(np.exp(roll['logp_full41']).sum(axis=1), 1, 'TEP full-feature normalization')
    true_logp = lp[np.arange(n)[:, None], np.arange(17), labels[:, None]]
    close(np.diff(true_logp, axis=1), roll['realized_selected_gains'], 'TEP realized gain')
    scores = roll['score_candidates']
    if scores.shape != (n, 16, 41):
        raise ValueError('Complete TEP candidate score array is required')
    mask = np.zeros((n, 41), bool)
    for budget in range(16):
        score, chosen = scores[:, budget], paths[:, budget]
        if not np.isneginf(score[mask]).all() or not np.isfinite(score[~mask]).all():
            raise ValueError('Invalid TEP unread-candidate mask')
        np.testing.assert_array_equal(score.argmax(axis=1), chosen)
        close(score.max(axis=1), roll['maxgain'][:, budget], 'TEP maximum candidate gain')
        mask[np.arange(n), chosen] = True
    close(roll['maxgain'], roll['predicted_selected_gains'], 'TEP selected gain storage')
    mass = roll['auxiliary_class_weights_0_to_15']
    if mass.shape != (n, 16, 28) or not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError('Invalid TEP auxiliary probabilities')
    close(mass.sum(axis=2), 1, 'TEP auxiliary probability normalization')
    if method == 'q':
        close(mass, np.exp(lp[:, :16]), 'Frozen original q weights')
    alpha = roll['mixture_alpha_0_to_15']
    if method in ('q', 'neighbor'):
        if not np.isnan(alpha).all():
            raise ValueError('Non-mixture alpha must be undefined')
    elif not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError('Invalid gate alpha')
    if len(np.unique(roll['source_seeds'])) != n:
        raise ValueError('Duplicate TEP confirmation seed')
    return (lp.argmax(axis=2) == labels[:, None]).astype(float), -true_logp


def tep_metrics(rolls, draws, summary, paired):
    indices, edges = draws['sampled_source_rows'], draws['class_block_edges']
    labels = rolls[PRIMARY]['ys']
    base.check_indices(indices, edges, labels)
    metrics, curves, distributions, validated = {}, [], {}, {}
    for method in METHODS:
        roll = rolls[method]
        for key in ('ys', 'original_rows', 'source_seeds'):
            np.testing.assert_array_equal(roll[key], rolls[PRIMARY][key])
        close(roll['logp_full41'], rolls[PRIMARY]['logp_full41'], 'Common full-feature endpoint', atol=1e-8)
        correct, nll = tep_validate(roll, method)
        validated[method] = correct, nll
        raw = {'auc_0_8': np.trapezoid(correct[:, [0, 1, 2, 4, 8]], [0, 1, 2, 4, 8], axis=1) / 8,
               'bac8': correct[:, 8], 'bac16': correct[:, 16], 'nll8': nll[:, 8], 'nll16': nll[:, 16]}
        metrics[method] = {}
        for metric, value in raw.items():
            point, distribution = base.tep_point_and_draw(value, labels, indices, edges, not metric.startswith('nll'))
            close(distribution, draws[f'{method}__{metric}'], 'TEP absolute bootstrap draws')
            metrics[method][metric] = base.ci(point, distribution)
            distributions[(method, metric)] = distribution
        for budget in list(range(17)) + [41]:
            lp = roll['logp_full41'] if budget == 41 else roll['logp_states_0_to_16'][:, budget]
            hit = (lp.argmax(axis=1) == labels).astype(float)
            curves.append({'split': 'confirmation', 'method': method, 'budget': budget, 'n': len(labels),
                           'bac': base.class_mean(hit, labels), 'accuracy': float(hit.mean()),
                           'nll': float(-lp[np.arange(len(labels)), labels].mean())})
    tree(metrics, summary, 'TEP confirmation endpoints')
    comparisons = {}
    for method in METHODS:
        if method == PRIMARY:
            continue
        comparisons[method] = {}
        for metric in metrics[PRIMARY]:
            distribution = distributions[(PRIMARY, metric)] - distributions[(method, metric)]
            close(distribution, draws[f'joint_minus_{method}__{metric}'], 'TEP paired draws')
            comparisons[method][metric] = base.ci(metrics[PRIMARY][metric]['mean'] - metrics[method][metric]['mean'], distribution)
    tree(comparisons, paired['comparisons'], 'TEP paired confirmation summary')
    return metrics, curves, comparisons, validated


def perturbed_macro(conditions, bootstrap):
    """Equal-graph mean of metrics, not pooled-root MSE or new graph inference."""
    entries = sorted([c for c in conditions if c['quality'] == 'perturbed'], key=lambda c: c['graph_seed'])
    if tuple(c['graph_seed'] for c in entries) != GRAPH_SEEDS:
        raise ValueError('Expected the three predefined perturbed graph conditions')
    absolute, comparisons, draws = {}, {}, {}
    for method in SCM_METHODS:
        absolute[method] = {}
        for metric in METRIC_MAP:
            point = np.mean([c['summary'][method][metric]['mean'] for c in entries])
            distribution = np.mean([bootstrap[(c['graph_seed'], 'perturbed')][f'{method}__{metric}'] for c in entries], axis=0)
            absolute[method][metric] = base.ci(point, distribution)
            draws[f'{method}__{metric}'] = distribution
    for method in SCM_METHODS:
        if method == PRIMARY:
            continue
        comparisons[method] = {}
        for metric in METRIC_MAP:
            distribution = draws[f'{PRIMARY}__{metric}'] - draws[f'{method}__{metric}']
            point = absolute[PRIMARY][metric]['mean'] - absolute[method][metric]['mean']
            comparisons[method][metric] = base.ci(point, distribution)
            draws[f'joint_minus_{method}__{metric}'] = distribution
    return {'graph_seeds': list(GRAPH_SEEDS), 'quality': 'perturbed', 'summary': absolute,
            'comparisons': comparisons,
            'estimand': 'Equal mean of three fixed-graph condition metrics; each graph RMSE is rooted before averaging',
            'scope': 'Conditional on the three frozen graphs, models and training sets; independent query-run resampling'}, draws


def figures(out, scm, macro, curves, stopping):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    names = [f"G{c['graph_seed'] % 10}\n{c['quality']}" for c in scm]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.2), constrained_layout=True)
    for ax, metric, title in zip(axes, ('candidate_rmse', 'selection_regret'), ('(a) Candidate-gain RMSE', '(b) Selection regret')):
        matrix = np.array([[c['summary'][m][metric]['mean'] for c in scm] for m in SCM_METHODS])
        colored = np.log10(np.maximum(matrix, 1e-7))
        norm = Normalize(vmin=float(colored.min()), vmax=max(float(colored.max()), float(colored.min()) + 1e-8))
        im = ax.imshow(colored, cmap='viridis', aspect='auto', norm=norm)
        for i in range(len(SCM_METHODS)):
            for j in range(len(scm)):
                ax.text(j, i, f'{matrix[i,j]:.3g}', ha='center', va='center',
                        color='white' if norm(colored[i,j]) < .52 else 'black', fontsize=8)
        ax.set_xticks(np.arange(len(scm)), names)
        ax.set_yticks(np.arange(len(SCM_METHODS)), [LABELS[m] for m in SCM_METHODS])
        ax.set_title(title + ' (nats; lower is better)', loc='left', fontsize=10)
        for label in ax.get_yticklabels():
            if label.get_text() == LABELS[PRIMARY]:
                label.set_fontweight('bold')
        bar = fig.colorbar(im, ax=ax, shrink=.78, pad=.02)
        bar.set_label('log10(error), color floor 1e-7', fontsize=8)
    fig.suptitle('EXP-013: new SCM runs, frozen graphs and fitted rules', fontsize=12)
    base.save_figure(fig, out / 'scm_gain_error_and_selection'); plt.close(fig)

    comparators = [m for m in SCM_METHODS if m != PRIMARY]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.1), sharey=True, constrained_layout=True)
    for i, method in enumerate(comparators):
        color = COLORS.get(method, '#4C3C78')
        for ax, metric in zip(axes, ('candidate_rmse', 'selection_regret')):
            item = macro['comparisons'][method][metric]
            point, (lo, hi) = item['mean'], item['ci95']
            ax.plot([lo, hi], [i, i], color=color, linewidth=2 if method in ('q', 'nll_gate') else 1.2)
            ax.plot([lo, hi], [i, i], '|', color=color, markersize=6)
            ax.scatter([point], [i], color=color, marker='s' if method in ('q', 'nll_gate') else 'o', s=36, zorder=3)
    axes[0].set_yticks(range(len(comparators)), [LABELS[m] for m in comparators])
    axes[0].set_ylim(len(comparators)-.5, -.5)
    for ax, title in zip(axes, ('(a) Candidate RMSE difference', '(b) Selection regret difference')):
        ax.axvline(0, color='.4', linestyle='--', linewidth=.8)
        ax.set_title(title, loc='left')
        ax.set_xlabel('Joint-loss gate minus comparator (nats)\nNegative values favor joint-loss gate')
        ax.grid(axis='x', color='.9', linewidth=.6)
    fig.suptitle('Predefined perturbed-graph mean: paired 95% intervals\nConditional on three frozen graphs; new source runs', fontsize=11)
    base.save_figure(fig, out / 'scm_perturbed_macro_intervals'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    fig.subplots_adjust(left=.07, right=.98, top=.73, bottom=.14, wspace=.27)
    for method, style, marker in zip(METHODS, ('-', '--', ':', '-.', '--', ':', '-', '-.'), ('o', 'v', '.', 's', '^', 'D', 'o', 'x')):
        data = sorted([r for r in curves if r['method'] == method and r['budget'] <= 16], key=lambda r: r['budget'])
        for ax, metric in zip(axes, ('bac', 'nll')):
            ax.plot([r['budget'] for r in data], [r[metric] * (100 if metric == 'bac' else 1) for r in data],
                    color=COLORS[method], linestyle=style, marker=marker, markevery=2, markersize=3.5,
                    linewidth=2.2 if method == PRIMARY else 1.1, label=LABELS[method])
            ax.grid(color='.91', linewidth=.6); ax.set_xlabel('Acquired channels'); ax.set_xticks([0, 2, 4, 8, 12, 16])
    axes[0].set_ylabel('Balanced accuracy (%)'); axes[0].set_title('(a) Diagnostic accuracy', loc='left')
    axes[1].set_ylabel('Mean NLL (nats)'); axes[1].set_title('(b) Diagnostic log loss', loc='left')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52, .94), ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"EXP-013 confirmation: {curves[0]['n']} new TEP runs, frozen fitted rules", y=.995, fontsize=12)
    base.save_figure(fig, out / 'tep_confirmation_budget_curves'); plt.close(fig)

    policies = {r['policy']: r for r in stopping}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), sharey=True, constrained_layout=True)
    for i, method in enumerate(METHODS):
        stop, mix = policies[method+'_tau0'], policies[method+'_own_exact_cost_mix']
        for ax, item, scale in ((axes[0], stop['metrics']['cost'], 1), (axes[1], mix['own_stop_minus_mix']['bac'], 100)):
            point, (lo, hi) = item['mean']*scale, np.array(item['ci95'])*scale
            ax.plot([lo, hi], [i, i], color=COLORS[method], linewidth=1.3)
            ax.plot([lo, hi], [i, i], '|', color=COLORS[method], markersize=6)
            ax.scatter([point], [i], color=COLORS[method], marker='s' if method == PRIMARY else 'o', s=37, zorder=3)
    axes[0].set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
    axes[0].set_ylim(len(METHODS)-.5, -.5); axes[0].set_xlim(.8, 16.5)
    axes[0].set_xlabel('Mean acquired channels'); axes[0].set_title('(a) Frozen zero-threshold stopping', loc='left')
    axes[1].axvline(0, linestyle='--', color='.4', linewidth=.8)
    axes[1].set_xlabel('Stop minus own-order exact-cost mix\nBAC difference (percentage points)')
    axes[1].set_title('(b) Descriptive matched-cost diagnostic', loc='left')
    for ax in axes:
        ax.grid(axis='x', color='.9', linewidth=.6)
    fig.suptitle('EXP-013 descriptive stopping analysis: paired 95% intervals', fontsize=12)
    base.save_figure(fig, out / 'tep_confirmation_stopping_diagnostic'); plt.close(fig)


def report(out, scm, macro, tep, comparisons, stopping, behavior, audits, path_accounting):
    def fmt(item, scale=1):
        return f"{item['mean']*scale:+.6g} [{item['ci95'][0]*scale:+.6g}, {item['ci95'][1]*scale:+.6g}]"
    def better(metric, comparator):
        return sum(c['summary'][PRIMARY][metric]['mean'] < c['summary'][comparator][metric]['mean'] for c in scm)
    lines = ['# EXP-013：冻结收益监督规则的新运行确认', '',
        '全部模型、诊断器、参考库和方法参数沿用EXP-012；没有新增拟合、选择消融或调整停止阈值。主规则仍为joint_gate，主对照为q及同池nll_gate。新增数据仅用于确认既有规则，未将旧验证结果并入本轮统计。', '',
        f"SCM在三个既有图上分别生成320条独立来源运行（每类80条），每运行保留两个预定随机观测状态。clean与perturbed共享同图的来源和mask，因此共有960条独立运行、六条件3840个状态，而不是六组独立新机制。TEP固定请求28类各20条Run101–120，共560条，实际纳入{audits['tep']['included_runs']}条，明确排除{560-audits['tep']['included_runs']}条且不补位；来源seed与旧2800条运行不相交。", '',
        '模型、冻结锁、数据来源和源代码哈希均核验；本报告从原始数组独立复算指标及已有bootstrap分布，不训练、不重新抽样。置信区间以类别内来源运行配对bootstrap 2000次计算，条件于固定训练数据、模型和图，不涵盖重新训练或新图的不确定性。', '',
        '## SCM：收益估计与候选选择分别确认', '',
        f"联合门控的候选RMSE相对q在{better('candidate_rmse','q')}/6个条件点估计降低，相对NLL门控在{better('candidate_rmse','nll_gate')}/6个条件降低；选择regret相对q为{better('selection_regret','q')}/6，相对NLL为{better('selection_regret','nll_gate')}/6。完整条件均报告，不能用有利子集代替整体结论。", '',
        '| 图 / 条件 | q RMSE | joint RMSE | joint−q RMSE [95% CI] | q regret | joint regret | joint−q regret [95% CI] |',
        '|---|---:|---:|---|---:|---:|---|']
    for c in scm:
        q, joint, delta = c['summary']['q'], c['summary'][PRIMARY], c['comparisons']['q']
        lines.append(f"| {c['graph_seed']} / {c['quality']} | {q['candidate_rmse']['mean']:.6g} | {joint['candidate_rmse']['mean']:.6g} | {fmt(delta['candidate_rmse'])} | {q['selection_regret']['mean']:.6g} | {joint['selection_regret']['mean']:.6g} | {fmt(delta['selection_regret'])} |")
    lines += ['', '| 图 / 条件 | joint−NLL RMSE [95% CI] | joint−NLL regret [95% CI] |', '|---|---|---|']
    for c in scm:
        p = c['comparisons']['nll_gate']
        lines.append(f"| {c['graph_seed']} / {c['quality']} | {fmt(p['candidate_rmse'])} | {fmt(p['selection_regret'])} |")
    lines += ['', '差值为joint−对照，RMSE与regret负值更好。候选RMSE先对每状态未读候选取平方误差均值，再按类/状态汇总并开方；不是各状态RMSE的平均。中心化与共同水平误差的平方和等于总MSE，RMSE本身不能直接相加。收益回归精度不能替代最大候选的选择质量。', '',
        '## 预设补充：三个扰动图的等图平均', '',
        '下表先在每个固定图计算RMSE或regret，再等权平均三个perturbed图；RMSE先在各图开方，之后才平均。每次bootstrap分别在图内按类重采样来源运行，再对应合并；同图clean与perturbed使用相同来源抽样索引。该汇总预先指定，并非看完新结果后筛选条件；它只描述既定三图，不能外推到随机新图。', '',
        '| 方法 | 平均RMSE [95% CI] | 平均regret [95% CI] |', '|---|---|---|']
    for method in SCM_METHODS:
        s = macro['summary'][method]
        lines.append(f"| {method} | {fmt(s['candidate_rmse'])} | {fmt(s['selection_regret'])} |")
    lines += ['', '| 对照 | joint−对照 平均RMSE [95% CI] | joint−对照 平均regret [95% CI] |', '|---|---|---|']
    for method, p in macro['comparisons'].items():
        lines.append(f"| {method} | {fmt(p['candidate_rmse'])} | {fmt(p['selection_regret'])} |")
    lines += ['', 'q和nll_gate是预设主要比较，其余为完整消融；表中为逐项95%区间，不是覆盖全部指标/条件的同时置信区间。true_weight_probe提供真实类别权重探针，既不部署也不称为性能上界。', '',
        '## TEP：独立新运行的诊断表现', '',
        '主指标为预算0/1/2/4/8梯形积分并除以8的BAC AUC；BAC/NLL@8和@16为预设次指标。所有方法使用相同新运行并保存0–16整数预算曲线；41通道共同终点仅用于诊断一致性核验。', '',
        '| 方法 | BAC AUC₀–₈ | BAC@8 (%) | BAC@16 (%) | NLL@8 | NLL@16 |', '|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        s = tep[method]
        lines.append(f"| {method} | {s['auc_0_8']['mean']:.6f} | {100*s['bac8']['mean']:.3f} | {100*s['bac16']['mean']:.3f} | {s['nll8']['mean']:.6f} | {s['nll16']['mean']:.6f} |")
    lines += ['', '| 对照 | joint−对照 AUC [95% CI] | BAC@8差 (百分点) | NLL@8差 (nats) |', '|---|---|---|---|']
    for method, p in comparisons.items():
        lines.append(f"| {method} | {fmt(p['auc_0_8'])} | {fmt(p['bac8'],100)} | {fmt(p['nll8'])} |")
    if all(abs(tep[PRIMARY][key]['mean']-tep['q'][key]['mean']) < 1e-12 for key in ('auc_0_8', 'bac8', 'bac16')):
        lines += ['', '本轮joint_gate与q的预设BAC/AUC终点完全相同，因此不能称为超过原CCG；相对NLL门控的改善应解释为恢复/保持原q表现。终点相同不意味着路径相同。']
    lines += ['', '| 方法 | 轨迹α均值 | α最大值 | 前16步路径完全等于q (%) |', '|---|---:|---:|---:|']
    for b in behavior:
        mean = '—' if b['alpha_mean'] is None else f"{b['alpha_mean']:.6g}"
        maximum = '—' if b['alpha_max'] is None else f"{b['alpha_max']:.6g}"
        lines.append(f"| {b['method']} | {mean} | {maximum} | {100*b['same_first16_path_fraction_as_q']:.2f} |")
    lines += ['', 'BAC/AUC正差值更好；NLL负差值更好。若主差值区间跨0，应描述估计及精度，不把未检出差异说成等效性证明。', '',
        '## 描述性停止与同排序等成本核算', '',
        'τ=0、至少1且最多16通道；16通道上限终止不是一次收益阈值判定。每方法仅与自身排序的相邻整数预算随机混合做精确同平均成本核算，使用逐运行指标的期望而非混合预测概率；每次bootstrap依重采样停止成本重算混合权重，成本差逐次为0。此处描述既有停止行为，正式EXP-014尚未执行，不调阈值或把停止成本减少本身写成同成本优势。', '',
        '| 方法 | 平均读取数 | 停止BAC (%) | 停止NLL | stop−自身等成本 BAC差 [95% CI] (百分点) | NLL差 [95% CI] |', '|---|---:|---:|---:|---|---|']
    policies = {p['policy']: p for p in stopping}
    for method in METHODS:
        stop, mix = policies[method+'_tau0'], policies[method+'_own_exact_cost_mix']
        lines.append(f"| {method} | {stop['metrics']['cost']['mean']:.4f} | {100*stop['metrics']['bac']['mean']:.3f} | {stop['metrics']['nll']['mean']:.6f} | {fmt(mix['own_stop_minus_mix']['bac'],100)} | {fmt(mix['own_stop_minus_mix']['nll'])} |")
    if all(c['summary'][m]['continue_rate']['mean'] == 1 for c in scm for m in ('q', PRIMARY)):
        lines += ['', 'SCM六条件中，q与joint_gate在允许停止状态均继续读取。两者stop-aware regret的差异因此仍来自预算≥1子集的候选选择，不能解释成已形成有效停止行为。']
    p = path_accounting['summary']
    lines += ['', '### 统一的停止路径核算', '',
        f"相对q，joint_gate读取更多的运行有{p['more_read_runs']}条，读取更少{p['fewer_read_runs']}条，读取数相同{p['equal_read_runs']}条。正向额外读取共{p['additional_read_count']}次，少读共{p['removed_read_count']}次，净读取差为{p['net_read_difference']}次。正向额外读取的已实现真实标签log-score增量合计为{p['additional_realized_gain_sum']:.9g} nats，其中float64记录精确为0的增量有{p['additional_exact_zero_gain_count']}次。", '',
        '这里的“额外步骤”定义为joint自身路径中，预算从q自身停止读取数到joint自身停止读取数之间的增量；它没有假定两方法到达相同观测状态。该核算不是同状态因果差分，也不把浮点零当作真实条件期望严格等于零。全部28个fault均按相同规则统计，未只挑选先前出现异常的类别；逐运行和完整类别分布见stopping_path_accounting.json及对应CSV。']
    lines += ['', '## 核验与论文用途', '',
        'SCM的完整九方法中心化/水平误差、类别TV/KL、α、错误停止/继续及候选选择指标均保留；TEP完整八方法、逐运行轨迹、所有预算、停止指标及配对区间均保留。分数与固定H的投影、未读mask、原q复现、来源隔离、模型冻结及2000次bootstrap分布均从原始数据核验。', '',
        '该实验确认的是固定图、固定模型与既定TEP生成设置上的新运行表现，既不是新增工业装置验证，也不是训练重复性的估计。收益估计改善、获取决策改善与最终诊断收益分别判断；不按本轮结果替换主规则或遗漏不利消融。', '']
    (out / 'report_zh.md').write_text('\n'.join(lines), encoding='utf-8')


def resolve_record_path(value, project):
    """Resolve original server paths within an intact local snapshot as well."""
    text = str(value).replace('\\', '/')
    direct = Path(value)
    if direct.is_file():
        return direct.resolve()
    if not direct.is_absolute():
        relative = project / direct
        if relative.is_file():
            return relative.resolve()
    for anchor in ('/outputs/', '/data/', '/scripts/', '/docs/'):
        if anchor in text:
            relative = text[text.index(anchor)+1:]
            target = (project / relative).resolve()
            if target.is_file() and target.is_relative_to(project):
                return target
    raise FileNotFoundError('Cannot locate frozen source within project/snapshot: ' + text)


def verify_records(records, project, checked):
    for row in records:
        path = resolve_record_path(row['path'], project)
        key = str(path)
        current = {'sha256': sha(path), 'bytes': path.stat().st_size}
        if current['sha256'] != row['sha256'] or (row.get('bytes') is not None and current['bytes'] != row['bytes']):
            raise ValueError('Frozen external input hash mismatch: ' + key)
        if key in checked and checked[key] != current:
            raise ValueError('External source changed while reporting: ' + key)
        checked[key] = current


def verify_artifact_manifest(folder):
    before = base.manifest(folder)
    for relative, entry in read(folder / 'artifact_sha256.json').items():
        digest = entry['sha256'] if isinstance(entry, dict) else entry
        if relative not in before or before[relative]['sha256'] != digest:
            raise ValueError('Frozen artifact differs from its manifest: ' + str(folder / relative))
    return before


def audit_frozen_models(source, project, checked):
    config = read(source / 'configuration_frozen_before_run.json')
    if (config['primary'] != PRIMARY or config['scope'] != 'independent_run_confirmation' or
            not config['no_refitting'] or config['bootstrap_seed'] != BOOTSTRAP_SEED or config['bootstrap_resamples'] != 2000):
        raise ValueError('Unexpected EXP-013 configuration')
    close([config['h'], config['kappa'], config['negative_tolerance']], [.5, 8, .002], 'Frozen numerical parameters')
    lock = read(source / 'before_generation_lock.json')
    if sha(source / 'before_generation_lock.json') != config['generation_lock_sha256']:
        raise ValueError('Before-generation lock hash mismatch')
    if sha(source / 'protocol_frozen_before_run.md') != lock['protocol_sha256']:
        raise ValueError('Protocol differs from the before-generation freeze')
    rows = lock['files']
    if isinstance(rows, dict):
        rows = [{'path': k, 'sha256': v if isinstance(v, str) else v['sha256']} for k, v in rows.items()]
    verify_records(rows, project, checked)
    model_lock = read(source / 'frozen_models_before_evaluation.json')
    if (not model_lock['no_refitting'] or model_lock['training_conditions'] != 7 or model_lock['evaluation_arrays_loaded'] or
            len(model_lock['models']) != 14 or not model_lock['all_prior_fit_artifacts_and_sources_verified']):
        raise ValueError('Frozen model load lock is invalid')
    prior = project / 'outputs/reliability_decision_exp012/experiment'
    fit_path = prior / 'fit_lock_before_evaluation.json'
    fit = read(fit_path)
    if sha(fit_path) != model_lock['prior_fit_lock_sha256'] or len(fit['artifact_sha256']) != 42:
        raise ValueError('Original seven-fit lock changed')
    if fit['evaluation_arrays_loaded'] or not fit['all_training_models_finished_before_evaluation']:
        raise ValueError('EXP-012 fit-before-evaluation condition was not met')
    verify_records([{'path': str(prior / p), 'sha256': h} for p, h in fit['artifact_sha256'].items()], project, checked)
    verify_records([{'path': p, 'sha256': h} for p, h in fit['source_sha256'].items()], project, checked)
    copied = set()
    for row in model_lock['models']:
        original, copy = resolve_record_path(row['path'], project), resolve_record_path(row['copied_to'], project)
        if not copy.is_relative_to(source) or sha(original) != row['sha256'] or sha(copy) != row['sha256']:
            raise ValueError('Frozen model byte copy differs')
        copied.add(copy.relative_to(source).as_posix())
    expected = {f'training/tep/{name}.json' for name in ('model', 'legacy_model')}
    expected |= {f'training/scm/seed_{s}/{q}/{name}.json' for s in GRAPH_SEEDS for q in ('clean', 'perturbed') for name in ('model', 'legacy_model')}
    if copied != expected:
        raise ValueError('Not all fourteen model JSON artifacts were copied')
    after_manifest = read(source / 'source_manifest_after.json')
    if not after_manifest['source_unchanged']:
        raise ValueError('Experiment reported source modifications')
    verify_records(after_manifest['files'], project, checked)
    generation_candidates = [resolve_record_path(r['path'], project).parent for r in after_manifest['files']
                             if str(r['path']).replace('\\', '/').endswith('/generation_manifest_before.json')]
    if len(set(generation_candidates)) != 1:
        raise ValueError('Cannot identify a unique audited SCM generation directory')
    return {'training_conditions': 7, 'copied_model_files': 14, 'original_fit_artifacts_verified': 42,
            'no_refitting': True, 'prior_fit_lock_sha256': model_lock['prior_fit_lock_sha256'],
            'generation_lock_sha256': config['generation_lock_sha256']}, generation_candidates[0]


def audit_oracle(folder, quality, state_arrays):
    audit = read(folder / f'oracle_audit_{quality}.json')
    cached = load(folder / f'oracle_audit_{quality}.npz')
    mask, labels = state_arrays['mask'], state_arrays['source_y']
    ix = np.array([np.flatnonzero((labels == c) & (mask.sum(axis=1) == b))[0]
                   for c in range(4) for b in (0, 1, 2, 4, 8)])
    np.testing.assert_array_equal(audit['audit_state_indices'], ix)
    np.testing.assert_array_equal(cached['state_indices'], ix)
    np.testing.assert_array_equal(audit['audit_state_labels'], labels[ix])
    np.testing.assert_array_equal(audit['audit_budgets'], mask[ix].sum(axis=1))
    if (not audit['passed'] or audit['method_scores_computed'] or audit['tolerance_nats'] != .002 or
            audit['old_amplitude_nodes'] != 128 or audit['old_noise_nodes'] != 128 or audit['maximum_reference_nodes'] != 1024):
        raise ValueError('SCM oracle numerical audit failed or changed protocol')
    a, n = 128, 128
    for step, row in enumerate(audit['rounds']):
        if (row['amplitude_nodes'], row['noise_nodes'], row['amplitude_reference_nodes'], row['noise_reference_nodes']) != (a, n, 2*a, 2*n):
            raise ValueError('Non-prespecified oracle order escalation')
        original = cached[f'gain_a{a}_n{n}']
        da = np.nanmax(np.abs(cached[f'gain_a{2*a}_n{n}'] - original), axis=1)
        dn = np.nanmax(np.abs(cached[f'gain_a{a}_n{2*n}'] - original), axis=1)
        close(da, row['amplitude_difference_by_audit_state'], 'Oracle amplitude audit errors')
        close(dn, row['noise_difference_by_audit_state'], 'Oracle noise audit errors')
        close(da.max(), row['amplitude_max_abs_difference'], 'Oracle maximum amplitude error')
        close(dn.max(), row['noise_max_abs_difference'], 'Oracle maximum noise error')
        pa, pn = bool(da.max() <= .002), bool(dn.max() <= .002)
        if pa != row['amplitude_passed'] or pn != row['noise_passed']:
            raise ValueError('Oracle acceptance label does not match numerical differences')
        if pa and pn:
            if step != len(audit['rounds'])-1:
                raise ValueError('Oracle orders were changed after passing the fixed audit')
            break
        a, n = a if pa else 2*a, n if pn else 2*n
    if (a, n) != (audit['selected_amplitude_nodes'], audit['selected_noise_nodes']) or not (pa and pn):
        raise ValueError('Selected oracle order lacks a passing final-coordinate audit')
    close(state_arrays['oracle_gain'][ix], cached[f'gain_a{a}_n{n}'], 'Full-state oracle uses locked audited nodes')
    close(state_arrays['true_conditional_class_posterior'][ix], cached[f'posterior_a{a}_n{n}'], 'Full-state oracle class distribution')
    return {'quality': quality, 'passed': True, 'audit_states': len(ix), 'selected_amplitude_nodes': a,
            'selected_noise_nodes': n, 'tolerance_nats': .002, 'audit_rounds': len(audit['rounds'])}


def audit_tep_sources(folder, project, rolls, checked):
    metadata = read(folder / 'source_rows.json')
    data = load(folder / 'confirmation_arrays.npz')
    old = load(folder / 'prior_run_inventory.npz')
    requests = [json.loads(line) for line in (folder / 'request_manifest.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    positions = [(int(r['fault_id']), int(r['run_id'])) for r in requests]
    expected = {(c, r) for c in range(1, 29) for r in range(101, 121)}
    if len(requests) != 560 or set(positions) != expected:
        raise ValueError('The fixed 560 TEP requests were altered or omitted')
    old_positions = set(zip(map(int, old['fault_id']), map(int, old['run_id'])))
    old_seeds = set(map(int, old['seed']))
    if old_positions != {(c, r) for c in range(1, 29) for r in range(1, 101)} or len(old['seed']) != 2800 or len(old_seeds) != 2800:
        raise ValueError('Prior TEP identity inventory is incomplete')
    seeds = [int(r['seed']) for r in requests]
    if len(set(seeds)) != 560 or set(seeds) & old_seeds:
        raise ValueError('New TEP request seeds overlap themselves or previous runs')
    allowed = {'run_ended_before_complete_fixed_window', 'fixed_timestamp_grid_mismatch', 'nonfinite_fixed_window_values'}
    accepted, excluded = [], []
    for row in sorted(requests, key=lambda r: (r['fault_id'], r['run_id'])):
        if row['status'] == 'included':
            accepted.append(row)
        elif row['status'] == 'excluded' and row.get('reason') in allowed:
            excluded.append(row)
        else:
            raise ValueError('Undocumented TEP request exclusion')
    n = len(accepted)
    if len(metadata) != n or data['X'].shape != (n, 41) or not np.isfinite(data['X']).all():
        raise ValueError('TEP included metadata/feature counts differ')
    if [(r['fault_id'], r['run_id']) for r in metadata] != [(r['fault_id'], r['run_id']) for r in accepted]:
        raise ValueError('TEP included source order changed')
    for i, (row, original) in enumerate(zip(metadata, accepted)):
        for key in ('fault_id', 'run_id', 'seed', 'npz_file', 'npz_sha256', 'measurements_float64_c_order_sha256'):
            if row[key] != original[key]:
                raise ValueError('TEP selected source differs from request record')
        if (row['partition'] != 'confirmation' or row['original_row'] != i or row['mode'] != 1 or
                row['magnitude_percent'] != 100 or row['raw_row_interval_zero_based'] != [600, 700] or
                row['measurement_column_indices_zero_based'] != list(range(1, 42))):
            raise ValueError('TEP included source role or window definition changed')
        path = project / 'data/tep/mode1_confirmation_exp013' / row['npz_file']
        verify_records([{'path': str(path), 'sha256': row['npz_sha256']}], project, checked)
        raw = load(path)
        if raw['measurements'].shape != (100, 41) or not np.isfinite(raw['measurements']).all():
            raise ValueError('Invalid complete TEP measurement window')
        np.testing.assert_array_equal(raw['mean_measurements'], raw['measurements'].mean(axis=0))
        np.testing.assert_array_equal(data['X'][i], raw['mean_measurements'])
        np.testing.assert_allclose(raw['time_hours'], np.arange(600, 700)*.05, rtol=0, atol=1e-8)
        if base.hashlib.sha256(np.asarray(raw['measurements'], dtype=np.float64).tobytes(order='C')).hexdigest() != row['measurements_float64_c_order_sha256']:
            raise ValueError('TEP measurement content hash mismatch')
    np.testing.assert_array_equal(data['y'], [r['fault_id']-1 for r in accepted])
    np.testing.assert_array_equal(data['seed'], [r['seed'] for r in accepted])
    np.testing.assert_array_equal(data['original_rows'], np.arange(n))
    for roll in rolls.values():
        np.testing.assert_array_equal(roll['ys'], data['y'])
        np.testing.assert_array_equal(roll['source_seeds'], data['seed'])
        np.testing.assert_array_equal(roll['original_rows'], data['original_rows'])
    audit = read(folder / 'input_audit.json')
    close([audit['requested'], audit['accepted'], audit['prior_records']], [560, n, 2800], 'TEP identity audit counts')
    if audit['excluded'] != excluded or not audit['no_replacements'] or not audit['extractor_split_ignored']:
        raise ValueError('TEP request-accounting audit differs from manifest')
    return {'requested_runs': 560, 'included_runs': n, 'excluded_runs': len(excluded),
            'counts_by_class': np.bincount(data['y'], minlength=28).tolist(), 'old_unique_seeds': 2800,
            'new_old_seed_overlap': 0, 'no_replacements': True, 'all_windows_and_means_verified': True}


def verify_saved_seed_stream(draws, labels, seed):
    """Replay only the saved sampling specification, never introduce new draws."""
    rng = np.random.default_rng(seed)
    expected = np.concatenate([rng.choice(np.flatnonzero(labels == cls),
                               size=(2000, int(np.sum(labels == cls))), replace=True)
                               for cls in np.unique(labels)], axis=1)
    np.testing.assert_array_equal(draws['sampled_source_rows'], expected)


def stopping_path_accounting(rolls, metadata):
    """Count within-own-path extra steps; this is not a matched-state contrast."""
    def costs(roll):
        events = roll['maxgain'][:, 1:16] <= 0
        return np.where(events.any(axis=1), events.argmax(axis=1)+1, 16).astype(int)
    q, joint = rolls['q'], rolls[PRIMARY]
    qcost, jcost = costs(q), costs(joint)
    n, labels = len(qcost), q['ys']
    if len(metadata) != n:
        raise ValueError('Stop-path identity metadata count differs')
    difference = jcost-qcost
    additional, removed = np.maximum(difference, 0), np.maximum(-difference, 0)
    gain_sum = np.zeros(n)
    gain_zeros = np.zeros(n, int)
    gain_positive = np.zeros(n, int)
    gain_negative = np.zeros(n, int)
    rows, steps = [], []
    for i in range(n):
        values = joint['realized_selected_gains'][i, qcost[i]:jcost[i]] if difference[i] > 0 else np.array([])
        gain_sum[i], gain_zeros[i] = values.sum(), int(np.sum(values == 0))
        gain_positive[i], gain_negative[i] = int(np.sum(values > 0)), int(np.sum(values < 0))
        if len(values):
            expected = joint['logp_states_0_to_16'][i, jcost[i], labels[i]] - joint['logp_states_0_to_16'][i, qcost[i], labels[i]]
            close(values.sum(), expected, 'Own-path additional gains telescope')
        divergence = np.flatnonzero(q['paths'][i, :16] != joint['paths'][i, :16])
        row = {'source_row': i, 'fault_id': int(labels[i])+1, 'run_id': int(metadata[i]['run_id']),
               'source_seed': int(q['source_seeds'][i]), 'q_stop_budget': int(qcost[i]), 'joint_stop_budget': int(jcost[i]),
               'joint_minus_q_read_count': int(difference[i]), 'additional_read_count': int(additional[i]),
               'removed_read_count': int(removed[i]), 'additional_realized_gain_sum': float(gain_sum[i]),
               'additional_exact_zero_gain_count': int(gain_zeros[i]), 'additional_positive_gain_count': int(gain_positive[i]),
               'additional_negative_gain_count': int(gain_negative[i]),
               'first_different_action_observed_budget': int(divergence[0]) if len(divergence) else None}
        rows.append(row)
        for t in range(qcost[i], jcost[i]):
            steps.append({'source_row': i, 'fault_id': int(labels[i])+1, 'run_id': int(metadata[i]['run_id']),
                'source_seed': int(q['source_seeds'][i]), 'observed_budget_before_read': t,
                'selected_channel_zero_based': int(joint['paths'][i, t]),
                'predicted_gain_on_joint_path': float(joint['maxgain'][i, t]),
                'realized_label_logscore_increment_on_joint_path': float(joint['realized_selected_gains'][i, t]),
                'label_log_probability_before': float(joint['logp_states_0_to_16'][i, t, labels[i]]),
                'label_log_probability_after': float(joint['logp_states_0_to_16'][i, t+1, labels[i]])})
    def summarize(mask):
        return {'runs': int(mask.sum()), 'more_read_runs': int(np.sum(difference[mask] > 0)),
                'fewer_read_runs': int(np.sum(difference[mask] < 0)), 'equal_read_runs': int(np.sum(difference[mask] == 0)),
                'additional_read_count': int(additional[mask].sum()), 'removed_read_count': int(removed[mask].sum()),
                'net_read_difference': int(difference[mask].sum()), 'additional_realized_gain_sum': float(gain_sum[mask].sum()),
                'additional_exact_zero_gain_count': int(gain_zeros[mask].sum()), 'additional_positive_gain_count': int(gain_positive[mask].sum()),
                'additional_negative_gain_count': int(gain_negative[mask].sum())}
    by_fault = [{'fault_id': cls+1, **summarize(labels == cls)} for cls in range(28)]
    result = {'definition': 'For joint-cost > q-cost, sum joint-own-path increments at budgets q-cost..joint-cost-1',
              'scope': 'Descriptive all-fault own-path accounting; not a same-state or causal gain difference',
              'summary': summarize(np.ones(n, bool)), 'by_fault': by_fault}
    close(result['summary']['net_read_difference'], int(jcost.sum()-qcost.sum()), 'Stop-path net read identity')
    if len(steps) != result['summary']['additional_read_count']:
        raise ValueError('Additional stop-path steps were not all accounted for')
    return result, rows, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, help='Original project or intact snapshot root; inferred from experiment path by default')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    source, out = args.source_dir.resolve(), args.output_dir.resolve()
    project = args.project_root.resolve() if args.project_root else source.parents[2]
    if out == source or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Report outputs must be disjoint from the frozen experiment')
    if not args.check_only and out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError('Use a fresh empty report directory')
    before = verify_artifact_manifest(source)
    checked = {}
    model_audit, generator = audit_frozen_models(source, project, checked)
    generation_before = verify_artifact_manifest(generator)
    generation = read(generator / 'generation_manifest_before.json')
    if generation['new_trajectories_generated'] or generation['methods_evaluated']:
        raise ValueError('SCM generation was not frozen before generating new states')
    if generation['root_freeze_lock_sha256'] != sha(source / 'before_generation_lock.json'):
        raise ValueError('SCM generation and evaluation use different root locks')
    verify_records(generation['files'], project, checked)
    completion = read(generator / 'completion.json')
    if completion['status'] != 'completed' or completion['models_fitted'] != 0 or completion['method_scores_computed']:
        raise ValueError('SCM source generation is incomplete or fitted/evaluated methods')
    independence = read(generator / 'seed_independence.json')
    old_seeds = load(generator / 'old_seed_inventory.npz')['run_seeds']
    reconstructed_old = set()
    verify_records(independence['old_source_files'], project, checked)
    for record in independence['old_source_files']:
        path = resolve_record_path(record['path'], project)
        with np.load(path, allow_pickle=False) as raw:
            for key, count in record['seed_array_counts'].items():
                if len(raw[key]) != count or raw[key].dtype.kind not in 'iu' or raw[key].ndim != 1:
                    raise ValueError('Old SCM seed inventory does not match its source arrays')
                reconstructed_old.update(map(int, raw[key]))
    np.testing.assert_array_equal(old_seeds, np.array(sorted(reconstructed_old), dtype=np.uint64))
    if not independence['passed'] or not all(independence['checks'].values()):
        raise ValueError('SCM seed disjointness audit was not successful')
    original_scm = read(source / 'scm/summary.json')
    entries = original_scm['conditions']
    if {(r['graph_seed'], r['quality']) for r in entries} != {(s, q) for s in GRAPH_SEEDS for q in ('clean', 'perturbed')} or len(entries) != 6:
        raise ValueError('SCM condition set differs from the predefined six')
    conditions, state_rows, metric_rows, comparison_rows, bootstrap = [], [], [], [], {}
    source_audits, oracle_audits, seen_seeds, all_mask_seeds = {}, [], set(map(int, old_seeds)), set()
    graph_sources = {}
    for seed in GRAPH_SEEDS:
        folder = source / 'scm' / f'seed_{seed}'
        raw = load(folder / 'original_state_sources.npz')
        generator_raw = load(generator / f'seed_{seed}/independent_state_sources.npz')
        if raw.keys() != generator_raw.keys():
            raise ValueError('SCM source copy fields differ')
        for key in raw:
            np.testing.assert_array_equal(raw[key], generator_raw[key])
        source_audits[seed] = audit_scm_sources(raw, seed, seen_seeds)
        seen_seeds.update(map(int, raw['run_seeds']))
        if all_mask_seeds & set(map(int, raw['mask_seeds'])):
            raise ValueError('SCM mask RNG seeds repeat across graphs')
        all_mask_seeds.update(map(int, raw['mask_seeds']))
        graph_sources[seed] = raw
    if all_mask_seeds & seen_seeds:
        raise ValueError('SCM mask seeds overlap any old or new trajectory seed')
    for entry in sorted(entries, key=lambda r: (r['graph_seed'], r['quality'])):
        seed, quality = int(entry['graph_seed']), entry['quality']
        folder = source / 'scm' / f'seed_{seed}'
        arrays = load(folder / f'state_results_{quality}.npz')
        audit_scm_observations(arrays, graph_sources[seed])
        oracle_audits.append({'graph_seed': seed, **audit_oracle(generator / f'seed_{seed}', quality, arrays)})
        values, descriptive, raw_rows = base.scm_raw(arrays)
        draws = load(folder / f'bootstrap_{quality}.npz')
        original_pairs = read(folder / f'paired_bootstrap_{quality}.json')
        subseed = seed_from(BOOTSTRAP_SEED, seed)
        if original_pairs['seed'] != BOOTSTRAP_SEED or original_pairs['graph_substream_seed'] != subseed:
            raise ValueError('SCM bootstrap substream metadata differs')
        verify_saved_seed_stream(draws, graph_sources[seed]['y'], subseed)
        bootstrap[(seed, quality)] = draws
        if quality == 'perturbed':
            np.testing.assert_array_equal(draws['sampled_source_rows'], bootstrap[(seed, 'clean')]['sampled_source_rows'])
        summary, comparisons = base.scm_intervals(values, arrays, draws,
            read(folder / f'summary_{quality}.json'), original_pairs)
        tree(summary, entry['summary'], 'Top-level SCM confirmation summary')
        tree(comparisons, entry['bootstrap']['comparisons'], 'Top-level SCM confirmation paired summary')
        conditions.append({'graph_seed': seed, 'quality': quality, 'source_runs': 320, 'states': len(arrays['mask']),
            'stop_allowed_states': int(arrays['stop_allowed'].sum()), 'summary': summary, 'comparisons': comparisons, 'descriptive': descriptive})
        state_rows.extend({'graph_seed': seed, 'quality': quality, **r} for r in raw_rows)
        for method, metrics in summary.items():
            for metric, value in metrics.items():
                if metric != 'alpha':
                    metric_rows.append({'graph_seed': seed, 'quality': quality, 'method': method, 'metric': metric,
                        'mean': value['mean'], 'ci95_low': value['ci95'][0], 'ci95_high': value['ci95'][1], 'valid_states': value['valid_states']})
        for comparator, metrics in comparisons.items():
            for metric, value in metrics.items():
                comparison_rows.append({'graph_seed': seed, 'quality': quality, 'comparator': comparator, 'metric': metric,
                    'joint_minus_comparator': value['mean'], 'ci95_low': value['ci95'][0], 'ci95_high': value['ci95'][1]})
    macro, macro_draws = perturbed_macro(conditions, bootstrap)
    expected_macro = read(source / 'scm/macro_perturbed.json')
    expected_macro_draws = load(source / 'scm/macro_perturbed_draws.npz')
    for field in ('summary', 'comparisons'):
        tree(macro[field], expected_macro[field], 'Predefined perturbed macro ' + field)
        tree(macro[field], original_scm['macro_perturbed'][field], 'Top-level predefined macro ' + field)
    if macro_draws.keys() != expected_macro_draws.keys():
        raise ValueError('Unexpected macro bootstrap metrics')
    for key, value in macro_draws.items():
        close(value, expected_macro_draws[key], 'Predefined macro bootstrap distribution')
    folder = source / 'tep/confirmation'
    rolls = {method: load(folder / (method + '.npz')) for method in METHODS}
    tep_audit = audit_tep_sources(folder, project, rolls, checked)
    tep_draws = load(folder / 'paired_bootstrap_draws.npz')
    verify_saved_seed_stream(tep_draws, rolls[PRIMARY]['ys'], BOOTSTRAP_SEED)
    tep, curves, paired, validated = tep_metrics(rolls, tep_draws, read(folder / 'summary.json'), read(folder / 'paired_bootstrap.json'))
    old_curves = {(r['method'], r['budget']): r for r in read(folder / 'metrics_full.json')}
    if len(old_curves) != len(curves):
        raise ValueError('Missing or duplicate TEP budget curves')
    for row in curves:
        expected = old_curves[(row['method'], row['budget'])]
        if expected['split'] != 'confirmation':
            raise ValueError('New TEP samples mislabeled as development validation')
        for key in ('n', 'bac', 'accuracy', 'nll'):
            close(row[key], expected[key], 'All-budget TEP confirmation metrics')
    stop_draws = load(folder / 'stopping_bootstrap_draws.npz')
    np.testing.assert_array_equal(stop_draws['sampled_source_rows'], tep_draws['sampled_source_rows'])
    stopping, stop_pairs, stop_rows = base.tep_stopping(rolls, validated, stop_draws,
        load(folder / 'stopping_per_run.npz'), read(folder / 'stopping_summary.json'))
    behavior = []
    for method, roll in rolls.items():
        alpha = roll['mixture_alpha_0_to_15']
        finite = alpha[np.isfinite(alpha)]
        behavior.append({'method': method, 'alpha_mean': float(finite.mean()) if len(finite) else None,
            'alpha_max': float(finite.max()) if len(finite) else None,
            'same_first16_path_fraction_as_q': float(np.all(roll['paths'][:, :16] == rolls['q']['paths'][:, :16], axis=1).mean())})
    path_accounting, path_rows, path_steps = stopping_path_accounting(rolls, read(folder / 'source_rows.json'))
    audits = {'models': model_audit, 'scm_sources': source_audits, 'scm_oracle_numerical_audits': oracle_audits, 'tep': tep_audit}
    checks = {'scope': 'independent_run_confirmation; fixed graphs, training sets and fitted models',
        'frozen_models_and_prior_fit_verified': True, 'scm_unique_new_source_runs': 960, 'scm_conditions': 6,
        'scm_condition_states': 3840, 'scm_state_method_rows': len(state_rows), 'scm_all_metrics_and_bootstrap_recomputed': True,
        'scm_perturbed_macro_all_distributions_recomputed': True, 'scm_quality_bootstrap_paired_and_graph_substreams_independent': True,
        'tep_requested_runs': 560, 'tep_included_runs': tep_audit['included_runs'], 'tep_methods': len(rolls),
        'tep_budget_rows': len(curves), 'tep_all_trajectory_metrics_and_bootstrap_recomputed': True,
        'stopping_policies': len(stopping), 'own_cost_matching_exact_in_every_draw': True,
        'stop_analysis_descriptive_only': True}
    if not args.check_only:
        out.mkdir(parents=True, exist_ok=True)
        dump(out / 'input_audits.json', audits)
        dump(out / 'recomputed_summary.json', {'scope': checks['scope'], 'primary': PRIMARY,
            'scm_conditions': conditions, 'scm_perturbed_macro': macro,
            'tep_confirmation': {'metrics': tep, 'comparisons': paired, 'stopping': stopping,
                'stopping_comparisons': stop_pairs, 'policy_behavior_descriptive': behavior, 'stopping_path_accounting': path_accounting}})
        base.csv_write(out / 'scm_state_metrics.csv', state_rows)
        base.csv_write(out / 'scm_metrics.csv', metric_rows)
        base.csv_write(out / 'scm_paired_differences.csv', comparison_rows)
        base.csv_write(out / 'scm_perturbed_macro.csv', [
            {'kind': kind, 'method': method, 'metric': metric, 'mean': item['mean'], 'ci95_low': item['ci95'][0], 'ci95_high': item['ci95'][1],
             'predefined_macro_endpoint': metric in ('candidate_rmse', 'selection_regret')}
            for kind, collection in (('absolute', macro['summary']), ('joint_minus_comparator', macro['comparisons']))
            for method, metrics in collection.items() for metric, item in metrics.items()])
        base.csv_write(out / 'tep_budget_metrics.csv', curves)
        base.csv_write(out / 'tep_endpoint_metrics.csv', [{'method': method, 'metric': metric, 'mean': item['mean'],
            'ci95_low': item['ci95'][0], 'ci95_high': item['ci95'][1]} for method, metrics in tep.items() for metric, item in metrics.items()])
        base.csv_write(out / 'tep_paired_differences.csv', [{'comparator': method, 'metric': metric,
            'joint_minus_comparator': item['mean'], 'ci95_low': item['ci95'][0], 'ci95_high': item['ci95'][1]}
            for method, metrics in paired.items() for metric, item in metrics.items()])
        base.csv_write(out / 'tep_stopping_per_run.csv', stop_rows)
        base.csv_write(out / 'tep_policy_behavior.csv', behavior)
        dump(out / 'stopping_path_accounting.json', path_accounting)
        base.csv_write(out / 'stopping_path_per_run.csv', path_rows)
        base.csv_write(out / 'stopping_path_by_fault.csv', path_accounting['by_fault'])
        if path_steps:
            base.csv_write(out / 'stopping_additional_steps.csv', path_steps)
        else:
            (out / 'stopping_additional_steps.csv').write_text('source_row,fault_id,run_id,source_seed,observed_budget_before_read,selected_channel_zero_based,predicted_gain_on_joint_path,realized_label_logscore_increment_on_joint_path,label_log_probability_before,label_log_probability_after\n', encoding='utf-8-sig')
        report(out, conditions, macro, tep, paired, stopping, behavior, audits, path_accounting)
        figures(out, conditions, macro, curves, stopping)
    after, generation_after = base.manifest(source), base.manifest(generator)
    for path, entry in checked.items():
        if sha(path) != entry['sha256'] or Path(path).stat().st_size != entry['bytes']:
            raise RuntimeError('External frozen source changed during reporting: ' + path)
    checks['source_files_unchanged'] = before == after and generation_before == generation_after
    if not checks['source_files_unchanged']:
        raise RuntimeError('Frozen source artifacts changed during reporting')
    if not args.check_only:
        dump(out / 'source_manifest_before.json', {'experiment': before, 'scm_generation': generation_before, 'external': checked})
        dump(out / 'source_manifest_after.json', {'experiment': after, 'scm_generation': generation_after, 'external': checked})
        dump(out / 'external_source_manifest.json', {'files': [{'path': p, **entry} for p, entry in checked.items()]})
        dump(out / 'checks.json', checks)
        dump(out / 'completion.json', {'completed_utc': datetime.now(timezone.utc).isoformat(), 'checks_passed': True,
            'source_dir': str(source), 'script_sha256': sha(__file__), 'independent_helper_sha256': sha(base.__file__), 'figure_count': 4})
        dump(out / 'artifact_sha256.json', base.manifest(out))
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == '__main__':
    main()
