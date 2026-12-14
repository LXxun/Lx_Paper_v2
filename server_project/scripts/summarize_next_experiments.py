#!/usr/bin/env python3
"""Read completed next-stage results; write only a new summary directory.

Requires NumPy and Matplotlib only. No training, torch/scipy import, parameter
selection, significance test, or mutation of existing experiment artifacts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SEEDS = [11, 23, 47]
BUDGETS = [0, 1, 2, 4, 8, 16, 32, 41]
METRICS = ['balanced_accuracy_observed_classes', 'macro_f1_observed_classes', 'nll_all_28_classes']
PATHS = {'diagnostic': 'outputs/diagnostic_v2', 'baseline': 'outputs/pilot_v1/tep',
         'mlp': 'outputs/tep_mlp_v1', 'data': 'data/tep/mode1_minimal_v1'}
OUTPUT = 'outputs/next_experiments_report'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Required completed result is missing: {path}')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, message, atol=1e-9):
    require(np.isfinite([a, b]).all() and np.isclose(a, b, atol=atol, rtol=1e-10), f'{message}: {a} != {b}')


def write_csv(path, rows):
    require(bool(rows), f'Empty output table: {path}')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def indexed(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        require(key not in result, f'Duplicate result key: {key}')
        result[key] = row
    return result


class SourceReader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.fingerprints = {}

    def track(self, path):
        path = Path(path).resolve()
        require(path.is_relative_to(self.root), f'Input leaves project: {path}')
        require(path.is_file(), f'Missing source: {path}')
        key = path.relative_to(self.root).as_posix()
        current = {'sha256': sha(path), 'bytes': path.stat().st_size}
        if key in self.fingerprints:
            require(self.fingerprints[key] == current, f'Input changed while reporting: {key}')
        self.fingerprints[key] = current
        return current

    def json(self, path, checksum_map=None, relative_name=None):
        fingerprint = self.track(path)
        if checksum_map is not None:
            expected = checksum_map.get(relative_name or Path(path).name)
            if isinstance(expected, dict):
                expected = expected.get('sha256')
            require(expected == fingerprint['sha256'], f'Artifact hash mismatch or absent: {path}')
        return read_json(path)

    def unchanged(self):
        for key, old in list(self.fingerprints.items()):
            self.track(self.root / key)


def validate_metric(row, expected_counts):
    split = row['split']
    counts = np.asarray(expected_counts[split], dtype=int)
    require(int(row['n']) == int(counts.sum()), f'Metric sample count mismatch: {split}')
    require(int(row['classes_with_truth_support']) == int(np.count_nonzero(counts)), 'Metric class coverage mismatch')
    require(row['is_complete_28_class_evaluation'] == bool(np.all(counts > 0)), 'Metric full-class flag mismatch')
    per_class = row['per_class']
    require(len(per_class) == 28, 'Missing class metrics')
    require([int(r['fault_id']) for r in per_class] == list(range(1, 29)), 'Class metric ordering mismatch')
    require([int(r['support']) for r in per_class] == counts.tolist(), 'Class supports differ from source data')
    cm = np.asarray(row['confusion_matrix'], dtype=int)
    require(cm.shape == (28, 28) and np.all(cm >= 0) and np.array_equal(cm.sum(axis=1), counts), 'Invalid confusion matrix')
    covered = counts > 0
    recall = np.divide(np.diag(cm), counts, out=np.zeros(28, dtype=float), where=covered)
    denom = cm.sum(axis=0) + counts
    f1 = np.divide(2 * np.diag(cm), denom, out=np.zeros(28, dtype=float), where=denom > 0)
    close(row['balanced_accuracy_observed_classes'], float(recall[covered].mean()), 'BAC recomputation')
    close(row['macro_f1_observed_classes'], float(f1[covered].mean()), 'macro-F1 recomputation')
    close(row['macro_f1_fixed_28_zero_for_unsupported'], float(f1.mean()), 'fixed-28 F1 recomputation')
    close(row['accuracy'], float(np.trace(cm) / counts.sum()), 'Accuracy recomputation')
    require(np.isfinite(row['nll_all_28_classes']) and row['nll_all_28_classes'] >= 0, 'Invalid NLL')


def load_sources(root):
    reader = SourceReader(root)
    dirs = {k: reader.root / v for k, v in PATHS.items()}
    # Presence and completion gates run before any output directory is created.
    diag_manifest = reader.json(dirs['diagnostic'] / 'artifact_manifest.json')['files']
    dc = reader.json(dirs['diagnostic'] / 'completion.json', diag_manifest)
    require(dc.get('complete') is True and dc.get('conditions') == 6, 'SCM diagnostic is incomplete')
    diagnostic = reader.json(dirs['diagnostic'] / 'metrics.json', diag_manifest)
    checks = reader.json(dirs['diagnostic'] / 'checks.json', diag_manifest)
    config = reader.json(dirs['diagnostic'] / 'frozen_config.json', diag_manifest)
    require(checks.get('integrity_passed') is True and checks.get('conditions_complete') is True, 'SCM diagnostic integrity failed')
    require(checks.get('inputs_unchanged') is True and checks.get('scripts_unchanged_during_run') is True, 'SCM provenance checks failed')
    require(config['seeds'] == SEEDS and set(config['scenarios']) == {'clean', 'perturbed'}, 'Unexpected diagnostic grid')
    di = indexed(diagnostic['all_conditions'], ['seed', 'scenario'])
    require(set(di) == {(s, q) for s in SEEDS for q in ['clean', 'perturbed']}, 'Missing one of six diagnostic groups')
    require(diagnostic['correlations_are_descriptive_no_p_values_or_CI'] is True, 'Diagnostic descriptive scope absent')
    for condition in di.values():
        require(condition['initial_primary_associations']['channel_count'] == 12, 'Unexpected diagnostic channel count')
        require({c['name'] for c in condition['contexts']} == {'initial', 'observed_0', 'observed_0_1'}, 'Diagnostic contexts incomplete')
    require(dc['independent_runs'] == diagnostic['independent_run_count'] == checks['independent_run_count'] == 960, 'Diagnostic run count mismatch')

    b_hash = reader.json(dirs['baseline'] / 'checksums_sha256.json')
    bs = reader.json(dirs['baseline'] / 'summary.json', b_hash)
    require(bs.get('status') == 'completed' and bs.get('input_audit_passed') is True, 'TEP baseline is incomplete')
    bp = reader.json(dirs['baseline'] / 'protocol_frozen_before_evaluation.json', b_hash)
    ba = reader.json(dirs['baseline'] / 'input_audit.json', b_hash)
    br = reader.json(dirs['baseline'] / 'metrics_full.json', b_hash)
    random_means = reader.json(dirs['baseline'] / 'random_path_means.json', b_hash)
    require(ba.get('passed') is True, 'TEP baseline input audit failed')
    require(bs['protocol_sha256'] == sha(dirs['baseline'] / 'protocol_frozen_before_evaluation.json'), 'Baseline frozen protocol mismatch')

    m_hash = reader.json(dirs['mlp'] / 'checksums_sha256.json')
    ms = reader.json(dirs['mlp'] / 'summary.json', m_hash)
    require(ms.get('status') == 'completed' and ms.get('input_audit_passed') is True, 'MLP is incomplete')
    mp = reader.json(dirs['mlp'] / 'protocol_frozen_before_training.json', m_hash)
    ma = reader.json(dirs['mlp'] / 'input_audit.json', m_hash)
    mr = reader.json(dirs['mlp'] / 'metrics_full.json', m_hash)
    mlp_aggregate = reader.json(dirs['mlp'] / 'aggregate_three_seeds.json', m_hash)
    lock = reader.json(dirs['mlp'] / 'selection_lock_before_test.json', m_hash)
    require(ma.get('passed') is True and ms['training_seeds'] == SEEDS, 'MLP seed/audit gate failed')
    require(lock.get('all_three_checkpoints_selected_before_any_test_prediction') is True, 'MLP test selection lock absent')
    require(ms['protocol_sha256'] == lock['protocol_sha256'] == sha(dirs['mlp'] / 'protocol_frozen_before_training.json'), 'MLP protocol lock mismatch')
    require(sorted(r['seed'] for r in ms['selected_models']) == SEEDS and sorted(r['seed'] for r in ms['test_evaluation_receipts']) == SEEDS, 'MLP seed results incomplete')
    require(all(r['test_passes'] == 1 and r['checkpoint_chosen_without_test_metric'] is True for r in ms['test_evaluation_receipts']), 'MLP one-pass/test-selection check failed')
    require(ms['selected_models'] == lock['selected_models'], 'MLP selected models changed after lock')
    require(bp['input_fingerprint'] == mp['inputs'], 'Classical and neural baselines used different inputs')
    for name, expected in bp['input_fingerprint'].items():
        require(reader.track(dirs['data'] / name) == expected, f'Data differs from frozen evaluation fingerprint: {name}')
    ds = reader.json(dirs['data'] / 'extraction_summary.json')
    dp = reader.json(dirs['data'] / 'protocol_frozen_before_extraction.json')
    require(ds['records_requested'] == ds['records_manifest'] == 1680 and ds['all_requested_runs_accounted_for'] is True, 'TEP 1680-position extraction incomplete')
    require(dp['fault_ids'] == list(range(1, 29)) and dp['requested_run_ids_per_fault'] == list(range(1, 61)), 'TEP sampling protocol differs')
    records = [json.loads(line) for line in (dirs['data'] / 'run_manifest.jsonl').read_text(encoding='utf-8').splitlines() if line]
    require(len(records) == 1680 and {(r['fault_id'], r['run_id']) for r in records} == {(f, r) for f in range(1, 29) for r in range(1, 61)}, 'TEP source grid mismatch')
    require(all(r['status'] in ['included', 'excluded'] and r['split'] in ['train', 'validation', 'test'] for r in records), 'Unexpected inclusion/split state')
    included = [r for r in records if r['status'] == 'included']
    excluded = [r for r in records if r['status'] == 'excluded']
    require(len(included) == ds['included'] and len(excluded) == ds['excluded'], 'TEP inclusion count mismatch')
    counts = {s: [sum(r['status'] == 'included' and r['split'] == s and r['fault_id'] == f for r in records)
                  for f in range(1, 29)] for s in ['train', 'validation', 'test']}
    require(min(counts['train']) > 0, 'Training has missing fault classes')
    require(counts == ba['class_counts'] == ma['class_counts'], 'Class coverage differs across source/classical/MLP artifacts')
    seed_split = {}
    for r in records:
        require(r['seed'] not in seed_split or seed_split[r['seed']] == r['split'], 'True seed crosses data splits')
        seed_split[r['seed']] = r['split']
    require(ds['seed_cross_partition_violations'] == 0, 'Extraction reports seed leakage')
    with np.load(dirs['data'] / 'baseline_arrays.npz', allow_pickle=False) as arrays:
        require(arrays['X'].shape == (len(included), 41), 'Feature array size mismatch')
        for name, expected in [('y', [r['fault_id'] - 1 for r in included]), ('seed', [r['seed'] for r in included]),
                               ('run_id', [r['run_id'] for r in included]), ('split', [r['split'] for r in included])]:
            require(np.array_equal(arrays[name], np.asarray(expected)), f'Feature row provenance mismatch: {name}')
    bi = indexed(br, ['split', 'method', 'budget'])
    policies = [f'random_{s}' for s in SEEDS] + ['fisher_fixed', 'posterior_mean_separation']
    expected_b = {(s, p, b) for s in ['validation', 'test'] for p in policies for b in BUDGETS}
    expected_b |= {(s, p, 41) for s in ['validation', 'test'] for p in ['gaussian_full_reference', 'logistic_full_reference']}
    require(set(bi) == expected_b, 'Classical baseline grid is incomplete')
    mi = indexed(mr, ['split', 'seed'])
    require(set(mi) == {(s, seed) for s in ['validation', 'test'] for seed in SEEDS}, 'MLP three-seed grid is incomplete')
    for row in br + mr:
        validate_metric(row, counts)
    for split in ['validation', 'test']:
        reference = bi[(split, 'gaussian_full_reference', 41)]
        for policy in policies:
            for metric in METRICS:
                close(bi[(split, policy, 41)][metric], reference[metric], 'Shared all-feature Gaussian prediction')
    ri = indexed(random_means, ['split', 'budget'])
    require(set(ri) == {(s, b) for s in ['validation', 'test'] for b in BUDGETS}, 'Random averages incomplete')
    for (split, budget), row in ri.items():
        require(row['number_of_paths'] == 3, 'Random path count differs')
        for metric in METRICS:
            close(row[metric], np.mean([bi[(split, f'random_{seed}', budget)][metric] for seed in SEEDS]), 'Random mean readback')
    ag = indexed(mlp_aggregate, ['split'])
    require(set(ag) == {('validation',), ('test',)}, 'MLP aggregates incomplete')
    for split in ['validation', 'test']:
        require(ag[(split,)]['seeds'] == SEEDS, 'MLP aggregated seed set differs')
        for metric in METRICS:
            values = [mi[(split, seed)][metric] for seed in SEEDS]
            close(ag[(split,)]['metrics'][metric]['mean'], np.mean(values), 'MLP seed mean')
            close(ag[(split,)]['metrics'][metric]['sample_sd'], np.std(values, ddof=1), 'MLP sample SD')
    for selected in ms['selected_models']:
        require(1 <= selected['selected_epoch'] <= selected['epochs_run'] <= 100, 'Invalid MLP epoch count')
        require(selected['training_and_validation_wall_seconds'] >= 0, 'Invalid MLP timing')
        checkpoint = dirs['mlp'] / f'seed_{selected["seed"]}' / 'best_validation_checkpoint.pt'
        require(reader.track(checkpoint)['sha256'] == selected['checkpoint_sha256'], 'MLP checkpoint differs from selected artifact')
    reader.unchanged()
    return {'reader': reader, 'dirs': dirs, 'diagnostic': diagnostic, 'diag_index': di, 'diag_completion': dc,
            'diag_checks': checks, 'baseline_summary': bs, 'baseline_rows': br, 'baseline_index': bi,
            'mlp_summary': ms, 'mlp_rows': mr, 'mlp_index': mi, 'data_summary': ds, 'records': records,
            'class_counts': counts, 'excluded': excluded, 'included': included}


def unified_rows(data):
    rows = []
    def append(source, method, kind, replicate_id, count, values):
        rows.append({'split': source['split'], 'method': method, 'budget': int(source['budget']),
                     'summary_kind': kind, 'replicate_id': replicate_id, 'replicate_count': count,
                     'n_examples_per_replicate': source['n'], 'classes_with_truth_support': source['classes_with_truth_support'],
                     'full_28_class_coverage': source['is_complete_28_class_evaluation'],
                     'balanced_accuracy': values[0][0], 'balanced_accuracy_sample_sd': values[0][1],
                     'macro_f1_observed_classes': values[1][0], 'macro_f1_sample_sd': values[1][1],
                     'nll_all_28_classes': values[2][0], 'nll_sample_sd': values[2][1]})
    for r in data['baseline_rows']:
        append(r, r['method'], 'single_fixed_path_or_fit', '', 1, [(r[m], '') for m in METRICS])
    for r in data['mlp_rows']:
        append(r, 'mlp_full_capacity_reference', 'individual_model_seed', r['seed'], 1, [(r[m], '') for m in METRICS])
    for split in ['validation', 'test']:
        for budget in BUDGETS:
            selected = [data['baseline_index'][(split, f'random_{s}', budget)] for s in SEEDS]
            append(selected[0], 'random_three_paths_mean', 'mean_over_random_paths', '11;23;47', 3,
                   [(float(np.mean([r[m] for r in selected])), float(np.std([r[m] for r in selected], ddof=1))) for m in METRICS])
        selected = [data['mlp_index'][(split, s)] for s in SEEDS]
        append(selected[0], 'mlp_three_training_seeds_mean', 'mean_over_model_initializations', '11;23;47', 3,
               [(float(np.mean([r[m] for r in selected])), float(np.std([r[m] for r in selected], ddof=1))) for m in METRICS])
    return rows


def diagnostic_rows(data):
    rows = []
    for quality in ['clean', 'perturbed']:
        for seed in SEEDS:
            association = data['diag_index'][(seed, quality)]['initial_primary_associations']
            row = {'seed': seed, 'scenario': quality, 'channel_count': association['channel_count']}
            for name, key in [('raw_B_mix', 'U_vs_B_mix'), ('scaled_B_mix_auxiliary', 'U_vs_B_mix_scaled_auxiliary'),
                              ('raw_NLL', 'U_vs_NLL'), ('standardized_NLL_auxiliary', 'U_vs_NLL_standardized_auxiliary')]:
                for kind in ['pearson', 'spearman']:
                    item = association[key][kind]
                    require(int(item['n']) <= 12, 'Invalid diagnostic correlation sample size')
                    if item['value'] is not None:
                        require(np.isfinite(item['value']) and abs(item['value']) <= 1 + 1e-10, 'Invalid correlation')
                    row[f'U_vs_{name}_{kind}'] = '' if item['value'] is None else item['value']
                    row[f'{name}_{kind}_finite_pairs'] = item['n']
                    row[f'{name}_{kind}_undefined_reason'] = item['undefined_reason'] or ''
            rows.append(row)
    return rows


def make_figures(out, rows, full_coverage):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12,
                         'axes.labelsize': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    ri = indexed([r for r in rows if r['split'] == 'test' and r['method'] in
                  ['random_three_paths_mean', 'fisher_fixed', 'posterior_mean_separation',
                   'gaussian_full_reference', 'logistic_full_reference', 'mlp_three_training_seeds_mean']], ['method', 'budget'])
    caption_scope = 'All 28 classes represented' if full_coverage else 'BAC uses only classes represented in test data'
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    styles = [('random_three_paths_mean', 'Random (3-path mean)', '#777777', 'o'),
              ('fisher_fixed', 'Train Fisher ranking', '#0072B2', 's'),
              ('posterior_mean_separation', 'Posterior mean separation', '#D55E00', '^')]
    for method, label, color, marker in styles:
        ax.plot(BUDGETS, [ri[(method, b)]['balanced_accuracy'] for b in BUDGETS],
                label=label, color=color, marker=marker, markersize=4.5, linewidth=1.8)
    ax.set(xlabel='Acquired measurement channels', ylabel='Balanced accuracy',
           title='TEP Mode 1: fixed-window budget baselines', xlim=(-0.8, 42), ylim=(0, 1.02))
    ax.set_xticks(BUDGETS)
    ax.grid(axis='y', alpha=0.22)
    ax.legend(frameon=False, loc='best', fontsize=9)
    fig.text(0.5, 0.015, f'{caption_scope}. Fixed split; no confidence bands. Mean features from [30,35) h.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'tep_budget_bac.{extension}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    methods = ['gaussian_full_reference', 'logistic_full_reference', 'mlp_three_training_seeds_mean']
    full = [ri[(m, 41)] for m in methods]
    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    ax.bar(np.arange(3), [r['balanced_accuracy'] for r in full], color=['#777777', '#0072B2', '#009E73'], width=.58)
    ax.errorbar([2], [full[2]['balanced_accuracy']], yerr=[full[2]['balanced_accuracy_sample_sd']],
                color='black', fmt='none', capsize=5, linewidth=1.5)
    for i, r in enumerate(full):
        label = f'{r["balanced_accuracy"]:.3f}'
        if i == 2:
            label += f' ± {r["balanced_accuracy_sample_sd"]:.3f}'
        label_height = r['balanced_accuracy'] + (r['balanced_accuracy_sample_sd'] if i == 2 else 0) + .025
        ax.text(i, min(1.055, label_height), label, ha='center', va='bottom', fontsize=10)
    ax.set_xticks(np.arange(3), ['Gaussian\n(one fit)', 'Logistic\n(one fit)', 'MLP\n(3 seeds)'])
    ax.set(ylabel='Balanced accuracy', title='TEP Mode 1: all 41 measurements', ylim=(0, 1.08))
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.text(.5, .015, 'MLP: mean ± sample SD across three fixed training seeds; SD is not a confidence interval.\n'
             'Gaussian/logistic: one fit each; no replicate SD. ' + caption_scope + '.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .075, 1, 1))
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'tep_full_feature_bac.{extension}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(str(v).replace('|', '/') for v in row) + ' |' for row in rows])


def fmt(value, digits=3):
    return '不可定义' if value is None or value == '' else f'{float(value):.{digits}f}'


def report_text(data, unified, diag_rows):
    ds, counts = data['data_summary'], data['class_counts']
    ui = indexed([r for r in unified if r['split'] == 'test' and r['method'] in
                  ['random_three_paths_mean', 'fisher_fixed', 'posterior_mean_separation',
                   'gaussian_full_reference', 'logistic_full_reference', 'mlp_three_training_seeds_mean']], ['method', 'budget'])
    coverage = []
    for split in ['train', 'validation', 'test']:
        missing = [i + 1 for i, n in enumerate(counts[split]) if n == 0]
        coverage.append([split, sum(counts[split]), sum(n > 0 for n in counts[split]),
                         f'{min(counts[split])}–{max(counts[split])}', ','.join(map(str, missing)) or '无'])
    full_rows = []
    for name, method in [('Gaussian', 'gaussian_full_reference'), ('Logistic', 'logistic_full_reference'),
                         ('MLP（三 seed）', 'mlp_three_training_seeds_mean')]:
        r = ui[(method, 41)]
        is_mean = r['replicate_count'] == 3
        display = []
        for mean, sd in [('balanced_accuracy', 'balanced_accuracy_sample_sd'),
                         ('macro_f1_observed_classes', 'macro_f1_sample_sd'), ('nll_all_28_classes', 'nll_sample_sd')]:
            display.append(fmt(r[mean]) + (' ± ' + fmt(r[sd]) if is_mean else '（单次拟合）'))
        full_rows.append([name] + display)
    mlp = data['mlp_summary']
    times = {r['seed']: r for r in mlp['test_evaluation_receipts']}
    epoch_rows = [[r['seed'], f'{r["selected_epoch"]}/{r["epochs_run"]}',
                   fmt(r['best_validation_nll']), fmt(r['training_and_validation_wall_seconds'], 2),
                   fmt(times[r['seed']]['test_inference_wall_seconds'], 4),
                   fmt(r['cuda_peak_allocated_bytes'] / 1024**2, 1)] for r in mlp['selected_models']]
    perturbed = [r for r in diag_rows if r['scenario'] == 'perturbed']
    raw_nll = '/'.join(fmt(r['U_vs_raw_NLL_spearman']) for r in perturbed)
    std_nll = '/'.join(fmt(r['U_vs_standardized_NLL_auxiliary_spearman']) for r in perturbed)
    positive_bias_association = all(r['U_vs_raw_B_mix_spearman'] != '' and r['U_vs_raw_B_mix_spearman'] > 0 for r in perturbed)
    association_note = ('扰动先验下三组 U–B_mix 的 Spearman 均为正，支持本设置中分歧与均值偏差相关这一描述。'
                        if positive_bias_association else '各组关联按原始结果逐项保留，不筛选方向一致的种子。')
    exclusions = dict(Counter(r['reason'] for r in data['excluded']))
    warnings = data['diag_checks'].get('numerical_bound_warning_count', 0)
    lines = ['# 下一步实验综合报告', '',
             '本报告仅读取已完成的独立 SCM 诊断、TEP 基础基线和 GPU MLP 参照。全部固定种子与尺度口径均保留，没有新增训练、调参或显著性检验。', '',
             f'**TEP 数据：请求 {ds["records_requested"]} 个运行位置，纳入 {ds["included"]} 条，隔离 {ds["excluded"]} 条。** '
             '仍为 Mode1、100% 幅度、已知故障发生条件下的类别诊断；输入是 [30,35) 小时的 41 通道均值。', '',
             table(['分区', '纳入条数', '有支持类别/28', '每类条数范围', '缺失类别 ID'], coverage), '',
             f'隔离原因：{json.dumps(exclusions, ensure_ascii=False) if exclusions else "无"}。完整逐类数量见 [覆盖表](tep_class_coverage.csv)。'
             '缺窗隔离可能产生选择偏差；BAC 与主要 macro-F1 只在有真实支持的类别上计算，NLL 仍保留全部 28 个候选。', '',
             '## 预算与完整特征参照', '',
             table(['预算', 'Random 三路径均值 BAC', 'Fisher BAC', '后验均值分离 BAC'],
                   [[b] + [fmt(ui[(m, b)]['balanced_accuracy']) for m in
                           ['random_three_paths_mean', 'fisher_fixed', 'posterior_mean_separation']] for b in BUDGETS]), '',
             '![TEP budget BAC](tep_budget_bac.png)', '',
             table(['完整 41 通道模型', 'BAC', 'macro-F1（有支持类）', 'NLL'], full_rows), '',
             '![TEP full feature BAC](tep_full_feature_bac.png)', '',
             'Random 的三个重复是读取路径；MLP 的三个重复是同一数据划分上的训练初始化。均值和样本 SD 不构成独立数据重复或置信区间。'
             'Gaussian/Logistic 只有一次拟合，不虚构重复间 SD。MLP 是更灵活的容量参照，不是理论上限或机制方法。', '',
             '## GPU 训练回执', '',
             f'实际设备：`{mlp["cuda"]["device"]}` / {mlp["cuda"]["name"]}；三次训练串行。'
             f'训练、选择及评测合计 {mlp["elapsed_training_selection_and_evaluation_seconds"]:.2f} 秒。', '',
             table(['模型 seed', '选中轮/实际轮', '选中验证 NLL', '训练+验证/秒', '一次测试推理/秒', '峰值 allocated/MiB'], epoch_rows), '',
             '三个检查点均在测试前由验证 NLL 选定并锁定哈希；每个 seed 只进行一次测试遍历。这里的推理时间是批处理耗时，非工业在线响应延迟。', '',
             '## 独立机制诊断：六组关联并列', '',
             table(['seed', '先验', 'U–原始 B_mix Pearson', 'Spearman', 'U–归一化 B_mix Pearson', 'Spearman'],
                   [[r['seed'], r['scenario'], fmt(r['U_vs_raw_B_mix_pearson']), fmt(r['U_vs_raw_B_mix_spearman']),
                     fmt(r['U_vs_scaled_B_mix_auxiliary_pearson']), fmt(r['U_vs_scaled_B_mix_auxiliary_spearman'])] for r in diag_rows]), '',
             f'每组初始关联使用 12 个通道；诊断共有 {data["diagnostic"]["independent_run_count"]} 条独立运行，clean/perturbed 复用同一运行集合。'
             f'扰动先验下 U–NLL 的 Spearman（seed 11/23/47）为 {raw_nll}，标准化 NLL 后为 {std_nll}。'
             '尺度处理会改变关联，NLL 及其标准化结果都不能直接当成纯机制误差或校准指标。关联也不能证明减去 U 会改善取证收益。', '',
             association_note + '本汇总没有新增检验固定线性惩罚收益的实验，不能据这些关联改写此前方法结论，也不能单凭关联归因于模型分歧迅速消失。', '',
             f'诊断完整性检查通过；数值边界检查为 {data["diag_checks"]["numerical_bounds_passed"]}，告警数 {warnings}。'
             '若存在数值边界告警，相关效用不能解释为精确互信息。上下文后验熵、全部动作与不可定义关联原因保留在原始诊断报告和 CSV；本汇总不作新因果归因。', '',
             '## 文件与使用范围', '',
             '- [统一基线表](unified_baselines.csv)：全部验证/测试预算、三个 Random 路径、三个 MLP seed 及各自聚合。',
             '- [诊断关联表](diagnostic_associations.csv)：原始/归一化 B_mix、原始/标准化 NLL 全部关联与不可定义原因。',
             '- [原始诊断报告](../diagnostic_v2/diagnostic_report_zh.md)：全部上下文后验熵、动作和数值边界。',
             '- 英文科学图同时提供 PNG 和 PDF；报告来源及图表哈希见 `report_manifest.json`。', '',
             '这些结果属于当前固定划分、工况、幅度和窗口表示下的可行性证据。它们不能单独证明机制惩罚有效、真实根因定位、维修效果或跨工况泛化；也没有新增这些方向的统计检验。', '']
    if data['baseline_summary'].get('logistic_warnings'):
        lines.insert(-2, 'Logistic 运行警告：' + '; '.join(data['baseline_summary']['logistic_warnings']))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = root / OUTPUT
    require(not out.exists(), f'Refusing to overwrite an existing report directory: {out}')
    data = load_sources(root)
    unified = unified_rows(data)
    diag = diagnostic_rows(data)
    coverage = [{'fault_id': f, 'train_included': data['class_counts']['train'][f - 1],
                 'validation_included': data['class_counts']['validation'][f - 1],
                 'test_included': data['class_counts']['test'][f - 1],
                 'excluded': sum(r['fault_id'] == f for r in data['excluded'])} for f in range(1, 29)]
    report = report_text(data, unified, diag)
    # Resolve plotting dependency before creating the new directory.
    import matplotlib
    data['reader'].unchanged()
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'unified_baselines.csv', unified)
    write_csv(out / 'diagnostic_associations.csv', diag)
    write_csv(out / 'tep_class_coverage.csv', coverage)
    make_figures(out, unified, min(data['class_counts']['test']) > 0)
    data['reader'].unchanged()
    (out / 'report.md').write_text(report, encoding='utf-8')
    manifest = {'complete': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'three_source_experiments_complete': True, 'source_files_unchanged': True,
                'no_training_tuning_or_new_significance_tests': True,
                'source_files': data['reader'].fingerprints, 'summarizer_sha256': sha(__file__),
                'numpy_version': np.__version__, 'matplotlib_version': matplotlib.__version__,
                'outputs': {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size}
                            for p in sorted(out.iterdir()) if p.is_file()}}
    dump(out / 'report_manifest.json', manifest)
    print(json.dumps({'complete': True, 'report': str(out / 'report.md'),
                      'included_tep_runs': data['data_summary']['included'], 'outputs': list(manifest['outputs'])}, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'REPORT NOT COMPLETED: {error}', file=sys.stderr)
        raise
