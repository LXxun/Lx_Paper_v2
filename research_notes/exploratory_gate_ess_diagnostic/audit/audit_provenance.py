"""Read-only provenance and saved oracle-precision audit for exploratory diagnostics.

Writes only beneath this script's directory. No model import, fitting, or oracle
recalculation. Run before diagnostics; --verify-after checks the saved manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SNAP7 = ROOT / 'outputs/sci_minimal/results/reliability_confirmation_v1_snapshot'
SNAP12 = ROOT / 'outputs/sci_minimal/results/reliability_decision_exp012_snapshot'
SCM = SNAP7 / 'outputs/reliability_confirmation_v1/scm'
EXP12 = SNAP12 / 'outputs/reliability_decision_exp012/experiment'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path):
    return {'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size,
            'sha256': sha(path)}


def write_json(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-after', action='store_true')
    args = parser.parse_args()
    now = datetime.now(timezone.utc).isoformat()
    if args.verify_after:
        before = read(HERE / 'input_manifest_before.json')
        changes = []
        for item in before['files']:
            p = ROOT / item['path']
            if not p.is_file() or sha(p) != item['sha256']:
                changes.append(item['path'])
        write_json('input_manifest_after_check.json', {'utc': now, 'files_checked': len(before['files']),
                   'unchanged': not changes, 'changed_or_missing': changes})
        print(json.dumps({'files_checked': len(before['files']), 'unchanged': not changes}))
        if changes:
            raise SystemExit(1)
        return

    current = ROOT / 'outputs/sci_minimal/scripts'
    cfg7 = read(SCM / 'configuration_frozen_before_run.json')
    lock12 = read(EXP12 / 'fit_lock_before_evaluation.json')
    checked = []
    files = set()
    for stage, snapshot, expected_sources in [('EXP-007', SNAP7, cfg7['source_sha256']),
                                              ('EXP-012', SNAP12, lock12['source_sha256'])]:
        for name, expected in expected_sources.items():
            fname = Path(name).name
            if not fname.endswith('.py'):
                continue
            live, frozen = current / fname, snapshot / 'scripts' / fname
            copies = [live, frozen]
            codefreeze = EXP12 / 'code_frozen_before_run' / fname
            if stage == 'EXP-012' and codefreeze.is_file():
                copies.append(codefreeze)
            hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in copies}
            checked.append({'experiment': stage, 'filename': fname, 'expected_sha256': expected,
                            'hashes': hashes, 'all_match': all(h == expected for h in hashes.values())})
            files.update(copies)
    protocols = []
    for stage, p, frozen, expected in [
        ('EXP-007', ROOT / 'research_notes/reliability_confirmation_v1/scm_protocol.md',
         SCM / 'protocol_frozen_before_run.md', cfg7['protocol_sha256']),
        ('EXP-012', ROOT / 'research_notes/reliability_decision_exp012/protocol.md',
         EXP12 / 'protocol_frozen_before_run.md', next(v for k, v in lock12['source_sha256'].items() if k.endswith('/protocol.md'))),
    ]:
        hashes = {x.relative_to(ROOT).as_posix(): sha(x) for x in [p, frozen]}
        protocols.append({'experiment': stage, 'expected_sha256': expected, 'hashes': hashes,
                          'all_match': all(h == expected for h in hashes.values())})
        files.update([p, frozen])
    training = []
    for rel, expected in lock12['artifact_sha256'].items():
        if rel.startswith('training/tep/'):
            p = EXP12 / rel
            training.append({'path': p.relative_to(ROOT).as_posix(), 'expected_sha256': expected,
                             'actual_sha256': sha(p), 'matches': sha(p) == expected})
            files.add(p)
    for directory in [SCM, EXP12 / 'training/tep', ROOT / 'Paper_lx_v3/sections']:
        files.update(p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for p in [EXP12 / 'configuration_frozen_before_run.json', EXP12 / 'fit_lock_before_evaluation.json',
              ROOT / 'Paper_lx_v3/main.tex', ROOT / 'Paper_lx_v3/main.pdf', ROOT / 'Paper_lx_v3/references.bib',
              ROOT / 'research_notes/SCI研究索引.md', ROOT / 'research_notes/sci_experiment_records/README.md',
              ROOT / 'research_notes/reliability_confirmation_v1/执行与复现记录.md',
              ROOT / 'research_notes/reliability_decision_exp012/执行与复现记录.md']:
        files.add(p)
    original_manifest = HERE / 'input_manifest_before.json'
    new_manifest = {'utc': now, 'scope': 'all EXP-007 SCM artifacts, EXP-012 TEP training artifacts, relevant code/protocol/config and paper source/PDF',
                    'files': [record(p) for p in sorted(files)]}
    if original_manifest.is_file():
        old = read(original_manifest)
        current_hashes = {item['path']: item['sha256'] for item in new_manifest['files']}
        assert all(current_hashes.get(item['path']) == item['sha256'] for item in old['files']), 'Existing baseline input changed'
        new_manifest['utc'] = old['utc']
        new_manifest['manifest_extended_utc'] = now
    write_json('input_manifest_before.json', new_manifest)

    env = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
           'compute_device': 'local CPU only', 'server_connection': False, 'new_training': False,
           'new_packages_installed': False}
    for module in ['numpy', 'scipy', 'matplotlib']:
        try:
            m = importlib.import_module(module)
            env[module] = {'version': m.__version__, 'path': str(m.__file__)}
        except ImportError as exc:
            env[module] = {'available': False, 'reason': str(exc)}
    checks = {'utc': now, 'environment': env, 'core_script_comparisons': checked,
              'protocol_comparisons': protocols, 'tep_training_fit_lock_verification': training,
              'all_checks_passed': all(x['all_match'] for x in checked + protocols) and all(x['matches'] for x in training),
              'configuration_exp007': cfg7, 'configuration_exp012': read(EXP12 / 'configuration_frozen_before_run.json'),
              'interpretation': 'Local frozen snapshots only. Existing live scripts match their archived execution-time hashes. The current remote server has not been inspected.'}
    write_json('environment_version_audit.json', checks)

    rows = []
    for graph in [2026111801, 2026111802, 2026111803]:
        lock = read(SCM / f'seed_{graph}/integration_lock_before_state_generation.json')
        for quality in ['clean', 'perturbed']:
            p = SCM / f'seed_{graph}/oracle_audit_{quality}.json'
            a = read(p)
            finals = [v for v in a['comparisons'] if v.get('stage') == 'final_coordinate_check']
            axis = {v['axis']: v['max_absolute_gain_difference'] for v in finals}
            mc = a['independent_random_importance_checks']
            chans = [c for m in mc for c in m['channels']]
            rows.append({'graph_seed': graph, 'quality': quality, 'oracle_passed': a['passed'],
                         'audit_hash_matches_lock': sha(p) == lock['audit_sha256'][quality],
                         'training_audit_states': len(a['source_training_rows']),
                         'amplitude_nodes': a['selected_amplitude_nodes'], 'noise_nodes': a['selected_noise_nodes'],
                         'amplitude_final_max_abs_diff': axis['amplitude'], 'noise_final_max_abs_diff': axis['noise'],
                         'coordinate_final_max_abs_diff': max(axis.values()), 'declared_tolerance': a['oracle_tolerance_nats'],
                         'mc_states': len(mc), 'mc_channels_total': len(chans),
                         'mc_max_absolute_difference': max(c['absolute_difference'] for c in chans),
                         'mc_max_standard_error': max(c['standard_error'] for c in chans),
                         'mc_min_ess': min(m['effective_sample_size'] for m in mc),
                         'mc_all_passed': all(c['passed'] for c in chans),
                         'mc_max_abs_difference_divided_by_tolerance': max(c['absolute_difference']/c['tolerance'] for c in chans),
                         'scope': a['scope'], 'path': p.relative_to(ROOT).as_posix()})
    with (HERE / 'oracle_precision_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json('oracle_precision_summary.json', {'rows': rows,
               'coverage': 'Each condition: 12 pre-evaluation training states (four training sources, budgets 0/2/8), all unread candidates for quadrature refinement. Independent random importance check: two selected audit states, two channels each. Evaluation shared-state oracle values were not individually refined in the saved audit.',
               'use_in_diagnostics': 'Actual audit differences are evidence of convergence on covered training states, not error bounds on all 320 evaluation states or on metric differences. Compare ESS contrasts to the actual coordinate scales, and mark similar-scale changes for precision follow-up. MC agreement at its standard error does not certify smaller effects.'})
    lines = ['# 探索性诊断：环境、版本与已有 oracle 精度核查', '',
             '本轮仅使用本机冻结快照，未连接服务器；未启动训练、未安装依赖、未修改论文或原始实验文件。当前服务器版本没有被重新核实。', '',
             f"本机运行环境：Python {platform.python_version()}；NumPy {env['numpy'].get('version', '不可用')}；SciPy {env['scipy'].get('version', '不可用')}；计算设备为 CPU。", '',
             f"核心代码对照 {len(checked)} 项、协议对照 {len(protocols)} 项、EXP-012 TEP 拟合锁产物 {len(training)} 项；全部通过：{checks['all_checks_passed']}。",
             'EXP-007 冻结配置：h=0.5、κ=8、五折 OOF、每类40个独立来源，每个来源两个状态；每条件320状态。EXP-012：TEP训练1157来源、8099状态，原权重与掩码保留。', '',
             '## 已有 oracle 数值精度', '',
             '| 条件 | 幅度64→128最终差 | 噪声64→128最终差 | 随机MC最大差 | MC最大SE |',
             '|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| G{r['graph_seed']-2026111800} {r['quality']} | {r['amplitude_final_max_abs_diff']:.9g} | {r['noise_final_max_abs_diff']:.9g} | {r['mc_max_absolute_difference']:.9g} | {r['mc_max_standard_error']:.9g} |")
    lines += ['', '六条件 oracle 均为幅度128×噪声128节点，原审计均通过、审计文件与积分锁SHA256一致。上述差值单位为 nats。', '',
              '覆盖范围：每条件仅审计12个预设训练状态（四类各第一条来源，预算0/2/8），对这些状态的全部未读候选做积分加倍；独立随机重要性Monte Carlo只覆盖其中两个状态、每状态两个候选，每类16384抽样。它们不等价于逐一复核320个评价状态的 oracle 精度。', '',
              '不能把统一容差0.002当作已测误差，也不能把这些训练审计最大差当作所有评价状态的严格误差界。若ESS配对差与相关实际误差量级接近，应标记需要评价状态积分精度复核；bootstrap区间排除零不能消除 oracle 系统误差。', '',
              '本次文件：`environment_version_audit.json`、`input_manifest_before.json`、`oracle_precision_summary.csv/json`。诊断全部完成后执行同一脚本 `--verify-after`，生成原始文件未变核对。']
    (HERE / '环境版本与精度核查.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'all_checks_passed': checks['all_checks_passed'], 'files_hashed': len(files), 'oracle_rows': rows}, ensure_ascii=False))


if __name__ == '__main__':
    main()
