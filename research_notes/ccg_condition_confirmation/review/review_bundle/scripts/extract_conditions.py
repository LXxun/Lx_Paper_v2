#!/usr/bin/env python3
"""Audit then extract two predeclared official TEP conditions, without training.

Audit reads HDF5 metadata, channel names, and fault/setpoint configuration only.
It NEVER indexes processdata values. The frozen selection is made before window
eligibility is considered. Extraction requires an external frozen protocol that
binds the selection JSONL hashes; incomplete selected windows are not replaced.
All execution is restricted to the Linux lx_project workspace.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import re
import sys
import time
import urllib.request


METADATA_URL = 'https://api.figshare.com/v2/articles/13385936/versions/1'
CONDITIONS = [('mode1_mag50', 1, 50), ('mode2_mag100', 2, 100)]
ROOT_PREFIX = Path('/home/ubuntu/lx_project')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bytes_sha(value):
    return hashlib.sha256(value).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def reference_attrs_json(value):
    """Encode nonfinite reference-only attributes, never model values or idv."""
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('+Infinity' if value > 0 else '-Infinity')
    if isinstance(value, list):
        return [reference_attrs_json(item) for item in value]
    if isinstance(value, dict):
        return {key: reference_attrs_json(item) for key, item in value.items()}
    return value


def preserve_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError(f'Existing artifact differs; preserve it and use a new root: {path}')
        return
    with path.open('xb') as f:
        f.write(value)


def preserve_json(path, value):
    preserve_bytes(path, encoded(value))


def write_jsonl(path, records):
    preserve_bytes(path, ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in records).encode('utf-8'))


def load_legacy(path):
    # Import the frozen module without creating __pycache__ beside old source.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('tep_range_readonly', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def download_once(url, path):
    path = Path(path)
    if path.exists():
        return path.read_bytes()
    req = urllib.request.Request(url, headers={'User-Agent': 'TEP-condition-confirmation/1.0'})
    with urllib.request.urlopen(req, timeout=120) as response:
        data = response.read()
    preserve_bytes(path, data)
    return data


def official_sources(root):
    directory = root / 'data' / 'official_metadata'
    meta_path = directory / 'figshare_metadata.json'
    metadata_preexisted = meta_path.exists()
    meta = json.loads(download_once(METADATA_URL, meta_path))
    if int(meta['id']) != 13385936 or int(meta['version']) != 1 or meta['doi'] != '10.11583/DTU.13385936.v1':
        raise ValueError('Wrong official dataset/version')
    files = {f['name']: f for f in meta['files']}
    readme = files['Readme.html']
    readme_path = directory / 'Readme.html'
    readme_preexisted = readme_path.exists()
    body = download_once(readme['download_url'], readme_path)
    if hashlib.md5(body).hexdigest() != readme['computed_md5']:
        raise ValueError('Official Readme MD5 mismatch')
    source = {}
    for name, mode, magnitude in CONDITIONS:
        f = files[f'TEP_Mode{mode}.h5']
        source[name] = {'condition': name, 'mode': mode, 'magnitude_percent': magnitude,
                        'url': f['download_url'], 'size': int(f['size']),
                        'file_name': f['name'], 'file_id': int(f['id']),
                        'published_full_file_md5': f['computed_md5'],
                        'full_file_md5_verified': False}
    receipt_path = directory / 'download_receipt.json'
    receipt = {
        'metadata_url': METADATA_URL, 'metadata_sha256': sha(meta_path),
        'readme_url': readme['download_url'], 'readme_sha256': sha(readme_path),
        'readme_published_md5_verified': True, 'sources': source,
        'metadata_acquisition': ('reused_preexisting_official_snapshot' if metadata_preexisted else 'downloaded_official_version_API'),
        'readme_acquisition': ('reused_preexisting_official_snapshot' if readme_preexisted else 'downloaded_official_file'),
        'metadata_declared_origin_url': meta.get('url'),
        'metadata_declared_version': meta['version'], 'metadata_declared_doi': meta['doi'],
        'snapshot_reuse_note': 'Preexisting files may be copied from the original project official metadata snapshot. SHA256 binds their exact content; reuse does not claim a fresh successful online metadata retrieval. Earlier failed retrieval logs are preserved externally.'}
    if receipt_path.exists():
        prior = read_json(receipt_path)
        for key in ('metadata_sha256', 'readme_sha256', 'sources'):
            if prior[key] != receipt[key]:
                raise ValueError(f'Official cached source changed: {key}')
    else:
        preserve_json(receipt_path, receipt)
    return source, sha(meta_path)


def previous_sources(project):
    manifests = sorted((project / 'data' / 'tep').rglob('run_manifest.jsonl'))
    fresh = project / 'experiments/direct_gain_stability_trajectory/data/fresh_source/run_manifest.jsonl'
    if not fresh.exists():
        raise FileNotFoundError(f'DGR-004 Run141-160 manifest is required: {fresh}')
    manifests.append(fresh)
    if len(manifests) < 2:
        raise ValueError('Missing historical TEP manifests')
    seeds, original_labels, files = set(), None, []
    for path in manifests:
        count = 0
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if 'seed' not in row:
                raise ValueError(f'Manifest row has no actual seed: {path}')
            seeds.add(int(row['seed']))
            count += 1
            labels = row.get('measurement_labels')
            if labels is not None:
                if len(labels) != 41:
                    raise ValueError(f'Unexpected legacy channel count in {path}')
                if original_labels is not None and labels != original_labels:
                    raise ValueError('Historical channel-label mismatch')
                original_labels = labels
        files.append({'path': str(path), 'sha256': sha(path), 'records': count})
    if original_labels is None:
        raise ValueError('No verified original 41-channel label list in source manifests')
    bank = project / 'outputs/reliability_v1/reference_bank.npz'
    if not bank.exists():
        raise FileNotFoundError(bank)
    return seeds, original_labels, {'manifests': files, 'unique_numeric_seeds': len(seeds),
        'all_manifest_rows_including_excluded_count_as_previous_sources': True,
        'frozen_reference_bank_path': str(bank), 'frozen_reference_bank_sha256': sha(bank),
        'reference_bank_loaded_or_refitted': False, 'original_measurement_labels': original_labels}


def scalar_int(value, name, np):
    a = np.asarray(value).reshape(-1)
    if a.size != 1 or not np.isfinite(a[0]) or float(a[0]) != int(a[0]):
        raise ValueError(f'Invalid scalar integer {name}: {value}')
    return int(a[0])


def range_reader(module, source, cache, max_mb):
    return module.HTTPRangeFile(source['url'], source['size'], cache,
                                block_size=65536, max_bytes=max_mb * 1024 * 1024)


def corrected_receipt(remote, source, **extra):
    # Legacy receipt hardcodes Mode1's MD5: replace it with the actual file metadata.
    receipt = remote.receipt()
    receipt['published_full_file_md5'] = source['published_full_file_md5']
    receipt['full_file_md5_verified'] = False
    receipt.update(extra)
    return receipt


def read_run_metadata(h5, key, source, fault, module):
    """Read source configuration and dataset shape only; no signal values."""
    np = module.np
    run = h5[key['source_path']]
    attrs = dict(run.attrs)
    seed = scalar_int(attrs['seed'], 'seed', np)
    actual_mode = scalar_int(attrs['modeAtInit'], 'modeAtInit', np)
    if actual_mode != source['mode']:
        raise ValueError(f'Unexpected modeAtInit: {run.name}')
    pd_shape = list(run['processdata'].shape)
    if len(pd_shape) != 2 or pd_shape[1] != 54:
        raise ValueError(f'Unexpected processdata shape: {run.name}')
    idv = run['idv_init'][()]
    expected = np.zeros((3, 28), dtype=np.float64)
    expected[1, fault - 1] = source['magnitude_percent'] / 100.0
    expected[2, fault - 1] = 30.0
    idv_valid = idv.shape == expected.shape and bool(np.array_equal(idv, expected))
    return {'condition': source['condition'], 'mode': source['mode'],
        'magnitude_percent': source['magnitude_percent'], 'fault_id': fault,
        'run_id': key['run_id'], 'seed': seed, 'source_path': run.name,
        'termination_branch': key['termination_branch'],
        'source_attrs_reference_only': reference_attrs_json(module.jsonable(attrs)),
        'source_attrs_nonfinite_encoding': 'Reference-only NaN/+Infinity/-Infinity stored as explicit strings; seed/mode, fault metadata, and process values are not converted.',
        'source_processdata_shape': pd_shape,
        'idv_init_reference_only': module.jsonable(idv),
        'setpoint_init_reference_only': module.jsonable(run['setpoint_init'][()]),
        'fault_magnitude_onset_metadata_match': idv_valid,
        'has_complete_requested_window_by_shape': pd_shape[0] >= 700,
        'processdata_values_read': False}


def audit_fault(job):
    root, legacy, source, fault, original_labels, max_mb, context_sha, forbidden_list, target_count = job
    root = Path(root)
    out = root / 'data' / source['condition'] / 'audit'
    forbidden = set(forbidden_list)
    forbidden_sha = bytes_sha(encoded(sorted(forbidden)))
    path = out / f'fault{fault:02d}_prefix_{forbidden_sha[:16]}.json'
    if path.exists():
        result = read_json(path)
        if result['context_sha256'] != context_sha:
            raise ValueError(f'Cached audit context differs: {path}')
        return result
    m = load_legacy(legacy)
    np = m.np
    remote = range_reader(m, source, root / 'data/http_cache', max_mb)
    rows, branches, run_keys, direct_probes = [], [], [], []
    enumeration_complete = True
    try:
        with m.h5py.File(remote, 'r') as h5:
            labels = [v.decode() if isinstance(v, bytes) else str(v) for v in h5['Processdata_Labels'][()]]
            if len(labels) != 54 or labels[0] != 'Time' or labels[1:42] != original_labels:
                raise ValueError(f'{source["condition"]}: labels do not match frozen diagnosis inputs')
            mode = source['mode']
            for status in ('SimulationCompleted', 'SimulationStopped'):
                group_path = f'Mode{mode}/SingleFault/{status}/IDV{fault}/Mode{mode}_IDVInfo_{fault}_{source["magnitude_percent"]}'
                if group_path not in h5:
                    branches.append({'path': group_path, 'exists': False, 'runs': [], 'enumeration_complete': True})
                    continue
                group = h5[group_path]
                try:
                    names = list(group.keys())
                except (RuntimeError, OSError) as exc:
                    enumeration_complete = False
                    branches.append({'path': group_path, 'exists': True, 'runs': [],
                        'enumeration_complete': False,
                        'enumeration_error': {'type': type(exc).__name__, 'message': str(exc)}})
                    continue
                if any(re.fullmatch(r'Run\d+', k) is None for k in names):
                    raise ValueError(f'Unexpected keys in {group_path}: {names}')
                ordered = sorted(names, key=lambda x: int(x[3:]))
                branches.append({'path': group_path, 'exists': True, 'runs': [int(k[3:]) for k in ordered],
                                 'enumeration_complete': True})
                run_keys.extend({'run_id': int(name[3:]), 'source_path': f'{group_path}/{name}',
                                 'termination_branch': status} for name in ordered)
            eligible_seeds = set()
            if enumeration_complete:
                run_keys.sort(key=lambda r: r['run_id'])
                ids = [r['run_id'] for r in run_keys]
                if len(ids) != len(set(ids)):
                    raise ValueError(f'Duplicate RunID across termination branches: fault{fault}')
                for key in run_keys:
                    row = read_run_metadata(h5, key, source, fault, m)
                    rows.append(row)
                    if row['seed'] not in forbidden:
                        eligible_seeds.add(row['seed'])
                    if len(eligible_seeds) >= target_count:
                        break
            else:
                # Technical amendment before any signal-value inspection:
                # explicitly probe every positive ID, retaining inaccessible
                # metadata as exclusions. Readable records remain Run-ordered.
                run_keys = []
                for run_id in range(1, 201):
                    found, branch_probes, uncertain_branch = [], [], False
                    for status in ('SimulationCompleted', 'SimulationStopped'):
                        direct_path = f'Mode{mode}/SingleFault/{status}/IDV{fault}/Mode{mode}_IDVInfo_{fault}_{source["magnitude_percent"]}/Run{run_id}'
                        probe = {'termination_branch': status, 'source_path': direct_path}
                        try:
                            h5[direct_path]
                        except (KeyError, RuntimeError, OSError) as exc:
                            bad_table = 'bad symbol' in str(exc).lower()
                            probe.update(open_ok=False, exists=(False if isinstance(exc, KeyError) and not bad_table else None),
                                open_error={'type': type(exc).__name__, 'message': str(exc)})
                            uncertain_branch = uncertain_branch or not isinstance(exc, KeyError) or bad_table
                        else:
                            probe.update(open_ok=True, exists=True, open_error=None)
                            found.append({'run_id': run_id, 'source_path': direct_path, 'termination_branch': status})
                        branch_probes.append(probe)
                    record = {'condition': source['condition'], 'fault_id': fault, 'run_id': run_id,
                        'branch_probes': branch_probes, 'metadata_status': 'UNREADABLE_METADATA',
                        'metadata_error': None, 'seed_eligible_at_audit': False,
                        'processdata_values_read': False}
                    if len(found) != 1 or uncertain_branch:
                        record['metadata_error'] = {'type': 'SourceMetadataAccessError',
                            'message': 'Exactly one unambiguous readable source branch could not be established',
                            'accessible_branches': len(found), 'uncertain_branch': uncertain_branch}
                    else:
                        try:
                            row = read_run_metadata(h5, found[0], source, fault, m)
                        except (KeyError, RuntimeError, OSError) as exc:
                            record['metadata_error'] = {'type': type(exc).__name__, 'message': str(exc)}
                        else:
                            record.update(metadata_status='READABLE_METADATA', readable_source_path=row['source_path'],
                                actual_seed=row['seed'], seed_eligible_at_audit=(row['seed'] not in forbidden and row['seed'] not in eligible_seeds))
                            rows.append(row)
                            run_keys.append(found[0])
                            if row['seed'] not in forbidden:
                                eligible_seeds.add(row['seed'])
                    direct_probes.append(record)
                    if len(eligible_seeds) >= target_count:
                        break
        result = {'context_sha256': context_sha, 'fault_id': fault,
            'condition': source['condition'], 'branches': branches,
            'measurement_labels_verified': labels[1:42],
            'records': sorted(rows, key=lambda r: r['run_id']),
            'enumerated_run_keys': run_keys,
            'enumeration_complete': enumeration_complete,
            'enumeration_method': ('full_group_key_iteration' if enumeration_complete else 'direct_ascending_metadata_eligible_RunID_prefix'),
            'enumerated_record_count': len(run_keys) if enumeration_complete else None,
            'available_records_lower_bound': len(run_keys),
            'direct_probe_records': direct_probes,
            'direct_probe_max_run_id': direct_probes[-1]['run_id'] if direct_probes else None,
            'direct_probe_upper_bound': None if enumeration_complete else 200,
            'direct_prefix_run_ids_verified': None if enumeration_complete else [r['run_id'] for r in direct_probes],
            'metadata_access_exclusions': [r for r in direct_probes if r['metadata_status'] == 'UNREADABLE_METADATA'],
            'metadata_records_read': len(rows),
            'metadata_scan_complete': enumeration_complete and len(rows) == len(run_keys),
            'prefix_stopped_after_target_seed_eligible': len(eligible_seeds) >= target_count,
            'forbidden_numeric_seed_set_sha256': forbidden_sha,
            'processdata_values_read': False}
        preserve_json(path, result)
        print(f'AUDIT {source["condition"]} IDV{fault}: {len(run_keys)} keys ({result["enumeration_method"]}), {len(rows)} metadata rows read', flush=True)
        return result
    finally:
        receipt = out / f'receipt_fault{fault:02d}_{time.time_ns()}.json'
        preserve_json(receipt, corrected_receipt(remote, source, phase='metadata_audit',
                                               processdata_values_read=False))
        remote.close()


def audit(args, source, oldseeds, labels, provenance, legacy):
    root = args.root
    context = {'version': 'condition_extraction_v3_metadata_access_eligibility', 'conditions': source,
        'per_class': args.per_class, 'official_metadata_sha256': sha(root / 'data/official_metadata/figshare_metadata.json'),
        'previous_sources': provenance, 'legacy_range_module_path': str(legacy),
        'legacy_range_module_sha256': sha(legacy), 'extractor_sha256': sha(__file__),
        'selection_rule': 'fault ascending, then RunID ascending; first per_class records with readable source metadata excluding all historical numeric seeds and already selected numeric seeds in this condition; selection ignores window completeness and processdata values',
        'audit_scan_rule': 'enumerate all group Run keys; inspect the shortest metadata prefix containing per_class seed-eligible records; extend only when cross-fault selected seed collisions require it',
        'enumeration_recovery_rule': 'Only if HDF5 group enumeration raises RuntimeError/OSError: directly probe every ascending RunID from 1 up to 200 across both branches, preserve every access result, explicitly exclude unreadable source metadata, and stop at per_class readable unique source-disjoint records. If insufficient by 200, report blocked. No condition or method-performance substitution.',
        'technical_amendment': {'stage': 'before any processdata value inspection and before evaluation protocol freeze',
            'reason': 'Some original HDF5 group tables cannot be enumerated, while selected named Run objects remain directly accessible; some direct records are also unavailable.',
            'metadata_access_eligibility': 'UNREADABLE_METADATA records are separate technical exclusions, not fixed-window exclusions.',
            'probe_cap': 200, 'probe_cap_basis': 'Fixed metadata-only cap corroborated by intact Mode2/100% Run-key inventories; not selected using method results.'},
        'reference_attrs_encoding': 'Nonfinite reference-only source attributes encoded as NaN/+Infinity/-Infinity strings; no conversion of seed/mode, idv, or processdata.',
        'selected_incomplete_windows': 'exclude after selection; never replenish',
        'no_candidate_condition_or_model_performance_search': True}
    context_sha = bytes_sha(encoded(context))
    preserve_json(root / 'data/audit_context.json', context)
    jobs = [(str(root), str(legacy), source[name], fault, labels, args.max_mb_per_job, context_sha,
             sorted(oldseeds), args.per_class)
            for name, _, _ in CONDITIONS for fault in range(1, 29)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(audit_fault, job) for job in jobs]):
            results.append(future.result())
    report = {'status': 'AUDIT_COMPLETE', 'context_sha256': context_sha,
        'processdata_values_read': False, 'conditions': {},
        'selection_uses_window_completeness': False,
        'substitution_for_seed_reuse_or_incomplete_window': False,
        'formal_extraction_requires_external_frozen_protocol': True}
    for name, _, _ in CONDITIONS:
        selected, allrows, counts, within, key_inventory, metadata_exclusions = [], [], [], set(), [], []
        for item in sorted((r for r in results if r['condition'] == name), key=lambda r: r['fault_id']):
            eligible = {r['seed'] for r in item['records'] if r['seed'] not in oldseeds and r['seed'] not in within}
            if len(eligible) < args.per_class and not item['metadata_scan_complete']:
                # Extend this class's prefix only if earlier selected classes used
                # some of its seeds. No process values or method scores are read.
                item = audit_fault((str(root), str(legacy), source[name], item['fault_id'], labels,
                    args.max_mb_per_job, context_sha, sorted(oldseeds | within), args.per_class))
            key_inventory.append({'fault_id': item['fault_id'], 'branches': item['branches'],
                'run_keys': item['enumerated_run_keys'],
                'enumeration_complete': item['enumeration_complete'],
                'enumeration_method': item['enumeration_method'],
                'available_records': item['enumerated_record_count'],
                'available_records_lower_bound': item['available_records_lower_bound'],
                'direct_prefix_run_ids_verified': item['direct_prefix_run_ids_verified'],
                'direct_probe_records': item['direct_probe_records'],
                'direct_probe_max_run_id': item['direct_probe_max_run_id'],
                'direct_probe_upper_bound': item['direct_probe_upper_bound']})
            metadata_exclusions.extend(item['metadata_access_exclusions'])
            chosen, old_count, duplicate_count = [], 0, 0
            for row in item['records']:
                row = dict(row)
                row['overlaps_previous_numeric_seed'] = row['seed'] in oldseeds
                row['selected'] = False
                if row['overlaps_previous_numeric_seed']:
                    old_count += 1
                elif row['seed'] in within:
                    duplicate_count += 1
                elif len(chosen) < args.per_class:
                    row['selected'] = True
                    row['selection_rank_within_class'] = len(chosen) + 1
                    within.add(row['seed'])
                    chosen.append(row)
                allrows.append(row)
            selected.extend(chosen)
            counts.append({'fault_id': item['fault_id'], 'available_records': item['enumerated_record_count'],
                'available_records_lower_bound': item['available_records_lower_bound'],
                'enumeration_complete': item['enumeration_complete'],
                'enumeration_method': item['enumeration_method'],
                'metadata_access_excluded_count': len(item['metadata_access_exclusions']),
                'direct_probe_max_run_id': item['direct_probe_max_run_id'],
                'direct_probe_upper_bound': item['direct_probe_upper_bound'],
                'metadata_records_read': len(item['records']),
                'uninspected_records': (item['enumerated_record_count'] - len(item['records'])) if item['enumeration_complete'] else None,
                'metadata_scan_complete': item['metadata_scan_complete'],
                'old_numeric_seed_records': old_count, 'already_selected_seed_records': duplicate_count,
                'selected': len(chosen), 'requested': args.per_class,
                'selected_incomplete_window_by_shape': sum(not r['has_complete_requested_window_by_shape'] for r in chosen),
                'selected_fault_metadata_mismatch': sum(not r['fault_magnitude_onset_metadata_match'] for r in chosen),
                'selected_run_ids': [r['run_id'] for r in chosen]})
        directory = root / 'data' / name
        preserve_json(directory / 'run_key_inventory.json', key_inventory)
        write_jsonl(directory / 'metadata_access_exclusions.jsonl', metadata_exclusions)
        write_jsonl(directory / 'inventory_manifest.jsonl', allrows)
        selection_path = directory / 'selection_manifest.jsonl'
        write_jsonl(selection_path, selected)
        sufficient = all(c['selected'] == args.per_class for c in counts)
        metadata_match = all(r['fault_magnitude_onset_metadata_match'] for r in selected)
        inventory_complete = all(c['enumeration_complete'] for c in counts)
        result = {'source': source[name], 'counts_by_fault': counts,
            'total_inventory': sum(c['available_records'] for c in counts) if inventory_complete else None,
            'total_inventory_lower_bound': sum(c['available_records_lower_bound'] for c in counts),
            'inventory_enumeration_complete': inventory_complete,
            'metadata_records_read': len(allrows),
            'metadata_access_excluded_count': len(metadata_exclusions),
            'metadata_access_exclusions_sha256': sha(directory / 'metadata_access_exclusions.jsonl'),
            'inventory_manifest_scope': 'readable metadata records only; run_key_inventory.json gives full enumeration where possible, otherwise every directly probed positive RunID and every UNREADABLE_METADATA exclusion, with only an inventory lower bound',
            'old_seed_reuse_counts_scope': 'inspected prefixes, not uninspected records',
            'run_key_inventory_sha256': sha(directory / 'run_key_inventory.json'),
            'total_selected': len(selected), 'requested_per_class': args.per_class,
            'selection_manifest_sha256': sha(selection_path),
            'inventory_manifest_sha256': sha(directory / 'inventory_manifest.jsonl'),
            'selection_complete_all_28_classes': sufficient,
            'selected_fault_metadata_all_match': metadata_match,
            'ready_for_protocol_freeze': sufficient and metadata_match,
            'selected_seeds_disjoint_from_all_previous_manifests': not bool(within & oldseeds),
            'old_seed_reuse_records': sum(c['old_numeric_seed_records'] for c in counts),
            'source_file_full_md5_verified': False}
        preserve_json(directory / 'audit_summary.json', result)
        report['conditions'][name] = result
    report['status'] = ('READY_FOR_PROTOCOL_FREEZE' if all(c['ready_for_protocol_freeze'] for c in report['conditions'].values())
                        else 'BLOCKED_SELECTION_OR_METADATA_REQUIRES_REVIEW')
    preserve_json(root / 'data/audit_report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def extract_chunk(job):
    root, legacy, source, selected, labels, max_mb, selection_sha = job
    root = Path(root)
    directory = root / 'data' / source['condition']
    m = load_legacy(legacy)
    np = m.np
    remote = range_reader(m, source, root / 'data/http_cache', max_mb)
    result = []
    try:
        with m.h5py.File(remote, 'r') as h5:
            actual_labels = [v.decode() if isinstance(v, bytes) else str(v) for v in h5['Processdata_Labels'][()]]
            if actual_labels[1:42] != labels:
                raise ValueError('Extract-time channel-label mismatch')
            for selected_row in selected:
                row = dict(selected_row)
                stem = f'fault{row["fault_id"]:02d}_run{row["run_id"]:04d}'
                meta_path = directory / 'runs' / (stem + '.json')
                npz_path = directory / 'runs' / (stem + '.npz')
                if meta_path.exists():
                    previous = read_json(meta_path)
                    if previous['selection_manifest_sha256'] != selection_sha:
                        raise ValueError('Cached extraction differs from frozen selection')
                    if previous['status'] == 'included' and sha(npz_path) != previous['npz_sha256']:
                        raise ValueError('Existing extracted array hash mismatch')
                    result.append(previous)
                    continue
                run = h5[row['source_path']]
                if scalar_int(run.attrs['seed'], 'seed', np) != row['seed']:
                    raise ValueError('Source identity changed since metadata audit')
                if scalar_int(run.attrs['modeAtInit'], 'modeAtInit', np) != source['mode']:
                    raise ValueError('Source mode changed since metadata audit')
                if not np.array_equal(run['idv_init'][()], np.asarray(row['idv_init_reference_only'])):
                    raise ValueError('Fault metadata changed since audit')
                pd = run['processdata']
                if list(pd.shape) != row['source_processdata_shape']:
                    raise ValueError('Source shape changed since audit')
                row.update(selection_manifest_sha256=selection_sha,
                    fixed_window_hours=[30.0, 35.0], fixed_window_end_exclusive=True,
                    raw_row_interval_zero_based=[600, 700],
                    measurement_column_indices_zero_based=list(range(1, 42)),
                    measurement_labels=labels, acquisition_unit='one measured channel over the complete fixed five-hour window')
                if pd.shape[0] < 700:
                    row.update(status='excluded', reason='run_ended_before_complete_fixed_window', processdata_values_read=False)
                else:
                    block = pd[600:700, :42]
                    row['processdata_values_read'] = True
                    if block.shape != (100, 42) or not np.allclose(block[:, 0], np.arange(600, 700) * .05, rtol=0, atol=1e-8):
                        row.update(status='excluded', reason='fixed_timestamp_grid_mismatch')
                    elif not np.isfinite(block).all():
                        row.update(status='excluded', reason='nonfinite_fixed_window_values')
                    else:
                        values = block[:, 1:42].copy()
                        means = values.mean(axis=0)
                        npz_path.parent.mkdir(parents=True, exist_ok=True)
                        if npz_path.exists():
                            raise ValueError(f'Orphan array preserved; inspect before resuming: {npz_path}')
                        with npz_path.open('xb') as f:
                            np.savez_compressed(f, time_hours=block[:, 0], measurements=values,
                                                mean_measurements=means)
                        row.update(status='included', npz_file=f'runs/{stem}.npz',
                            npz_sha256=sha(npz_path), included_time_points=100,
                            measurements_float64_c_order_sha256=bytes_sha(values.tobytes()))
                preserve_json(meta_path, row)
                result.append(row)
                print(f'EXTRACT {source["condition"]} {stem}: {row["status"]}', flush=True)
        return result
    finally:
        receipt = directory / 'receipts' / f'extract_{selected[0]["fault_id"]:02d}_{selected[0]["run_id"]:04d}_{time.time_ns()}.json'
        preserve_json(receipt, corrected_receipt(remote, source, phase='frozen_window_extraction',
                                               selection_manifest_sha256=selection_sha))
        remote.close()


def extract(args, source, labels, provenance, legacy):
    root = args.root
    if args.protocol is None:
        raise ValueError('--extract requires --protocol binding both selection_manifest_sha256 hashes')
    protocol = read_json(args.protocol)
    if protocol.get('status') != 'frozen':
        raise ValueError('Protocol must have status=frozen')
    context = read_json(root / 'data/audit_context.json')
    report = read_json(root / 'data/audit_report.json')
    if report['status'] != 'READY_FOR_PROTOCOL_FREEZE':
        raise ValueError('Metadata/selection audit is not ready; no silent source replacement')
    if context['previous_sources'] != provenance or context['legacy_range_module_sha256'] != sha(legacy):
        raise ValueError('Frozen original inputs changed since audit')
    if context['conditions'] != source:
        raise ValueError('Official source metadata changed since audit')
    if context['extractor_sha256'] != sha(__file__):
        raise ValueError('Extractor changed after metadata audit; review and freeze a new audit explicitly')
    required = protocol.get('condition_selection_sha256', {})
    jobs = []
    for name, _, _ in CONDITIONS:
        path = root / 'data' / name / 'selection_manifest.jsonl'
        expected_sha = report['conditions'][name]['selection_manifest_sha256']
        if sha(path) != expected_sha or required.get(name) != expected_sha:
            raise ValueError(f'Protocol does not bind frozen selection for {name}')
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        for fault in range(1, 29):
            group = [r for r in rows if r['fault_id'] == fault]
            for begin in range(0, len(group), args.run_chunk_size):
                jobs.append((str(root), str(legacy), source[name], group[begin:begin + args.run_chunk_size],
                             labels, args.max_mb_per_job, expected_sha))
    preserve_json(root / 'data/extraction_authorization.json', {
        'protocol_path': str(args.protocol.resolve()), 'protocol_sha256': sha(args.protocol),
        'selection_hashes': required, 'extractor_sha256': sha(__file__),
        'model_parameters_fitted_or_updated': False, 'window_eligibility_replenishment': False})
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(extract_chunk, job) for job in jobs]):
            records.extend(future.result())
    np = load_legacy(legacy).np
    summary = {'status': 'COMPLETE', 'conditions': {}, 'new_model_fit': False}
    # Read parameters solely to check the frozen input dimensionality; do not modify them.
    bank_path = Path(provenance['frozen_reference_bank_path'])
    with np.load(bank_path, allow_pickle=False) as bank:
        if bank['means'].shape != (28, 41) or bank['scaler_mean'].shape != (41,) or bank['scaler_scale'].shape != (41,):
            raise ValueError('Frozen model/reference dimensions differ from 28 classes and 41 channels')
    for name, _, _ in CONDITIONS:
        directory = root / 'data' / name
        rows = sorted((r for r in records if r['condition'] == name), key=lambda r: (r['fault_id'], r['run_id']))
        included = [r for r in rows if r['status'] == 'included']
        X = np.stack([np.load(directory / r['npz_file'], allow_pickle=False)['mean_measurements'] for r in included]) if included else np.empty((0, 41))
        arrays = {'Xnative': X, 'y': np.asarray([r['fault_id'] - 1 for r in included], dtype=np.int64),
            'seed': np.asarray([r['seed'] for r in included], dtype=np.int64),
            'run_id': np.asarray([r['run_id'] for r in included], dtype=np.int64),
            'fault_id': np.asarray([r['fault_id'] for r in included], dtype=np.int64)}
        target = directory / 'baseline_arrays.npz'
        if target.exists():
            with np.load(target, allow_pickle=False) as old:
                if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                    raise ValueError('Existing aggregate arrays differ')
        else:
            with target.open('xb') as f:
                np.savez_compressed(f, **arrays)
        write_jsonl(directory / 'run_manifest.jsonl', rows)
        receipts = sorted((directory / 'audit').glob('receipt_*.json')) + sorted((directory / 'receipts').glob('*.json'))
        item = {'selected': len(rows), 'included': len(included), 'excluded': [r for r in rows if r['status'] != 'included'],
            'class_counts': np.bincount(arrays['y'], minlength=28).tolist(),
            'baseline_arrays_sha256': sha(target), 'run_manifest_sha256': sha(directory / 'run_manifest.jsonl'),
            'selection_manifest_sha256': required[name], 'receipt_sha256': {str(p.relative_to(root)): sha(p) for p in receipts},
            'features': '41 native-unit channel means from fixed [30,35) h; original training scaler must be reused downstream',
            'selected_incomplete_records_not_replaced': True}
        preserve_json(directory / 'extraction_summary.json', item)
        summary['conditions'][name] = item
    if sha(bank_path) != provenance['frozen_reference_bank_sha256']:
        raise ValueError('Frozen reference bank changed during extraction')
    preserve_json(root / 'data/extraction_complete.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--project-root', required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--audit-only', action='store_true')
    action.add_argument('--extract', action='store_true')
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--range-module', type=Path)
    parser.add_argument('--per-class', type=int, default=20)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--run-chunk-size', type=int, default=5)
    parser.add_argument('--max-mb-per-job', type=int, default=256)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.project_root = args.project_root.resolve()
    if platform.system() != 'Linux' or not args.root.is_relative_to(ROOT_PREFIX) or not args.project_root.is_relative_to(ROOT_PREFIX):
        raise ValueError('Run only on the authorized Linux server inside /home/ubuntu/lx_project')
    if args.root == args.project_root or args.per_class <= 0 or args.workers < 1 or args.run_chunk_size < 1:
        raise ValueError('Use a distinct experiment root and positive sampling/scheduling values')
    legacy = (args.range_module or args.project_root / 'scripts/tep_range_subset.py').resolve()
    if not legacy.exists():
        raise FileNotFoundError(legacy)
    args.root.mkdir(parents=True, exist_ok=True)
    source, _ = official_sources(args.root)
    oldseeds, labels, provenance = previous_sources(args.project_root)
    if args.audit_only:
        audit(args, source, oldseeds, labels, provenance, legacy)
    else:
        extract(args, source, labels, provenance, legacy)


if __name__ == '__main__':
    main()
