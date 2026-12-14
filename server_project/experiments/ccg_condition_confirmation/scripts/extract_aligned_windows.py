#!/usr/bin/env python3
"""Extract the unchanged physical TEP [30,35) h window using timestamp origin.

The metadata audit and source selections remain frozen. This separate executable
is bound by its own SHA in the revised protocol, while the original metadata
extractor SHA remains bound to the unchanged audit context. No model is fitted.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def metadata_module(root):
    path = root / 'scripts/extract_conditions.py'
    context = json.loads((root / 'data/audit_context.json').read_text(encoding='utf-8'))
    if sha(path) != context['extractor_sha256']:
        raise ValueError('Original metadata extractor no longer matches frozen audit context')
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('frozen_metadata_extractor', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def extract_chunk(job):
    root, legacy, source, selected, labels, max_mb, selection_sha, window_sha, protocol_sha = job
    root = Path(root)
    m, _ = metadata_module(root)
    legacy_module = m.load_legacy(legacy)
    np = legacy_module.np
    directory = root / 'data' / source['condition']
    remote = m.range_reader(legacy_module, source, root / 'data/http_cache', max_mb)
    results = []
    try:
        with legacy_module.h5py.File(remote, 'r') as h5:
            actual_labels = [v.decode() if isinstance(v, bytes) else str(v) for v in h5['Processdata_Labels'][()]]
            if len(actual_labels) != 54 or actual_labels[0] != 'Time' or actual_labels[1:42] != labels:
                raise ValueError('Channel labels differ from the frozen model input')
            for selected_row in selected:
                row = dict(selected_row)
                stem = f'fault{row["fault_id"]:02d}_run{row["run_id"]:04d}'
                meta_path = directory / 'runs' / (stem + '.json')
                npz_path = directory / 'runs' / (stem + '.npz')
                if meta_path.exists():
                    previous = m.read_json(meta_path)
                    if (previous['selection_manifest_sha256'] != selection_sha or
                            previous.get('window_extractor_sha256') != window_sha or
                            previous.get('window_protocol_sha256') != protocol_sha):
                        raise ValueError(f'Existing window uses a different extractor/protocol; preserve it before rerunning: {meta_path}')
                    if previous['status'] == 'included' and sha(npz_path) != previous['npz_sha256']:
                        raise ValueError('Existing extracted window hash mismatch')
                    results.append(previous)
                    continue
                run = h5[row['source_path']]
                if m.scalar_int(run.attrs['seed'], 'seed', np) != row['seed']:
                    raise ValueError('Source seed changed since metadata audit')
                if m.scalar_int(run.attrs['modeAtInit'], 'modeAtInit', np) != source['mode']:
                    raise ValueError('Source mode changed since metadata audit')
                if not np.array_equal(run['idv_init'][()], np.asarray(row['idv_init_reference_only'])):
                    raise ValueError('Fault metadata changed since audit')
                pd = run['processdata']
                if list(pd.shape) != row['source_processdata_shape']:
                    raise ValueError('Source shape changed since metadata audit')
                if pd.shape[0] < 2:
                    raise ValueError(f'Cannot determine source clock from fewer than two timestamps: {row["source_path"]}')
                first_times = np.asarray(pd[:2, 0], dtype=np.float64)
                origin = float(first_times[0])
                interval = float(first_times[1] - first_times[0])
                if not np.isfinite(first_times).all() or not any(abs(origin - allowed) <= 1e-8 for allowed in (0.0, .05)):
                    raise ValueError(f'Unsupported source time origin {origin}: {row["source_path"]}; no automatic correction')
                if abs(interval - .05) > 1e-8:
                    raise ValueError(f'Unsupported sampling interval {interval}: {row["source_path"]}; no automatic correction')
                start = int(round((30.0 - origin) / .05))
                stop = start + 100
                if start not in (599, 600):
                    raise ValueError('Timestamp-only row mapping must start at 599 or 600')
                row.update(selection_manifest_sha256=selection_sha, window_extractor_sha256=window_sha,
                    window_protocol_sha256=protocol_sha,
                    fixed_window_hours=[30.0, 35.0], fixed_window_end_exclusive=True,
                    source_time_origin_hours=origin, sampling_interval_hours=interval,
                    source_initial_time_values_hours=first_times.tolist(),
                    time_alignment_uses_timestamps_only=True,
                    raw_row_interval_zero_based=[start, stop], actual_raw_row_interval_zero_based=[start, stop],
                    timestamp_grid_absolute_tolerance=1e-8,
                    measurement_column_indices_zero_based=list(range(1, 42)), measurement_labels=labels,
                    acquisition_unit='one measured channel over the complete fixed five-hour physical window',
                    processdata_timestamp_values_read=True, processdata_signal_values_read=False,
                    processdata_values_read=True)
                if pd.shape[0] < stop:
                    row.update(status='excluded', reason='run_ended_before_complete_fixed_window')
                else:
                    block = pd[start:stop, :42]
                    row['processdata_signal_values_read'] = True
                    expected_time = np.arange(600, 700, dtype=np.float64) * .05
                    if block.shape != (100, 42) or not np.allclose(block[:, 0], expected_time, rtol=0, atol=1e-8):
                        row.update(status='excluded', reason='fixed_timestamp_grid_mismatch')
                    elif not np.isfinite(block).all():
                        row.update(status='excluded', reason='nonfinite_fixed_window_values')
                    else:
                        values = block[:, 1:42].copy()
                        means = values.mean(axis=0)
                        npz_path.parent.mkdir(parents=True, exist_ok=True)
                        if npz_path.exists():
                            raise ValueError(f'Orphan array preserved; inspect it before retrying: {npz_path}')
                        with npz_path.open('xb') as stream:
                            np.savez_compressed(stream, time_hours=block[:, 0], measurements=values, mean_measurements=means)
                        row.update(status='included', npz_file=f'runs/{stem}.npz', npz_sha256=sha(npz_path),
                            included_time_points=100, measurements_float64_c_order_sha256=m.bytes_sha(values.tobytes()))
                m.preserve_json(meta_path, row)
                results.append(row)
                print(f'ALIGNED {source["condition"]} {stem}: origin={origin:.17g}, rows={start}:{stop}, {row["status"]}', flush=True)
        return results
    finally:
        receipt = directory / 'receipts' / f'aligned_{selected[0]["fault_id"]:02d}_{selected[0]["run_id"]:04d}_{time.time_ns()}.json'
        m.preserve_json(receipt, m.corrected_receipt(remote, source, phase='frozen_physical_window_extraction',
            selection_manifest_sha256=selection_sha, window_extractor_sha256=window_sha, protocol_sha256=protocol_sha))
        remote.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--project-root', required=True, type=Path)
    ap.add_argument('--protocol', type=Path)
    ap.add_argument('--extract', action='store_true', help='Compatibility flag; this script only extracts frozen physical windows')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--run-chunk-size', type=int, default=5)
    ap.add_argument('--max-mb-per-job', type=int, default=256)
    args = ap.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    if platform.system() != 'Linux' or not root.is_relative_to(Path(__file__).resolve().parents[3]) or not project.is_relative_to(Path(__file__).resolve().parents[3]) or root == project:
        raise ValueError('Execute only inside the dedicated project experiment directory on the server')
    if args.workers < 1 or args.run_chunk_size < 1:
        raise ValueError('Positive scheduling parameters required')
    protocol_path = (args.protocol or root / 'configs/protocol.json').resolve()
    m, metadata_path = metadata_module(root)
    context = m.read_json(root / 'data/audit_context.json')
    report = m.read_json(root / 'data/audit_report.json')
    protocol = m.read_json(protocol_path)
    if protocol.get('status') != 'frozen' or report['status'] != 'READY_FOR_PROTOCOL_FREEZE':
        raise ValueError('Both the protocol and metadata-only selection must be frozen and ready')
    own_path = Path(__file__).resolve()
    window_sha, metadata_sha, protocol_sha = sha(own_path), sha(metadata_path), sha(protocol_path)
    alignment = protocol.get('window_alignment', {})
    if alignment.get('extractor_sha256') != window_sha or alignment.get('metadata_extractor_sha256') != metadata_sha:
        raise ValueError('Protocol must separately bind actual window and metadata extractor SHA256 values')
    bound_path = Path(alignment.get('extractor_path', ''))
    if not bound_path.is_absolute():
        bound_path = root / bound_path
    if bound_path.resolve() != own_path:
        raise ValueError('Protocol window extractor path does not identify this executable')
    required_alignment = {'allowed_time_origins_hours': [0.0, .05], 'sampling_interval_hours': .05,
        'start_hour': 30, 'end_hour_exclusive': 35, 'time_points': 100, 'grid_absolute_tolerance': 1e-8}
    if any(alignment.get(k) != v for k, v in required_alignment.items()):
        raise ValueError('Protocol does not bind the unchanged physical window and specified timestamp-only mapping')
    if not protocol.get('previous_protocol_sha256'):
        raise ValueError('Revised protocol must link the preserved earlier protocol SHA')
    source, _ = m.official_sources(root)
    _, labels, provenance = m.previous_sources(project)
    legacy = project / 'scripts/tep_range_subset.py'
    if context['previous_sources'] != provenance or context['legacy_range_module_sha256'] != sha(legacy) or context['conditions'] != source:
        raise ValueError('Frozen metadata-audit dependencies changed')
    required = protocol.get('condition_selection_sha256', {})
    if set(required) != {name for name, _, _ in m.CONDITIONS}:
        raise ValueError('Protocol must preserve both source selections')
    jobs = []
    for name, _, _ in m.CONDITIONS:
        path = root / 'data' / name / 'selection_manifest.jsonl'
        if sha(path) != required[name] or required[name] != report['conditions'][name]['selection_manifest_sha256']:
            raise ValueError('Source selection changed; timestamp alignment cannot reselect sources')
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        for fault in range(1, 29):
            group = [row for row in rows if row['fault_id'] == fault]
            if len(group) != 20:
                raise ValueError('Each frozen selection must retain exactly twenty sources per fault before window exclusions')
            for start in range(0, len(group), args.run_chunk_size):
                jobs.append((str(root), str(legacy), source[name], group[start:start + args.run_chunk_size], labels,
                    args.max_mb_per_job, required[name], window_sha, protocol_sha))
    m.preserve_json(root / 'data/extraction_authorization.json', {
        'protocol_path': str(protocol_path), 'protocol_sha256': protocol_sha,
        'previous_protocol_sha256': protocol['previous_protocol_sha256'],
        'selection_hashes': required, 'extractor_sha256': window_sha,
        'window_extractor_path': str(own_path), 'window_extractor_sha256': window_sha,
        'metadata_extractor_path': str(metadata_path), 'metadata_extractor_sha256': metadata_sha,
        'audit_context_sha256': sha(root / 'data/audit_context.json'),
        'time_alignment_uses_timestamps_only': True,
        'physical_window_hours': [30.0, 35.0], 'physical_window_end_exclusive': True,
        'model_parameters_fitted_or_updated': False, 'window_eligibility_replenishment': False})
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(extract_chunk, job) for job in jobs]):
            records.extend(future.result())
    np = m.load_legacy(legacy).np
    summary = {'status': 'COMPLETE', 'conditions': {}, 'new_model_fit': False,
        'window_extractor_sha256': window_sha, 'metadata_extractor_sha256': metadata_sha,
        'time_alignment_uses_timestamps_only': True, 'protocol_sha256': protocol_sha}
    bank_path = Path(provenance['frozen_reference_bank_path'])
    with np.load(bank_path, allow_pickle=False) as bank:
        if bank['means'].shape != (28, 41) or bank['scaler_mean'].shape != (41,) or bank['scaler_scale'].shape != (41,):
            raise ValueError('Frozen model/reference dimensions differ from the unchanged 28-class/41-channel input')
    for name, _, _ in m.CONDITIONS:
        directory = root / 'data' / name
        rows = sorted((row for row in records if row['condition'] == name), key=lambda r: (r['fault_id'], r['run_id']))
        included = [row for row in rows if row['status'] == 'included']
        means = []
        for row in included:
            with np.load(directory / row['npz_file'], allow_pickle=False) as raw:
                means.append(raw['mean_measurements'].copy())
        arrays = {'Xnative': np.stack(means) if means else np.empty((0, 41)),
            'y': np.asarray([r['fault_id'] - 1 for r in included], dtype=np.int64),
            'seed': np.asarray([r['seed'] for r in included], dtype=np.int64),
            'run_id': np.asarray([r['run_id'] for r in included], dtype=np.int64),
            'fault_id': np.asarray([r['fault_id'] for r in included], dtype=np.int64)}
        target = directory / 'baseline_arrays.npz'
        if target.exists():
            with np.load(target, allow_pickle=False) as prior:
                if set(prior.files) != set(arrays) or any(not np.array_equal(prior[k], v) for k, v in arrays.items()):
                    raise ValueError('Existing aggregate arrays differ; retain the old products separately')
        else:
            with target.open('xb') as stream:
                np.savez_compressed(stream, **arrays)
        m.write_jsonl(directory / 'run_manifest.jsonl', rows)
        receipts = sorted((directory / 'audit').glob('receipt_*.json')) + sorted((directory / 'receipts').glob('*.json'))
        origin_counts = {str(origin): sum(abs(r['source_time_origin_hours'] - origin) <= 1e-8 for r in rows) for origin in (0.0, .05)}
        item = {'selected': len(rows), 'included': len(included), 'excluded': [r for r in rows if r['status'] != 'included'],
            'class_counts': np.bincount(arrays['y'], minlength=28).tolist(), 'source_time_origin_counts': origin_counts,
            'baseline_arrays_sha256': sha(target), 'run_manifest_sha256': sha(directory / 'run_manifest.jsonl'),
            'selection_manifest_sha256': required[name], 'receipt_sha256': {str(path.relative_to(root)): sha(path) for path in receipts},
            'features': '41 native-unit channel means over physical [30,35) h, with timestamp-only mapping for origin 0 or 0.05 h; original training scaler reused downstream',
            'time_alignment_uses_timestamps_only': True, 'selected_incomplete_records_not_replaced': True,
            'window_extractor_sha256': window_sha, 'metadata_extractor_sha256': metadata_sha}
        m.preserve_json(directory / 'extraction_summary.json', item)
        summary['conditions'][name] = item
    if sha(bank_path) != provenance['frozen_reference_bank_sha256'] or sha(metadata_path) != metadata_sha or sha(own_path) != window_sha or sha(protocol_path) != protocol_sha:
        raise ValueError('A frozen extraction dependency changed during execution')
    m.preserve_json(root / 'data/extraction_complete.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
