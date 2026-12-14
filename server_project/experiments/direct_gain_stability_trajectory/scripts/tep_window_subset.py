#!/usr/bin/env python3
"""Frozen Mode1/100%/IDV1..28 TEP window extraction; no training or inference.

Uses official source bytes through HTTP Range. Defaults: Run1..Run60 per fault,
time [30,35) h, measured variables only, seed-global 70/15/15 split. Completed
and stopped branches are both searched. Incomplete windows remain in manifest
with an exclusion reason; they are never zero-filled or silently dropped.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys

from tep_range_subset import HTTPRangeFile, SOURCE_URL, SOURCE_SIZE, SOURCE_MD5, h5py, np, jsonable

SALT = 'industrial_fault_evidence/tep_minimal_v1/seed-split'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def split_for_seed(seed):
    bucket = int(hashlib.sha256(f'{SALT}|{seed}'.encode()).hexdigest()[:16], 16) % 100
    return 'train' if bucket < 70 else 'validation' if bucket < 85 else 'test'


def scalar_int(attrs, key):
    array = np.asarray(attrs[key]).reshape(-1)
    if array.size != 1 or not np.isfinite(array[0]) or int(array[0]) != array[0]:
        raise ValueError(f'Invalid integer attribute {key}: {array}')
    return int(array[0])


def extraction_jobs(faults, run_ids, output_dir, cache_dir, max_mb, run_chunk_size=0):
    """Partition scheduling only; preserve the requested source run order."""
    if run_chunk_size < 0:
        raise ValueError('run-chunk-size must be nonnegative')
    chunks = ([run_ids] if run_chunk_size == 0 else
              [run_ids[i:i + run_chunk_size] for i in range(0, len(run_ids), run_chunk_size)])
    return [(fault, chunk, output_dir, cache_dir, max_mb) for fault in faults for chunk in chunks]


def worker(job):
    fault, run_ids, output_dir, cache_dir, max_mb = job
    out = Path(output_dir)
    per_run = out / 'runs'
    per_run.mkdir(exist_ok=True)
    remote = HTTPRangeFile(SOURCE_URL, SOURCE_SIZE, cache_dir, block_size=65536,
                           max_bytes=max_mb * 1024**2)
    records = []
    try:
        with h5py.File(remote, 'r') as h5:
            labels = [x.decode() if isinstance(x, bytes) else str(x) for x in h5['Processdata_Labels'][()]]
            if len(labels) != 54 or labels[0] != 'Time':
                raise ValueError(f'Unexpected variable schema: {labels}')
            for run_id in run_ids:
                stem = f'fault{fault:02d}_run{run_id:04d}'
                meta_path = per_run / f'{stem}.json'
                npz_path = per_run / f'{stem}.npz'
                if meta_path.exists():
                    prior = json.loads(meta_path.read_text(encoding='utf-8'))
                    if prior['status'] == 'excluded' or (npz_path.exists() and digest(npz_path) == prior['npz_sha256']):
                        records.append(prior)
                        continue
                candidates = []
                for termination in ['SimulationCompleted', 'SimulationStopped']:
                    path = f'Mode1/SingleFault/{termination}/IDV{fault}/Mode1_IDVInfo_{fault}_100/Run{run_id}'
                    if path in h5:
                        candidates.append(path)
                if len(candidates) != 1:
                    raise ValueError(f'Expected exactly one source for IDV{fault}/Run{run_id}: {candidates}')
                path = candidates[0]
                run = h5[path]
                attrs = dict(run.attrs)
                seed = scalar_int(attrs, 'seed')
                if scalar_int(attrs, 'modeAtInit') != 1:
                    raise ValueError(f'Wrong mode: {path}')
                pd = run['processdata']
                if len(pd.shape) != 2 or pd.shape[1] != 54:
                    raise ValueError(f'Unexpected processdata shape {pd.shape}')
                idv = run['idv_init'][()]
                expected = np.zeros((3, 28), dtype=np.float64)
                expected[1, fault - 1] = 1.0
                expected[2, fault - 1] = 30.0
                if idv.shape != expected.shape or not np.array_equal(idv, expected):
                    raise ValueError(f'Fault/magnitude/onset metadata mismatch: {path}')
                record = {
                    'source_path': path, 'fault_id': fault, 'run_id': run_id,
                    'seed': seed, 'split': split_for_seed(seed), 'mode': 1,
                    'magnitude_percent': 100,
                    'termination_branch': path.split('/')[2],
                    'source_processdata_shape': list(pd.shape),
                    'source_attrs_reference_only': jsonable(attrs),
                    'idv_init_reference_only': jsonable(idv),
                    'setpoint_init_reference_only': jsonable(run['setpoint_init'][()]),
                    'time_info_reference_only': jsonable(run['time_info'][()]),
                    'fixed_window_hours': [30.0, 35.0], 'fixed_window_end_exclusive': True,
                    'measurement_column_indices_zero_based': list(range(1, 42)),
                    'measurement_labels': labels[1:42],
                    'raw_row_interval_zero_based': [600, 700],
                }
                if pd.shape[0] < 700:
                    record.update(status='excluded', reason='run_ended_before_complete_fixed_window')
                else:
                    # Row interval is frozen from the official standard grid.
                    # Verify actual timestamps, never shift using per-run truth.
                    block = pd[600:700, :42]
                    times = block[:, 0]
                    expected_time = np.arange(600, 700, dtype=float) * 0.05
                    if block.shape != (100, 42) or not np.allclose(times, expected_time, rtol=0, atol=1e-8):
                        record.update(status='excluded', reason='fixed_timestamp_grid_mismatch')
                    elif not np.isfinite(block).all():
                        record.update(status='excluded', reason='nonfinite_fixed_window_values')
                    else:
                        x = block[:, 1:42].copy()
                        mean = x.mean(axis=0)
                        np.savez_compressed(npz_path, time_hours=times, measurements=x, mean_measurements=mean)
                        with np.load(npz_path, allow_pickle=False) as check:
                            if not np.array_equal(check['measurements'], x) or not np.array_equal(check['mean_measurements'], mean):
                                raise ValueError('Array readback mismatch')
                        record.update(status='included', npz_file=f'runs/{stem}.npz',
                                      npz_sha256=digest(npz_path),
                                      measurements_float64_c_order_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                                      included_time_points=100)
                write_json(meta_path, record)
                records.append(record)
                print(f'IDV{fault} Run{run_id} seed={seed} {record["status"]}', flush=True)
    finally:
        suffix = f'_runs{run_ids[0]:04d}-{run_ids[-1]:04d}' if run_ids else '_runs_empty'
        write_json(out / f'http_receipt_fault{fault:02d}{suffix}.json', remote.receipt())
        remote.close()
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--faults', default=','.join(map(str, range(1, 29))))
    p.add_argument('--runs', default='1:60', help='Inclusive a:b or comma separated run IDs')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--run-chunk-size', type=int, default=0,
                   help='Scheduling only: 0 keeps one job per fault; positive values split run IDs into disjoint chunks')
    p.add_argument('--max-mb-per-fault', type=int, default=256)
    args = p.parse_args()
    faults = [int(x) for x in args.faults.split(',')]
    if ':' in args.runs:
        start, end = map(int, args.runs.split(':'))
        run_ids = list(range(start, end + 1))
    else:
        run_ids = [int(x) for x in args.runs.split(',')]
    if len(set(faults)) != len(faults) or any(f < 1 or f > 28 for f in faults):
        raise ValueError('Fault IDs must be unique and in 1..28')
    if len(set(run_ids)) != len(run_ids) or any(r < 1 or r > 200 for r in run_ids):
        raise ValueError('Run IDs must be unique and in 1..200')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        'protocol_version': 'tep_minimal_v1',
        'source_doi': '10.11583/DTU.13385936.v1', 'source_url': SOURCE_URL,
        'source_full_file_bytes': SOURCE_SIZE, 'published_full_file_md5': SOURCE_MD5,
        'full_file_md5_verified': False, 'mode': 1, 'fault_ids': faults,
        'magnitude_percent': 100, 'requested_run_ids_per_fault': run_ids,
        'task': f'{len(faults)}-way diagnosis conditional on known fault occurrence; no healthy class',
        'input': 'mean of each of 41 measured channels during fixed [30,35) h',
        'acquisition_unit': 'one measured channel over the complete fixed window',
        'window_zero_based_rows': [600, 700], 'window_time_points': 100,
        'columns_zero_based': list(range(1, 42)),
        'disallowed_model_inputs': ['time', 'manipulated variables', 'additional_meas', 'idv_monitoring',
                                    'idv_init', 'setpoint_init', 'time_info', 'run/seed IDs', 'all source attrs',
                                    'termination status', 'fault paths'],
        'split': {'group': 'actual numeric seed across ALL faults; RunID is not a seed',
                  'salt': SALT, 'hash': 'int(sha256(salt + pipe + decimal_seed)[:16],16) modulo 100',
                  'buckets': {'train': [0, 70], 'validation': [70, 85], 'test': [85, 100]}},
        'both_completed_and_stopped_branches_searched': True,
        'excluded_window_policy': 'Explicit manifest record; no zero-fill; report exclusions by fault and split.',
        'scope': 'feasibility baseline, not causal root-cause ground truth or final SCI evidence',
    }
    protocol_path = out / 'protocol_frozen_before_extraction.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
            raise ValueError('Existing protocol differs. Use a separate output directory.')
    else:
        write_json(protocol_path, protocol)
    jobs = extraction_jobs(faults, run_ids, str(out), args.cache,
                           args.max_mb_per_fault, args.run_chunk_size)
    records = []
    if args.workers == 1:
        for job in jobs:
            records.extend(worker(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(worker, job) for job in jobs]):
                records.extend(future.result())
    records.sort(key=lambda r: (r['fault_id'], r['run_id']))
    (out / 'run_manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')
    included = [r for r in records if r['status'] == 'included']
    if len(records) != len(faults) * len(run_ids):
        raise ValueError('Coverage mismatch')
    seed_split = {}
    for r in records:
        if r['seed'] in seed_split and seed_split[r['seed']] != r['split']:
            raise ValueError('Seed crosses partitions')
        seed_split[r['seed']] = r['split']
    if included:
        x = np.stack([np.load(out / r['npz_file'], allow_pickle=False)['mean_measurements'] for r in included])
        np.savez_compressed(out / 'baseline_arrays.npz', X=x,
                            y=np.array([r['fault_id'] - 1 for r in included]),
                            seed=np.array([r['seed'] for r in included]),
                            run_id=np.array([r['run_id'] for r in included]),
                            split=np.array([r['split'] for r in included]))
    counts = {}
    for r in records:
        key = f'{r["fault_id"]}/{r["split"]}/{r["status"]}'
        counts[key] = counts.get(key, 0) + 1
    class_split_counts = {
        str(f): {split: sum(r['fault_id'] == f and r['split'] == split and r['status'] == 'included' for r in records)
                 for split in ['train', 'validation', 'test']}
        for f in faults
    }
    missing_class_splits = [{'fault_id': int(f), 'split': split}
                            for f, splits in class_split_counts.items() for split, count in splits.items() if count == 0]
    summary = {'records_requested': len(faults) * len(run_ids), 'records_manifest': len(records),
               'included': len(included), 'excluded': len(records) - len(included),
               'unique_seeds': len(seed_split), 'counts_fault_split_status': counts,
               'included_class_split_counts': class_split_counts,
               'class_splits_with_zero_included': missing_class_splits,
               'seed_cross_partition_violations': 0, 'all_requested_runs_accounted_for': True,
               'array_rows_match_included_manifest_order': True,
               'selection_bias_note': 'Runs without a full [30,35) h observation window are excluded; quantify by fault.',
               'source_full_file_md5_verified': False,
               'protocol_sha256': digest(protocol_path)}
    write_json(out / 'extraction_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
