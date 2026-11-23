#!/usr/bin/env python3
"""Inspect timestamp quality for frozen selected records; no policy evaluation.

Does not modify the extractor, frozen selection, protocol, or extraction outputs.
Only debug reports and new cache misses are written to its diagnostics directory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('+Infinity' if value > 0 else '-Infinity')
    if isinstance(value, bytes):
        return value.decode(errors='backslashreplace')
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if hasattr(value, 'tolist'):
        return safe(value.tolist())
    return value


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(safe(value), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--project-root', type=Path, required=True)
    ap.add_argument('--cases', default='mode1_mag50:6:7,mode1_mag50:5:14')
    ap.add_argument('--full-width-check', action='store_true')
    ap.add_argument('--output-name', default='window_debug_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    args = ap.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    if platform.system() != 'Linux' or not root.is_relative_to('/home/ubuntu/lx_project') or not project.is_relative_to('/home/ubuntu/lx_project'):
        raise ValueError('Execute only on the authorized server')
    if Path(args.output_name).name != args.output_name or args.output_name in ('.', '..'):
        raise ValueError('Use one output directory name')
    out = root / 'diagnostics' / args.output_name
    out.mkdir(parents=True, exist_ok=False)
    module_path = project / 'scripts/tep_range_subset.py'
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('tep_window_debug_range', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np = module.np
    audit = json.loads((root / 'data/audit_report.json').read_text())
    protocol = root / 'configs/protocol.json'
    summary = {'protocol_sha256': sha(protocol), 'extractor_unchanged': True,
               'process_values_used_only_for_data_quality': True, 'model_fits_or_evaluations': 0, 'cases': []}
    for case in args.cases.split(','):
        name, fault_text, run_text = case.split(':')
        fault, run_id = int(fault_text), int(run_text)
        selection_path = root / 'data' / name / 'selection_manifest.jsonl'
        selection = [json.loads(line) for line in selection_path.read_text().splitlines() if line.strip()]
        candidates = [r for r in selection if r['fault_id'] == fault and r['run_id'] == run_id]
        if len(candidates) != 1:
            raise ValueError(f'Case is not a unique frozen selected source: {case}')
        record = candidates[0]
        source = audit['conditions'][name]['source']
        url, size = source['url'], source['size']
        old_cache = root / 'data/http_cache' / hashlib.sha256(url.encode()).hexdigest()[:16]

        class ReadOnlyFallbackRange(module.HTTPRangeFile):
            def _block(self, start):
                end = min(self.size, start + self.block_size) - 1
                large_start = start // 1048576 * 1048576
                for left, right in ((large_start, min(self.size, large_start + 1048576) - 1), (start, end)):
                    path = old_cache / f'{left}_{right}.bin'
                    checksum = old_cache / f'{left}_{right}.sha256'
                    if path.exists() and checksum.exists():
                        data = path.read_bytes()
                        if len(data) == right - left + 1 and hashlib.sha256(data).hexdigest() == checksum.read_text().strip():
                            self.cache_hits += 1
                            return data[start-left:end-left+1]
                return super()._block(start)

        remote = ReadOnlyFallbackRange(url, size, out / 'http_cache', block_size=65536, max_bytes=128 * 1024 * 1024)
        result = {'case': case, 'source_path': record['source_path'], 'seed': record['seed'],
                  'selection_manifest_sha256': sha(selection_path), 'source_dtype': None}
        try:
            with module.h5py.File(remote, 'r') as h5:
                ds = h5[record['source_path'] + '/processdata']
                result.update(source_dtype=str(ds.dtype), source_shape=list(ds.shape),
                    source_itemsize=ds.dtype.itemsize, source_chunks=ds.chunks, source_compression=ds.compression)
                block = ds[600:700, :42]
                expected = np.arange(600, 700, dtype=float) * .05
                times = block[:, 0]
                error = times - expected[:len(times)]
                finite_error = np.isfinite(error)
                max_error = float(np.max(np.abs(error[finite_error]))) if finite_error.any() else float('nan')
                result.update(block_shape=list(block.shape), first_five_time_values=times[:5].tolist(),
                    last_five_time_values=times[-5:].tolist(), all_time_values=times.tolist(),
                    expected_first_five=expected[:5].tolist(), expected_last_five=expected[-5:].tolist(),
                    max_absolute_grid_error=max_error, finite_time_count=int(np.isfinite(times).sum()),
                    time_count=len(times), whole_block_finite=bool(np.isfinite(block).all()),
                    channel_nonfinite_counts=np.sum(~np.isfinite(block[:, 1:42]), axis=0).tolist(),
                    first_time_differences=np.diff(times)[:10].tolist(),
                    fixed_tolerance_1e8_pass=bool(block.shape == (100, 42) and np.allclose(times, expected, rtol=0, atol=1e-8)),
                    nonmatching_time_indices_at_1e8=np.flatnonzero(~np.isclose(times, expected[:len(times)], rtol=0, atol=1e-8)).tolist(),
                    full_fixed_block_float_bytes_sha256=hashlib.sha256(block.tobytes()).hexdigest())
                if np.issubdtype(ds.dtype, np.floating):
                    result['source_float_epsilon'] = float(np.finfo(ds.dtype).eps)
                if args.full_width_check:
                    full = ds[600:700, :]
                    columns = ds[600:700, 1:42]
                    result['full_width_check'] = {
                        'full_shape': list(full.shape),
                        'first_42_exactly_equal_including_nan': bool(np.array_equal(block, full[:, :42], equal_nan=True)),
                        'channels_direct_slice_equal_including_nan': bool(np.array_equal(block[:, 1:42], columns, equal_nan=True)),
                        'full_width_time_first_five': full[:5, 0].tolist(),
                        'full_width_time_last_five': full[-5:, 0].tolist()}
        finally:
            receipt = remote.receipt()
            receipt['published_full_file_md5'] = source['published_full_file_md5']
            result['receipt'] = receipt
            remote.close()
        save(out / f'{name}_fault{fault:02d}_run{run_id:04d}.json', result)
        summary['cases'].append(result)
        display = {k: v for k, v in result.items() if k not in ('all_time_values', 'receipt', 'channel_nonfinite_counts')}
        print(json.dumps(safe(display), ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    if sha(protocol) != summary['protocol_sha256']:
        raise ValueError('Frozen protocol changed during debug')
    save(out / 'complete.json', summary)
    print(json.dumps({'status': 'DEBUG_COMPLETE', 'output': str(out)}), flush=True)


if __name__ == '__main__':
    main()
