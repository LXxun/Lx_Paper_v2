#!/usr/bin/env python3
"""Read bounded subsets of the official DTU TEP HDF5 without a full download.

Dependencies: numpy, h5py; optional truststore uses OS certificate trust.
All transfers require HTTP 206 with exact Content-Range and length. A server
returning HTTP 200 is rejected before its body is read. Cached blocks are
source byte ranges, not a claim that the full published file MD5 was verified.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

LOCAL_DEPS = Path(__file__).resolve().parents[1] / 'tep_deps'
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass
import h5py
import numpy as np

SOURCE_URL = 'https://ndownloader.figshare.com/files/26003087'
SOURCE_SIZE = 23924710848
SOURCE_MD5 = 'c79ecc6d12a5ccb49caffcd8f531feae'


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, size, cache_dir, block_size=1048576, max_bytes=536870912):
        super().__init__()
        self.url = url
        self.resolved_url = url
        self.size = size
        self.block_size = block_size
        self.pos = 0
        self.max_bytes = max_bytes
        self.transferred = 0
        self.requests = 0
        self.cache_hits = 0
        self.etag = None
        self.cache = Path(cache_dir) / hashlib.sha256(url.encode()).hexdigest()[:16]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.read_ranges = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if pos < 0:
            raise ValueError('negative seek')
        self.pos = pos
        return pos

    def _block(self, start):
        end = min(self.size, start + self.block_size) - 1
        length = end - start + 1
        target = self.cache / f'{start}_{end}.bin'
        checksum = self.cache / f'{start}_{end}.sha256'
        if self.block_size < 1048576:
            large_start = start // 1048576 * 1048576
            large_end = min(self.size, large_start + 1048576) - 1
            large_target = self.cache / f'{large_start}_{large_end}.bin'
            large_checksum = self.cache / f'{large_start}_{large_end}.sha256'
            if large_target.exists() and large_checksum.exists() and end <= large_end:
                cached = large_target.read_bytes()
                if len(cached) == large_end - large_start + 1 and hashlib.sha256(cached).hexdigest() == large_checksum.read_text().strip():
                    self.cache_hits += 1
                    return cached[start - large_start:end - large_start + 1]
        if target.exists() and checksum.exists():
            data = target.read_bytes()
            if len(data) == length and hashlib.sha256(data).hexdigest() == checksum.read_text().strip():
                self.cache_hits += 1
                return data
        if self.transferred + length > self.max_bytes:
            raise RuntimeError(f'HTTP byte limit reached: {self.max_bytes}')
        # Figshare redirects to signed storage URLs. Re-resolve the canonical URL
        # for each range; reusing a signed URL can fail for a different Range.
        request = urllib.request.Request(self.url, headers={
            'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity',
            'User-Agent': 'TEP-research-subset/1.0',
        })
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    expected = f'bytes {start}-{end}/{self.size}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise RuntimeError(f'Range unsupported/mismatched: {response.status}, {response.headers.get("Content-Range")}')
                    etag = response.headers.get('ETag')
                    if self.etag is not None and etag != self.etag:
                        raise RuntimeError('Remote object ETag changed within session')
                    self.etag = etag
                    self.resolved_url = response.geturl()
                    data = response.read(length + 1)
                if len(data) != length:
                    raise RuntimeError(f'Wrong range length: {len(data)} != {length}')
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
        self.transferred += length
        self.requests += 1
        digest = hashlib.sha256(data).hexdigest()
        target.write_bytes(data)
        checksum.write_text(digest + '\n')
        self.read_ranges.append({'start': start, 'end': end, 'sha256': digest})
        print(f'range {self.requests}: {start}-{end}; transferred={self.transferred}', file=sys.stderr, flush=True)
        return data

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.pos
        size = min(size, self.size - self.pos)
        chunks = []
        while size > 0:
            start = self.pos // self.block_size * self.block_size
            block = self._block(start)
            inner = self.pos - start
            part = block[inner:inner + size]
            chunks.append(part)
            self.pos += len(part)
            size -= len(part)
        return b''.join(chunks)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)

    def receipt(self):
        return {'source_url': self.url, 'source_size': self.size,
                'published_full_file_md5': SOURCE_MD5, 'full_file_md5_verified': False,
                'http_bytes_transferred_this_session': self.transferred,
                'http_requests_this_session': self.requests,
                'cache_hits': self.cache_hits, 'etag': self.etag,
                'newly_fetched_ranges': self.read_ranges}


def jsonable(value):
    if isinstance(value, np.ndarray):
        return [jsonable(x) for x in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [jsonable(x) for x in value]
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='backslashreplace')
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    return value


def describe(obj, read_values=False):
    if isinstance(obj, h5py.Group):
        return {'path': obj.name, 'kind': 'group', 'keys': list(obj.keys()),
                'attrs': jsonable(dict(obj.attrs))}
    result = {'path': obj.name, 'kind': 'dataset', 'shape': obj.shape,
              'dtype': str(obj.dtype), 'chunks': obj.chunks,
              'compression': obj.compression, 'attrs': jsonable(dict(obj.attrs))}
    if read_values:
        result['values'] = jsonable(obj[()])
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['inspect', 'extract'])
    p.add_argument('--out', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--max-mb', type=int, default=512)
    p.add_argument('--faults', default='1,2,4,6,7,8')
    p.add_argument('--runs', default='1,2,3')
    p.add_argument('--magnitude', type=int, default=100)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    remote = HTTPRangeFile(SOURCE_URL, SOURCE_SIZE, args.cache, max_bytes=args.max_mb * 1024**2)
    try:
        with h5py.File(remote, 'r') as h5:
            if args.action == 'inspect':
                result = {'root': describe(h5), 'mode': describe(h5['Mode1'])}
                for label in ['Processdata_Labels', 'Additional_Meas_Labels']:
                    result[label] = describe(h5[label], read_values=True)
                fault_group = h5['Mode1/SingleFault']
                result['single_fault'] = describe(fault_group)
                result['probed_runs'] = []
                write_json(out / 'inspection.json', result)
                for fault, run_id in [(1, 1), (2, 1), (1, 2)]:
                    for status in ['SimulationCompleted', 'SimulationStopped']:
                        path = f'Mode1/SingleFault/{status}/IDV{fault}/Mode1_IDVInfo_{fault}_100/Run{run_id}'
                        if path not in h5:
                            continue
                        run = h5[path]
                        item = describe(run)
                        item['datasets'] = {
                            name: describe(run[name], read_values=name not in ['processdata', 'additional_meas', 'economic_data', 'idv_monitoring'])
                            for name in run
                        }
                        pd = run['processdata']
                        item['processdata_corner'] = jsonable(pd[:3, :3])
                        result['probed_runs'].append(item)
                        write_json(out / 'inspection.json', result)
                        print(f'inspected {path}', file=sys.stderr, flush=True)
                        break
                write_json(out / 'inspection.json', result)
            else:
                faults = [int(x) for x in args.faults.split(',')]
                runs = [int(x) for x in args.runs.split(',')]
                rows = []
                with h5py.File(out / 'tep_mode1_subset.h5', 'w') as dst:
                    for label in ['Processdata_Labels', 'Additional_Meas_Labels']:
                        src = h5[label]
                        target = dst.create_dataset(label, data=src[()])
                        for key, value in src.attrs.items():
                            target.attrs[key] = value
                    for fault in faults:
                        for run_id in runs:
                            candidates = []
                            for status in ['SimulationCompleted', 'SimulationStopped']:
                                path = f'Mode1/SingleFault/{status}/IDV{fault}/Mode1_IDVInfo_{fault}_{args.magnitude}/Run{run_id}'
                                if path in h5:
                                    candidates.append(path)
                            if len(candidates) != 1:
                                raise ValueError(f'Expected one status for fault={fault}, run={run_id}, found {candidates}')
                            path = candidates[0]
                            src_run = h5[path]
                            target_run = dst.require_group(path)
                            for key, value in src_run.attrs.items():
                                target_run.attrs[key] = value
                            entry = {'source_path': path, 'fault_id': fault, 'run_id': run_id,
                                     'magnitude_percent': args.magnitude,
                                     'status': path.split('/')[2], 'datasets': {}}
                            for name in src_run:
                                src = src_run[name]
                                if not isinstance(src, h5py.Dataset):
                                    raise ValueError(f'Unexpected nested group: {src.name}')
                                value = src[()]
                                kwargs = {'compression': 'gzip', 'shuffle': True} if value.ndim and value.size > 100 else {}
                                target = target_run.create_dataset(name, data=value, **kwargs)
                                for key, attr in src.attrs.items():
                                    target.attrs[key] = attr
                                entry['datasets'][name] = {'shape': value.shape, 'dtype': str(value.dtype),
                                                          'array_sha256': hashlib.sha256(value.tobytes()).hexdigest()}
                                if name in ['idv_init', 'time_info', 'setpoint_init']:
                                    entry['datasets'][name]['values'] = jsonable(value)
                            rows.append(entry)
                            print(f'extracted {path}', file=sys.stderr, flush=True)
                write_json(out / 'subset_manifest.json', {'records': rows, 'count': len(rows),
                           'fault_ids_are_sensor_root_causes': False,
                           'split_requirement': 'Group all data sharing a run/seed across faults and conditions into the same partition.'})
    finally:
        write_json(out / 'http_range_receipt.json', remote.receipt())
        remote.close()


if __name__ == '__main__':
    main()
