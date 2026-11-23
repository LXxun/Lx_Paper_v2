#!/usr/bin/env python3
"""Read-only HDF5 group enumeration diagnosis; never reads processdata values.

All downloaded debug bytes and reports go to a separate diagnostics directory.
Existing range-cache files are inspected/read only. A second reader downloads
fresh ranges, distinguishing a cached-byte issue from a reproducible HDF5 issue.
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
import time
import traceback
import urllib.request


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('+Infinity' if value > 0 else '-Infinity')
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='backslashreplace')
    if isinstance(value, (tuple, list)):
        return [json_value(x) for x in value]
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if hasattr(value, 'tolist'):
        return json_value(value.tolist())
    if hasattr(value, 'item'):
        return json_value(value.item())
    return value


def save(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(json_value(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def call(fn):
    begin = time.monotonic()
    try:
        value = fn()
        return {'ok': True, 'value': json_value(value), 'seconds': time.monotonic() - begin}
    except Exception as exc:
        return {'ok': False, 'error_type': type(exc).__name__, 'error': str(exc),
                'traceback': traceback.format_exc(), 'seconds': time.monotonic() - begin}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--project-root', required=True, type=Path)
    p.add_argument('--faults', default='6,12,13,18,28')
    p.add_argument('--output-name', default='metadata_debug_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    p.add_argument('--skip-fresh', action='store_true', help='Only cached-byte reader; default also checks newly downloaded bytes')
    a = p.parse_args()
    root, project = a.root.resolve(), a.project_root.resolve()
    if platform.system() != 'Linux' or not root.is_relative_to('/home/ubuntu/lx_project') or not project.is_relative_to('/home/ubuntu/lx_project'):
        raise ValueError('Execute only on the authorized lx_project server')
    if Path(a.output_name).name != a.output_name or a.output_name in ('.', '..'):
        raise ValueError('output-name must be one directory name')
    out = root / 'diagnostics' / a.output_name
    out.mkdir(parents=True, exist_ok=False)
    faults = [int(x) for x in a.faults.split(',')]
    if any(x < 1 or x > 28 for x in faults) or len(set(faults)) != len(faults):
        raise ValueError('Distinct fault IDs 1..28 required')
    meta_path = root / 'data/official_metadata/figshare_metadata.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    source = next(x for x in meta['files'] if x['name'] == 'TEP_Mode2.h5')
    url, size = source['download_url'], int(source['size'])
    old_cache = root / 'data/http_cache' / hashlib.sha256(url.encode()).hexdigest()[:16]
    legacy_path = project / 'scripts/tep_range_subset.py'
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('tep_range_debug_readonly', legacy_path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    h5py = legacy.h5py

    def header_probe():
        request = urllib.request.Request(url, headers={'Range': 'bytes=0-63', 'Accept-Encoding': 'identity',
                                                      'User-Agent': 'TEP-condition-metadata-debug/1.0'})
        with urllib.request.urlopen(request, timeout=90) as response:
            expected = f'bytes 0-63/{size}'
            if response.status != 206 or response.headers.get('Content-Range') != expected:
                raise ValueError(f'Unexpected byte-range response: {response.status}, {response.headers.get("Content-Range")}')
            value = response.read(65)
            if len(value) != 64:
                raise ValueError('Header probe length mismatch')
            etag = response.headers.get('ETag')
            return {'source_url': url, 'status': response.status, 'content_range': response.headers.get('Content-Range'),
                    'etag': etag, 'last_modified': response.headers.get('Last-Modified'),
                    'first_64_bytes_hex': value.hex(), 'first_64_bytes_sha256': hashlib.sha256(value).hexdigest(),
                    'hdf5_signature_at_zero': value[:8] == b'\x89HDF\r\n\x1a\n',
                    'superblock_version_byte': value[8],
                    'published_md5': source['computed_md5'],
                    'etag_is_not_assumed_to_be_file_md5': True}

    summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'faults': faults,
        'metadata_sha256': sha(meta_path), 'source': source, 'legacy_module_sha256': sha(legacy_path),
        'h5py_version': h5py.__version__, 'hdf5_version': h5py.version.hdf5_version,
        'hdf5_build_info': str(h5py.version.info), 'python_version': sys.version,
        'nonfinite_metadata_encoding': 'Nonfinite metadata floats are represented by explicit strings NaN/+Infinity/-Infinity; original source bytes are unchanged.',
        'processdata_values_read': False, 'old_cache_readonly': str(old_cache),
        'independent_http_header_probe': call(header_probe), 'readers': {}}
    save(out / 'environment_and_header.json', summary)
    print(json.dumps({'environment': summary['h5py_version'], 'hdf5': summary['hdf5_version'],
                      'header': summary['independent_http_header_probe']}, ensure_ascii=False), flush=True)

    for reader_name in (['existing_cache'] if a.skip_fresh else ['existing_cache', 'fresh_ranges']):
        cache_checks = {}

        class DebugRangeFile(legacy.HTTPRangeFile):
            def _block(self, start):
                end = min(self.size, start + self.block_size) - 1
                if reader_name == 'existing_cache':
                    base = start // 1048576 * 1048576
                    candidates = [(base, min(self.size, base + 1048576) - 1), (start, end)]
                    for left, right in candidates:
                        path = old_cache / f'{left}_{right}.bin'
                        digest_path = old_cache / f'{left}_{right}.sha256'
                        if not path.exists() and not digest_path.exists():
                            continue
                        key = str(path)
                        if path.exists() and digest_path.exists():
                            data = path.read_bytes()
                            actual_sha = hashlib.sha256(data).hexdigest()
                            claimed_sha = digest_path.read_text().strip()
                            valid = len(data) == right - left + 1 and actual_sha == claimed_sha
                            cache_checks[key] = {'bytes': len(data), 'expected_bytes': right - left + 1,
                                'actual_sha256': actual_sha, 'sidecar_sha256': claimed_sha, 'valid': valid}
                            if valid and left <= start and right >= end:
                                self.cache_hits += 1
                                return data[start-left:end-left+1]
                        else:
                            cache_checks[key] = {'valid': False, 'bin_exists': path.exists(),
                                                 'sidecar_exists': digest_path.exists()}
                return super()._block(start)

        remote = DebugRangeFile(url, size, out / 'http_cache' / reader_name,
                                block_size=65536, max_bytes=512 * 1024 * 1024)
        reader_result = {'groups': [], 'reader': reader_name, 'processdata_values_read': False}
        try:
            with h5py.File(remote, 'r') as h5:
                reader_result['root_keys_comprehension'] = call(lambda: [name for name in h5])
                for fault in faults:
                    for branch in ('SimulationCompleted', 'SimulationStopped'):
                        path = f'Mode2/SingleFault/{branch}/IDV{fault}/Mode2_IDVInfo_{fault}_100'
                        item = {'path': path, 'fault': fault, 'branch': branch}
                        item['exists'] = call(lambda: path in h5)
                        try:
                            group = h5[path]
                        except Exception as exc:
                            item['open'] = {'ok': False, 'error_type': type(exc).__name__, 'error': str(exc)}
                            reader_result['groups'].append(item)
                            save(out / f'{reader_name}_fault{fault:02d}_{branch}.json', item)
                            print(json.dumps({'reader': reader_name, 'path': path, 'open': item['open']}, ensure_ascii=False), flush=True)
                            continue
                        item['open'] = {'ok': True}
                        item['object_address'] = call(lambda: int(h5py.h5o.get_info(group.id).addr))
                        item['len_group'] = call(lambda: len(group))
                        item['list_group_keys'] = call(lambda: list(group.keys()))
                        item['keys_without_length_hint'] = call(lambda: [name for name in group])
                        item['list_explicit_iterator'] = call(lambda: list(iter(group)))

                        def lowlevel_iterate():
                            names = []
                            def visitor(name):
                                names.append(json_value(name))
                                return None
                            result = group.id.links.iterate(visitor)
                            return {'names': names, 'return_value': json_value(result)}

                        item['lowlevel_links_iterate'] = call(lowlevel_iterate)
                        item['lowlevel_get_num_objs'] = call(lambda: int(group.id.get_num_objs()))
                        item['direct_run_metadata'] = {}
                        for run_id in (1, 20):
                            def run_metadata(run_id=run_id):
                                run = h5[path + f'/Run{run_id}']
                                return {'attrs': legacy.jsonable(dict(run.attrs)),
                                        'processdata_shape_only': list(run['processdata'].shape)}
                            item['direct_run_metadata'][str(run_id)] = call(run_metadata)
                        reader_result['groups'].append(item)
                        save(out / f'{reader_name}_fault{fault:02d}_{branch}.json', item)
                        print(json.dumps({'reader': reader_name, 'path': path,
                            **{key: {'ok': item[key]['ok'], 'value': item[key].get('value') if key == 'len_group' else None,
                                     'error': item[key].get('error')} for key in ('len_group', 'list_group_keys', 'keys_without_length_hint', 'lowlevel_links_iterate')}}, ensure_ascii=False), flush=True)
        except Exception as exc:
            reader_result['reader_error'] = {'type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc()}
        finally:
            receipt = remote.receipt()
            receipt['published_full_file_md5'] = source['computed_md5']
            receipt['full_file_md5_verified'] = False
            reader_result['receipt'] = receipt
            reader_result['touched_old_cache_checks'] = cache_checks
            reader_result['all_touched_old_cache_blocks_integrity_valid'] = all(x['valid'] for x in cache_checks.values())
            save(out / f'{reader_name}_summary.json', reader_result)
            remote.close()
        summary['readers'][reader_name] = reader_result
    summary['interpretation_rules'] = [
        'If list(keys) and len fail but comprehension and low-level iteration succeed on fresh ranges, suspect length/count path rather than missing source data.',
        'If a failure vanishes with fresh ranges, inspect touched cached-block integrity and source-object identity before reusing the cache.',
        'If enumeration fails for every reader, retain the exception and direct-lookup evidence; do not silently treat the branch as empty.',
        'No method performance, observation values, fault selection, or model parameters were inspected or changed.'
    ]
    save(out / 'complete.json', summary)
    print(json.dumps({'output': str(out), 'status': 'DEBUG_COMPLETE', 'processdata_values_read': False}), flush=True)


if __name__ == '__main__':
    main()
