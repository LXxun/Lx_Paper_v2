"""Verify preserved source snapshots before the authorized final evaluation."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    assert platform.system() == 'Linux'
    assert root.is_relative_to(Path(__file__).resolve().parents[3])
    expected = json.loads((root/'provenance/local_source_manifest_hashes.json').read_text())
    counts = [124, 77, 70, 89]
    snapshot = {}
    for (name, digest), count in zip(expected.items(), counts):
        source = root.parent/name
        manifest = source/'record_manifest.json'
        assert sha(manifest) == digest, ('Local/server source version differs', name)
        records = json.loads(manifest.read_text())['files']
        assert len(records) == count
        for row in records:
            path = (source/row['path']).resolve()
            assert path.is_relative_to(source)
            assert path.stat().st_size == row['bytes']
            assert sha(path) == row['sha256'], path
        snapshot[name] = {'manifest_sha256': digest, 'files': records}
    with (root/'provenance/source_preservation_before.json').open('x') as f:
        json.dump(snapshot, f, indent=2)
    receipt = {'status': 'PASS', 'utc': datetime.now(timezone.utc).isoformat(),
               'source_files_verified': sum(counts), 'source_file_counts': dict(zip(expected, counts)),
               'server_root': str(root), 'local_server_manifest_match': True,
               'method_core_sha256': sha(root.parent/'hydraulic_partial_observation/scripts/lda_acquisition.py'),
               'final_test_authorization': 'Explicit user instruction recorded in HYD-005 protocol; original source authorization metadata preserved.'}
    with (root/'provenance/preflight.json').open('x') as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
