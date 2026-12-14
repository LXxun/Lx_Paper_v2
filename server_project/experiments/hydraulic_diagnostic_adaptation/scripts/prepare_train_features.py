"""HYD-002: deterministic training-row temporal features, server execution only."""
import argparse
from pathlib import Path
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--source-root', type=Path, required=True)
    a = p.parse_args()
    root, source = a.root.resolve(), a.source_root.resolve()
    assert platform.system() == 'Linux'
    assert root.is_relative_to(Path(__file__).resolve().parents[3])
    assert source.is_relative_to(Path(__file__).resolve().parents[3]) and source != root
    out = root/'data/train_temporal.npz'
    assert not out.exists(), 'Never overwrite frozen output.'
    start = time.perf_counter()
    (root/'data').mkdir(parents=True, exist_ok=True)
    (root/'provenance').mkdir(exist_ok=True)
    source_manifest = json.loads((source/'record_manifest.json').read_text())
    checked = []
    for e in source_manifest['files']:
        assert sha(source/e['path']) == e['sha256'], e['path']
        checked.append(e)
    (root/'provenance/source_preservation_before.json').write_text(json.dumps({
        'utc': datetime.now(timezone.utc).isoformat(), 'source_manifest_sha256': sha(source/'record_manifest.json'),
        'files': checked, 'source_unchanged': True}, indent=2)+'\n')
    with np.load(source/'data/processed/train.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    assert len(data['X']) == 1360 and data['X'].shape[1:] == (14,4)
    ids = data['cycle_ids']
    lookup = {int(c): i for i,c in enumerate(ids)}
    temporal = np.empty((len(ids),14,16), dtype=np.float64)
    audits = []
    for j,ch in enumerate(data['physical_channels'].tolist()):
        path = source/'data/raw/uci_original'/f'{ch}.txt'
        channel_start = time.perf_counter()
        rate = 100 if ch.startswith('PS') or ch == 'EPS1' else 10 if ch.startswith('FS') else 1
        seen = set()
        max_error = 0.
        with path.open() as f:
            for cycle_id,line in enumerate(f,1):
                if cycle_id not in lookup:
                    continue  # do not parse validation/test numeric values
                x = np.fromstring(line, sep=' ', dtype=np.float64)
                assert x.shape == (60*rate,) and np.isfinite(x).all()
                i = lookup[cycle_id]
                base = np.array([x.mean(),x.std(ddof=0),x.min(),x.max()])
                error = float(np.max(np.abs(base-data['X'][i,j])))
                max_error = max(max_error,error)
                np.testing.assert_allclose(base,data['X'][i,j],rtol=1e-12,atol=1e-12)
                segments = x.reshape(6,10*rate)
                temporal[i,j] = np.r_[base,np.stack([segments.mean(axis=1),segments.std(axis=1,ddof=0)],axis=1).ravel()]
                seen.add(cycle_id)
        assert len(seen) == len(ids)
        audits.append({'channel':ch,'parsed_training_rows':len(seen),'samples_per_cycle':60*rate,
                       'base_max_abs_error':max_error,'seconds':time.perf_counter()-channel_start})
        print(json.dumps(audits[-1]),flush=True)
    assert np.isfinite(temporal).all()
    meta = {k:v for k,v in data.items() if k not in ['X','statistics']}
    names = ['mean','std_ddof0','min','max'] + [f'bin{b}_{s}' for b in range(6) for s in ['mean','std_ddof0']]
    np.savez_compressed(out,X=temporal,statistics=np.array(names),**meta)
    audit = {'status':'passed','scope':'training physical channels only','no_new_cycle_samples':True,
             'training_shape':list(temporal.shape),'channel_audits':audits,
             'total_seconds':time.perf_counter()-start,'output_sha256':sha(out),
             'training_npz_sha256':sha(source/'data/processed/train.npz'),
             'protocol_sha256':sha(root/'configs/protocol.json'),
             'numeric_data_read':['source data/processed/train.npz','raw sensor rows whose IDs occur in training'],
             'validation_test_npz_loaded':False}
    (root/'provenance/train_feature_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit),flush=True)


if __name__ == '__main__':
    main()
