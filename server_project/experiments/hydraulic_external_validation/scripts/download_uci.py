"""Download original UCI 447 archive, record provenance, safely extract once."""
from pathlib import Path
import hashlib
import json
import time
import urllib.request
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
URL = 'https://archive.ics.uci.edu/static/public/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems.zip'

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    (ROOT/'provenance').mkdir(exist_ok=True)
    dest = RAW/'uci_447_original.zip'
    receipt = ROOT/'provenance/download.json'
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding='utf-8'))
        assert sha(dest) == old['archive_sha256']
        print('Original archive already verified; no overwrite.')
        return
    assert not dest.exists(), 'Existing unrecorded archive requires inspection.'
    start = time.perf_counter()
    req = urllib.request.Request(URL, headers={'User-Agent': 'Research-reproducibility/1.0'})
    partial = dest.with_suffix('.part')
    assert not partial.exists()
    with urllib.request.urlopen(req, timeout=60) as response, partial.open('wb') as f:
        final_url = response.url
        headers = dict(response.headers)
        while b := response.read(1024 * 1024):
            f.write(b)
    partial.rename(dest)
    files = []
    extract = RAW/'uci_original'
    extract.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest) as archive:
        assert archive.testzip() is None
        for member in archive.infolist():
            target = (extract/member.filename).resolve()
            assert target.is_relative_to(extract.resolve()), member.filename
            assert not target.exists(), target
            archive.extract(member, extract)
            if target.is_file():
                files.append({'path':target.relative_to(ROOT).as_posix(),'bytes':target.stat().st_size,'sha256':sha(target)})
    record = {'dataset':'UCI 447 Condition monitoring of hydraulic systems',
              'doi':'10.24432/C5CW21','license':'CC BY 4.0',
              'source_url':URL,'resolved_url':final_url,
              'retrieved_utc':datetime.now(timezone.utc).isoformat(),
              'archive_bytes':dest.stat().st_size,'archive_sha256':sha(dest),
              'response_headers':headers,'elapsed_seconds':time.perf_counter()-start,
              'files':files}
    receipt.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:record[k] for k in ['archive_bytes','archive_sha256','elapsed_seconds']}))
    print([r['path'] for r in files])

if __name__ == '__main__':
    main()
