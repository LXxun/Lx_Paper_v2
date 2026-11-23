"""Freeze the completed EXP-014 reader documents and their supplementary ZIP."""
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / 'research_notes/reliability_stopping_exp014'
SNAP = ROOT / 'outputs/sci_minimal/results/reliability_stopping_exp014_snapshot'
REPORT = SNAP / 'outputs/reliability_stopping_exp014/report'
EXPERIMENT = SNAP / 'outputs/reliability_stopping_exp014/experiment'


def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def record(path, base):
    return {'path': path.relative_to(base).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def main():
    assert read(DOC / 'local_archive_verification.json')['status'] == 'passed'
    local = read(DOC / 'local_recompute.log')
    assert local['checks_passed']
    assert sha(DOC / 'protocol.md') == '0b95ba458e8ba49db1c8ec8e858339ab2a41901bbdf061d3315a4768049dd44d'
    assert read(EXPERIMENT / 'completion.json')['status'] == 'completed'
    originals = {p.relative_to(REPORT).as_posix(): p for p in REPORT.rglob('*') if p.is_file()}
    previews = {p.relative_to(DOC / 'results').as_posix(): p for p in (DOC / 'results').rglob('*') if p.is_file()}
    assert set(originals) == set(previews)
    rows = []
    for key, p in sorted(previews.items()):
        assert p.read_bytes() == originals[key].read_bytes()
        rows.append(record(p, DOC))
    dump(DOC / 'results_copy_manifest.json', {'verified_utc': datetime.now(timezone.utc).isoformat(),
         'files': rows, 'file_count': len(rows), 'all_identical_to_verified_snapshot_report': True})
    source = Path(__file__).resolve()
    shutil.copyfile(source, DOC / 'reproduction_scripts' / source.name)
    env = read(EXPERIMENT / 'evaluate_environment.json')
    dump(DOC / 'execution_verification.json', {
        'status': 'completed', 'experiment': 'EXP-014', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': sha(DOC / 'protocol.md'),
        'stopping_lock_sha256': sha(EXPERIMENT / 'stopping_lock_before_evaluation.json'),
        'core_and_driver_tests_passed': 19, 'independent_checks': local,
        'server_independent_report': read(REPORT / 'completion.json'),
        'development': read(EXPERIMENT / 'development_completion.json'),
        'confirmation': read(EXPERIMENT / 'evaluate_completion.json'),
        'environment': env, 'report_preview_files': len(rows),
        'complete_archive': read(DOC / 'packaging_attempt2_receipt.json'),
        'local_archive_verification_sha256': sha(DOC / 'local_archive_verification.json'),
        'claim_review_receipt_sha256': sha(DOC / 'claim_review_receipt.json'),
        'visual_review_receipt_sha256': sha(DOC / 'visual_review_receipt.json'),
        'independent_local_check_log_sha256': sha(DOC / 'local_recompute.log')})
    files = sorted(p for p in DOC.rglob('*') if p.is_file() and p.name not in {'record_manifest.json', 'sync_receipt.json'})
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'completed', 'experiment': 'EXP-014',
                'manifest_self_and_sync_receipt_excluded': True, 'files': [record(p, DOC) for p in files]}
    dump(DOC / 'record_manifest.json', manifest)
    archive = ROOT / 'outputs/sci_minimal/results/reliability_stopping_exp014_docs.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files + [DOC / 'record_manifest.json']:
            z.write(p, p.relative_to(DOC).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == len(files) + 1
        for row in manifest['files']:
            payload = z.read(row['path'])
            assert len(payload) == row['bytes'] and hashlib.sha256(payload).hexdigest() == row['sha256']
    receipt = {'status': 'completed', 'archive': str(archive), 'sha256': sha(archive),
               'bytes': archive.stat().st_size, 'archive_files': len(files) + 1,
               'manifest_files': len(files), 'report_files': len(rows)}
    dump(ROOT / 'outputs/sci_minimal/results/reliability_stopping_exp014_docs_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
