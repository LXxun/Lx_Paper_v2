"""Package the completed SCI register; copies artifacts without rerunning experiments."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re
import shutil
import zipfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    workspace = Path(__file__).resolve().parents[3]
    snapshot = workspace / 'outputs/sci_minimal/results/server_snapshot'
    records = workspace / 'research_notes/sci_experiment_records'
    attachments = []
    pairs = [
        (snapshot / 'docs' / name, records / 'protocols' / name)
        for name in ['minimal_protocol_v1.md', 'tep_baseline_protocol_v1.md',
                     'diagnostic_protocol_v2.md', 'tep_torch_protocol_v1.md']
    ]
    for ext in ['png', 'pdf']:
        pairs.append((snapshot / f'outputs/pilot_v1/scm/acquisition_curves.{ext}',
                      records / f'figures/scm_acquisition_curves.{ext}'))
        for name in ['tep_budget_bac', 'tep_full_feature_bac']:
            pairs.append((snapshot / f'outputs/next_experiments_report/{name}.{ext}',
                          records / f'figures/{name}.{ext}'))
    for relative in ['bundle_hashes_sha256.json', 'outputs/next_experiments_bundle_manifest.json']:
        pairs.append((snapshot / relative, records / 'provenance' / Path(relative).name))
    for name in ['build_experiment_register.py', 'package_experiment_records.py']:
        pairs.append((workspace / 'outputs/sci_minimal/scripts' / name, records / 'tools' / name))
    for source, target in pairs:
        if target.exists() and sha(target) != sha(source):
            raise RuntimeError(f'Existing attachment differs: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert sha(source) == sha(target)
        attachments.append({'path': target.relative_to(records).as_posix(),
                            'source_workspace_relative': source.relative_to(workspace).as_posix(),
                            'sha256': sha(source), 'bytes': source.stat().st_size})

    validation = json.loads((records / 'register_validation.json').read_text(encoding='utf-8'))
    assert validation['passed'] and validation['source_files_unchanged_before_after']
    for item in validation['generated_files']:
        target = records / item['path']
        assert sha(target) == item['sha256'], str(target)
    broken = []
    checked_links = 0
    for name in ['README.md', 'SCI实验记录.md', '论文论点与证据.md']:
        source = records / name
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', source.read_text(encoding='utf-8')):
            if '://' in target or target.startswith('#'):
                continue
            checked_links += 1
            if not (source.parent / target.split('#')[0]).exists():
                # The package manifest is generated immediately below.
                if target != 'record_package_manifest.json':
                    broken.append((name, target))
    assert not broken, broken
    excluded = {'record_package_manifest.json', 'sync_receipt.json'}
    payload_files = sorted(p for p in records.rglob('*') if p.is_file() and p.name not in excluded)
    manifest = {
        'schema_version': 'sci_record_package_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Completed experiments and evidence for later SCI writing; no training performed.',
        'server_record_dir': '/home/ubuntu/lx_project/industrial_fault_evidence/docs/experiment_records',
        'hash_excludes': sorted(excluded),
        'files': [{'path': p.relative_to(records).as_posix(), 'sha256': sha(p),
                   'bytes': p.stat().st_size} for p in payload_files],
        'byte_identical_attachments': attachments,
        'reader_markdown_links_checked': checked_links,
        'reader_markdown_broken_links': broken,
        'register_generated_hashes_verified': len(validation['generated_files']),
    }
    (records / 'record_package_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    archive = workspace / 'outputs/sci_minimal/results/sci_experiment_records.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(records.rglob('*')):
            if p.is_file() and p.name != 'sync_receipt.json':
                zf.write(p, 'docs/experiment_records/' + p.relative_to(records).as_posix())
        zf.write(workspace / 'outputs/sci_minimal/scripts/build_experiment_register.py',
                 'scripts/build_experiment_register.py')
        zf.write(snapshot / 'bundle_hashes_sha256.json', 'bundle_hashes_sha256.json')
    with zipfile.ZipFile(archive) as zf:
        assert zf.testzip() is None
        archive_count = len(zf.namelist())
    print(json.dumps({'archive': str(archive), 'sha256': sha(archive),
                      'bytes': archive.stat().st_size, 'archive_files': archive_count,
                      'record_payload_files': len(payload_files),
                      'verified_attachments': len(attachments),
                      'checked_markdown_links': checked_links}, ensure_ascii=False))


if __name__ == '__main__':
    main()
