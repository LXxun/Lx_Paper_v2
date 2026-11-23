#!/usr/bin/env python3
"""Seal DGR-003 after numerical, report and visual verification; no model work."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import tarfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main(root):
    assert platform.system() == 'Linux' and '/lx_project/' in str(root)
    assert not (root/'completion.json').exists(), 'Preserve sealed experiment'
    boundary = read(root/'audit/boundary.json')
    evaluation = read(root/'evaluation/summary.json')
    verification = read(root/'provenance/independent_verification.json')
    visual = read(root/'provenance/visual_quality_check.json')
    paper = read(root/'provenance/paper_v5_unchanged.json')
    assert all(x['status']=='PASS' for x in [boundary,evaluation,verification,visual,paper])
    protected = boundary['protected_inputs'] + read(root/'provenance/preserved_artifacts_before.json')['files']
    for row in protected:
        assert sha(row['path']) == row['sha256'], row['path']
    before = read(root/'provenance/preserved_artifacts_before.json')
    actual = {str(p) for d in before['roots'] for p in Path(d).rglob('*') if p.is_file()}
    assert actual == {r['path'] for r in before['files']}
    for name in ['README.md','paper_ready_results.md','tables/main_results.tex','tables/paired_comparisons.tex',
                 'figures/confirmation_budget_curves.pdf','figures/paired_budget_differences.pdf']:
        assert (root/name).is_file(), name
    dump(root/'provenance/final_preservation.json', {'status':'PASS',
        'original_boundary_inputs_unchanged':len(boundary['protected_inputs']),
        'prior_experiment_files_unchanged':len(before['files']), 'prior_file_sets_unchanged':True,
        'paper_local_file_hashes_unchanged':paper, 'checked_utc':datetime.now(timezone.utc).isoformat()})
    completion = {'status':'COMPLETE','experiment':'DGR-003',
        'scope':evaluation['scope'],'sources':560,'primary_states':3360,'budget16_states':560,
        'new_training':False,'new_parameter_search':False,'paper_modified':False,
        'evaluation_sha256':sha(root/'evaluation/summary.json'),
        'verification_sha256':sha(root/'provenance/independent_verification.json'),
        'report_sha256':sha(root/'README.md'), 'visual_check_sha256':sha(root/'provenance/visual_quality_check.json'),
        'completed_utc':datetime.now(timezone.utc).isoformat()}
    dump(root/'completion.json',completion)
    entries=[{'path':str(p.relative_to(root)),'sha256':sha(p),'bytes':p.stat().st_size}
             for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json']
    dump(root/'artifact_manifest.json',entries)
    archive = root.parent/(root.name+'_complete.tar.gz')
    assert not archive.exists(), 'Preserve existing archive'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(root.rglob('*')):
            if p.is_file():
                tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
    print(json.dumps({'status':'COMPLETE','manifest_files':len(entries),'archive_path':str(archive),
                      'bytes':archive.stat().st_size,'sha256':sha(archive)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    main(p.parse_args().root.resolve())
