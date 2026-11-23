"""Finalize MECH-001 provenance and a compact review bundle on the server."""
import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    a=ap.parse_args();r=a.root.resolve()
    if (r/'completion.json').exists():
        raise FileExistsError('Completed experiment must not be overwritten')
    required=['analysis/mechanisms/completion.json','verification/states.json',
              'figures_final/completion.json','provenance/existing_artifacts_after.json',
              'provenance/Paper_lx_v8_after.json']
    for f in required:
        assert json.loads((r/f).read_text(encoding='utf-8-sig'))['status']=='PASS', f
    summary=json.loads((r/'analysis/mechanisms/summary.json').read_text())
    assert len(summary['datasets'])==16
    assert len(list((r/'states').glob('*.npz')))==16
    proof=json.loads((r/'verification/states.json').read_text())
    assert proof['full_16_artifact_check']
    meta=[]
    for p in sorted((r/'states').glob('*.npz')):
        x=json.loads(p.with_suffix('.json').read_text())
        assert x['status']=='PASS'
        assert sha(p)==x['output_sha256']
        meta.append({'dataset':p.stem,'seconds':x.get('total_seconds',x.get('runtime_seconds'))})
    status={'experiment_id':'MECH-001','status':'PASS','finished_utc':datetime.now(timezone.utc).isoformat(),
            'analysis_type':'exploratory mechanism analysis on previously viewed cohorts',
            'states':sum(x['states'] for x in summary['datasets']),'state_artifacts':16,
            'bootstrap_replicates':2000,'final_figures':5,'figures_directory':'figures_final',
            'state_scoring_process_seconds':meta,'analysis_seconds':summary['elapsed_seconds'],
            'verification_seconds':proof['runtime_seconds'],'no_training':True,'no_paper_changes':True,
            'numerical_execution':'4090 server, under /home/ubuntu/lx_project',
            'preserved_paper_files':225,'preserved_existing_project_files':1934,
            'main_report':'README_zh.md',
            'review_bundle_note':'Bundle contains code, configs, tables, figures, logs and metadata. Raw arrays and all bootstrap arrays remain at the canonical server root.'}
    (r/'completion.json').write_text(json.dumps(status,indent=2)+'\n')
    manifest={str(p.relative_to(r)):sha(p) for p in sorted(r.rglob('*')) if p.is_file() and p.suffix!='.zip' and p.name!='final_artifact_manifest.json'}
    (r/'provenance/final_artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    bundle=r/'MECH001_review_bundle.zip'
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(r.rglob('*')):
            rel=p.relative_to(r)
            if not p.is_file() or p==bundle or p.suffix in ('.npz','.pyc'):
                continue
            if rel.parts[0] in ('smoke','figures') or (len(rel.parts)>1 and rel.parts[0]=='analysis' and rel.parts[1]!='mechanisms'):
                continue
            z.write(p,arcname=str(rel))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
    print(json.dumps({'status':'PASS','states':status['states'],'manifest_files':len(manifest),'bundle':str(bundle),'bundle_bytes':bundle.stat().st_size,'bundle_sha256':sha(bundle)}))


if __name__=='__main__':
    main()
