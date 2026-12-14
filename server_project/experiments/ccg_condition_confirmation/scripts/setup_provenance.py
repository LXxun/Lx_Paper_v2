"""Server-only provenance snapshot before COND-001 model evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--project-root',type=Path,required=True)
    a=ap.parse_args();root=a.root.resolve();p=a.project_root.resolve()
    assert root.is_relative_to(p) and Path(root).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    out=root/'provenance/existing_artifacts_before.json';assert not out.exists()
    before=json.loads((p/'experiments/ccg_applicability_mechanisms/provenance/existing_artifacts_before.json').read_text())
    for key,want in before.items():assert sha(p/key)==want,key
    for f in (p/'experiments/ccg_applicability_mechanisms').rglob('*'):
        if f.is_file():before[str(f.relative_to(p))]=sha(f)
    out.write_text(json.dumps(before,indent=2)+'\n')
    roles=[]
    for f in sorted((p/'data/tep').glob('*/run_manifest.jsonl'))+[p/'experiments/direct_gain_stability_trajectory/data/fresh_source/run_manifest.jsonl']:
        rows=[json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        roles.append({'path':str(f),'sha256':sha(f),'records':len(rows),'conditions':sorted({(x.get('mode',1),x.get('magnitude_percent',100)) for x in rows}),'min_run':min(x['run_id'] for x in rows),'max_run':max(x['run_id'] for x in rows)})
    z={'status':'PASS','utc':datetime.now(timezone.utc).isoformat(),'protected_files':len(before),'old_TEP_manifest_inventory':roles,
       'hydraulic_source_audit':{'original_cycles':2205,'training':1360,'development':422,'test':423,'new_unused_cycles':0,'source':'same hydraulic test rig; no independent machine ID; labels indicate component conditions, not changing imposed cycle load'},
       'condition_candidates':[{'name':'mode1_mag50','mode':1,'magnitude_percent':50,'reason':'Prespecified midpoint severity to test fault-amplitude transfer with the same production mode'},{'name':'mode2_mag100','mode':2,'magnitude_percent':100,'reason':'First official production mode not present in training; same fault magnitude'}],
       'condition_selection':'Metadata and source identity only; no target model evaluation used',
       'deferred':'CCG-G; no gate expansion, no retraining, no parameter search'}
    (root/'provenance/source_inventory.json').write_text(json.dumps(z,indent=2)+'\n')
    print(json.dumps({'status':'PASS','protected_files':len(before),'old_TEP_manifests':len(roles)}))

if __name__=='__main__':main()
