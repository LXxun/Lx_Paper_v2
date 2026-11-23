"""Preserve the first index-based extraction before timestamp alignment."""
import json, hashlib, platform
from pathlib import Path
root=Path('/home/ubuntu/lx_project/industrial_fault_evidence/experiments/ccg_condition_confirmation').resolve()
assert platform.system()=='Linux' and root.is_relative_to('/home/ubuntu/lx_project')
dest=root/'provenance/window_alignment_v1'; dest.mkdir(exist_ok=False)
pairs=[('configs/protocol.json','protocol.json'),('data/extraction_authorization.json','extraction_authorization.json')]
for c in ['mode1_mag50','mode2_mag100']:
    pairs.extend([(f'data/{c}/runs',f'{c}_runs'),(f'data/{c}/receipts',f'{c}_receipts')])
done=[]
for a,b in pairs:
    src=(root/a).resolve(); dst=(dest/b).resolve()
    assert src.is_relative_to(root) and dst.is_relative_to(dest) and not dst.exists()
    if src.exists():
        src.rename(dst); done.append({'original':str(src),'archived':str(dst)})
(dest/'archive_record.json').write_text(json.dumps({'reason':'Data contain different timestamp origins; preserve failed row-index extraction before correct fixed-physical-time mapping. No strategy evaluation was run.','items':done},indent=2)+'\n')
print(json.dumps({'status':'PRESERVED','items':len(done)}))
