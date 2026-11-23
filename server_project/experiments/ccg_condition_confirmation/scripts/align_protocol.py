"""Correct file-row mapping while retaining the frozen physical experiment."""
import hashlib,json,platform
from datetime import datetime,timezone
from pathlib import Path
root=Path('/home/ubuntu/lx_project/industrial_fault_evidence/experiments/ccg_condition_confirmation').resolve()
assert platform.system()=='Linux' and root.is_relative_to('/home/ubuntu/lx_project')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
old=root/'provenance/window_alignment_v1/protocol.json'
assert sha(old)=='8da0981ec801161bdc180d65b8e048e7c496dd2ec14ef5e70c9feb3e2dccabb8'
protocol=json.loads(old.read_text())
for name,want in protocol['condition_selection_sha256'].items(): assert sha(root/'data'/name/'selection_manifest.jsonl')==want
protocol['protocol_version']=2
protocol['previous_protocol_sha256']=sha(old)
protocol['frozen_utc']=datetime.now(timezone.utc).isoformat()
protocol['window']='[30,35) hours; 100 samples at0.05h; native mean of41measurement channels. Derive row indices only from source timestamp origin0 or0.05h: [600,700) or[599,699). Verify all100timestamps at absolute tolerance1e-8.'
protocol['technical_source_availability_amendment']=protocol['technical_source_availability_amendment'].replace('two non-enumerable Mode2 groups','three non-enumerable Mode2 groups (IDV17,18,28)')
adapter=root/'scripts/extract_aligned_windows.py'
assert adapter.is_file()
protocol['window_alignment']={'extractor_path':str(adapter),'extractor_sha256':sha(adapter),'metadata_extractor_sha256':sha(root/'scripts/extract_conditions.py'),
  'allowed_time_origins_hours':[0.0,0.05],'sampling_interval_hours':0.05,'start_hour':30.0,'end_hour_exclusive':35.0,'time_points':100,'grid_absolute_tolerance':1e-8,
  'indices_use_only_time_metadata':True,'source_selections_unchanged':True,'physical_window_unchanged':True,'method_scores_inspected':False,
  'reason':'New50% source files omit t=0 row; old100% source files include it. Original fixed row indices incorrectly shifted the physical window by0.05h. The correction preserves the originally intended time window.',
  'quality_diagnostics':{str(p.relative_to(root)):sha(p) for p in (root/'diagnostics/window_debug_01').glob('*.json')}}
with (root/'configs/protocol.json').open('x') as f: json.dump(protocol,f,indent=2); f.write('\n')
print(json.dumps({'status':'FROZEN_VERSION2','sha256':sha(root/'configs/protocol.json'),'previous_sha256':sha(old),'selection_unchanged':True}))
