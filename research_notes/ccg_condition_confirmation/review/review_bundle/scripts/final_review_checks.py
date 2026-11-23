#!/usr/bin/env python3
"""Read-only result inspection and a separate visual-QA receipt; no scoring."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path('/home/ubuntu/lx_project/industrial_fault_evidence/experiments/ccg_condition_confirmation')
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert read(root/'figures/figure_values.json') == read(root/'figures_final/figure_values.json')
assert read(root/'figures/captions.json') == read(root/'figures_final/captions.json')
paper = read(root/'provenance/Paper_lx_v8_after.json')
assert paper['status'] == 'PASS' and paper['checked_files'] == 225
receipt = {
    'status': 'PASS', 'created_utc': datetime.now(timezone.utc).isoformat(),
    'inspection': 'Root agent visually inspected all four final PNG exports; labels, legends, axes and intervals are visible without clipping.',
    'layout_change_only': 'savefig bbox_inches=tight and pad_inches=0.12; original figure exports preserved',
    'plot_values_identical_to_original': True, 'captions_identical_to_original': True,
    'formats': ['vector PDF', 'SVG', 'PNG'],
    'script_sha256': sha(root/'scripts/build_figures_final.py'),
    'actual_command': '/home/ubuntu/anaconda3/bin/python -B '+str(root/'scripts/build_figures_final.py')+' --root '+str(root)+' --output-name figures_final',
    'manifest_command_note': 'Inherited command text in figures_final/manifest.json names build_figures.py; the actual command is recorded here and in final reproduction instructions. Its script input hash binds the executed final script.',
    'local_paper_audit': paper,
}
with (root/'verification/visual_QA.json').open('x', encoding='utf-8') as stream:
    json.dump(receipt, stream, ensure_ascii=False, indent=2)
for condition in ['mode1_mag50', 'mode2_mag100']:
    boundary = read(root/f'data/boundary_{condition}.json')
    verify = read(root/f'verification/{condition}.json')
    complete = read(root/f'evaluation/{condition}/complete.json')
    print(json.dumps({'condition': condition, 'excluded': boundary['excluded_records'],
                     'verification': verify['status'], 'stats': verify['statistics']['status'],
                     'resources': complete['shared_metadata']}, ensure_ascii=False))
    precision = verify['statistics'].get('precision_audit')
    if precision:
        print(json.dumps({key: value if not isinstance(value, list) else {'count':len(value),'first':value[:2]}
                          for key,value in precision.items() if key != 'records'}, ensure_ascii=False))
print(json.dumps({'status': 'PASS', 'visual_QA':str(root/'verification/visual_QA.json')}))
