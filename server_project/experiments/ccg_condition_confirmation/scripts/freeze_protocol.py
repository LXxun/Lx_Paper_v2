#!/usr/bin/env python3
"""Freeze COND-001 after metadata selection and before signal extraction."""
import argparse, hashlib, json, platform
from pathlib import Path
from datetime import datetime, timezone

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--project-root',type=Path,required=True)
    a=p.parse_args(); root=a.root.resolve(); project=a.project_root.resolve()
    assert platform.system()=='Linux' and root.is_relative_to(Path(__file__).resolve().parents[3])
    audit=json.loads((root/'data/audit_report.json').read_text())
    assert audit['status']=='READY_FOR_PROTOCOL_FREEZE'
    conditions=['mode1_mag50','mode2_mag100']
    selections={}; seeds={}
    for c in conditions:
        f=root/'data'/c/'selection_manifest.jsonl'
        rows=[json.loads(line) for line in f.read_text().splitlines()]
        selections[c]=sha(f)
        assert selections[c]==audit['conditions'][c]['selection_manifest_sha256']
        assert len(rows)==560 and all(not r['processdata_values_read'] for r in rows)
        seeds[c]={int(r['seed']) for r in rows}
        assert len(seeds[c])==560
    overlap=sorted(seeds[conditions[0]] & seeds[conditions[1]])
    assert not overlap, 'Cross-condition seed reuse requires explicitly revised dependence protocol before values are opened'
    lockpath=project/'experiments/direct_gain_stability_trajectory/training/selection_lock.json'
    lock=json.loads(lockpath.read_text())
    dependencies=[project/'outputs/reliability_v1/reference_bank.npz',project/'outputs/reliability_v1/plugin_reference_bank.npz',
        project/'outputs/reliability_decision_exp012/experiment/code_frozen_before_run/reliability_core.py',lockpath]
    protocol={
      'experiment':'COND-001','status':'frozen','frozen_utc':datetime.now(timezone.utc).isoformat(),
      'scope':'Predeclared frozen-model transfer to two previously unused operating conditions; no new training or CCG-G evaluation',
      'conditions':conditions,'condition_selection_sha256':selections,'audit_report_sha256':sha(root/'data/audit_report.json'),
      'condition_selection':'First 20 metadata-readable previously unused actual seeds per fault, ascending RunID; previous includes every historical manifest and DGR-004 Run141-160',
      'technical_source_availability_amendment':'Before any processdata value inspection or model evaluation, unreadable metadata paths are logged as technical exclusions. For two non-enumerable Mode2 groups, every positive RunID from1 up to the last selected ID is directly probed in both branches (ceiling200); no failed probe is concealed. Fixed-window eligibility is applied only after selection, without replenishment.',
      'window':'[30,35) hours; rows 600:700; mean of original 41 measurement channels; incomplete selected records excluded without replacement',
      'prior_signal_value_inspection':False,'cross_condition_numeric_seed_overlap':overlap,
      'frozen_inputs':{str(f.relative_to(project)):sha(f) for f in dependencies},'model_selection_lock':lock,
      'methods':['CCG','Global_OOF','kNN','Plug_in_EIG','Posterior_separation','CCG_deploy']+[f'DGR_seed_{s}' for s in range(2026112311,2026112316)],
      'diagnostic':'Original Gaussian diagnostic, uniform class prior, training-only scaler; all models and OOF/plugin libraries unchanged',
      'CCG_deploy':'Only reference candidate likelihood terms replaced by frozen deployment diagnostic terms; outer q, context matching, bandwidth and shrinkage rules unchanged',
      'hyperparameters':{'bandwidth':0.5,'kappa':8.0,'knn_k':40,'plugin_nodes_per_class':128},
      'autonomous_trajectory':{'steps':list(range(17)),'maximum_reads':16,'no_stopping_or_retraining':True},
      'shared_states':{'budgets':[0,1,2,4,8,12,16],'primary_scope':'t<16','terminal_scope':'t=16 separately','mask_seed':2026112341,'templates':8,
        'assignment':"SHA256(f'{mask_seed}|{actual_source_seed}') first 8 bytes big endian mod 8; no labels or signal values"},
      'primary':{'comparison':'CCG minus DGR_seed_mean','endpoint':'class-balanced BAC, trapezoidal normalized AUC over [0,1,2,4,8] divided by8',
         'unit':'percentage points','condition_reporting':'Each prespecified condition separately; no best-condition selection or pooled overall superiority claim'},
      'DGR_aggregate':'Arithmetic mean of five separately deployed models metrics; not an ensemble policy and not five independent data cohorts',
      'secondary':['BAC/NLL at every autonomous budget0..16','BAC-AUC and NLL-AUC all budgets0..16','shared candidate MSE/RMSE and selected realized log-score gain','frozen full41 diagnostic BAC/NLL endpoint','shared posterior confidence and calibration','timing and memory'],
      'shared_target':'Realized deployment log-score change, not a conditional oracle; Posterior separation is not a gain predictor and has no candidate MSE',
      'bootstrap':{'replicates':2000,'seed':2026112342,'unit':'actual source run','strata':'fault class','paired':True,'confidence':0.95,
         'additional':'Resample five model seeds with replacement in addition to sources for DGR comparisons; report source-only and source+modelseed intervals',
         'multiplicity':'Two prespecified condition-specific primary estimates with marginal intervals; no familywise any-condition success claim'},
      'resource_policy':'One CUDA device, float64 structured scores, batch8, memory fraction0.30, two CPU math threads; no driver changes',
      'reporting':'Report every method and condition, exclusions, and negative results; no post-evaluation search or automatic model extension'}
    path=root/'configs/protocol.json'
    with path.open('x',encoding='utf-8') as f: json.dump(protocol,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({'status':'FROZEN','sha256':sha(path),'selection_sha256':selections,'cross_condition_overlap':len(overlap)}))

if __name__=='__main__': main()
