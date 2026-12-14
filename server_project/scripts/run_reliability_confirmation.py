#!/usr/bin/env python3
"""Evaluate NEW TEP runs with the byte-identical EXP005 trained banks/rules."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import shutil
import time
import numpy as np
import run_reliability_v1 as v1


def records(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]


def select_rows(source_dirs, old_manifest, target=20):
    old = records(old_manifest)
    old_seeds = {int(r['seed']) for r in old}
    old_keys = {(int(r['fault_id']), int(r['run_id'])) for r in old}
    candidates = []
    for directory in source_dirs:
        manifest = records(directory / 'run_manifest.jsonl')
        extraction = v1.read(directory / 'extraction_summary.json')
        protocol = v1.read(directory / 'protocol_frozen_before_extraction.json')
        expected = {(f,r) for f in protocol['fault_ids'] for r in protocol['requested_run_ids_per_fault']}
        actual = {(int(r['fault_id']),int(r['run_id'])) for r in manifest}
        if actual != expected or len(manifest) != len(expected) or not extraction['all_requested_runs_accounted_for']:
            raise ValueError('Source manifest does not cover all requested positions')
        if (protocol['window_zero_based_rows'] != [600,700] or
            protocol['columns_zero_based'] != list(range(1,42)) or protocol['mode'] != 1 or
            protocol['magnitude_percent'] != 100):
            raise ValueError('Unexpected extraction protocol')
        for r in manifest:
            candidates.append((int(r['fault_id']), int(r['run_id']), directory, r))
    candidates.sort(key=lambda t: t[:2])
    if len({t[:2] for t in candidates}) != len(candidates):
        raise ValueError('Repeated fault/run source positions')
    initial = {(f,r) for f in range(1,29) for r in range(61,81)}
    if not initial.issubset({t[:2] for t in candidates}):
        raise ValueError('Initial 28 x Run61-80 source positions must all be accounted for')
    accepted, excluded, used, counts = [], [], set(), Counter()
    for fault, run, directory, record in candidates:
        seed = int(record['seed'])
        reason = None
        if (fault, run) in old_keys or seed in old_seeds:
            reason = 'overlaps_prior_source_position_or_actual_seed'
        elif seed in used:
            reason = 'repeated_new_actual_seed'
        elif record['status'] != 'included':
            reason = record.get('reason', 'incomplete_source_window')
        elif counts[fault] >= target:
            reason = 'beyond_prespecified_first_20_eligible_runs'
        row = {'fault_id': fault, 'run_id': run, 'seed': seed,
               'source_dir': str(directory), 'source_path': record['source_path']}
        if reason:
            excluded.append({**row, 'reason': reason})
            continue
        if not (1 <= fault <= 28 and 61 <= run <= 200):
            raise ValueError('Unexpected confirmation source position')
        if (record['mode'] != 1 or record['magnitude_percent'] != 100 or
            record['raw_row_interval_zero_based'] != [600, 700] or
            record['measurement_column_indices_zero_based'] != list(range(1, 42))):
            raise ValueError('Source window or mode changed')
        path = directory / record['npz_file']
        if v1.sha(path) != record['npz_sha256']:
            raise ValueError('Source NPZ hash mismatch')
        with np.load(path, allow_pickle=False) as z:
            x = z['mean_measurements'].copy()
            raw = z['measurements']
            if raw.shape != (100, 41) or x.shape != (41,) or not np.isfinite(raw).all():
                raise ValueError('Invalid source measurements')
            np.testing.assert_array_equal(x, raw.mean(axis=0))
            np.testing.assert_allclose(z['time_hours'], np.arange(600, 700)*.05, rtol=0, atol=1e-8)
        accepted.append(({**row, 'npz_sha256': record['npz_sha256'],
                          'npz_file': record['npz_file'], 'partition': 'confirmation',
                          'extractor_original_partition_ignored': record['split']}, x))
        used.add(seed); counts[fault] += 1
    audit = {'accepted': len(accepted), 'target_per_class': target,
             'counts_by_fault': dict(sorted(counts.items())), 'excluded': excluded,
             'old_records': len(old), 'old_unique_seeds': len(old_seeds),
             'accepted_seeds_disjoint_from_all_old_seeds': not bool(used & old_seeds),
             'accepted_seeds_globally_unique': len(used) == len(accepted),
             'all_rows_partition': 'confirmation',
             'missing_by_fault': {str(c): target-counts[c] for c in range(1,29) if counts[c] < target}}
    return accepted, audit


def bootstrap(ours, controls):
    y = ours['ys']; bs = np.array([0,1,2,4,8]); rng = np.random.default_rng(v1.SEED)
    groups = [np.flatnonzero(y==c) for c in np.unique(y)]
    samples = [rng.choice(g, size=(2000,len(g)), replace=True) for g in groups]
    def values(r):
        lp = r['logp_states_0_to_16']; correct = lp.argmax(2) == y[:,None]
        return {'auc_0_8':np.trapezoid(correct[:,bs].astype(float), bs, axis=1)/8,
                'bac8':correct[:,8].astype(float), 'bac16':correct[:,16].astype(float),
                'nll8':-lp[np.arange(len(y)),8,y]}
    a=values(ours); result={}
    for name,r in controls.items():
        b=values(r); result[name]={}
        for metric in a:
            delta=a[metric]-b[metric]
            draws=np.stack([delta[s].mean(1) for s in samples]).mean(0)
            result[name][metric]={'difference':float(np.mean([delta[g].mean() for g in groups])),
                'ci95':np.percentile(draws,[2.5,97.5]).tolist()}
    return {'seed':v1.SEED,'resamples':2000,'unit':'paired new globally distinct run, stratified by fault',
            'direction':'CCG minus comparator; BAC/AUC positive and NLL negative favor CCG',
            'comparisons':result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', required=True)
    p.add_argument('--source-dir', action='append', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--protocol-file', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--audit-only', action='store_true')
    a=p.parse_args(); started=time.perf_counter()
    root=Path(a.project_root).resolve(); out=Path(a.output_dir).resolve()
    if not out.is_relative_to(root): raise ValueError('Output outside project')
    old=root/'outputs/reliability_v1'; olddata=root/'data/tep/mode1_minimal_v1'
    lockfile=old/'selection_lock_before_test.json'; lock=v1.read(lockfile)
    protocol=Path(a.protocol_file); protocol_obj=v1.read(protocol)
    assert v1.sha(lockfile)==protocol_obj['lock_sha256']
    assert v1.code_hashes()==lock['code_sha256'], 'Original scientific code changed'
    for name,digest in lock['input_sha256'].items(): assert v1.sha(olddata/name)==digest
    for name,digest in lock['artifact_sha256'].items(): assert v1.sha(old/name)==digest
    assert (lock['selected_bandwidth'],lock['selected_knn_k'],lock['kappa']) == (.5,40,8)
    sources=[Path(d).resolve() for d in a.source_dir]
    accepted,audit=select_rows(sources,olddata/'run_manifest.jsonl')
    if a.audit_only:
        print(json.dumps(audit,ensure_ascii=False,indent=2)); return
    if audit['missing_by_fault']: raise ValueError('Fetch prespecified replacements: '+str(audit))
    if out.exists(): raise FileExistsError('Use a fresh confirmation output')
    out.mkdir(parents=True)
    inputs={str(d/n):v1.sha(d/n) for d in sources for n in
            ['run_manifest.jsonl','extraction_summary.json','protocol_frozen_before_extraction.json']}
    codefiles=[Path(__file__).resolve()]+[Path(v1.__file__).parent/n for n in lock['code_sha256']]
    frozen={'started_utc':v1.utc(),'inputs':inputs,'prior_lock_sha256':v1.sha(lockfile),
            'code_sha256':{str(f):v1.sha(f) for f in codefiles},'protocol_sha256':v1.sha(protocol),
            'h':.5,'kappa':8,'knn_k':40,'no_refitting':True,'methods':['ccg']+v1.BASELINES}
    v1.dump(out/'frozen_before_evaluation.json',frozen)
    shutil.copyfile(protocol,out/'protocol_frozen_before_extraction.json')
    v1.dump(out/'input_audit.json',audit)
    v1.dump(out/'source_rows.json',[r for r,x in accepted])
    bank=v1.load_bank(old/'reference_bank.npz'); plugin=v1.load_bank(old/'plugin_reference_bank.npz')
    raw=np.stack([x for r,x in accepted]); y=np.array([r['fault_id']-1 for r,x in accepted])
    seeds=np.array([r['seed'] for r,x in accepted]); ids=np.arange(len(y))
    np.savez_compressed(out/'confirmation_arrays.npz',X=raw,y=y,seed=seeds,
                        run_id=np.array([r['run_id'] for r,x in accepted]))
    x=(raw-bank['scaler_mean'])/bank['scaler_scale']
    import torch
    torch.set_num_threads(2)
    if a.device.startswith('cuda'):
        assert torch.cuda.is_available(); torch.cuda.set_per_process_memory_fraction(.3,a.device)
        torch.cuda.reset_peak_memory_stats(a.device)
    rolls={}; rows=[]; timings={}
    for method in ['ccg']+v1.BASELINES:
        roll=v1.rollout(x,y,ids,bank,plugin,method,.5,a.device,knn_k=40)
        roll['source_seeds']=seeds
        np.savez_compressed(out/(method+'.npz'),**roll)
        rolls[method]=roll; rows.extend(v1.result_rows(roll,'confirmation',method))
        timings[method]=float(roll['elapsed_seconds'])
        print(json.dumps({'completed':method,**v1.auc_summary(v1.result_rows(roll,'confirmation',method))}),flush=True)
    for r in rolls.values():
        np.testing.assert_allclose(rolls['ccg']['logp_full41'],r['logp_full41'],rtol=1e-10,atol=1e-9)
    v1.write_metrics(out,rows)
    v1.dump(out/'auc_summary.json',{m:v1.auc_summary(v1.result_rows(r,'confirmation',m)) for m,r in rolls.items()})
    v1.dump(out/'paired_bootstrap.json',bootstrap(rolls['ccg'],{m:r for m,r in rolls.items() if m!='ccg'}))
    v1.dump(out/'stopping_probe.json',v1.stop_probe(rolls['ccg']))
    v1.dump(out/'timing.json',timings)
    assert v1.sha(lockfile)==frozen['prior_lock_sha256']
    for name,digest in lock['artifact_sha256'].items(): assert v1.sha(old/name)==digest
    for name,digest in lock['input_sha256'].items(): assert v1.sha(olddata/name)==digest
    for name,digest in frozen['code_sha256'].items(): assert v1.sha(name)==digest
    for name,digest in inputs.items(): assert v1.sha(name)==digest
    assert v1.sha(protocol)==frozen['protocol_sha256']
    v1.dump(out/'environment.json',{'python':platform.python_version(),'numpy':np.__version__,
        'torch':torch.__version__,'device':a.device,'threads':2,'dtype':'float64',
        'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(a.device) if a.device.startswith('cuda') else None})
    v1.dump(out/'checks.json',{'all_560_new_rows_accounted':len(y)==560,'all_28_classes_20_rows':all(np.bincount(y)==20),
        'all_methods_same_full_endpoint_within_tolerance':True,'frozen_sources_unchanged':True,
        'all_seeds_independent_of_old_data_and_each_other':True,'original_training_banks_loaded_without_refit':True})
    v1.dump(out/'completion.json',{'status':'completed','experiment':'EXP006','n':len(y),
        'completed_utc':v1.utc(),'elapsed_seconds':time.perf_counter()-started})
    v1.dump(out/'checksums_sha256.json',{p.name:v1.sha(p) for p in sorted(out.iterdir()) if p.is_file()})


if __name__=='__main__': main()
