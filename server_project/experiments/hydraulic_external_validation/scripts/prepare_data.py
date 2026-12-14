"""Audit UCI 447 and freeze group splits using labels/IDs only, on the server.

No classifier is fitted and no validation/test prediction is made here. Four
statistics per complete physical sensor cycle are deterministic feature maps.
"""
from pathlib import Path
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ['cooler', 'valve', 'pump', 'accumulator']
PHYSICAL = [f'PS{i}' for i in range(1,7)] + ['EPS1','FS1','FS2'] + [f'TS{i}' for i in range(1,5)] + ['VS1']
VIRTUAL = ['CE','CP','SE']
LEVELS = [[3,20,100],[73,80,90,100],[0,1,2],[90,100,115,130]]
STATS = ['mean','std_ddof0','min','max']
SEED = 2026111901

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def count_matrix(labels,groups):
    # One total-count column plus all marginal class/stability counts.
    levels=[np.unique(labels[:,j]) for j in range(labels.shape[1])]
    columns=[np.ones(len(labels),dtype=float)]
    for j, values in enumerate(levels):
        columns += [(labels[:,j]==v).astype(float) for v in values]
    a=np.column_stack(columns)
    return np.stack([a[groups==g].sum(axis=0) for g in np.unique(groups)])

def balanced_group_assignment(labels,groups,ratios,seed):
    """One deterministic label-only greedy pass, then strict improving moves.

    Objective: squared deviations from target fractions for total count and
    every marginal class. This balances a split, never model performance.
    """
    unique=np.unique(groups)
    counts=count_matrix(labels,groups)
    totals=counts.sum(axis=0)
    fractions=counts/totals
    target=np.asarray(ratios,dtype=float)[:,None]
    assigned=np.zeros((len(ratios),len(totals)))
    rng=np.random.default_rng(seed)
    order=np.lexsort((rng.random(len(unique)),-counts[:,0]))
    answer=np.full(len(unique),-1,dtype=int)
    def objective(a): return float(np.square(a-target).sum())
    for g in order:
        changes=[]
        for s in range(len(ratios)):
            candidate=assigned.copy(); candidate[s]+=fractions[g]
            changes.append(objective(candidate))
        s=int(np.argmin(changes)); answer[g]=s; assigned[s]+=fractions[g]
    iterations=0
    for iteration in range(50):
        changed=False
        for g in order:
            source=answer[g]; before=objective(assigned)
            destination=source; best=before
            # Preserve all represented marginal classes in every split.
            if np.any(assigned[source]-fractions[g] < 1e-12): continue
            for dest in range(len(ratios)):
                if dest==source: continue
                a=assigned.copy(); a[source]-=fractions[g]; a[dest]+=fractions[g]
                value=objective(a)
                if value < best-1e-14: best=value; destination=dest
            if destination!=source:
                assigned[source]-=fractions[g]; assigned[destination]+=fractions[g]
                answer[g]=destination; changed=True
        iterations=iteration+1
        if not changed: break
    mapping=dict(zip(unique.tolist(),answer.tolist()))
    row_answer=np.array([mapping[int(g)] for g in groups],dtype=np.int16)
    for s in range(len(ratios)):
        assert (row_answer==s).any()
        # Only the four diagnosis targets require complete class coverage.
        # The stable flag balances splits but is neither a task nor an input.
        for j in range(min(4,labels.shape[1])):
            assert np.array_equal(np.unique(labels[row_answer==s,j]),np.unique(labels[:,j])), (s,j)
    return row_answer, {'seed':seed,'target_fractions':list(ratios),'objective':objective(assigned),
                        'greedy_passes':1,'local_move_passes':iterations,
                        'model_performance_used':False,
                        'group_counts':[int(np.sum(answer==s)) for s in range(len(ratios))]}

def main():
    start=time.perf_counter()
    assert platform.system()=='Linux', 'Execute data preparation on the authorized Linux server.'
    assert Path(ROOT).resolve().is_relative_to(Path(__file__).resolve().parents[3]), ROOT
    lock=ROOT/'configs/data_split_lock.json'
    assert not lock.exists(), 'Frozen split exists: do not overwrite.'
    original=ROOT/'data/raw/uci_original'
    receipt=json.loads((ROOT/'provenance/download.json').read_text())
    for entry in receipt['files']:
        assert sha(ROOT/entry['path'])==entry['sha256'],entry['path']
    profile=np.loadtxt(original/'profile.txt',dtype=np.int64)
    assert profile.shape==(2205,5)
    y=np.empty((len(profile),4),dtype=np.int64)
    for j,levels in enumerate(LEVELS):
        assert np.array_equal(np.unique(profile[:,j]),levels)
        y[:,j]=np.searchsorted(levels,profile[:,j])
    cycle_ids=np.arange(1,len(profile)+1,dtype=np.int64)
    boundaries=np.r_[True,np.any(profile[1:,:4]!=profile[:-1,:4],axis=1)]
    segments=np.cumsum(boundaries)-1
    fingerprints=[hashlib.sha256() for _ in profile]
    features=[]; channel_rows=[]
    for channel in PHYSICAL+VIRTUAL:
        load_start=time.perf_counter()
        rate=100 if channel.startswith('PS') or channel=='EPS1' else 10 if channel.startswith('FS') else 1
        x=np.loadtxt(original/f'{channel}.txt',dtype=np.float64)
        assert x.shape==(len(profile),60*rate),(channel,x.shape)
        assert np.isfinite(x).all(),channel
        if channel in PHYSICAL:
            features.append(np.stack([x.mean(axis=1),x.std(axis=1,ddof=0),x.min(axis=1),x.max(axis=1)],axis=-1))
            for row,hasher in zip(x,fingerprints):
                hasher.update(channel.encode('ascii')); hasher.update(row.astype('<f8',copy=False).tobytes())
        channel_rows.append({'channel':channel,'kind':'physical' if channel in PHYSICAL else 'virtual_derived',
                             'rate_hz':rate,'shape':list(x.shape),'missing_nonfinite':0,
                             'constant_cycles':int((np.ptp(x,axis=1)==0).sum()),
                             'source_sha256':sha(original/f'{channel}.txt'),
                             'audit_elapsed_seconds':time.perf_counter()-load_start})
        del x
        print('Audited',channel,flush=True)
    X=np.stack(features,axis=1)
    assert X.shape==(2205,14,4)
    hashes=np.array([h.hexdigest() for h in fingerprints])
    # Exact duplicate full physical cycles, if present, connect their segments.
    parent={int(g):int(g) for g in np.unique(segments)}
    def find(g):
        while parent[g]!=g: parent[g]=parent[parent[g]];g=parent[g]
        return g
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    duplicate_sets=[]
    unique_hash,counts=np.unique(hashes,return_counts=True)
    for h in unique_hash[counts>1]:
        rows=np.flatnonzero(hashes==h); duplicate_sets.append(cycle_ids[rows].tolist())
        for row in rows[1:]: union(int(segments[rows[0]]),int(segments[row]))
    roots=np.array([find(int(g)) for g in segments])
    _,groups=np.unique(roots,return_inverse=True)
    assignment,split_info=balanced_group_assignment(profile,groups,[.6,.2,.2],SEED)
    train=assignment==0
    fold_ids,fold_info=balanced_group_assignment(profile[train],groups[train],[.2]*5,SEED+1)
    full_fold=np.full(len(profile),-1,dtype=np.int16); full_fold[train]=fold_ids
    names=['train','validation','test']
    summaries={}
    for s,name in enumerate(names):
        take=assignment==s
        summaries[name]={'cycles':int(take.sum()),'groups':int(len(np.unique(groups[take]))),
                         'labels':{task:{str(level):int(np.sum(profile[take,j]==level)) for level in LEVELS[j]} for j,task in enumerate(TASKS)},
                         'stable_flag':{str(v):int(np.sum(profile[take,4]==v)) for v in [0,1]}}
        dest=ROOT/'data/processed'/f'{name}.npz'; dest.parent.mkdir(parents=True,exist_ok=True)
        assert not dest.exists(),dest
        np.savez_compressed(dest,X=X[take],y=y[take],cycle_ids=cycle_ids[take],group_ids=groups[take],segment_ids=segments[take],
                            fold_ids=full_fold[take],profile=profile[take],physical_channels=np.array(PHYSICAL),statistics=np.array(STATS),task_names=np.array(TASKS))
    manifest=ROOT/'splits/cycle_manifest.csv'
    with manifest.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['cycle_id','row_index_0based','segment_id','group_id','split','train_oof_fold','cooler','valve','pump','accumulator','stable_flag','physical_cycle_sha256'])
        for i in range(len(profile)):
            w.writerow([i+1,i,int(segments[i]),int(groups[i]),names[assignment[i]],int(full_fold[i]),*profile[i].tolist(),hashes[i]])
    with (ROOT/'splits/segment_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['segment_id','group_id','first_cycle','last_cycle','n_cycles','split','fold','cooler','valve','pump','accumulator'])
        for segment in np.unique(segments):
            rows=np.flatnonzero(segments==segment);i=rows[0]
            assert len(np.unique(assignment[rows]))==1
            w.writerow([int(segment),int(groups[i]),int(cycle_ids[i]),int(cycle_ids[rows[-1]]),len(rows),names[assignment[i]],int(full_fold[i]),*profile[i,:4].tolist()])
    adjacent_split_changes=int(np.sum(assignment[1:]!=assignment[:-1]))
    audit={'source':'UCI 447 official archive','cycles':2205,'complete_cycle_seconds':60,'physical_channels':PHYSICAL,'excluded_virtual_channels':VIRTUAL,
           'statistics':STATS,'features_shape':list(X.shape),'channels':channel_rows,
           'cycle_order':'One-based original row order retained; no independent timestamp, machine ID, experiment-run ID or batch file is provided.',
           'group_definition':'Maximal consecutive rows with identical four component setpoints; exact duplicate physical cycles join groups if needed. Stable flag does not split groups.',
           'group_interpretation':'Setting segments are observable grouping proxies, not certified independent runs; adjacent segments may retain thermal/temporal dependence.',
           'n_segments':int(len(np.unique(segments))),'n_groups':int(len(np.unique(groups))),
           'exact_duplicate_cycle_sets':duplicate_sets,'adjacent_split_boundary_count':adjacent_split_changes,
           'purging':'No cycles purged; all cycles, including stable_flag=1, retained.',
           'split_summary':summaries,'split_algorithm':split_info,'train_oof_algorithm':fold_info,
           'training_fold_summary':[{'fold':i,'cycles':int(np.sum(fold_ids==i)),'groups':int(len(np.unique(groups[train][fold_ids==i])))} for i in range(5)],
           'metadata_only_split':True,'validation_test_predictions_computed':False,
           'elapsed_seconds':time.perf_counter()-start,'python':sys.version,'numpy':np.__version__}
    dump(ROOT/'provenance/data_audit.json',audit)
    inputs={str(p.relative_to(ROOT)):sha(p) for p in [manifest,ROOT/'splits/segment_manifest.csv',*(ROOT/'data/processed'/f'{n}.npz' for n in names)]}
    dump(lock,{'locked_utc':datetime.now(timezone.utc).isoformat(),'seed':SEED,'inputs_sha256':inputs,'prepare_script_sha256':sha(Path(__file__)),
               'archive_sha256':receipt['archive_sha256'],'grouping':audit['group_definition'],'split_algorithm':split_info,
               'train_oof_algorithm':fold_info,'performance_not_used':True,'test_evaluation_authorized':False})
    print(json.dumps({'split_summary':summaries,'train_folds':audit['training_fold_summary'],'elapsed_seconds':audit['elapsed_seconds']}),flush=True)

if __name__=='__main__': main()
