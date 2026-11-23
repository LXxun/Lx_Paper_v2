"""Package saved binary results without changing any experiment or source file."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import tarfile

ROOT=Path(__file__).resolve().parents[1]
EXTENSIONS={'.npz','.npy','.pt','.pth','.pkl','.pickle','.joblib','.h5','.hdf5'}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True,type=Path)
    a=parser.parse_args();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    assets_dir=ROOT/'artifacts';assets_dir.mkdir(exist_ok=True)
    selected=[];objects={}
    for folder in ['server_project','research_notes','paper']:
        for p in sorted((ROOT/folder).rglob('*')):
            if not p.is_file() or p.is_symlink():continue
            if p.suffix.lower()not in EXTENSIONS and p.stat().st_size<40*1024**2:continue
            digest=sha(p);row={'path':p.relative_to(ROOT).as_posix(),'sha256':digest,'bytes':p.stat().st_size,'object':'objects/'+digest}
            selected.append(row);objects.setdefault(digest,p)
    batches=[];current=[];size=0
    for digest,p in sorted(objects.items()):
        if current and size+p.stat().st_size>160*1024**2:
            batches.append(current);current=[];size=0
        current.append(digest);size+=p.stat().st_size
    if current:batches.append(current)
    assets=[];assignment={}
    for i,batch in enumerate(batches,1):
        name=f'results-models-{i:03d}.tar.gz';target=out/name
        assert not target.exists(),'Preserve existing archive: '+str(target)
        with tarfile.open(target,'w:gz',compresslevel=3)as tar:
            for digest in batch:
                p=objects[digest];info=tar.gettarinfo(str(p),arcname='objects/'+digest)
                info.uid=info.gid=0;info.uname=info.gname='';info.mode=0o644;info.mtime=0
                with p.open('rb')as f:tar.addfile(info,f)
                assignment[digest]=name
        with tarfile.open(target,'r|gz')as tar:
            verified=[]
            for member in tar:
                assert member.isfile() and member.name.startswith('objects/')
                digest=member.name.split('/')[1];h=hashlib.sha256()
                with tar.extractfile(member)as f:
                    for b in iter(lambda:f.read(1024**2),b''):h.update(b)
                assert h.hexdigest()==digest;verified.append(digest)
            assert sorted(verified)==sorted(batch)
        assets.append({'name':name,'sha256':sha(target),'bytes':target.stat().st_size,'objects':batch})
        print(json.dumps({'archive':name,'MiB':round(target.stat().st_size/1024**2,2),'objects':len(batch),'verified':True}),flush=True)
    for row in selected:row['asset']=assignment[row['sha256']]
    manifest={'version':1,'repository':'LXxun/Lx_Paper_v2','release_tag':'paper-v9-experiment-archive',
              'scope':'Saved experimental arrays, model parameters and checkpoints; no bulk datasets. Mixed NPZ copies exclude observation inputs, documented in provenance. No statistical recomputation.',
              'files':selected,'assets':assets,'logical_file_count':len(selected),'unique_objects':len(objects),
              'logical_bytes':sum(r['bytes']for r in selected),'unique_object_bytes':sum(p.stat().st_size for p in objects.values()),
              'archive_bytes':sum(x['bytes']for x in assets),'verification':'All archive members re-read and SHA256 matched before upload'}
    (assets_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (assets_dir/'SHA256SUMS').write_text(''.join(x['sha256']+'  '+x['name']+'\n'for x in assets),encoding='utf-8')
    ignore=['# Runtime files; experimental logs/figures remain tracked.','__pycache__/','*.pyc','.venv*/','.env','/artifacts/cache/',
            '# Large result/model files are stored in the private Release and mapped by artifacts/manifest.json.']
    ignore += ['/'+r['path'].replace('[','[[]').replace('*','\\*').replace('?','\\?')for r in selected]
    (ROOT/'.gitignore').write_text('\n'.join(ignore)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items()if k not in {'files','assets'}},ensure_ascii=True),flush=True)
if __name__=='__main__':main()
