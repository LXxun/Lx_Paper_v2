"""Apply only the user's D01-D42 deletions to the verified latest ZIP source."""
from pathlib import Path
import difflib
import hashlib
import json
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / 'Paper_lx_v7'
REQUEST = Path('C:/Users/HONOR/.codex/attachments/898ccb83-2cc6-4941-8240-c7433a1fa52d/已粘贴的文本.txt')
BASE = ROOT / '.build/baseline_latest_zip'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert not BASE.exists(), 'This edit is deliberately one-time; baseline already exists.'
protected = [p for p in OLD.rglob('*') if p.is_file() and '.build' not in p.parts]
snapshot = [{'path': str(p), 'sha256': sha(p)} for p in protected]
(ROOT/'notes/original_preservation.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding='utf-8')
shutil.copy2(REQUEST, ROOT/'notes/user_deletion_request.txt')
with zipfile.ZipFile(OLD/'Overleaf_Paper_lx_v7.zip') as z:
    for n in z.namelist():
        dest = (BASE/n).resolve()
        assert dest.is_relative_to(BASE.resolve())
    z.extractall(BASE)
    for n in z.namelist():
        if n.endswith(('.tex','.bib')) or n == 'latexmkrc' or n.startswith(('figures/','figure_data/','scripts/')):
            dst=ROOT/n
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(BASE/n,dst)

request = REQUEST.read_text(encoding='utf-8-sig')
chunks = re.findall(r'^#### (D\d+)(?:[—–-](D\d+))?｜([^\n]+)\n(.*?)(?=^#### |^### |^## |\Z)',request,re.M|re.S)
entries=[]
for first,last,location,body in chunks:
    start=int(first[1:]); stop=int(last[1:]) if last else start
    quotes=re.findall(r'^> (.+)$',body,re.M)
    if start==31:
        sentences=re.split(r'(?<=\.)\s+(?=[A-Z])',quotes[0])
    elif stop>start:
        sentences=quotes[:stop-start+1]
    else:
        sentences=quotes[:1]
    assert len(sentences)==stop-start+1,(start,stop,sentences)
    for num,sentence in zip(range(start,stop+1),sentences):
        file=('introduction' if num==1 else 'related_work' if num<=4 else 'method' if num<=7
              else 'experimental_setup' if num<=16 else 'results')
        section=('1.3' if num==1 else '2.1' if num==2 else '2.2' if num<=4 else '3.1' if num==5
                 else '3.6' if num==6 else '3.7' if num==7 else '4.1' if num<=9 else '4.2' if num<=12
                 else '4.4' if num<=15 else '4.5' if num==16 else '5.1' if num<=19 else '5.2' if num<=22
                 else '5.4' if num<=24 else '5.5' if num<=26 else '5.6' if num<=28 else '5.7' if num<=30
                 else '5.8' if num<=41 else '5.6 / Figure 8 caption')
        actual=sentence
        if num==6:
            actual=actual.replace('Appendix D.1',r'Appendix~\ref{app:budget-scope}')
        if num==17:
            actual=actual.replace('CCG–Global','CCG--Global')
        if num==30:
            actual=actual.replace('B = 8',r'$B=8$')
        if num==35:
            actual=actual.replace('CCG',r'\ccg{}')
        entries.append(dict(id=f'D{num:02}',section=section,requested_location=location,
                            file=f'sections/{file}.tex',requested_sentence=sentence,actual_tex=actual,
                            category='caption' if num==42 else 'body'))
assert len(entries)==42 and len({e['id'] for e in entries})==42

changes={}
for e in entries:
    p=ROOT/e['file']
    source=(BASE/e['file']).read_bytes().decode('utf-8-sig')
    count=source.count(e['actual_tex'])
    if count!=1:
        e.update(status='未执行' if count else '已不存在',reason=f'Exact source matches: {count}')
        continue
    pos=source.index(e['actual_tex'])
    e.update(status='已删除',reason='',original_line=source[:pos].count('\n')+1,
             original_offset=pos,local_repair='无')
    changes.setdefault(e['file'],[]).append(e)

assert all(e['status']=='已删除' for e in entries), [(e['id'],e['status']) for e in entries if e['status']!='已删除']
for rel,items in changes.items():
    text=(BASE/rel).read_bytes().decode('utf-8-sig')
    for e in sorted(items,key=lambda x:x['original_offset'],reverse=True):
        pos=e['original_offset'];end=pos+len(e['actual_tex'])
        # Delete one adjoining space only; preserve paragraphs and TeX environments.
        if text[end:end+1]==' ':end+=1
        elif pos>0 and text[pos-1:pos]==' ':pos-=1
        text=text[:pos]+text[end:]
    if rel=='sections/results.tex':
        old=r'\subsection{Discussion and scope of the findings}'
        assert text.count(old)==1
        text=text.replace(old,r'\subsection{Discussion}',1)
        # The removed complete paragraph leaves just an extra blank paragraph.
        text=re.sub(r'(\r?\n){3,}',lambda m:'\r\n\r\n' if '\r' in m[0] else '\n\n',text)
    (ROOT/rel).write_bytes(text.encode('utf-8'))

diff=[]
for rel in sorted(changes):
    a=(BASE/rel).read_text(encoding='utf-8-sig').splitlines(True)
    b=(ROOT/rel).read_text(encoding='utf-8-sig').splitlines(True)
    diff.extend(difflib.unified_diff(a,b,fromfile='latest_v7_zip/'+rel,tofile='Paper_lx_v8/'+rel))
(ROOT/'notes/source.diff').write_text(''.join(diff),encoding='utf-8')
(ROOT/'notes/deletion_manifest.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
baseline_info=dict(source_archive=str(OLD/'Overleaf_Paper_lx_v7.zip'),archive_sha256=sha(OLD/'Overleaf_Paper_lx_v7.zip'),
    source_pdf=str(OLD/'main.pdf'),source_pdf_sha256=sha(OLD/'main.pdf'),entry='main.tex',
    reason='ZIP abstract matches latest PDF and contains To address this challenge; loose abstract is an older revision.',
    abstract_sha256=sha(BASE/'sections/abstract.tex'),body_deleted=41,caption_deleted=1,
    title_before='Discussion and scope of the findings',title_after='Discussion',local_repairs=[])
(ROOT/'notes/baseline_and_edit_receipt.json').write_text(json.dumps(baseline_info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(status='PASS',body_deleted=41,caption_deleted=1,files_changed=list(changes),original_files_hashed=len(snapshot))))
