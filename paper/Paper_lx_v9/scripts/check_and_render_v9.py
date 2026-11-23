"""Check manuscript assets/references and render the compiled PDF for review."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / 'notes'
seen = set()
missing = []
assets = []
texts = []

def visit(path):
    if path in seen:
        return
    seen.add(path)
    if not path.exists():
        missing.append(str(path)); return
    text = path.read_text(encoding='utf-8-sig')
    # All manuscript percent comments follow unescaped percent characters.
    stripped = re.sub(r'(?<!\\)%[^\n]*', '', text)
    texts.append((str(path.relative_to(ROOT)), stripped))
    for ref in re.findall(r'\\(?:input|include)\{([^}]+)\}', stripped):
        visit(ROOT / (ref if ref.endswith('.tex') else ref+'.tex'))
    for ref in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', stripped):
        candidates = [ROOT/ref, ROOT/'figures'/ref]
        if not Path(ref).suffix:
            candidates += [p.with_suffix(ext) for p in list(candidates) for ext in ['.pdf','.png','.jpg']]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None: missing.append(ref)
        else: assets.append(str(found.relative_to(ROOT)))

visit(ROOT/'main.tex')
text = '\n'.join(t for _, t in texts)
labels = re.findall(r'\\label\{([^}]+)\}', text)
refs = re.findall(r'\\(?:ref|eqref|pageref|autoref)\{([^}]+)\}', text)
citations = [k.strip() for value in re.findall(r'\\cite\w*(?:\[[^\]]*\])*\{([^}]+)\}', text) for k in value.split(',')]
bib = set(re.findall(r'@\w+\s*\{\s*([^,\s]+)', (ROOT/'references.bib').read_text(encoding='utf-8')))
duplicates = {k:v for k,v in Counter(labels).items() if v>1}
missing_refs = sorted(set(refs)-set(labels))
missing_cites = sorted(set(citations)-bib)
log = (ROOT/'main.log').read_text(encoding='utf-8', errors='replace')
blocking_log = [line for line in log.splitlines() if re.search(r'Overfull|undefined|multiply defined|Missing character|Too many unprocessed|Float too large', line)]
original = json.loads((NOTES/'v8_before.json').read_text(encoding='utf-8-sig'))
changed = [row['path'] for row in original if hashlib.sha256(Path(row['path']).read_bytes()).hexdigest().upper()!=row['sha256']]
report = {'status':'PASS' if not any([missing,duplicates,missing_refs,missing_cites,blocking_log,changed]) else 'FAIL',
    'reachable_tex_files':sorted(str(p.relative_to(ROOT)) for p in seen),'included_graphics':assets,
    'missing_files':missing,'duplicate_labels':duplicates,'undefined_refs':missing_refs,'undefined_citations':missing_cites,
    'blocking_latex_messages':blocking_log,'original_v8_files':len(original),'original_changes':changed,
    'figures':len(re.findall(r'\\begin\{figure\}',text)), 'tables':len(re.findall(r'\\begin\{table\}',text)),
    'bibliography_entries':len(bib), 'cited_entries':len(set(citations)),
    'graphic_reuse':{k:v for k,v in Counter(assets).items() if v>1}}
doc=fitz.open(ROOT/'main.pdf')
report['pdf_pages']=len(doc)
report['pdf_metadata']=doc.metadata
page_rows=[]
preview=ROOT/'.build/preview'
preview.mkdir(parents=True,exist_ok=True)
thumbs=[]
for i,page in enumerate(doc):
    t=page.get_text()
    page_rows.append({'page':i+1,'chars':len(t),'text':t})
    pix=page.get_pixmap(matrix=fitz.Matrix(.62,.62),alpha=False)
    im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    canvas=Image.new('RGB',(im.width,im.height+24),'#eeeeee')
    canvas.paste(im,(0,24))
    ImageDraw.Draw(canvas).text((8,5),f'Page {i+1}',fill='black')
    thumbs.append(canvas)
for start in range(0,len(thumbs),8):
    chunk=thumbs[start:start+8]; w,h=thumbs[0].size
    sheet=Image.new('RGB',(2*w,4*h),'#d4d4d4')
    for k,im in enumerate(chunk):sheet.paste(im,((k%2)*w,(k//2)*h))
    sheet.save(preview/f'contact_{start+1:02d}_{min(start+8,len(thumbs)):02d}.png')
(NOTES/'pdf_pages_text.json').write_text(json.dumps(page_rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(NOTES/'static_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ['reachable_tex_files','included_graphics','pdf_metadata']},ensure_ascii=True))
if report['status']!='PASS':raise SystemExit(1)
