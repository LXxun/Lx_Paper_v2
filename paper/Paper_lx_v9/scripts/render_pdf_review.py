"""Render the manuscript with Poppler and inspect PDF text geometry."""
from pathlib import Path
import hashlib
import json
import math
import subprocess
import pdfplumber
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
preview = ROOT / '.build' / 'preview'
preview.mkdir(parents=True, exist_ok=True)
pdf = ROOT / 'main.pdf'
subprocess.run(['pdftoppm', '-r', '108', '-png', str(pdf), str(preview / 'page')], check=True)
rows = []
with pdfplumber.open(pdf) as doc:
    for number, page in enumerate(doc.pages, 1):
        text = page.extract_text() or ''
        flags = [dict(text=w['text'], x0=round(w['x0'], 2), x1=round(w['x1'], 2))
                 for w in page.extract_words() if w['x0'] < 61.8 or w['x1'] > page.width - 61.8]
        rows.append(dict(page=number, characters=len(text), replacement_characters=text.count('\ufffd'),
                         unresolved_ref_markers=text.count('??'), horizontal_margin_flags=flags))
images = sorted(preview.glob('page-*.png'))
for start in range(0, len(images), 8):
    chunk = images[start:start+8]
    sheet = Image.new('RGB', (1760, 640 * math.ceil(len(chunk) / 4)), '#dedede')
    draw = ImageDraw.Draw(sheet)
    for j, path in enumerate(chunk):
        im = Image.open(path)
        im.thumbnail((420, 600))
        x, y = (j % 4) * 440 + 10, (j // 4) * 640 + 28
        sheet.paste(im, (x, y))
        draw.text((x, y - 20), f'Page {start+j+1}', fill='black')
    sheet.save(preview / f'contact-{start+1:02d}-{start+len(chunk):02d}.png')
result = dict(pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(), page_count=len(rows), pages=rows,
              rendering='Poppler pdftoppm, 108 dpi; pdfplumber geometry; full-page review supplements contact sheets')
(ROOT / 'notes' / 'pdf_geometry_review.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(dict(pages=len(rows), horizontal_flags={p['page']: len(p['horizontal_margin_flags']) for p in rows if p['horizontal_margin_flags']},
                      replacement_characters=sum(p['replacement_characters'] for p in rows), unresolved_refs=sum(p['unresolved_ref_markers'] for p in rows))))
