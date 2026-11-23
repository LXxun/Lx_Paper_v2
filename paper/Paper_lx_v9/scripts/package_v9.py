"""Package the self-contained Overleaf sources and frozen evidence, not caches."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / 'Overleaf_Paper_lx_v9.zip'
files = {ROOT/name for name in ['main.tex', 'references.bib', 'latexmkrc',
                              'README.md', '修改说明_三组实验整合.md']}
for folder in ['sections', 'tables', 'figures', 'figure_data', 'source_figures']:
    files.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for name in ['build_v9_evidence_tables.py', 'import_v9_figures.py',
             'format_v9_mechanism_figures.py', 'check_and_render_v9.py', 'package_v9.py']:
    files.add(ROOT/'scripts'/name)
for name in ['evidence_map.md', 'figure_import_manifest.json', 'static_checks.json',
             'v8_before.json', 'compile_console.txt', 'final_checks.json']:
    path = ROOT/'notes'/name
    if path.exists():
        files.add(path)
assert all(p.is_file() for p in files), [str(p) for p in files if not p.is_file()]
assert all(ROOT in p.resolve().parents for p in files)
entries = [{'path': p.relative_to(ROOT).as_posix(),
            'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
            'bytes': p.stat().st_size} for p in sorted(files)]
manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
            'scope': 'Self-contained manuscript sources, figures, and frozen evidence; no experiment execution',
            'main_file': 'main.tex', 'compiler': 'XeLaTeX and BibTeX', 'files': entries}
manifest_path = ROOT/'notes/delivery_manifest.json'
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
files.add(manifest_path)
with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
    for p in sorted(files):
        bundle.write(p, p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(output) as bundle:
    assert bundle.testzip() is None
    for item in entries:
        assert hashlib.sha256(bundle.read(item['path'])).hexdigest() == item['sha256']
print(json.dumps({'status':'PASS', 'archive':str(output), 'files':len(files),
                  'bytes':output.stat().st_size, 'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}))
