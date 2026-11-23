"""Check only the TeX files reachable from main.tex; write a reproducible receipt."""
from pathlib import Path
import collections
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
seen = {}

def visit(path):
    path = path.resolve()
    if path in seen:
        return
    text = path.read_text(encoding="utf-8-sig")
    text = re.sub(r"(?<!\\)%.*", "", text)
    seen[path] = text
    for stem in re.findall(r"\\input\{([^}]+)\}", text):
        visit(ROOT / (stem if stem.endswith(".tex") else stem + ".tex"))

visit(ROOT / "main.tex")
body = "\n".join(seen.values())
labels = re.findall(r"\\label\{([^}]+)\}", body)
refs = re.findall(r"\\(?:ref|eqref|autoref)\{([^}]+)\}", body)
cites = {key.strip() for group in re.findall(r"\\cite\w*\{([^}]+)\}", body) for key in group.split(",")}
bib = (ROOT / "references.bib").read_text(encoding="utf-8-sig")
keys = re.findall(r"@\w+\s*\{\s*([^,]+),", bib)
figs = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", body)
missing_figs = [f for f in figs if not (ROOT / f).exists() and not (ROOT / "figures" / f).exists()]
errors = {
    "duplicate_labels": [k for k, n in collections.Counter(labels).items() if n > 1],
    "missing_references": sorted(set(refs) - set(labels)),
    "missing_citations": sorted(cites - set(keys)),
    "duplicate_bib_keys": [k for k, n in collections.Counter(keys).items() if n > 1],
    "missing_figure_files": missing_figs,
    "draft_markers": re.findall(r"\b(?:TODO|FIXME|TBD|PLACEHOLDER)\b", body),
}
result = {
    "status": "pass" if not any(errors.values()) else "fail",
    "reachable_tex_files": [str(p.relative_to(ROOT)).replace("\\", "/") for p in seen],
    "file_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in seen},
    "bibliography_sha256": hashlib.sha256((ROOT / "references.bib").read_bytes()).hexdigest(),
    "figures": body.count(r"\begin{figure}"),
    "tables": body.count(r"\begin{table}"),
    "algorithms": body.count(r"\begin{algorithm}"),
    "references": len(cites),
    "unused_bib_keys": sorted(set(keys) - cites),
    "intentional_blank_fields": ["author"],
    "errors": errors,
}
(ROOT / "notes" / "manuscript_static_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: result[k] for k in ["status", "figures", "tables", "algorithms", "references", "errors"]}, ensure_ascii=False, indent=2))
raise SystemExit(0 if result["status"] == "pass" else 1)
