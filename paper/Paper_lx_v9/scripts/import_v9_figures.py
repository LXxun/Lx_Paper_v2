"""Import frozen vectors and compose one figure; no statistical computation."""
from pathlib import Path
import hashlib
import json
import shutil
import fitz
import importlib.util
from pypdf import PdfWriter

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
OUT = ROOT / 'figures'
SOURCES = ROOT / 'figure_data/new_experiments/source_figures'
SOURCES.mkdir(parents=True, exist_ok=True)
DGR = WORK / 'research_notes/direct_gain_stability_trajectory/review_bundle/analysis/fresh/figures'
MECH = WORK / 'research_notes/ccg_applicability_mechanisms/review/figures_final'
COND = WORK / 'research_notes/ccg_condition_confirmation/review/review_bundle/figures_final'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

records = []
mapping = {
    'fig_stable_training.pdf': DGR / 'training_stability.pdf',
    'fig_hydraulic_budget_gap_attribution.pdf': MECH / 'hydraulic_budget_gap_attribution.pdf',
    'fig_controlled_selection_changes.pdf': MECH / 'controlled_selection_changes.pdf',
    'fig_controlled_estimation.pdf': MECH / 'controlled_estimation_changes.pdf',
    'fig_reference_support.pdf': MECH / 'reference_support_sensitivity.pdf',
    'fig_true_outer_probe.pdf': MECH / 'scm_true_outer_probability_probe.pdf',
    'fig_condition_contrasts.pdf': COND / 'paired_low_budget_differences.pdf',
    'fig_condition_curves.pdf': COND / 'adaptive_diagnosis_curves.pdf',
    'fig_condition_shared.pdf': COND / 'shared_candidate_estimation_and_selection.pdf',
    'fig_condition_deployment.pdf': COND / 'deployment_likelihood_trajectory_probe.pdf',
}
for name, source in mapping.items():
    dest = OUT / name
    shutil.copy2(source, dest)
    assert sha(source) == sha(dest)
    records.append({'source': str(source), 'destination': str(dest.relative_to(ROOT)), 'sha256': sha(source), 'unchanged': True})

for name in ['adaptive_bac_nll.pdf', 'shared_state_gain.pdf']:
    source = DGR / name
    dest = SOURCES / name
    shutil.copy2(source, dest)
    records.append({'source': str(source), 'destination': str(dest.relative_to(ROOT)), 'sha256': sha(source), 'unchanged': True})

# Keep every plotted vector, interval and original axis range. The lower-row
# duplicate legend is outside its clip. Only panel titles change (a,b)->(c,d).
top = fitz.open(SOURCES / 'adaptive_bac_nll.pdf')
bottom = fitz.open(SOURCES / 'shared_state_gain.pdf')
page = bottom[0]
titles = []
for block in page.get_text('dict')['blocks']:
    for line in block.get('lines', []):
        for span in line['spans']:
            if span['text'].startswith('(a) Candidate') or span['text'].startswith('(b) Candidate'):
                titles.append(span)
assert len(titles) == 2
for span in titles:
    rect = fitz.Rect(span['bbox'])
    page.add_redact_annot(rect, fill=(1, 1, 1))
page.apply_redactions(images=0, graphics=0, text=0)
font = Path(importlib.util.find_spec('matplotlib').origin).parent / 'mpl-data/fonts/ttf/DejaVuSerif.ttf'
page.insert_font(fontname='PanelSerif', fontfile=str(font))
for span in titles:
    text = span['text'].replace('(a)', '(c)').replace('(b)', '(d)')
    page.insert_text(span['origin'], text, fontname='PanelSerif', fontsize=span['size'], color=(0, 0, 0))

clip = fitz.Rect(0, 33, page.rect.width, page.rect.height)
gap = 10
combined = fitz.open()
target = combined.new_page(width=top[0].rect.width, height=top[0].rect.height + gap + clip.height)
target.show_pdf_page(top[0].rect, top, 0)
target.show_pdf_page(fitz.Rect(0, top[0].rect.height + gap, clip.width, target.rect.height), bottom, 0, clip=clip)
dest = OUT / 'fig_stable_gain_combined.pdf'
combined.save(dest, garbage=4, deflate=True)
combined.close()
top.close()
bottom.close()
# The source charts and added text/forms use PDF 1.5-compatible primitives.
# PyMuPDF defaults to a 1.7 header; serialize explicitly for the TeX backend.
writer = PdfWriter(clone_from=dest)
writer.pdf_header = '%PDF-1.5'
compatible = dest.with_suffix('.compatible.pdf')
writer.write(compatible)
compatible.replace(dest)
preview = ROOT / 'notes/figure_previews'
preview.mkdir(exist_ok=True)
with fitz.open(dest) as document:
    document[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).save(preview / 'stable_gain_combined.png')
records.append({'destination': str(dest.relative_to(ROOT)), 'sha256': sha(dest),
                'operation': 'Vector composition only; shared top legend; bottom titles relabeled c/d; no data or axis changes',
                'inputs': ['adaptive_bac_nll.pdf', 'shared_state_gain.pdf'], 'pymupdf': fitz.VersionBind})
(ROOT / 'notes/figure_import_manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps({'status':'PASS', 'imported_figures':len(mapping), 'vector_composites':1, 'statistical_recomputation':False}))
