# Paper_lx_v8 — exact sentence-deletion revision

This version starts from the updated `Paper_lx_v7/Overleaf_Paper_lx_v7.zip`, whose abstract matches the latest v7 PDF. The older loose v7 abstract was not used. The original v7 files are preserved.

Upload `Overleaf_Paper_lx_v8.zip` as a new Overleaf project, select `main.tex`, and use **XeLaTeX** with BibTeX (`unsrtnat`). All referenced sections, tables, and figures are included. No experimental server connection is required.

The only manuscript edits are the requested D01–D41 body-sentence deletions, D42 in the Figure 8 caption, and the Section 5.8 heading change to `Discussion`. Whitespace left by deletions is cleaned locally. There are no additional prose, experimental, numerical, formula, figure, or appendix changes. The finalized abstract, including `To address this challenge`, and the conclusion are unchanged.

`修改记录_D01-D42_中文.md` records each deletion and its original source location. `notes/source.diff` and `notes/deletion_manifest.json` provide the exact changes. The figure-generation script and frozen figure inputs are retained for provenance; this revision did not rerun them or any experiment.
