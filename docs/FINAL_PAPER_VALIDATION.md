# IEEE Paper & Overleaf Source Validation Report

**Paper Sources:** [`FINAL_IEEE_PAPER.tex`](FINAL_IEEE_PAPER.tex), [`FINAL_IEEE_REFERENCES.bib`](FINAL_IEEE_REFERENCES.bib)  
**Technical Figures:** [`fig1_hybrid_architecture.png`](diagrams/fig1_hybrid_architecture.png), [`fig2_qa_workflow.png`](diagrams/fig2_qa_workflow.png), [`fig3_kg_evidence_provenance.png`](diagrams/fig3_kg_evidence_provenance.png), [`fig4_reframe_evaluation.png`](diagrams/fig4_reframe_evaluation.png)  
**Overleaf Bundle:** `submission/IEEE_PAPER_OVERLEAF.zip`

---

## 1. LaTeX Compilation Status Disclosure

- **Local TeX / Office Availability:** Checked Windows PATH via PowerShell (`pdflatex`, `xelatex`, `bibtex`, `soffice`, `dot`) — **none installed locally**.
- **PDF Compilation Status:** **PDF COMPILATION REMAINS UNVERIFIED LOCALLY** (exact compiled PDF page count cannot be measured locally without a TeX compiler; note that older `Symbolic_Document_QA_IEEE_Report.*` files from Phase 1–6.4 are legacy pre-Reframe artifacts). `submission/IEEE_PAPER_OVERLEAF.zip` packages the exact `.tex`, `.bib`, and all 4 high-DPI PNG figures for immediate one-click Overleaf compilation.
- **Overleaf Upload Note:** Upload `submission/IEEE_PAPER_OVERLEAF.zip` to Overleaf (`pdflatex` + `bibtex`), verify visually that total compiled output is $\le 6$ pages, and check figure/table placement.

---

## 2. Automated Source-Level Structural & Integrity Checks

Verified via Python validation against [`FINAL_IEEE_PAPER.tex`](FINAL_IEEE_PAPER.tex) and [`FINAL_IEEE_REFERENCES.bib`](FINAL_IEEE_REFERENCES.bib):
1. **Author Attribution Check:** Only `Shivam Gupta` (`Roll No. 25ETAI410138`, `Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India`) appears; zero invented co-authors, emails, or advisors.
2. **Syntax & Structural Balance:** `0` unescaped `&`, `0` stray `_` outside equations/macros, brace depth balanced `(0, 0)`, environments balanced (`18` `\begin` / `18` `\end`), zero prohibited terms (`0` matches).
3. **Estimated Length Budget (Two-Column IEEEtran):**
   - Clean prose word count (`~2,311` non-command words via automated stripped-TeX check) plus 3 wide `figure*` blocks, 1 column `figure`, 1 wide `table*`, 3 equations, and 10 bibliography entries targeting **~5.5 to 5.9 pages** in 10pt `IEEEtran` conference layout ($\le 6$-page limit).
4. **Asset & Citation Resolution:**
   - All 4 `\includegraphics` assets exist cleanly inside `docs/diagrams/` and inside `figures/` and root paths in `IEEE_PAPER_OVERLEAF.zip`, matched by {% raw %}`\graphicspath{{./}{diagrams/}{figures/}}`{% endraw %}.
   - Every `\cite{...}` key resolves cleanly inside `FINAL_IEEE_REFERENCES.bib` (including classical BM25 `robertson2009bm25` plus the 9 original verified citations).
5. **Visual Diagram Inspection:** All 4 regenerated `300 DPI` PNG figures were individually inspected via multimodal image reading after coordinate tuning to confirm zero text clipping, label overlap, or legend occlusion.
6. **Factual Cross-Check:** All numbers reconcile verbatim against [`PAPER_EVIDENCE_SHEET.md`](PAPER_EVIDENCE_SHEET.md), [`REFRAME_EVALUATION_RESULTS.json`](REFRAME_EVALUATION_RESULTS.json), [`IMPULSE_FIVE_QUESTION_EVALUATION.json`](IMPULSE_FIVE_QUESTION_EVALUATION.json), and [`../models/resnet18_config.json`](../models/resnet18_config.json).
