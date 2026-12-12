# IEEE Paper & Overleaf Source Validation Report

**Paper Sources:** [`docs/FINAL_IEEE_PAPER.tex`](FINAL_IEEE_PAPER.tex), [`docs/FINAL_IEEE_REFERENCES.bib`](FINAL_IEEE_REFERENCES.bib)  
**Overleaf Bundle:** `submission/IEEE_PAPER_OVERLEAF.zip`

---

## 1. LaTeX Compilation Status Disclosure

- **Local TeX Compiler Availability:** Checked Windows PATH via `Get-Command pdflatex,xelatex,lualatex,bibtex,tectonic` — **none installed locally**.
- **PDF Compilation Status:** **PDF COMPILATION REMAINS UNVERIFIED LOCALLY** (exact compiled PDF page count cannot be measured locally without a TeX distribution; the Overleaf bundle is packaged cleanly for direct single-click Overleaf compilation).
- **Important Requirement:** Upon uploading `submission/IEEE_PAPER_OVERLEAF.zip` to Overleaf with `pdflatex` + `bibtex`, confirm visually that total compiled output is $\le 6$ pages and that no figure/table floats overflow column boundaries.

---

## 2. Automated Source-Level Structural & Integrity Checks

Verified directly against [`docs/FINAL_IEEE_PAPER.tex`](FINAL_IEEE_PAPER.tex) and [`docs/FINAL_IEEE_REFERENCES.bib`](FINAL_IEEE_REFERENCES.bib):
1. **Author Attribution Check:** Only `Shivam Gupta` (`Roll No. 25ETAI410138`, `Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India`) appears; zero invented co-authors, emails, or advisors.
2. **Document Class & Two-Column Structure:** `\documentclass[conference]{IEEEtran}` with `Abstract`, `IEEEkeywords`, Sections I–VIII, 2 wide `figure*` environments, 1 wide `table*`, 2 numbered equations, and `IEEEtran` bibliography.
3. **Estimated Length Budget (Two-Column IEEEtran):**
   - Body + Abstract + References word count is intentionally compact (~2,350 words of prose plus 2 banner figures, 1 summary table, and 9 bibliography entries), targeting **~5.0 to 5.5 pages** in standard 10pt `IEEEtran` conference layout — safely below the **6-page maximum** without font shrinking.
4. **Asset & Citation Resolution:**
   - Figures referenced (`fig1_final_architecture.png`, `fig2_evaluation_summary.png`) match the exact filenames included inside `figures/` and root in `IEEE_PAPER_OVERLEAF.zip`, backed by `\graphicspath{{./}{diagrams/}{figures/}}`.
   - Every `\cite{...}` key (`russell2021aima`, `brachman2004knowledge`, `sowa2000knowledge`, `genesereth1987logical`, `he2016deep`, `pfitzmann2022doclaynet`, `zhong2019publaynet`, `hogan2021knowledge`, `wilson1927probable`) exists in `FINAL_IEEE_REFERENCES.bib` with verifiable authors, titles, venues/publishers, and publication years.
5. **Factual Consistency:** Every accuracy, CER/WER, confidence interval, and test count cites exact values recorded in project JSON artifacts (`EXPERIMENT_B_RESNET18.json`, `PHASE3_OCR_INGESTION_RESULTS.json`, `PHASE4_EXTRACTION_KG_RESULTS.json`, `PHASE5_1_CORRECTIVE_RESULTS.json`, `PHASE6_1_CORRECTED_RESULTS.json`, `PHASE6_2_RESULTS.json`, `PHASE6_3_RESULTS.json`, `PHASE6_4_SMOKE_RESULTS.json`).
