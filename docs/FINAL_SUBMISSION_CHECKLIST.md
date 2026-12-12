# Final Academic Submission Checklist

**Project:** AI-Based Document Question Answering System (`Symbolic_Document_QA_Project`)  
**Author:** Shivam Gupta (`25ETAI410138`, Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India)  
**Target Tag:** `phase-6.4-final`

---

| Criterion | Status | Evidence / Artifact | Notes & Caveats |
|---|---|---|---|
| **93 Automated Tests Passing** | Complete | `tests/` (`78 + 10 + 5 = 93 OK`) | Executed without relaxed assertions |
| **Live App Startup & 8+1 Smoke Tests** | Complete | [`docs/PHASE6_4_SMOKE_RESULTS.json`](PHASE6_4_SMOKE_RESULTS.json) | Live `uvicorn` HTTP (`TXT`, `DOCX`, `PDF`, scanned `PNG`, multi-hop, conflict, abstention, delete, `400/404`); browser UI clicks not re-run in 6.4 |
| **TXT, DOCX, PDF, Scanned, Table Workflows** | Complete | [`docs/PHASE6_3_RESULTS.json`](PHASE6_3_RESULTS.json) | `4/4` integration scenarios verified (`0.93`, `0.96`, `0.855`, `0.7754` heuristic conf) |
| **Evidence, Conflicts & Abstention** | Complete | [`docs/FINAL_TEST_REPORT.md`](FINAL_TEST_REPORT.md) | `0/240` unsupported on frozen holdout; `0` conflicted inferred on DEV |
| **Metrics Reconciled With Exact Denominators** | Complete | [`docs/FINAL_EVALUATION_SUMMARY.md`](FINAL_EVALUATION_SUMMARY.md) | Distinguishes Phase 4 relaxed recall vs Phase 6.1–6.3 strict normalized matching & `V2-DEV-0253` |
| **Zero Prohibited Technologies (NLP/RAG/LLM)** | Complete | Automated AST/string scan of `app/*.py` | `HITS: []`; pure vision + OCR + symbolic AI |
| **IEEE LaTeX Manuscript & BibTeX** | Complete (Uncompiled Locally) | [`docs/FINAL_IEEE_PAPER.tex`](FINAL_IEEE_PAPER.tex), [`docs/FINAL_IEEE_REFERENCES.bib`](FINAL_IEEE_REFERENCES.bib) | Clean `IEEEtran` <= 6-page budget (~5–5.5 pages estimated); **local TeX unavailable, compile PDF on Overleaf** |
| **Overleaf Paper ZIP Archive** | Complete | `submission/IEEE_PAPER_OVERLEAF.zip` | Contains `.tex`, `.bib`, and both `300 DPI` PNG figures; verified readable via `zipfile.testzip()` |
| **Live Demonstration Guide** | Complete | [`docs/FINAL_DEMONSTRATION_GUIDE.md`](FINAL_DEMONSTRATION_GUIDE.md) | Reproducible 10-step presentation flow with real sample commands |
| **Source Code Submission ZIP Archive** | Complete | `submission/FINAL_PROJECT_SUBMISSION.zip` | Includes `app/`, `frontend/`, `models/`, `scripts/`, `tests/`, core `data/` QA & manifests, `README.md`, `requirements.txt`, `docs/FINAL_*` |
| **Final Architecture, Manifest & Reports** | Complete | [`docs/FINAL_PROJECT_REPORT.md`](FINAL_PROJECT_REPORT.md), [`docs/FINAL_PROJECT_MANIFEST.json`](FINAL_PROJECT_MANIFEST.json) | Complete file hashes & tag provenance |
| **Final Git Checkpoint & Historical Tags** | Complete | Annotated tag `phase-6.4-final` | Historical tags `phase-1-baseline` through `phase-6.3-accepted` untouched |
