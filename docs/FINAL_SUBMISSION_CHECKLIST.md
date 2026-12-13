# Final Academic Submission Checklist

**Project:** AI-Based Document Question Answering System (`Symbolic_Document_QA_Project`)  
**Author:** Shivam Gupta (`25ETAI410138`, Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India)  
**Architecture Baseline:** Reframe R1–R4 Dual-Path Hybrid + Light/Dark Theme Switcher

---

| Criterion | Status | Evidence / Artifact | Notes & Caveats |
|---|---|---|---|
| **133 Automated Tests Passing** | Complete | `tests/` (`10` test suites, `133 / 133 OK`) | Executed with `0` failures, `0` errors, `0` skipped |
| **Dual-Path Reframe Evaluation (DEV & Frozen)** | Complete | [`REFRAME_EVALUATION_RESULTS.json`](REFRAME_EVALUATION_RESULTS.json) | DEV `56.25% -> 93.75%` (`100%` Recall@5); Frozen `50.00% -> 81.25%` (`92.31%` Recall@5, `0.00%` unsupported) |
| **Scanned Form Case Study (`impulse form.pdf`)** | Complete | [`IMPULSE_FIVE_QUESTION_EVALUATION.json`](IMPULSE_FIVE_QUESTION_EVALUATION.json) | Full acronym, mentor cell, 8 disciplines, 8 opportunities, Path B MSRUAS affiliation, safe abstention |
| **ResNet-18 Held-Out Visual Test** | Complete | [`../models/resnet18_config.json`](../models/resnet18_config.json) | `85.71%` acc, `0.8697` macro-F1 on `154` crops (`Table = 1.000`, `Figure = 1.000`, CPU only) |
| **UI Light/Dark Theme & Live Browser E2E** | Complete | `frontend/styles.css`, `frontend/app.js`, `tests/test_theme_system.py` | All 8 pages verified in headless Chromium (`0` console / `0` HTTP 5xx errors) |
| **Zero Prohibited Technologies (NLP/RAG/LLM)** | Complete | Static codebase verification | Zero `spacy`, `nltk`, `transformers`, `langchain`, `faiss`, `chromadb`, or LLM APIs |
| **Revised IEEE LaTeX, BibTeX & 4 Figures** | Complete (Uncompiled Locally) | [`FINAL_IEEE_PAPER.tex`](FINAL_IEEE_PAPER.tex), [`FINAL_IEEE_REFERENCES.bib`](FINAL_IEEE_REFERENCES.bib), `docs/diagrams/fig1..4.png` | Clean `IEEEtran` <= 6-page budget + 4 visually inspected 300 DPI PNGs; **local TeX unavailable, compile PDF on Overleaf** |
| **Overleaf Paper ZIP Archive** | Complete | `submission/IEEE_PAPER_OVERLEAF.zip` | Contains `.tex`, `.bib`, and `figures/fig1..4.png`; verified via `zipfile.testzip()` |
| **Professor Explanation & Live Demo Guides** | Complete | [`PROFESSOR_EXPLANATION_GUIDE.md`](PROFESSOR_EXPLANATION_GUIDE.md), [`FINAL_DEMONSTRATION_GUIDE.md`](FINAL_DEMONSTRATION_GUIDE.md) | Complete faculty viva guide, tough Q&A bank, and live walkthrough |
| **Source Code Submission ZIP Builder** | Complete | [`../scripts/package_reframe_submission.py`](../scripts/package_reframe_submission.py) | Generates `submission/FINAL_PROJECT_SUBMISSION.zip` on demand (excluded from Git to avoid duplicating the repo inside Git) |
| **Historical Checkpoints Preserved** | Complete | Git history & annotated tags | All historical tags `phase-1-baseline` through `feature-application-theme-switcher` untouched |
