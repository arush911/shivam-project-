# Consolidated IEEE Paper Content & Section Mapping

**Title:** A Deterministic Knowledge Graph-Based Framework for Document Question Answering Using Visual Layout Analysis and Symbolic Reasoning  
**Author:** Shivam Gupta (`25ETAI410138`, Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India)  
**Target Format:** IEEE Conference Two-Column (`IEEEtran`), maximum 6 pages (`docs/FINAL_IEEE_PAPER.tex` + `docs/FINAL_IEEE_REFERENCES.bib`)

---

## Manuscript Structure & Word-Budget Mapping

| Section | Core Technical Content Included | Visual / Equation / Table Support |
|---|---|---|
| **Abstract & Index Terms** | Zero NLP/RAG constraints; 5-class ResNet-18 + RapidOCR + deterministic KG + conflict-safe inference; verified P1/P3/DEV/Frozen metrics; explicit limitations. | Exact denominators reported (`20/20`, `55%->80%`, `298/360`, `152/240`) |
| **I. Introduction** | DQA provenance challenge; limitations of OCR-only QA & opaque generative models; 4 explicit engineering contributions. | Citations: `[1] Russell & Norvig`, `[6] Hogan et al.` |
| **II. Related Work** | Layout analysis (`ResNet-18`, `DocLayNet`, `PubLayNet`) and Knowledge Graphs + classical logic chaining. | Citations: `[3]`, `[4]`, `[5]`, `[2]`, `[8]`, `[9]` |
| **III. Proposed System Architecture** | 10-stage decoupled pipeline from TXT/DOCX/PDF/PNG input through ResNet-18, OCR, table/section parsing, extractor, KG, conflict engine, reasoning & FastAPI UI. | **Fig. 1** (`fig1_final_architecture.png`, full-width banner) |
| **IV. Methodology** | 5-class ResNet-18 (`0.45` threshold + Figure override); OCR deskew/border/tabular column sorting; order-independent surname resolution; conflict-safe bounded inference. | **Eq. (1)** OCR-attenuated extraction confidence; **Eq. (2)** bounded inferred score ($0.90 \cdot \min$) |
| **V. Experimental Setup** | 1,215 5-class + 6,851 9-class DocLayNet/PubLayNet splits; Phase 1 (20), DEV (360), Frozen (240, single locked run); Windows CPU; Wilson 95% CI internal audit. | Citation: `[7] Wilson 1927` |
| **VI. Results and Discussion** | ResNet-18 test (`85.71%`, macro-F1 `0.8697`); Phase 3 OCR gains; reconciled Phases 1–6.3 progression; strict gold (`169/212`), audited precision (`106/107`), `0` conflicted inferred, determinism `10/10`, smoke `9/9`, Frozen `152/240`. | **Fig. 2** (`fig2_evaluation_summary.png`) + **Table I** (`tab:consolidated`) |
| **VII. Limitations** | Rule coverage gaps, uncalibrated heuristic confidence, 5-class checkpoint + CPU-only (`CUDA untested`), lack of external blind audit, `V2-DEV-0253` label conflict. | Explicit non-exaggeration disclosures |
| **VIII. Conclusion & Future Work** | Deterministic auditability achievements (`93/93` tests, `0/240` frozen unsupported) and grounded future directions. | Aligned strictly with implemented artifacts |
| **References** | 9 verifiable bibliographic entries (`IEEEtran` + `FINAL_IEEE_REFERENCES.bib`). | Zero fabricated DOIs/venues/years |
