# Consolidated IEEE Paper Content & Section Mapping

**Title:** A Hybrid Dual-Path Deterministic Document Question Answering System Integrating Visual Layout Analysis, Symbolic Reasoning, and Structured Lexical Evidence Retrieval  
**Author:** Shivam Gupta (`25ETAI410138`, Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India)  
**Target Format:** IEEE Conference Two-Column (`IEEEtran`, `a4paper`), maximum 6 pages ([`FINAL_IEEE_PAPER.tex`](FINAL_IEEE_PAPER.tex) + [`FINAL_IEEE_REFERENCES.bib`](FINAL_IEEE_REFERENCES.bib))

---

## Manuscript Structure & Content Mapping

| Section | Core Technical Content Included | Visual / Equation / Table Support |
|---|---|---|
| **Abstract & Index Terms** | Zero NLP/RAG/LLM constraints; 5-class ResNet-18 + RapidOCR + Unified Cross-Doc Path~A KG reasoning + Path~B Parallel Evidence Repository (BM25 + extractive QA) + 5-tier arbitration + Three.js 3D Explorer & Click-to-Source; DEV (`93.75%`), Frozen (`81.25%`), ResNet-18 (`85.71%`), `142` tests; explicit limitations. | Exact verified denominators (`56.25% -> 93.75%`, `50.00% -> 81.25%`) |
| **I. Introduction** | Institutional DQA provenance gap; structural brittleness of extraction-only rules; 4 dual-path hybrid + cross-doc 3D click-to-source contributions. | Citations: `[1]`, `[5]`, `[6]`, `[8]`, `[10]` |
| **II. Related Work** | Visual layout segmentation (`ResNet-18`, `DocLayNet`, `PubLayNet`), classical KG/symbolic chaining, and non-neural BM25 lexical retrieval. | Citations: `[1]`–`[10]` |
| **III. System Architecture** | 20-module FastAPI + Light/Dark responsive 9-workspace web platform uniting `DocumentIngestor`, ResNet-18 + RapidOCR, Path~A (`52` rules, `80` predicates, `R1`–`R5`, `20` templates, `GraphAnalytics`), Path~B (`EvidenceRepository`, `LexicalEvidenceIndex`, `ExtractiveEvidenceAnswerer`), `WorkspaceManager` persistence, Three.js `09 3D Explorer`, and `#sourceViewerModal`. | **Fig. 1** ([`fig1_hybrid_architecture.png`](diagrams/fig1_hybrid_architecture.png)) |
| **IV. Methodology** | Decoupled ResNet-18 (`0.45` threshold + Figure override); `0.55` OCR gate; Eq. (1)–(2) bounded confidences; dual-store bidirectional provenance (`linked_fact_ids`); Eq. (3) scoped BM25 ($k_1=1.4, b=0.65$) structural score; coherence-gated extractive QA; 5-tier `AnswerArbitrator`. | **Eq. (1)–(3)** + **Fig. 2** ([`fig2_qa_workflow.png`](diagrams/fig2_qa_workflow.png)) + **Fig. 3** ([`fig3_kg_evidence_provenance.png`](diagrams/fig3_kg_evidence_provenance.png)) |
| **V. Experimental Setup** | 1,215-crop 5-class DocLayNet splits (`154` test crops), unseen Reframe DEV ($N=16$) and locked Frozen Holdout ($N=16$), legacy KG baselines context, real `impulse form.pdf` case study, CPU execution (`CUDA` untested). | Explicit separation of historical vs. Reframe benchmarks |
| **VI. Results and Discussion** | ResNet-18 `85.71%` acc / `0.8697` macro-F1; Reframe DEV `56.25% -> 93.75%` (`100%` Recall@5) & Frozen `50.00% -> 81.25%` (`92.31%` Recall@5, `0.00%` unsupported); `impulse form.pdf` recovery; `142/142` tests, cross-doc BFS/integrity & live Railway/Chromium verification. | **Fig. 4** ([`fig4_reframe_evaluation.png`](diagrams/fig4_reframe_evaluation.png)) + **Table I** (`tab:eval`) |
| **VII. Limitations** | Small internal Reframe sets ($N=16$), uncalibrated heuristic scores, CPU-only timing (`CUDA` untested), residual 5-class & extreme low-contrast OCR bounds. | Explicit non-exaggeration disclosures & Wilson CI citation `[9]` |
| **VIII. Conclusion & Future Work** | Deterministic auditability + Path B rule-gap recovery + third-party validation, calibration, and CUDA benchmarking plans. | Aligned strictly with verified code & [`PAPER_EVIDENCE_SHEET.md`](PAPER_EVIDENCE_SHEET.md) |
| **References** | 10 verifiable classical AI, KG, vision, layout, BM25 (`Robertson & Zaragoza 2009`), and statistical CI bibliography entries. | Zero fabricated DOIs/venues/years |
