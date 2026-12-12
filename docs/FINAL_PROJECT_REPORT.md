# Final Project Report — AI-Based Document Question Answering System

**Title:** Hybrid Symbolic Document Question Answering System Using Visual Document Understanding and Deterministic Reasoning  
**Author:** Shivam Gupta (`25ETAI410138`, Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India)  
**Final Checkpoint:** `phase-6.4-final`  
**Constraint Compliance:** Strictly Zero NLP Libraries (`spaCy`/`NLTK`/`Transformers`), Zero Embeddings, Zero Vector Databases, Zero RAG, and Zero Generative LLM APIs.

---

## 1. Executive Summary

This project designs, builds, evaluates, and packages an explainable Document Question Answering (DQA) platform for heterogeneous institutional documents (`.txt`, `.docx`, digital `.pdf`, and scanned `.pdf`/`.png`/`.jpg`/`.tiff`). The architecture resolves scanned/image inputs via transfer-learned **ResNet-18** visual layout analysis and preprocessed **RapidOCR**, while preserving strict determinism and auditability across extraction, Knowledge Graph construction, symbolic chaining, conflict-safe inference, and grounded answer generation.

---

## 2. Final System Architecture

The production pipeline executes ten sequential, inspectable stages (visualized in [`docs/diagrams/fig1_final_architecture.png`](diagrams/fig1_final_architecture.png) and detailed in [`docs/PHASE6_3_FINAL_ARCHITECTURE.md`](PHASE6_3_FINAL_ARCHITECTURE.md)):
1. **Multi-Format Ingestion (`app/ingestion.py`):** Routes TXT, DOCX, PDF (PyMuPDF + `pypdf`), and raster images cleanly.
2. **Visual Layout Analysis (`app/visual_document_classifier.py`):** OpenCV morphological segmentation + 5-class DocLayNet ResNet-18 classification (`0.45` confidence threshold) with evidence-aware Figure override retaining high-confidence bordered prose.
3. **OCR Preprocessing & Reading Order (`app/ocr_extractor.py`):** Affine deskewing ($|\hat{\theta}| \ge 0.35^\circ$), conditional median denoising and CLAHE contrast enhancement, 20 px white quiet borders, table-safe column sorting, and line confidence scoring (`>= 0.55` threshold).
4. **Table & Section Context (`app/ingestion.py`):** DOCX/PDF repeated header deduplication, multi-column OCR table recovery, and constrained section heading propagation.
5. **Deterministic Extraction (`app/extractor.py`):** Clause normalization (subordinate openers, relative guards, coordination), active/passive direction inversion, negation/prohibition polarity, temporal/quantitative extraction, table cell extraction, and OCR confidence scaling.
6. **Knowledge Graph (`app/knowledge_base.py`, `app/predicate_registry.py`):** Canonical entity IDs (`E0001..`), order-independent surname consolidation/collision demotion, doc-scoped alias quarantine, functional/polarity contradiction indices, and document deletion cleanup.
7. **Symbolic Reasoning (`app/reasoning.py`):** Conflict-safe forward chaining (`R1`–`R6`, inferred confidence bounded to $0.90 \cdot \min c_{\text{premise}}$), side-effect-free backward chaining, BFS path discovery, temporal/quantitative comparisons.
8. **Question Parsing (`app/question_processor.py`):** Deterministic intent classification, entity/attribute resolution, ambiguity detection, and constraint extraction.
9. **Grounded Answer Generation (`app/answer_generator.py`):** Explicit provenance citations, negative refutation for boolean questions, conflict refusal, classified abstentions (`answer_state`, `abstention_reason`), and uncalibrated heuristic certainty summaries (`AnswerResult.confidence`).
10. **FastAPI Backend & 8-Screen UI (`app/main.py`, `frontend/`):** Interactive upload, KB graph explorer, QA panel with heuristic confidence & conflict alerts, Reasoning Explorer, Visual Analysis, Evaluation, and System Information views.

---

## 3. Phase-Wise Development History & Consolidated Outcomes

| Phase | Core Engineering Advancement | Verified Headline Metric | Primary Disclosed Limitation |
|---|---|---|---|
| **Phase 1** | ResNet-18 + OCR + FastAPI + Baseline Symbolic QA | Digital QA `20/20`; Visual Test Acc `85.71%` (`154` crops); Scan QA `11/20` (`55.0%`) | High baseline scan `CER 0.2643`; layout/border crops truncated text |
| **Phase 2** | 6,851 Visual Crops & 600-QA DEV/Frozen Benchmark | Document-disjoint `360` DEV / `240` Frozen QA splits; zero page leakage | Production ResNet-18 checkpoint remains 5-class (`CDLA-Permissive-1.0`) |
| **Phase 3** | Deskew, 20px Quiet Border, Table & Reading Order | Scan `CER 0.2643 -> 0.0755`; `WER 0.2817 -> 0.0753`; `F1 0.7368 -> 0.8780`; Scan QA `16/20` (`80.0%`) | Unseen degraded frozen scan `CER 0.1639` |
| **Phase 4** | Negation, Temporal, Table & Canonical KG | Provenance `100%`; Phase 4 relaxed DEV triple recall `173/212` (`81.60%`) | Relaxed substring matching inflated historical triple metric |
| **Phase 5.1** | Structured Parser, Registry & Abstention Audit | DEV Scoped `297/360` (`82.50%`); Frozen `152/240` (`63.33%`); `0` unsupported | Conservative abstention on unseen frozen phrasing |
| **Phase 6.1** | Clause Normalisation, Coordination & Audit Corrections | DEV Strict Gold Direct `167/212` (`78.77%`); Audited Precision `92/97` (`94.85%`) | Conflicted inferences (`2/22`); partial drops remaining |
| **Phase 6.2** | Entity/Relation Correctness & Conflict-Safe Inference | DEV Scoped `298/360`; Strict Gold `169/212`; Family `173/212`; Conflicted Inf `2 -> 0`; Audits `106/107` (`99.07%`) | Cross-sentence year gap (`Ervin Graf`); `V2-DEV-0253` label mismatch |
| **Phase 6.3** | End-to-End Integration (`D1`–`D9`) & Bounds | **`93/93` tests; `4/4` integration scenarios; DEV `298/360`; Global `294/360`; Frozen `152/240`; Determinism `10/10`** | Heuristic uncalibrated confidence; CPU-only; Playwright UI untested in 6.3/6.4 |
| **Phase 6.4** | Technical Smoke Verification, IEEE Paper & Submission Packaging | **`9/9` live Uvicorn HTTP smoke checks; `93/93` tests; Overleaf & Submission ZIPs built** | Local `pdflatex` unavailable (PDF compile verified on Overleaf upload); external blind audit pending |

---

## 4. Technical Contributions, Final Evaluation & Limitations

- **Verifiability Without Hallucination:** Zero ungrounded positive answers were observed across the 240-question frozen holdout (`0/240` unsupported, Covered Accuracy `119/130 = 91.54%`) and the 122-case capability suite (`0/122`). On DEV, the lone `1/360` automated unsupported count corresponds solely to `V2-DEV-0253`, where `dev_doc_06` explicitly states `AUD-2025-MC09` while the unmodified benchmark label marks `expected_answerable: false`.
- **Conflict-Safe Reasoning:** Blocking conflicted premises stopped `Oncology Imaging Lab` spatial contamination cleanly (`"Whitefield, Bengaluru, Bengaluru, Mysuru." -> "Bengaluru."`).
- **Remaining Limitations Summary:** See consolidated limitations in [`docs/FINAL_EVALUATION_SUMMARY.md`](FINAL_EVALUATION_SUMMARY.md) and [`docs/PHASE6_3_LIMITATIONS.md`](PHASE6_3_LIMITATIONS.md) (uncalibrated heuristics, 5-class visual checkpoint, CPU-only execution, deferred cross-sentence rules, and external blind validation pending).

---

## 5. Conclusion

The completed system fulfills every assignment requirement—multi-format document ingestion, visual layout classification via ResNet-18, structured Knowledge Graph representation, deterministic symbolic inference, and explainable evidence-grounded question answering—supported by complete test reproducibility (`93/93`), live API verification (`9/9`), and IEEE research documentation ready for academic submission.
