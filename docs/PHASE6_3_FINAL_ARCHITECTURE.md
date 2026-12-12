# System Architecture — Hybrid Symbolic Document QA with Visual Layout Understanding

**Project:** AI-Based Document Question Answering System  
**Checkpoint:** Phase 6.3 Integrated Completion (`Zero NLP / Zero RAG / Zero LLM`)

---

## 1. End-to-End Pipeline Architecture

```
+-------------------------------------------------------------------------+
| 1. INPUT & INGESTION LAYER (app/ingestion.py)                           |
|    - Formats: .txt, .docx, .pdf (PyMuPDF + pypdf), .png/.jpg/.bmp/.tiff |
|    - Visual Layout: ResNet-18 + OpenCV segmentation (5 classes, CPU)    |
|    - OCR: RapidOCR (ONNX) + deskew, border padding, denoise, contrast   |
|    - Table & Section Preservation: DOCX/PDF/OCR column tables,          |
|      repeated-header deduplication, tight heading & section scoping     |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 2. DETERMINISTIC EXTRACTION & NORMALISATION (app/extractor.py)          |
|    - OCR confidence gate (threshold 0.55) quarantining unreliable text  |
|    - Ordered regex & clause normalisation (subordinate, coordinated,    |
|      relative, active/passive voice, modal prohibition/negation)        |
|    - Structured table cell extraction (EXT_TABLE_CELL + OCR attenuation)|
|    - Uncertainty filter & surface/canonical phrase boundary checks      |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 3. PROVENANCE KNOWLEDGE GRAPH (app/knowledge_base.py, predicate_reg)    |
|    - Directed labeled multigraph (Subject, Predicate, Object, Polarity) |
|    - Order-independent surname resolution & collision demotion          |
|    - Document-scoped alias provenance & ambiguity quarantine            |
|    - Conflict index (functional single-valued conflicts & polarity)     |
|    - Incremental document insertion, conflict recomputation & deletion    |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 4. SYMBOLIC REASONING & QA (reasoning.py, question_processor, answer)   |
|    - Conflict-safe forward chaining (inferred conf <= 0.90 * min prem)  |
|    - Side-effect-free backward chaining & BFS multi-hop path discovery  |
|    - Deterministic template & structured constraint question parser       |
|    - Evidence-grounded AnswerGenerator with explicit answer_state,      |
|      abstention_reason, negative refutation & heuristic confidence      |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 5. API & RESEARCH INTERFACE (app/main.py, frontend/)                    |
|    - FastAPI REST endpoints (/api/upload, /api/ask, /api/kb, /api/visual|
|      /api/reasoning/explorer, /api/documents, /api/evaluate, /system)   |
|    - Eight-screen research UI rendering provenance, conflicts & scores  |
+-------------------------------------------------------------------------+
```

---

## 2. Core Module Responsibilities & Key Schema

| Module | Primary Responsibility |
|---|---|
| [`app/models.py`](../app/models.py) | Dataclasses: `DocumentSegment`, `Fact` (SPO, `polarity`, `ocr_confidence`, `confidence`, `section_context`, `valid_from`/`valid_to`, `voice`, `surface_subject`/`surface_object`, `uncertainty_status`, `provenance_valid`), `ConflictRecord`, `InferenceRule`, `ParsedQuestion`, `AnswerResult`. |
| [`app/visual_document_classifier.py`](../app/visual_document_classifier.py) | ResNet-18 transfer-learning model classifying page & OpenCV regions (5 DocLayNet classes) with threshold `0.55`. |
| [`app/ocr_extractor.py`](../app/ocr_extractor.py) | RapidOCR wrapper with skew detection, contrast enhancement, table-safe reading order (`_sort_column_aware`), and line-level confidences. |
| [`app/ingestion.py`](../app/ingestion.py) | Unified parser preserving sections, DOCX/PDF/OCR tables, Figure/Image evidence-aware routing, and page/paragraph references. |
| [`app/predicate_registry.py`](../app/predicate_registry.py) | Canonical predicate ontology with family grouping and non-equivalence safeguards (`owns` != `manages`, `supplied_by` != `created_by`). |
| [`app/extractor.py`](../app/extractor.py) | Clause decomposition, rule matching, voice/polarity attribution, heuristic confidence scoring, and diagnostic auditing. |
| [`app/knowledge_base.py`](../app/knowledge_base.py) | Entity registry (`E0001..`), surname ambiguity engine, alias scoping, conflict detection, and safe document deletion. |
| [`app/reasoning.py`](../app/reasoning.py) | Conflict-safe forward chaining (`R1..R6`), side-effect-free backward chaining, BFS, temporal/quantitative comparison, negation verification. |
| [`app/question_processor.py`](../app/question_processor.py) | Deterministic intent classification, entity/attribute/constraint extraction, and ambiguity detection. |
| [`app/answer_generator.py`](../app/answer_generator.py) | Provenance-verified response formatting, negative refutation, conflict refusal, and classified abstention. |

---

## 3. Technology Stack (Assignment-Compliant)

- **Backend & API:** Python 3.14, FastAPI, Starlette, Pydantic
- **Document & Vision Processing:** `pymupdf` (`fitz`), `pypdf`, `python-docx`, Pillow, OpenCV (`cv2`), NumPy, PyTorch (`torch 2.15.0+cpu`, ResNet-18), `rapidocr-onnxruntime` (ONNX PP-OCR)
- **Prohibited Technologies Used:** None (`0` NLP libraries, `0` LLMs, `0` RAG, `0` vector stores, `0` word embeddings).
