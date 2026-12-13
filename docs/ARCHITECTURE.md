# System Architecture — Hybrid Symbolic Document QA & ResNet-18 Visual Document Understanding

## 1. Research Direction
**Title:** AI-Based Document Question Answering System Using Hybrid Symbolic Reasoning and Visual Document Understanding  
**Primary Direction:** Hybrid Symbolic Reasoning Framework for Document Question Answering  
**Supporting Concepts:**
1. Knowledge Graph-Based Document Question Answering Using Symbolic Reasoning.
2. Explainable Answer Generation Through Inference Trace and Knowledge Provenance.
3. Intelligent Document Question Answering Using Forward and Backward Chaining.
4. ResNet-18 Transfer Learning for Visual Document Layout Classification (CUDA / CPU).

## 2. Assignment Compliance (No NLP / No RAG)
This system strictly prohibits statistical NLP pipelines, transformers for QA, word/sentence embeddings, vector databases, Retrieval-Augmented Generation (RAG), and external generative AI APIs. Computer vision (ResNet-18 CNN, OpenCV morphology, RapidOCR ONNX) is permitted and scoped strictly to **visual layout classification and scanned text recovery**, while all fact extraction, reasoning, and answer generation remain deterministic and symbolic.

## 3. Pipeline Architecture

```
[Document Input: TXT / DOCX / PDF / PNG / JPG / BMP / TIFF]
           |
           v
  1. Document Preprocessing & Visual Layout Analysis (app/ingestion.py)
     - Digital TXT/DOCX/PDF text extraction (PyPDF2 + python-docx)
     - PDF page rasterization (PyMuPDF / fitz) & OpenCV morphological region segmentation
     - ResNet-18 Visual Layout Classification (app/visual_document_classifier.py)
       -> Classes: Paragraph / Text, Heading / Title, Table, Figure / Image, List / Structured Block
       -> Low-confidence (< 0.45) fallback: Other / Unknown
     - RapidOCR (ONNX PP-OCR, app/ocr_extractor.py) on scanned pages & non-Figure regions
           |
           v
  2. Rule-Based Information Extraction & Registry (app/extractor.py, app/predicate_registry.py)
     - 52 priority-ordered deterministic regex patterns covering 80 canonical predicates
       (including cross-document engineering relations: installed_in, connected_to,
        communicates_with, controls, monitors, depends_on, produces)
     - Compound list splitting, pronoun guard, polarity detection, page/offset/bbox provenance
           |
           +-----------------------------------------+
           |                                         |
           v                                         v
  3a. Unified Cross-Document Knowledge Graph   3b. Parallel Lossless Evidence Store
      (app/knowledge_base.py, graph_analytics.py)  (app/evidence_repository.py, lexical_search.py)
     - Canonical entity registry (ENT0001..)       - Sentences, paragraphs, headings, KVs, lists, rows
     - Cross-doc provenance aggregation            - Scoped BM25 (k1=1.4, b=0.65) + coherence gating
     - Uncertain match quarantine (possible_matches) - Extractive QA fallback (app/extractive_qa.py)
     - Single-valued/polarity ConflictRecord       - Bidirectional linked_fact_ids
           |                                         |
           +--------------------+--------------------+
                                |
                                v
  4. Symbolic Reasoning & 5-Tier Arbitration (app/reasoning.py, app/question_processor.py, app/answer_arbitrator.py)
     - Forward chaining (R1-R5 fixpoint), backward chaining (cycle guard), bounded cross-doc BFS
     - 20 symbolic templates + DeterministicQuestionAnalyzer
     - 5-Tier Arbitrator (Refusal Guard -> Direct/Inferred KG -> Extractive -> Tentative -> Abstain)
           |
           v
  5. FastAPI, Persistent Workspace Manager & 9-Workspace UI (app/main.py, app/workspace_manager.py, frontend/)
     - Per-device workspace isolation + atomic disk persistence (/app/storage or DQA_STORAGE_DIR)
     - 9 responsive UI pages + Light/Dark theme + Three.js r149 09 3D Explorer (Mobile 2D Card Mode)
     - Click-to-Source Document Viewer modal (/api/documents/{doc_id}/source & /page/{page_num})
```
