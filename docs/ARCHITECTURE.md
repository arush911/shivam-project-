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
  2. Rule-Based Information Extraction (app/extractor.py)
     - 11 priority-ordered deterministic regex patterns covering 9 core predicates
     - Compound list splitting + pronoun guard + explicit provenance attachment
           |
           v
  3. Knowledge Base & Graph Store (app/knowledge_base.py)
     - Triple store + outgoing/incoming adjacency lists + predicate index
     - Canonical entity indexing, duplicate skip counter, single-valued conflict guard
           |
           v
  4. Symbolic Reasoning Engine (app/reasoning.py)
     - Forward chaining (R1-R5 fixpoint) -> inferred facts with premise_ids
     - Backward chaining (recursive goal decomposition with cycle guard)
     - BFS shortest-path & multi-hop chain traversal
           |
           v
  5. Question Processing & Answer Generation (app/question_processor.py, app/answer_generator.py)
     - 15 deterministic question templates + partial-match ambiguity detection
     - Grounded template responses + reasoning trace + safe abstention
           |
           v
  6. FastAPI Web Platform (8 Workspaces) & Evaluation Suite (Experiments A, B, C)
```
