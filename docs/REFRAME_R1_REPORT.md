# Phase R1 Report: Parallel Original Evidence Repository Foundation

**Previous Checkpoint:** `phase-6.4-impulse-grounded-qa-repaired` (`833d173bb44036eba0a014782b576c4b285f88ce`)  
**Scope Completed:** Architecture audit + design specification (`docs/REFRAME_ARCHITECTURE_AND_DESIGN.md`) and Phase R1 parallel evidence storage implementation.

---

## 1. Summary of Changes

1. **Data Models (`app/models.py`):**
   - Extended `DocumentSegment` with backward-compatible provenance fields: `bbox`, `char_start`, `char_end`, and `unit_kind`.
   - Added `EvidenceUnit` dataclass representing verbatim searchable units (`sentence`, `heading`, `list_item`, `table_row`, `table_header`, `key_value`, `paragraph`) with parent heading, table headers/cells, list lead-in context, key/value splits, coordinates, OCR confidence, location label, and `linked_fact_ids`.
   - Extended `AnswerResult` with backward-compatible dual-path metadata fields (`answer_type`, `answer_source`, `supporting_passages`, `uncertainty_status`, `discrepancy_report`).
2. **Ingestion Provenance (`app/ingestion.py`):**
   - Preserved `bbox` coordinates from PyMuPDF layout blocks and RapidOCR line detections.
   - Tracked character offsets (`char_start`, `char_end`) in `_build_segments_from_blocks()`.
   - Prevented `Key: Value` lines from being misclassified as section headings, and preserved structured single-newline key-value/bullet lines in `_parse_txt()`.
3. **Parallel Repository (`app/evidence_repository.py`):**
   - Implemented `EvidenceRepository` storing every ingested segment, multi-sentence paragraph, heading, key-value pair, contextual list, profile column, and relational table row independently of triple-extraction matching.
   - Added bidirectional linking (`link_facts()`) recording which units yielded KB triples (`units_linked_to_kb_facts`) and which remain searchable without a structured triple (`units_searchable_without_kb_triple`).
4. **Pipeline & API Integration (`app/pipeline.py`, `app/main.py`):**
   - Synchronized `EvidenceRepository` on `append=False`, multi-document `append=True`, `delete_document()`, and `reset()`.
   - Added `GET /api/evidence` and exposed `evidence_stats` inside `/api/overview`, `/api/health`, `/api/upload`, and `DELETE /api/documents/{doc_id}`.

---

## 2. Verification Results

- **R1 & Full Regression Suite:** `python -m unittest discover -s tests -p "test_*.py" -v`  
  **Result:** `Ran 120 tests in 66.352s — OK` (`116` baseline + `4` new R1 tests in `tests/test_r1_evidence_repository.py`: `0` failures, `0` errors, `0` skipped).
- **Assignment Compliance:** Zero NLP libraries, zero transformers, zero LLMs, zero RAG, zero embeddings, zero vector databases.
