# Phase 6.3 Consolidated Integration Design

**Project:** AI-Based Document Question Answering System  
**Scope:** Modules A–D & UI/API End-to-End Integration (Zero NLP / Zero RAG / Zero New Dependencies)

---

## 1. End-to-End Data Flow Architecture

```
Upload / File (.txt, .docx, .pdf, .png/.jpg/.bmp/.tiff)
  -> DocumentIngestor:
       - ResNet-18 visual page & OpenCV region layout analysis (5 DocLayNet classes)
       - Page deskew + RapidOCR (threshold=0.55) with evidence-aware Figure override
       - Reading-order reconstruction, repeated-header filtering, OCR/DOCX/PDF table extraction
       - Tightened deterministic section heading propagation & DocumentSegment assembly
  -> RuleBasedExtractor:
       - OCR confidence gating (< 0.55 quarantined) & provenance/uncertainty validation
       - Rule extraction & table extraction (with OCR confidence attenuation on tables)
  -> KnowledgeBase:
       - Canonical entity resolution, order-independent surname disambiguation, doc-scoped aliases
       - Provenance indexing, contradiction detection (positive & polarity), uncertain/invalid rejection
  -> SymbolicReasoningEngine:
       - Conflict-safe forward chaining (inferred confidence <= min premise * 0.90, premise provenance preserved)
       - Side-effect-free backward chaining, BFS path discovery & compositional multi-hop reasoning
  -> QuestionProcessor & AnswerGenerator:
       - Deterministic question parsing + conflict/ambiguity/missing-evidence guards
       - Heuristic certainty bound (`AnswerResult.confidence`), `answer_state`, `abstention_reason`, provenance citations
  -> FastAPI & Frontend UI:
       - Surfacing answer state, abstention reason, conflict breakdown, supporting triple confidence & source excerpts
```

---

## 2. Targeted Fixes Across Modules

### Module A — Layout, OCR & Table Integration
1. **OCR Table Structure & Multi-Column Recovery (`app/ocr_extractor.py`, `app/ingestion.py`):** In `_sort_column_aware`, vertical column splits skip breaking horizontally row-aligned short tabular cells (preserving 3+ column tables below wide prose while leaving two-column prose reading order intact). Contiguous `is_table_row=True` blocks (`>= 2` rows, matching `>= 2` columns) are grouped into structured `tables` entries carrying `ocr_extracted=True` and mean `ocr_confidence`. Isolated non-tabular gap rows fall back cleanly to prose.
2. **Repeated Table Header Deduplication (`app/ingestion.py`):** Multi-page PDFs or split DOCX tables repeating the column header row inside data rows skip exact normalized header matches (`[c.strip().lower() for c in r] == hdr_norm`).
3. **Table OCR Confidence Propagation (`app/extractor.py`):** `extract_from_tables` checks optional `tbl.get("ocr_confidence")`: skips tables below `min_ocr_confidence` (recording quarantine diagnostics) and sets `Fact.ocr_confidence` and attenuated heuristic `Fact.confidence = round(min(1.0, 0.96 * ocr_mult), 4)`.

### Module D & Question Routing (`app/question_processor.py`, `app/answer_generator.py`)
1. **Specific Tail Pattern Precedence (`app/question_processor.py`):** Places passive/relational templates (`equipped with`, `created by`, `part of`) ahead of generic `What/Who is X?` inside `single_patterns` so passive equipment queries bind to `equipped_with` rather than `is_a`.
2. **Boolean Negative-Refutation Grounding (`app/answer_generator.py`):** When an unqualified affirmative boolean query (`"Does X use Y?"`) encounters no conflict and an explicit negative KB triple directly refutes `(X, pred, Y)`, `verify_negation()` returns `"No — <source_sentence>"` with traceable negative premise evidence.

### Module B — Section & Temporal Context
1. **Bullet/Fragment Guard in `_is_heading_line` (`app/ingestion.py`):** Excludes bullet-prefixed lines (`-`, `*`, `•`), measurement strings, and all-lowercase phrases from heuristic heading promotion while keeping Word `Heading` styles, `Heading / Title` visual regions, numbered section headings, ALL-CAPS titles, and Title-Case headers.
2. **Table Segment Section Alignment (`app/ingestion.py`):** Explicit `"section_title": "Structured Data Table"` prevents table rows from inheriting unrelated preceding paragraph headings or overwriting `current_section`.

### Module C — Confidence, Provenance & Abstention
1. **Bounded Inferred Confidence & Premise Provenance (`app/reasoning.py::_make_inferred_fact`):**
   - `confidence = round(min(float(premise1.confidence), float(premise2.confidence)) * 0.90, 4)` — ensuring derived beliefs never exceed direct extracted evidence.
   - `ocr_confidence`: minimum of non-`None` premise `ocr_confidence` values (`None` if all digital premises).
   - `section_context`: preserved when premises share a section or joined cleanly (`"; "`) when distinct.
   - `voice="inferred"`, `surface_subject=subject`, `surface_object=obj`.
2. **Side-Effect-Free Backward Chaining (`app/reasoning.py::_prove_goal`):** Returns proved derived `Fact` instances in `derived_matches` directly without inserting transient backward-chaining cache entries into `self.kb.facts` during read-only `ask()`, guaranteeing query-order independence and deterministic KB state.
3. **Heuristic Confidence Surface & Provenance Guard (`app/models.py`, `app/answer_generator.py`):**
   - `AnswerResult` adds optional `confidence: Optional[float] = None` and `confidence_note: str` explicitly labeling scores as uncalibrated heuristic symbolic certainties.
   - `AnswerGenerator` verifies supporting facts have `uncertainty_status == "certain"` and `provenance_valid is True`, assigns `0.0` confidence on abstentions/conflicts, and assigns `min` supporting fact confidence on positive grounded answers.

### Module D & UI/API Integration
1. **Multi-Doc Scoped Alias & Flag Parity (`app/pipeline.py::ask`):** Passes `doc_id=doc_id` to `scoped_kb.register_alias(...)` and propagates `kb` / `engine` conflict-safe & entity-resolution settings into temporary single-doc KBs.
2. **Ask Questions UI Enhancement (`frontend/app.js`):** Renders `ans.answer_state` / `ans.abstention_reason`, explicit conflict detail alert items from `ans.conflicts`, and per-triple heuristic `confidence`, `ocr_confidence`, and `section_context` inside evidence cards without altering overall UI styling or layout.
