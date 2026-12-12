# Phase 6.3 Integration Audit & Defect Matrix

**Project:** AI-Based Document Question Answering System  
**Baseline Verified:** Commit `4d7a5c96e2228b54f068095da276bf2cbd16a270` (`phase-6.2-accepted`, tag object `e5ba47f91d19bab843380151310c86ba3bcf574c`, `88/88` tests passing).

---

## 1. Baseline Architecture Inspection Summary (Modules A–D & UI/API)

### Module A — Layout, OCR & Table Integration
- Active ResNet-18 checkpoint (`app/visual_document_classifier.py`) operates on 5 DocLayNet visual classes (`Paragraph/Text`, `Heading/Title`, `Table`, `Figure/Image`, `List/Structured Block`) plus low-confidence fallback handling (`threshold=0.55`). It does **not** claim 9-class retraining coverage.
- Phase 3 OCR preprocessing (`deskew`, quiet-border, scaling, denoising, CLAHE contrast) and evidence-aware visual override (`app/ingestion.py` `_extract_ocr_blocks_with_visual_context`: retaining `Figure/Image`-predicted regions that contain `>= 2` high-confidence multi-word OCR lines) are active and prevent wholesale prose suppression on bordered scans.
- **Gaps Found:**
  1. Contiguous OCR table blocks (`is_table_row=True` in `app/ocr_extractor.py`) were never reconstructed into structured `tables` on scanned PNGs/scanned PDFs (`DocumentIngestionResult.tables`), causing `extract_from_segment` (`if segment.is_table_row: return []`) and `extract_from_tables` (`tables == []`) to drop OCR-detected tabular rows silently.
  2. Multi-page PDF/DOCX tables containing repeated header rows could emit duplicate/malformed rows; `extract_from_tables` hardcoded `confidence=0.96` without attenuating by table `ocr_confidence`.

### Module B — Section & Temporal Context
- Section headers propagate via `_build_segments_from_blocks` -> `DocumentSegment.section_title` -> `Fact.section_context`.
- `valid_from` and `valid_to` propagate deterministically without inventing years for yearless dates (`dev_doc_10` `"20 July"` stays `valid_to=None`).
- **Gaps Found:**
  1. `_is_heading_line` (`app/ingestion.py`) accepted arbitrary 1–10 word lowercase fragments or bullet points without trailing periods, risking false section shifts.
  2. `_parse_docx` parsed all paragraphs before tables and omitted explicit `section_title="Structured Data Table"` on table segments, creating inconsistent `section_title` vs `Fact.section_context`.

### Module C — Confidence, Provenance & Abstention
- Extracted prose facts attenuate rule reliability by segment `ocr_confidence` (`round(min(1.0, rel * ocr_mult), 4)`), and uncertain/invalid-provenance facts are blocked at `KB.add_fact`.
- Conflict-safe inference suppresses derivations from conflicted premises across forward chaining, backward chaining, and multi-hop reasoning.
- **Gaps Found:**
  1. **`_make_inferred_fact()` (`app/reasoning.py`) left `confidence` at dataclass default `1.0`** — strictly higher than extracted/OCR premises (`e.g., 0.68 -> 1.0`) — and dropped `ocr_confidence` and `section_context` propagation.
  2. **`_prove_goal()` (`app/reasoning.py`) called `self.kb.add_fact(inferred)` during read-only QA**, causing `KB.facts` counts and `Reasoning Explorer` state to mutate dynamically based on which questions were asked (`20` vs `21` inferred facts in DEV).
  3. **`AnswerResult` (`app/models.py`, `app/answer_generator.py`) lacked an answer-level heuristic `confidence` summary** and defensive uncertainty/provenance filtering at answer assembly time.

### Module D & UI/API Integration
- All 8 frontend screens connect to real FastAPI endpoints (`/api/upload`, `/api/load-sample`, `/api/documents`, `/api/kb`, `/api/ask`, `/api/reasoning/explorer`, `/api/visual/*`, `/api/evaluate`, `/api/system-info`).
- **Gaps Found:**
  1. `SymbolicQAPipeline.ask(question, doc_id=...)` scoped KB creation omitted `doc_id` in `register_alias` when reconstructing a single-document scope.
  2. `frontend/app.js` `renderAnswerCard()` did not display `ans.answer_state` / `ans.abstention_reason`, did not render structured `ans.conflicts` details in the Ask Questions card, and did not surface `f.confidence`, `f.ocr_confidence`, or `f.section_context` on evidence cards.

---

## 2. Defect Severity Matrix

| ID | File / Module | Observed Behaviour | Reproduction | Severity | Proposed Correction | Regression Risk |
|---|---|---|---|---|---|---|
| **D1** | `app/reasoning.py` (`_make_inferred_fact`) | Inferred facts default to `confidence=1.0`, exceeding extracted/OCR premise confidence and dropping `ocr_confidence` / `section_context`. | Forward-chain over two facts with `conf=0.80` -> `inferred.confidence == 1.0`. | **High** | Set `confidence = round(min(p1.confidence, p2.confidence) * 0.90, 4)`, propagate min premise `ocr_confidence` and shared `section_context`, set `voice="inferred"`. | Low (only affects derived confidence bounds; preserve predicate/answer logic). |
| **D2** | `app/ingestion.py`, `app/extractor.py` | Repeated table header rows not filtered; scanned OCR `is_table_row=True` blocks never enter `tables`; `extract_from_tables` ignores `ocr_confidence`. | Pass scanned image with 2+ column gap table or table with repeated header row. | **Medium** | Skip exact repeated header rows in DOCX/PDF; reconstruct structured tables from contiguous OCR `is_table_row` blocks with aligned columns; scale table fact confidence by `tbl.get("ocr_confidence")` & enforce low-conf gating. | Low (DEV/frozen scans have 0 `is_table_row` blocks; isolated to multi-row tables). |
| **D3** | `app/ingestion.py` (`_is_heading_line`, `_parse_docx`) | Lowercase fragments / bulleted lines without punctuation become section titles; DOCX table blocks inherit last paragraph section instead of `"Structured Data Table"`. | Ingest TXT/DOCX containing bulleted list followed by table. | **Medium** | Restrict heuristic heading detection away from bullets/all-lowercase lines; tag table blocks with `section_title="Structured Data Table"`. | Low (ALL-CAPS and Title-Case headers remain intact). |
| **D4** | `app/reasoning.py` (`_prove_goal`), `app/pipeline.py` (`ask`) | Backward chaining mutates `kb.facts` during read-only `ask()`; scoped `ask()` omits `doc_id` on `register_alias`. | Call `engine.backward_chain()` -> `len(kb.facts)` increases by 1 (`20 -> 21`). | **Medium** | Return proved transient `Fact` from `_prove_goal` without mutating `kb.facts`; pass `doc_id=doc_id` and pipeline conflict/entity flags in `pipeline.ask()` scoped KB. | Low (verified existing backward-chain tests assert `ReasoningOutcome`, not `kb.facts` mutation). |
| **D5** | `app/models.py`, `app/answer_generator.py`, `frontend/app.js` | `AnswerResult` lacks heuristic `confidence` summary; UI Ask panel omits `answer_state`, `abstention_reason`, conflict list details, and triple `confidence` / `section_context`. | Query a conflicting entity or OCR fact via `/api/ask` in browser UI. | **Medium** | Add optional `confidence: Optional[float]` & `confidence_note` to `AnswerResult`; display `answer_state`, `abstention_reason`, `conflicts`, and heuristic `confidence` in `renderAnswerCard()`. | Very Low (backward-compatible optional fields). |
| **D6** | `app/answer_generator.py` | Explicit secondary guard ensuring uncertain (`uncertainty_status != "certain"`) or invalid-provenance supporting facts cannot produce unqualified positive answers. | Construct manual KB bypassing `add_fact` with `provenance_valid=False`. | **Low** | Filter/guard supporting facts in `AnswerGenerator.answer()` before formatting positive responses. | Very Low. |
| **D7** | `app/question_processor.py` | Generic `What/Who is X?` captured `What is <X> equipped with?` before reaching specific `equipped_with` / `part of` / `created by` patterns. | Ask `"What is Nexus Sensor Wing equipped with?"`. | **Medium** | Place `equipped_with`, `created_by`, and `is_part_of` rules ahead of generic `What/Who is X?` inside `single_patterns`. | Very Low (`DEV`/`Cap122` preserved). |
| **D8** | `app/answer_generator.py` | Affirmative boolean query (*"Does X use Y?"*) returned `insufficient_evidence` when an explicit `polarity="negative"` triple negated `(X, uses, Y)`. | PDF states *"Nexus Sensor Wing does not use halogen lamps."* and query asks *"Does Nexus Sensor Wing use halogen lamps?"*. | **Medium** | Check `verify_negation(parsed)` when a non-conflicting boolean query carries `secondary_entity` and return grounded `"No — <source_sentence>"` with provenance. | Very Low (runs only on explicit negative triple refutation). |
| **D9** | `app/ocr_extractor.py` (`_sort_column_aware`) | Page-wide column split could separate the rightmost column of a 3-column scanned table into a trailing prose block below the table when full-width prose overlapped leftmost table columns. | Render prose above a 3-column scanned table (`Unit | Location | Power (kW)`). | **Medium** | Detect row-aligned short cell columns (`right_cell_like` + multi-column left or numeric cells) and keep table bands together before horizontal row assembly. | Low (two-column prose reading order preserved). |
