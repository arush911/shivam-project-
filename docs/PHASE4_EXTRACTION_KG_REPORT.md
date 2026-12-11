# Phase 4 Engineering Report — Fact Extraction & Knowledge Graph Improvements

**Project:** Hybrid Symbolic Document Question Answering System  
**Checkpoint Tag:** `phase-4-extraction-kg` (Baseline Reference: `phase-3-ocr-ingestion`)  
**Evaluation Timestamp:** `2026-12-11 18:40:02 UTC`  
**Constraint Verification:** **Zero** NLP pipelines, LLMs, RAG, embeddings, or vector databases (`rg` verified 0 matches across `app/` and `scripts/`).

---

## 1. Phase 3 Prerequisite Verification & Isolation Discipline

Before and during Phase 4 execution:
- Existing Git checkpoints remain intact (`phase-1-baseline`: `4dd7101b9dd68de0610fdac09f1ef146d1eebe75`, `phase-2-datasets`: `723ef5eeb0e09ec85cbfc7221582b308b0349400`, `phase-3-ocr-ingestion`: `408212114e4cd15b48d9beaf8d4cc58259859ff1`).
- `git diff --stat data/evaluation_dataset.json models/ data/expanded_qa_benchmark_v2/` confirms **zero modifications** to the Phase 1 benchmark, ResNet-18 checkpoint, or Phase 2 DEV / `frozen_test` datasets.
- All extraction rules, normalization rules, boundary guards, OCR paragraph-flushing fixes, and entity-resolution policies were developed exclusively using DEV documents and synthetic unit diagnostics (`data/phase4_extraction_kg_eval.json`) and locked prior to running the single final locked evaluation against `frozen_test`.

---

## 2. Summary of Technical Improvements Implemented

### A. Document & OCR Segmentation Hygiene (`app/ingestion.py`, `app/ocr_extractor.py`)
1. **Paragraph-Flush Guard in `OCRExtractor._reconstruct_ocr_layout`:** Flushes accumulated paragraph lines cleanly before and after ALL-CAPS banner headings, across column jumps (`row_y1 < prev_row_y1 - med_h`), across vertical whitespace gaps (`> max(10.0, 1.25 * med_h)`), and before new declarative sentence starts when an earlier OCR line lacks a trailing period. Eliminates the two run-on OCR false positives previously observed on `dev_doc_08`.
2. **Heading Context Gating (`DocumentIngestor._is_heading_line`):** Prevents short declarative OCR sentences (ending in punctuation or containing finite verbs such as `is`, `are`, `uses`, `supports`, `provides`) from overwriting the active `section_title` even if ResNet-18 classifies a single-line crop as `Heading / Title`.
3. **Abbreviation & Technical Sentence Splitting:** Preserves numbered section headings (`^\d+\.`) and lowercase API routine sentence starts during deterministic sentence segmentation, while propagating `section_title` into every `DocumentSegment`.

### B. Deterministic Fact Extraction (`app/extractor.py`)
1. **Unicode, Punctuation, and OCR Normalization (`normalize_text_for_extraction`):** Applies NFKC normalization, maps Unicode hyphens/dashes (`\u2010`–`\u2015`) to ASCII `-`, strips non-breaking spaces (`\u00a0`), normalizes smart quotes, strips leading bullet/pipe OCR noise, and cleans trailing stray commas before declarative period termination.
2. **Negation-Aware Polarity Extraction:** Added explicit negative rules (`EXT_NEG_COPULA_1`, `EXT_NEG_TYPE_1`, `EXT_NEG_VERB`, `EXT_NEG_PERMITTED`, `EXT_PROHIBITS`) emitting `polarity="negative"` rather than conflating negative constraints (`"is not a"`, `"does not use"`, `"not permitted"`) with positive assertions.
3. **Boundary Safety & Clause Splitting:** Expanded deterministic coordinated main-verb and financial-growth clause splitting (`_prepare_candidate_clauses`) and hardened `_is_boundary_safe` to reject captured subjects containing embedded finite verbs or multi-token ALL-CAPS banner prefixes.
4. **Quantitative, Temporal, and API Rules:** Added deterministic patterns for `inpatient_beds`, `calibration_interval_days`, `uptime_sla`, `peak_capacity`, `reserve_ratio`, `settlement_latency`, `daily_transactions`, `engineer_count`, `deep_water_berths`, `certified_in`, `adopted_protocol`, `chairman_of`, `ceo_of`, `joined_in`, `experience_years`, `visiting_lecturer_at`, structured multi-slot board tenure (`appointed_on`, `retired_on`, `resigned_on` with `valid_from`/`valid_to`), financial growth (`growth_amount`, `growth_pct`, `value`), section-bound `audit_score`, and technical API bindings (`interfaces_with`, `allocates`, `zeroes_with`, `fills_with`, `purpose`, `returns`, `uses_length_func`).
5. **Structured Table Extraction (`extract_from_tables`):** Converts preserved DOCX and PDF table rows cleanly into typed `(RowEntity, NormalizedHeaderPredicate, CellValue)` triples with full table provenance and `confidence=0.96`.
6. **Rule Reliability & OCR Confidence Propagation:** Computes final `Fact.confidence = min(1.0, rule.reliability * ocr_confidence)` and logs rule acceptance/rejection in `RuleBasedExtractor.audit_log`.

### C. Knowledge Graph & Reasoning Safety (`app/models.py`, `app/knowledge_base.py`, `app/reasoning.py`, `app/pipeline.py`)
1. **Canonical Entities & Deterministic Alias Resolution:** Assigns persistent canonical identifiers (`ENT0001...`), registers parenthetical acronyms via `extract_explicit_aliases`, normalizes honorific full names (`"Mr Ervin Graf"` / `"Dr. Meera Nair"`), and resolves unambiguous single-surname honorific references (`"Mr Scully"` -> `"Paul Scully"`) while refusing to merge ambiguous surnames (`"Mr Mercer"` when both `"John Mercer"` and `"Elena Mercer"` exist).
2. **Multi-Source Provenance (`supporting_sources`):** Duplicate triples across multiple documents merge cleanly into a single canonical fact storing all `{doc_id, location, source_sentence, rule_id, confidence}` entries and recomputing aggregated max confidence.
3. **Numeric & Polarity Contradiction Detection:** Replaces substring matching with strict numeric comparison (`"180 days"` vs `"90 days"` now triggers `quantitative_conflict`, whereas `"180 days"` vs `"180"` merges cleanly) and flags positive-vs-negative pairs as `polarity_conflict` without silently overwriting competing facts.
4. **Incremental Document Removal (`KnowledgeBase.remove_document`):** Cleanly removes document-exclusive facts, strips only the deleted document's entry from multi-source `supporting_sources`, removes stale inferred facts and invalidated conflicts, and preserves shared facts backed by other documents.
5. **Negative Fact Isolation (`SymbolicReasoningEngine`):** Forward chaining, backward chaining, and multi-hop BFS explicitly filter `polarity == "positive"` so negative assertions never trigger unintended positive transitive inferences.

---

## 3. Experimental Evaluation Results

Reproduced via `python scripts/evaluate_phase4_extraction_kg.py`, comparing the unmodified **Phase 3 (`phase-3-ocr-ingestion`)** extractor/KG against the locked **Phase 4** extractor/KG over identical ingested segments and tables (`docs/PHASE4_EXTRACTION_KG_RESULTS.json`).

### 3.1 Phase 1 Fixed University Benchmark (`sample_university_profile.txt`, 22 Exhaustive Gold Triples)

| Metric | Phase 3 Baseline | Phase 4 Upgraded |
|---|---|---|
| Gold Triples | 22 | 22 |
| Predicted Extracted Triples | 22 | 22 |
| Precision / Recall / F1 | **1.0000 / 1.0000 / 1.0000** | **1.0000 / 1.0000 / 1.0000** |

### 3.2 Phase 4 Multi-Phenomenon Capability Suite (`data/phase4_extraction_kg_eval.json`)

| Capability Metric | Measured Score | Raw Counts |
|---|---|---|
| Extraction Precision / Recall / F1 | **1.0000 / 1.0000 / 1.0000** | TP=18, FP=0, FN=0 |
| Entity Resolution Accuracy | **1.0000** | 5 / 5 (incl. ambiguous-surname guard) |
| Negation Detection Accuracy | **1.0000** | 2 / 2 |
| Temporal Extraction Accuracy | **1.0000** | 3 / 3 (valid_from/valid_to verified) |
| Quantitative Extraction Accuracy | **1.0000** | 6 / 6 |
| Structured Table Extraction P / R / F1 | **1.0000 / 1.0000 / 1.0000** | TP=8, FP=0, FN=0 |
| Duplicate Detection Precision / Recall | **1.0000 / 1.0000** | TP=2, FP=0, FN=0, TN=1 |
| Contradiction Detection Precision / Recall | **1.0000 / 1.0000** | TP=3, FP=0, FN=0, TN=2 |
| Provenance Completeness | **1.0000** | 26 / 26 facts with full provenance + `supporting_sources` |

### 3.3 Expanded v2 Corpus Comparison (DEV = 15 Docs, Locked Frozen Test = 11 Files)

| Metric | DEV Phase 3 Baseline | DEV Phase 4 | Frozen Test Phase 3 Baseline | Frozen Test Phase 4 (Locked) |
|---|---:|---:|---:|---:|
| Extracted Facts | 77 | **200** | 59 | **108** |
| Forward-Chained Inferred Facts | 0 | **22** | 0 | **14** |
| Canonical Entities | 83 | **217** | 67 | **111** |
| Duplicate Triples Merged | 3 | **4** | 2 | **2** |
| Conflicts Detected | 1 | **4** | 1 | **2** |
| Multi-Source Backed Facts | 0 | **3** | 0 | **2** |
| Explicit Negative Facts | 0 | **2** | 0 | **0** |
| Temporal Facts (`valid_from`/`valid_to`) | 0 | **43** | 0 | **14** |
| Unique Question Gold Triples | 212 | 212 | 132 | 132 |
| Exact Question-Triple Recall | 0.3208 (68/212) | **0.8160 (173/212)** | 0.3864 (51/132) | **0.7197 (95/132)** |
| Basic Provenance Completeness | 1.0000 | **1.0000** | 1.0000 | **1.0000** |
| Full Multi-Source Provenance Completeness | 0.0000 (0/77) | **1.0000 (200/200)** | 0.0000 (0/59) | **1.0000 (108/108)** |
| Extraction + KG Latency (ms total / per doc) | 41.14 ms / 2.74 ms | 58.49 ms / 3.90 ms | 3.77 ms / 0.34 ms | 16.86 ms / 1.53 ms |

---

## 4. Automated Test Suite

Executed `python -m unittest discover -s tests -v`: **37 / 37 tests passed (`OK` in `40.248s`)**:
- **Preserved 29/29 prior tests:** Phase 1 ingestion, extraction, KG, forward/backward chaining, BFS multi-hop, conflict handling, FastAPI endpoints, fixed 20-question benchmark, Phase 2 ResNet-18 visual classifier & OCR tests, and Phase 3 deskew/padding/table/confidence gating tests.
- **Added 8 targeted Phase 4 tests (`TestPhase4ExtractionAndKGUpgrades`):**
  1. `test_unicode_punctuation_and_ocr_normalization`
  2. `test_negation_extraction_and_polarity_conflict_isolation`
  3. `test_quantitative_numeric_conflict_without_substring_collision`
  4. `test_structured_table_extraction_and_provenance`
  5. `test_temporal_board_tenure_and_validity_bounds`
  6. `test_entity_alias_and_unambiguous_honorific_resolution`
  7. `test_multisource_provenance_and_incremental_deletion`
  8. `test_ocr_runon_false_positive_regression`

---

## 5. Honest Limitations & Scope Boundaries

1. **Question-Referenced Recall vs. Exhaustive Corpus Precision:** `dev_questions.json` and `frozen_test_questions.json` annotate only triples required to answer QA questions, not every sentence in all 26 documents. Exact precision (`P = 1.0000`) is established on the exhaustive 22-triple Phase 1 benchmark and the Phase 4 capability suite (`18/18` text + `8/8` table), alongside manual inspection confirming zero false positives across all `200` DEV extracted facts.
2. **Schema-Level Predicate Synonyms Remaining Before Phase 5:** On `frozen_test` (`71.97%` exact-predicate match vs `38.64%` baseline) and DEV (`81.60%` vs `32.08%`), several semantically captured triples use standardized canonical predicates that differ from QA benchmark labels (e.g., `located_in` vs `city`, `serves_as` vs `role`, `inpatient_beds` vs `has_quantity`, `supplied_by` vs `created_by`, `certified_in` vs `recognized_in`/`accredited_in`). Aligning query parsing and reasoning predicate synonyms belongs in **Phase 5** (`question_processor.py` and `reasoning.py`) rather than adding redundant duplicate predicates during extraction.
3. **Deterministic Coreference Boundary:** Pronominal coreference across arbitrary paragraphs (`"it"`, `"they"`, `"its division"`) remains intentionally out of scope without NLP; only deterministic honorific/unambiguous-surname resolution and parenthetical acronym aliases are resolved.
4. **Device Execution:** All experiments and tests ran on **CPU** (`CUDA` unavailable in the current environment; `CUDA` remains untested).

---

## 6. Reproducibility Commands

```powershell
# 1. Verify all 37 unit and integration tests
python -m unittest discover -s tests -v

# 2. Reproduce Phase 4 evaluation metrics and generate docs/PHASE4_EXTRACTION_KG_RESULTS.json
python scripts/evaluate_phase4_extraction_kg.py

# 3. Verify zero prohibited NLP/LLM/RAG imports
rg -n -i "(spacy|nltk|transformers|langchain|llama_index|openai|anthropic|sentence_transformers|chromadb|faiss)" app scripts/evaluate_phase4_extraction_kg.py
```
