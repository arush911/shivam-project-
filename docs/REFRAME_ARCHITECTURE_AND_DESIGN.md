# Project Reframe: Architecture Audit & Implementation Design

**Baseline Checkpoint:** `phase-6.4-impulse-grounded-qa-repaired` (`833d173bb44036eba0a014782b576c4b285f88ce`)  
**Regression Baseline:** `116/116` automated tests passing (`unittest discover`)  
**Mandatory Assignment Compliance:** Zero NLP libraries, zero transformers, zero LLMs, zero RAG, zero embeddings, zero vector databases.

---

## 1. Existing Architecture Audit

Previously, the pipeline operated sequentially through a narrow funnel:

`Document -> Deterministic Extraction Rules -> Knowledge Graph -> Template Parser -> Reasoning Engine -> Answer`

Whenever an extraction pattern failed to fire, a table/key-value/list lacked a rule mapping, or a user phrased a question outside `QuestionProcessor` templates, source facts present in the uploaded document became **completely invisible** to the QA layer.

### Component Classification

| Component | Disposition | Role & Findings |
|---|---|---|
| `app/ocr_extractor.py` | **Retain** | RapidOCR ONNX + OpenCV deskew, quiet-border padding, downscaling (`max_long_side=2400`), uncovered ink-band recovery. Already retains per-line OCR confidence and bounding boxes. |
| `app/visual_document_classifier.py` | **Retain** | ResNet-18 layout classifier (strictly visual classification, CPU/CUDA telemetry). Untouched. |
| `app/knowledge_base.py` & `app/reasoning.py` | **Retain** | Provenance-tracked SPO triples, aliases, polarity, temporal/quantitative constraints, conflict detection, forward/backward chaining, BFS multi-hop reasoning. |
| `app/predicate_registry.py` & `app/extractor.py` | **Retain (Minor hardening)** | Rule-based extractor + predicate synonym families. Remains Path A's symbolic fact producer; complemented rather than overloaded. |
| `app/models.py` | **Modify** | Preserve bounding boxes, character offsets, headings, list metadata, and add structured dual-path answer fields (`answer_type`, `answer_source`, `supporting_passages`, `discrepancy_report`, `uncertainty_status`, etc.) with backward compatibility. |
| `app/ingestion.py` | **Modify** | Preserve PyMuPDF/OCR bounding boxes, character offsets (`char_start`, `char_end`), key-value pairs, headings, lists, and table rows without losing source structure. |
| `app/question_processor.py` | **Modify** | Prevent false question-to-predicate misfires; coordinate with `DeterministicQuestionAnalyzer` for open-ended grammatical parsing beyond rigid templates. |
| `app/pipeline.py` & `app/main.py` | **Modify** | Build/update/delete the parallel `EvidenceRepository` alongside `KnowledgeBase`, expose `/api/evidence` endpoints, route `ask()` through Path A + Path B + `AnswerArbitrator`. |
| `app/answer_generator.py` | **Modify** | Expose structured Path A outputs cleanly into the arbitrator and preserve `Inspect Evidence` provenance across both Path A and Path B answers. |
| `frontend/index.html` & `frontend/app.js` | **Modify** | Surface `answer_type`, `answer_source`, supporting KG triples AND/OR verbatim evidence passages, page/section, confidence/uncertainty status, and dual-path conflict warnings. |
| `app/evidence_repository.py` | **New (R1)** | Parallel Original Evidence Repository storing all searchable source units (`sentence`, `paragraph`, `heading`, `list_item`, `table_row`, `key_value`) indexed by `doc_id` and linked to extracted `fact_id`s. |
| `app/lexical_search.py` | **New (R2)** | Deterministic Question Analyzer (subject, named entities, intent, expected answer type, cues, constraints) + Inspectable Inverted Lexical Index (normalized tokens, BM25-style TF-IDF, exact phrase proximity, entity/heading/table weighting). |
| `app/extractive_qa.py` & `app/answer_arbitrator.py` | **New (R3)** | Path B Extractive Answerer (span extraction for definitions, lists, tables, key-values, dates, quantities, entities, plus relevant-passage fallback) and Deterministic 5-tier Arbitrator with cross-path conflict detection. |

---

## 2. Parallel Evidence Repository & Knowledge Graph Interaction (R1)

Every uploaded document populates **both** stores atomically using identical `doc_id` and provenance coordinates:

1. **Ingestion (`DocumentIngestor`)** emits `DocumentIngestionResult` containing:
   - `segments` (with `segment_id`, `page_number`, `paragraph_number`, `sentence_index`, `section_title`, `bbox`, `char_start`, `char_end`, `ocr_confidence`)
   - `tables` (headers, rows, `table_kind`, `lead_in_context`, row confidences)
   - `headings` & detected `key_value_pairs` / `list_items`
2. **Knowledge Graph (`KnowledgeBase`)** stores admitted structured triples (`Fact` with `fact_id`).
3. **Parallel Repository (`EvidenceRepository`)** ingests every meaningful source unit (`EvidenceUnit`) — regardless of whether `RuleBasedExtractor` extracted a triple from it — and records bidirectional links (`linked_fact_ids` matching `Fact.location` / `source_sentence`).
4. **Synchronized Lifecycle:** `append=False`, document replacement, and `delete_document(doc_id)` remove all `EvidenceUnit`s and index postings belonging to `doc_id` alongside `KnowledgeBase` facts.

---

## 3. Deterministic Question Understanding & Search (R2)

Without any embeddings or neural models:
- **Deterministic Question Analyzer (`DeterministicQuestionAnalyzer`)** classifies broad grammatical families (`what`, `who`, `which`, `where`, `when`, `why`, `how`, `how many`, `how much`, `does/is/are/can`, `describe/explain/list/compare`), extracts question focus words, named entities, relationship/temporal/quantitative/negation/comparison cues, and expected answer type (`entity`, `person`, `list`, `quantity`, `date`, `definition`, `boolean`, `explanation`, `table_lookup`).
- **Guarded Predicate Mapping:** Low-confidence heuristic template guesses (`matched_template` fallbacks) no longer coerce an unseen question into an unrelated KB predicate when key question terms do not align with the candidate predicate.
- **Inspectable Lexical Search (`LexicalEvidenceIndex`)**:
  - Builds an explicit per-token inverted index over `EvidenceUnit`s (`lowercase`, punctuation stripping, deterministic rule-based inflectional stemming, UK/US spelling fold, stopword table).
  - Computes inspectable composite relevance scores combining:
    - BM25-style TF-IDF over non-stopword content tokens
    - Exact phrase / bigram proximity bonus
    - Named-entity & capitalized-term coverage bonus
    - Heading / section-title match bonus
    - Table header / list context match bonus
    - Question-term coverage ratio & OCR confidence weighting

---

## 4. Dual-Path Answering & Deterministic Arbitration (R3)

1. **Path A (Symbolic Knowledge Graph Reasoning):** Runs existing `QuestionProcessor` + `SymbolicReasoningEngine` + `AnswerGenerator` (forward chaining, backward chaining, BFS multi-hop, temporal/quantitative/negation/conflict handling).
2. **Path B (Extractive Document Answering):** Searches `EvidenceRepository` (strictly respecting `doc_id` scope), extracts exact answer spans cleanly for:
   - Acronym/definition expansions
   - Key-value labels (`Label: Value`) and table header-row lookups (`ColHeader = Cell`)
   - Coordinated / bulleted lists (preserving all supported items)
   - Quantities with units, dates with temporal qualifiers, named entity roles, and clause answers
   - Or returns the top-ranked **relevant passage** labeled explicitly as `relevant_passage` with an uncertainty notice when no tight answer span can be extracted safely.
3. **Deterministic Arbitration (`AnswerArbitrator`):**
   - **Priority 1:** Verified direct Knowledge Graph fact (`fact_origin == "extracted"` and answerable)
   - **Priority 2:** Verified Knowledge Graph inference (`fact_origin in {"inferred", "mixed"}` with complete provenance)
   - **Priority 3:** Direct extractive evidence from `EvidenceRepository` (strong coverage + high lexical/span match)
   - **Priority 4:** Relevant source passage with explicit uncertainty label (moderate evidence match, non-conclusive span)
   - **Priority 5:** Safe abstention (absent/below-threshold evidence, preserving existing abstention guarantees)
   - **Cross-Path Discrepancy Detection:** If both Path A and Path B yield substantive, conflicting concrete answers (normalized scalar/entity mismatch), surfaces a structured discrepancy warning instead of hiding the disagreement.

---

## 5. Phased Execution Plan

- **Phase R1:** Implement `app/models.py`, `app/ingestion.py` provenance enhancements, and `app/evidence_repository.py`, wire into `pipeline.py` & `main.py`, add R1 regression tests, verify, commit & tag (`phase-r1-evidence-foundation`).
- **Phase R2:** Implement `app/lexical_search.py`, refine `question_processor.py` misfire guards, expose search diagnostics, add R2 unit & unseen-question tests, verify, commit & tag (`phase-r2-question-search`).
- **Phase R3:** Implement `app/extractive_qa.py` & `app/answer_arbitrator.py`, wire dual-path answering into `pipeline.py` & UI (`frontend/`), add R3 tests, verify, commit & tag (`phase-r3-hybrid-answering`).
- **Phase R4:** Create realistic multi-format DEV & frozen holdout benchmarks (`data/`, `scripts/evaluate_reframe.py`), measure retrieval/extraction/QA/abstention/latency separately, run live Chromium E2E across unseen & IMPULSE documents, write final evaluation report, commit & tag (`phase-r4-final-evaluation`).
