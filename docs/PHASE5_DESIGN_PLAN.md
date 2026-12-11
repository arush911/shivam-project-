# Phase 5 Design & Evaluation Plan — Question Parser and Symbolic Reasoning Improvements

**Project:** AI-Based Document Question Answering System  
**Starting Checkpoint:** `phase-4-extraction-kg` (`cdd6ba8efc3f369cf0f49b02a7420c672c28c3f2`, commit `2e2acd8`)  
**DEV Current Baseline (Measured Read-Only on 360 DEV Questions):** `116 / 360 (32.2%)` overall (`single_hop`: `36/113`, `table`: `0/41`, `quantitative`: `0/33`, `temporal`: `4/36`, `multi_hop`: `12/35`, `multi_doc`: `0/19`, `scanned`: `1/20`), with abstention categories previously boosted artificially because unparsed questions failed safely by coincidence rather than parsed goal checking.  
**Prohibited Technologies:** Zero NLP libraries (`spacy`, `nltk`, `transformers`), zero RAG, zero LLMs/APIs, zero embeddings or vector databases.

---

## 1. Existing Modules to Modify

| Module | Planned Changes |
|---|---|
| `app/models.py` | Extend `ParsedQuestion` with structured Phase 5 fields (`intent`, `subject_entities`, `requested_attribute`, `canonical_predicates`, `temporal_constraint`, `quantitative_constraint`, `comparison_operator`, `negation`, `expected_answer_type`, `reasoning_type`, `parser_confidence`, `unresolved_constraints`) while keeping all existing fields & defaults intact. |
| `app/question_processor.py` | Replace reliance on 15 brittle full-sentence regexes with a modular deterministic Question Parser & Intent Classifier (frame normalization, source-scope stripping, longest-match KB entity/alias linking, constraint extraction, predicate-registry lookup, parser confidence calculation, and structured `unresolved_constraints` tracking). Keep `SUPPORTED_TEMPLATES` & `get_supported_patterns()` backward compatible. |
| `app/reasoning.py` | Add predicate-family lookup, path validation & deterministic ranking, temporal filtering/comparison, quantitative min/max/count/difference operations, list aggregation, negation-aware proof lookup (`polarity="negative"` / `prohibits`), and multi-document conflict comparison. Preserve forward/backward chaining & cycle prevention. |
| `app/answer_generator.py` | Support Direct, Inferred, Calculated, Boolean, List, Comparison, Historical, Conflict Explanation, Ambiguity Clarification, and Evidence-Grounded Abstention outputs while maintaining full provenance. |
| `app/pipeline.py` | Expose `predicate_registry` metadata in `get_transparency_metadata()` and preserve document-scoped `ask(question, doc_id)`. |
| `tests/test_symbolic_qa.py` | Preserve all `37` existing tests and add targeted Phase 5 parser, registry, reasoning, answer formatting, and safeguard tests. |

## 2. New Modules (Justified)

- `app/predicate_registry.py`: Single inspectable controlled vocabulary defining legitimate predicate synonym families and semantic boundary separation (avoiding duplicate hardcoded synonym tables across parser and reasoner).
- `data/phase5_qa_capability_eval.json` & `scripts/evaluate_phase5_qa.py`: Independent manually verified Phase 5 capability dataset and reproducible evaluation runner producing `docs/PHASE5_QA_RESULTS.json`.

## 3. Proposed `ParsedQuestion` Schema (`app/models.py`)

Preserves all existing fields (`raw_question`, `question_type`, `target_entities`, `goal_predicates`, `secondary_entity`, `relation_chain`, `ambiguous_matches`, `matched_template`, `is_valid`, `error_reason`) and adds:
- `intent: str = "entity_identification"`
- `subject_entities: List[str] = field(default_factory=list)`
- `requested_attribute: Optional[str] = None`
- `canonical_predicates: List[str] = field(default_factory=list)`
- `temporal_constraint: Optional[Dict[str, Any]] = None`
- `quantitative_constraint: Optional[Dict[str, Any]] = None`
- `comparison_operator: Optional[str] = None`
- `negation: bool = False`
- `expected_answer_type: str = "entity"`
- `reasoning_type: str = "single_hop"`
- `parser_confidence: float = 0.0`
- `unresolved_constraints: List[str] = field(default_factory=list)`

## 4. Intent Classification Architecture

Multi-stage deterministic pipeline:
1. **Normalize & De-frame:** Strip conversational preambles / source scope qualifiers (`According to all documents, ...`, `In the scanned certificate, ...`) into scope metadata (`multi_doc`, `scanned`, `table`).
2. **Feature & Operator Detection:** Identify explicit negation cues, comparison/extremum operators (`highest`, `lowest`, `longest`, `shortest`, `earliest`, `latest`, `most`, `difference`, `consistent`), temporal modifiers (`in YYYY`, `after/before YYYY`, `on <date>`), quantitative cues (`how many`, `total`, `percentage`, `what is the ... score/capacity/latency/interval`), boolean starters (`is`, `did`, `are`), and multi-hop relational connectives (`that ...`, `belonging to`, `whose`).
3. **Deterministic Entity & Ambiguity Linking:** Word-boundary scan of `kb.entity_display` and `kb.alias_to_canonical` (longest-match first, case/Unicode-normalized), plus unambiguous substring ambiguity detection.
4. **Structured Grammar Dispatch & Confidence Calculation:** Classify across all required Phase 5 intents (`entity_identification`, `attribute_lookup`, `relationship_lookup`, `single_hop`, `multi_hop`, `quantitative`, `comparison`, `temporal`, `negation`, `table`, `multi_document`, `list_aggregation`, `conflict`, `ambiguous`, `evidence_query`, `missing_or_unanswerable`). Compute `parser_confidence` deterministically from grammar specificity, resolved entities, and mapped predicate grounding.

## 5. Predicate Registry Design (`app/predicate_registry.py`)

Controlled bidirectional/directional synonym families with strict semantic guards:
- **Spatial:** `{"located_in", "city"}`
- **Leadership Role:** `{"serves_as", "role"}` (plus keyword-qualified links from `chairman_of` / `ceo_of` when querying a specific role without conflating unrelated companies)
- **Certification / Accreditation:** `{"certified_in", "recognized_in", "accredited_in"}`
- **Interval Metrics:** `{"calibration_interval_days", "inspection_interval_days", "inspection_interval"}`
- **Quantitative Capacity (`has_quantity` <-> unit-typed predicate):** Maps `has_quantity` <-> `inpatient_beds` **only** when the query or stored quantity shares the unit/scope token (`beds` / `inpatient beds`).
- **Strict Non-Equivalence Enforcement:** Never equate `supplied_by`/`vendor`/`supplier` with `created_by`, and never equate `owned_by` with `managed_by`.

## 6. Reasoning and Answer-Generation Flow

- `SymbolicReasoningEngine` dispatches cleanly by `reasoning_type`:
  1. `conflict_check`: Inspect `kb.conflicts` directly over the resolved subject/predicate family across documents.
  2. `negation_check`: Verify explicit `polarity="negative"` facts or `prohibits` relations without ever feeding negative triples into positive transitive inference.
  3. `temporal`: Evaluate exact years/dates, tenure spans (`valid_from`..`valid_to`), earliest/latest/longest tenure selection.
  4. `quantitative` / `comparison`: Extract numeric values + units deterministically, compute `min`/`max`/argmin/argmax/count/`difference`, and check compatibility.
  5. `multi_hop` / `backward_chain` / `single_hop`: Expand predicate families via `predicate_registry`, run cycle-safe BFS/chaining with deterministic path ranking (shorter hops -> multi-source corroboration -> extracted priority -> higher fact confidence).
  6. `list_aggregation`: Collect deduplicated matching facts sorted deterministically.
  7. `Abstention Guard`: Abstain when KB facts or constraints fail, exposing attempted proof path and `unresolved_constraints`.
- `AnswerGenerator` selects a deterministic template matching `reasoning_type` and outcome (`Direct`, `Inferred`, `Calculated`, `Boolean`, `List`, `Comparison`, `Historical`, `Conflict Explanation`, `Ambiguity Explanation`, or `Abstention`), always attaching provenance.

## 7. DEV and Capability Evaluation Design

- `data/phase5_qa_capability_eval.json`: Independent, manually verified diagnostic suite (disjoint from `frozen_test` entities) covering parser component accuracy (intent, entity ID, predicate ID, temporal constraint, quantitative constraint, negation) AND reasoning accuracy.
- `dev_questions.json` (`360` questions across `11` categories): Used for iterative parser/reasoner development.
- `evaluation_dataset.json` (`20` questions): Preserved Phase 1 baseline regression check.
- `scripts/evaluate_phase5_qa.py`: Reports all required metrics (with exact sample counts/denominators, mean/median/P95 latency, per-category breakdown, unsupported answer rate, abstention P/R) into `docs/PHASE5_QA_RESULTS.json`.

## 8. Frozen-Test Protection Procedure

- Zero inspection of `frozen_test_questions.json` or `test_doc_*` during design, parser engineering, or DEV tuning.
- `app/` code is locked completely before executing the single final evaluation run on `frozen_test_questions.json` (`240` questions), whose metrics are stored and reported in a strictly separate section from DEV and Capability Suite metrics.

## 9. New Tests Required (`tests/test_symbolic_qa.py`)

Preserve `37/37` existing tests and add `TestPhase5QuestionParserAndReasoning`:
1. Intent classification & structured `ParsedQuestion` fields (+ backward-compatibility test).
2. Central predicate registry synonym expansion and strict separation (`supplied_by != created_by`, `owned_by != managed_by`, scoped `inpatient_beds <-> has_quantity`).
3. Temporal filtering, tenure duration, and earliest/latest selection.
4. Quantitative min/max, argmin/argmax, difference, and comparison reasoning.
5. Cycle-safe multi-hop path ranking & list/aggregation queries.
6. Negation verification (`polarity="negative"` / `prohibits`) with zero positive transitive leakage.
7. Multi-document conflict explanation & entity-ambiguity abstention.
8. Insufficient-evidence abstention with zero unsupported/hallucinated answers and full provenance trace.

## 10. Expected API & Frontend Compatibility

- `POST /api/ask` continues returning `AnswerResult.to_dict()` (existing fields unchanged; `parsed_question` gains new structured keys cleanly).
- `GET /api/transparency` & `GET /api/system-info` gain inspectable `predicate_registry` entries alongside existing keys.
- All 8 frontend screens continue operating without breaking changes.
