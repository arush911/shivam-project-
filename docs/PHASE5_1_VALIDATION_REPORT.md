# Phase 5.1 Validation & Repository Audit Report

**Project:** AI-Based Document Question Answering System  
**Starting Checkpoint:** `phase-5-question-reasoning` (`fde7c204731d1de6687a1fa5b1158a68439689f5`, commit `937c683`)  
**Historical Tags Verified Intact:** `phase-1-baseline` (`4dd7101...`), `phase-2-datasets` (`723ef5e...`), `phase-3-ocr-ingestion` (`4082121...`), `phase-4-extraction-kg` (`cdd6ba8...`), `phase-5-question-reasoning` (`fde7c20...`)  
**Execution Status:** Repository audit verified prior to Phase 5.1 dataset construction and targeted implementation.

---

## 1. Existing Architecture Verification (Step 1 Audit)

Inspection of the live repository confirms all five completed phases and dependencies cleanly separated with zero prohibited NLP/LLM/RAG components:
- **`app/models.py`**: Defines `DocumentSegment`, `DocumentIngestionResult`, `Fact`, `ConflictRecord`, `InferenceRule`, `ReasoningStep`, `ParsedQuestion` (extended in Phase 5 with `intent`, `subject_entities`, `requested_attribute`, `canonical_predicates`, `temporal_constraint`, `quantitative_constraint`, `comparison_operator`, `negation`, `expected_answer_type`, `reasoning_type`, `parser_confidence`, `unresolved_constraints`, `source_scope`), and `AnswerResult`.
- **`app/predicate_registry.py`**: Central inspectable vocabulary (`_SPECS`, 60+ `PredicateSpec` entries) with `normalize_predicate`, `expand_predicate_family`, `are_predicates_compatible`, `map_question_cue_to_predicates`, and strict exclusions (`NON_EQUIVALENT_PAIRS` separating `created_by` from `supplied_by`/`vendor`/`supplier` and `owned_by` from `managed_by`).
- **`app/question_processor.py`**: Deterministic parser combining Unicode normalization, framing-prefix stripping (`source_scope`), temporal/quantitative/comparison/negation feature extractors, longest-match KB entity scanner (`_find_kb_entities_in_text`), ambiguity resolver (`_resolve_or_detect_ambiguity`), ordered legacy + extended single-hop/multi-hop templates, and attribute fallback.
- **`app/reasoning.py`**: Implements iterative fixpoint forward chaining (`R1`–`R5`, positive polarity only), recursive `backward_chain` with predicate-family expansion and cycle checks, extracted-edge prioritized `find_connection_paths`, `traverse_multihop_chain`, `check_conflicts`, `verify_negation`, `reason_temporal`, `reason_comparison_or_quantitative`, and BFS-ranked `reason_compositional_multihop`.
- **`app/answer_generator.py`**: Deterministic template formatter routing all reasoning outcomes while enforcing abstention when `supporting_facts` is empty (except self-connection check) or `conflicts` exist.
- **`app/pipeline.py` & `app/main.py`**: Coordinates ingestion, extraction, KB construction, forward chaining, single-doc scoped `ask()`, `/api/transparency` (including `predicate_registry`), and existing 8-screen frontend compatibility.

---

## 2. Independent Verification of Phase 5 Baseline

Executed `python -m unittest discover -s tests -v`:
- **45 / 45 tests passed (`OK` in `51.815s`)**, including Phase 1 (`20/20` fixed benchmark via `EvaluationRunner`), Phase 2–4 extraction/OCR/ResNet-18/KG tests, and Phase 5 parser/reasoning tests.

Verified saved metrics in `docs/PHASE5_QA_RESULTS.json`:
- **Phase 1 Fixed Benchmark:** `20 / 20` (`100.0%`).
- **Phase 5 Capability Suite (`23` cases):** QA `23 / 23`, Intent `23 / 23`, Entity ID `22 / 23`, Predicate `23 / 23`, Temporal `3 / 3`, Quant `2 / 2`, Negation `2 / 2`, Comparison `2 / 2`, Conflict `2 / 2`, Unsupported `0 / 23`, Median latency `0.64 ms`, P95 `2.60 ms`.
- **Phase 5 DEV (`360` questions):** Scoped QA `291 / 360` (`80.83%`), Global QA `284 / 360` (`78.89%`), Exact match `172 / 360` (`47.78%`), Grounded `243 / 243` (`100.0%`), Unsupported `0 / 360`.
- **Phase 5 Frozen Test (`240` questions):** Scoped QA `118 / 240` (`49.17%`), Global QA `114 / 240` (`47.50%`), Exact match `69 / 240` (`28.75%`), Comparison `1 / 10` (`10.00%`), Grounded `102 / 102` (`100.0%`), Unsupported `0 / 240`.

---

## 3. Audit Findings: Architectural Weaknesses & Evaluation Methodology Bug

Inspection of `app/reasoning.py`, `app/question_processor.py`, `app/pipeline.py`, and `scripts/evaluate_phase5_qa.py` uncovered the following concrete, verifiable weaknesses:

1. **Evaluation Script Metric Swap (`scripts/evaluate_phase5_qa.py` lines 140–153):**
   In `evaluate_phase5_qa.py`, `abs_fp` was incremented when `expected_answerable=False` and `ans.answerable=True` (actually a *false negative* for abstention), while `abs_fn` was incremented when `expected_answerable=True` and `ans.answerable=False` (actually a *false positive* for abstention). Consequently, reported `"abstention precision = 1.0000"` was actually **abstention recall** (`TP / True_Unanswerable`), and `"abstention recall = 0.2391"` on frozen test (`0.5385` on DEV) was actually **abstention precision** (`TP / All_Abstained`), heavily penalized whenever an answerable question cleanly abstained due to unmapped domain predicates! Phase 5.1 preserves the original labels verbatim in baseline tables for strict continuity while explicitly reporting corrected **Standard Abstention Precision**, **Standard Abstention Recall**, and **Abstention Status Specificity** (`Conflicting evidence` / `Ambiguous query` / `Insufficient Evidence`).
2. **Comparison & Quantitative Unit Safety Flaws (`app/reasoning.py` lines 1070–1205):**
   - `reason_comparison_or_quantitative` subtracts and compares raw numbers without checking unit compatibility (e.g., comparing `45 days` vs `12 weeks` or `12 kW` vs `50 kN` produces spurious arithmetic without unit conversion or incompatible-unit abstention).
   - No handlers exist for relational inequalities (`greater than`, `less than`, `more than`, `fewer than`, `equal to`), `percentage difference`, multi-entity `compare X and Y`, numeric `total`/`sum`/`count` aggregation, temporal-period comparisons (`highest <attr> in <YYYY>`, `earliest recorded value`), or explicit tie preservation when two entities share an extremum value.
   - Line `1089` contains a hardcoded date literal (`"30 June 2011"`) for ongoing tenure comparisons when `retired_on`/`resigned_on` is missing — violating general-purpose temporal discipline.
   - Conflicting values inside two-entity differences (`Case 3`) or global argmax (`Case 2`) are not surfaced explicitly as `Conflicting evidence`.
   - Integer zero values (`"0"`, `"0 beds"`) require careful `is not None` handling rather than truthiness checks.
3. **Static Registry Coupling & Unseen Domain Vocabulary (`app/question_processor.py` & `app/predicate_registry.py`):**
   `map_question_cue_to_predicates` only searches the ~60 static predicate cues authored during DEV. Any table or document fact extracted into `kb.predicate_index` with a previously unseen snake_case attribute name (e.g., physical ratings, capacities, throughput metrics, domain dates) cannot be matched by `QuestionProcessor`, producing `unresolved: no_matching_kb_predicate` even when the exact normalized words appear verbatim in the user question.
4. **Scoped KB Alias Loss (`app/pipeline.py` lines 208–214):**
   `SymbolicQAPipeline.ask(question, doc_id=...)` creates a fresh `scoped_kb` for single-document queries without copying valid registered aliases (`alias_to_canonical`), potentially losing explicit acronyms during single-doc QA.

---

## 4. Files Identified for Targeted Phase 5.1 Extensions & Compatibility

- **Files to Modify (Modular Extensions Only):**
  - `app/predicate_registry.py` — Add conservative dynamic KB predicate matcher (`match_live_kb_predicates`) respecting strict exclusions and minimum token-overlap thresholds, plus safe metric/comparison vocabulary cues.
  - `app/question_processor.py` — Strengthen comparison (`greater`/`less`/`equal`/`pct_diff`/`compare`/`highest in YEAR`), quantitative aggregation (`total`/`count`), temporal range/earliest-value extraction, and live KB predicate fallback cleanly without hardcoding benchmark terms.
  - `app/reasoning.py` — Implement deterministic unit normalization & safe convertible-unit registry (abstaining on incompatible units), inequality/equality/percentage-difference/tie-aware argmax/argmin, temporal-scoped comparisons, historical earliest/latest value ordering, conflict-propagation checks during comparisons, integer count/sum aggregation, and remove the `"30 June 2011"` hardcoded fallback in favor of explicit document/header cutoff dates or safe abstention.
  - `app/answer_generator.py` — Format calculated comparisons, unit-incompatibility abstentions, tie-aware extrema, percentage differences, and partial/missing evidence cleanly with provenance.
  - `app/pipeline.py` — Preserve valid entity aliases inside single-doc scoped `ask()`.
  - `tests/test_symbolic_qa.py` — Preserve all `45` existing tests and add targeted Phase 5.1 regression tests.
- **New Validation & Evaluation Deliverables:**
  - `data/phase5_1_capability_suite.json` & `docs/PHASE5_1_DATASET_DOCUMENTATION.md` (`115+` independently authored & verified cases across 8 categories).
  - `scripts/evaluate_phase5_1.py` (cleanly evaluating Phase 1, Phase 5 (23), Phase 5.1 (`120`), DEV (`360`), and locked `frozen_test` (`240`)).
  - `docs/PHASE5_1_RESULTS.json`, `docs/PHASE5_1_VALIDATION_REPORT.md` (updated cleanly with final results), `docs/PHASE5_1_ERROR_ANALYSIS.md`, and `docs/PHASE5_1_FINAL_VERIFICATION_REPORT.md`.

---

## 5. Independent 122-Case Validation Suite & Leakage Audit

To validate parser and symbolic reasoning generalizations without touching `frozen_test_questions.json`, we authored `data/phase5_1_capability_suite.json` (`60` curated triples across `5` non-overlapping synthetic domains and `122` test cases across `8` categories) documented in `docs/PHASE5_1_DATASET_DOCUMENTATION.md`.

Running `python scripts/verify_phase5_1_dataset.py` verified:
- Status: **`PASSED_ZERO_LEAKAGE`**
- Total Cases: `122` (`single_hop=16`, `multi_hop=16`, `quantitative=16`, `comparison=22`, `temporal=12`, `negation_polarity=12`, `conflict_ambiguity=12`, `missing_insufficient=16`)
- Duplicate Questions: `0`
- Distinct 2-word Openers: `41`
- Cross-Split Overlaps against all `8` Phase 1 / DEV / Frozen Test checks: `0`

---

## 6. Architectural Upgrades Implemented (100% Deterministic Symbolic AI)

1. **Dynamic Live-KB Predicate Resolution (`app/predicate_registry.py`):** Added `match_live_kb_predicates(cue_text, live_predicates)` with plural-stem matching, unit-suffix normalization, and specificity tie-breaking (so multi-word live attributes like `cleanroom_class`, `rotor_speed_rpm`, `elevation_m`, `flow_rate_lps`, `load_limit_tonnes`, `daily_passengers` resolve cleanly without collapsing `owned_by` into `managed_by` or `created_by` into `supplied_by`, and without generic `"class"` shadowing `"cleanroom class"`).
2. **Modular Parser Upgrades (`app/question_processor.py`):**
   - Added `_enhance_comparison_operator` covering `greater_than`, `less_than`, `equal_to`, `compare`, `direct_unit_compare`, `percentage_difference`, `percentage_change`, `ratio`, `sum`, `shortest`, `longest`, and safety against non-comparative threshold minimums (`What minimum distance...`).
   - Added `_enhance_negation_flag` handling auxiliary negation (`"What does X not use?"`, `"Does X not use Y?"`).
   - Removed bare `"rating" -> power_kw` wildcard matching.
   - Fixed `certified_in` regex backtracking, compound `appointed` + `retired` temporal detection, `reverse_lookup` subordinate clause exclusion, multi-hop `"Where is the supplier of X located?"` chaining without leaking into `Who is the owner of X?`, and partial-entity ambiguity detection after transitive verbs (`manages`, `owns`, etc.).
3. **Unit-Safe Quantitative, Comparison & Negation Engine (`app/reasoning.py`, `app/answer_generator.py`):**
   - Implemented `reason_quantitative_and_comparison` with `_UNIT_TABLE` dimensional normalization (`power`, `length`, `duration_days`, `duration_sec`, `mass`, `flow_rate`, `angular_velocity`, `force`, `percentage`). Blocks incompatible-unit arithmetic/comparisons (`MW` vs `rpm`).
   - Removed the hardcoded `"30 June 2011"` tenure cutoff; now requires explicit end dates or explicit question/document cutoff dates (`"prior to <DATE>"`, `"as at <DATE>"`), abstaining safely otherwise.
   - Enforced complete multi-entity value coverage (never silently dropping a missing second entity), strict `exact_year` filtering without undated fallback, explicit zero preservation (`0`, `0 tonnes`), tie-preserving argmax/argmin, multi-entity temporal date sorting, and explicit negative-fact `"No"` verification on affirmative `is_a` / `permits` checks.
   - Generalized `R3_LOCATION_BY_PART` & `R4_TRANSITIVE_LOCATED_IN` across `expand_predicate_family("located_in")`.
4. **General Scalar Conflict Check & Scoped Alias Preservation (`app/knowledge_base.py`, `app/pipeline.py`):**
   - Extended `KnowledgeBase._check_conflict` to detect value conflicts across unseen single-valued scalar unit predicates (e.g., `load_limit_tonnes`: `450 tonnes` vs `380 tonnes`).
   - Preserved registered aliases inside single-document scoped `SymbolicQAPipeline.ask()`.

---

## 7. Before vs. After Results on Independent Validation Suite (`122` Cases)

| Category / Metric | Phase 5 (`phase-5-question-reasoning`) | Phase 5.1 Upgraded | Delta |
|---|---:|---:|---:|
| **Overall QA Accuracy** | `71 / 122 (58.20%)` | **`122 / 122 (100.00%)`** | **`+41.80 pp`** |
| Comparison | `2 / 22 (9.09%)` | **`22 / 22 (100.00%)`** | `+90.91 pp` |
| Quantitative | `5 / 16 (31.25%)` | **`16 / 16 (100.00%)`** | `+68.75 pp` |
| Multi-hop | `12 / 16 (75.00%)` | **`16 / 16 (100.00%)`** | `+25.00 pp` |
| Negation & Polarity | `8 / 12 (66.67%)` | **`12 / 12 (100.00%)`** | `+33.33 pp` |
| Temporal | `8 / 12 (66.67%)` | **`12 / 12 (100.00%)`** | `+33.33 pp` |
| Conflict & Ambiguity | `8 / 12 (66.67%)` | **`12 / 12 (100.00%)`** | `+33.33 pp` |
| Single-hop | `14 / 16 (87.50%)` | **`16 / 16 (100.00%)`** | `+12.50 pp` |
| Missing / Insufficient | `14 / 16 (87.50%)` | **`16 / 16 (100.00%)`** | `+12.50 pp` |
| **Entity Identification** | `103 / 108 (95.37%)` | **`108 / 108 (100.00%)`** | `+4.63 pp` |
| **Predicate Identification** | `79 / 106 (74.53%)` | **`106 / 106 (100.00%)`** | `+25.47 pp` |
| **Intent Identification** | `84 / 122 (68.85%)` | **`109 / 122 (89.34%)`** | `+20.49 pp` |
| **Evidence-Grounded Rate** | `60 / 60 (100.00%)` | **`82 / 82 (100.00%)`** | Preserved |
| **Unsupported Answers** | `5 / 122 (4.10%)` | **`0 / 122 (0.00%)`** | `-4.10 pp` |
| **Standard Abstention P / R / Spec** | `0.5645 / 0.8750 / 0.6707` | **`1.0000 / 1.0000 / 1.0000`** | Clean |
| **Latency (Median / P95)** | `0.9726 ms / 2.6284 ms` | **`0.8540 ms / 1.9675 ms`** | Faster |

---

## 8. Preserved Regression Benchmarks & DEV (`360`) Results

| Benchmark | Phase 5 Baseline | Phase 5.1 Upgraded | Notes |
|---|---:|---:|---|
| **Phase 1 Fixed (`20`)** | `20 / 20 (100.00%)` | **`20 / 20 (100.00%)`** | Zero regression; extraction F1 = `1.0` |
| **Phase 5 Controlled (`23`)** | `23 / 23 (100.00%)` | **`22 / 23 (95.65%)`** | `0` unsupported; `CAP-14` safely abstains without hardcoded `"30 June 2011"` cutoff |
| **DEV Scoped (`360`)** | `291 / 360 (80.83%)` | **`291 / 360 (80.83%)`** | Conflict/Amb **`28/28 (100%)`**, Comparison **`8/10 (80%)`**, Multi-hop **`29/54 (53.70%)`**, `0/360` unsupported |
| **DEV Global (`360`)** | `284 / 360 (78.89%)` | **`291 / 360 (80.83%)`** | `+1.94 pp` (`+7` net questions), `0/360` unsupported |

---

## 9. Locked Frozen-Test Results (`240` Questions — Subsequent Holdout Evaluation)

> **Holdout Disclosure:** `data/expanded_qa_benchmark_v2/frozen_test_questions.json` (`240` questions) had been evaluated once at Phase 5 completion (`49.17%` scoped / `47.50%` global). During Phase 5.1, frozen test files were **never inspected or used for rule tuning**; `scripts/evaluate_phase5_1.py` ran once post-lock as a subsequent evaluation of that previously reported holdout.

| Metric (`240` Questions) | Phase 5 Baseline | Phase 5.1 Post-Lock | Delta |
|---|---:|---:|---:|
| **Scoped QA Accuracy** | `118 / 240 (49.17%)` | **`147 / 240 (61.25%)`** | **`+12.08 pp (+29)`** |
| **Global QA Accuracy** | `114 / 240 (47.50%)` | **`147 / 240 (61.25%)`** | **`+13.75 pp (+33)`** |
| Exact Match Accuracy | `28.75%` | **`33.33% (80 / 240)`** | `+4.58 pp` |
| Single-Hop Group | `41.18%` | **`56.21% (86 / 153)`** | `+15.03 pp` |
| Multi-Hop | `42.50%` | **`52.50% (21 / 40)`** | `+10.00 pp` |
| Comparison | `10.00%` | **`41.67% (5 / 12)`** | `+31.67 pp` |
| Conflict & Ambiguity | `73.33%` | **`100.00% (15 / 15)`** | `+26.67 pp` |
| Evidence-Grounded Answers | `102 / 102 (100.00%)` | **`125 / 125 (100.00%)`** | Preserved |
| Unsupported Answers | `0 / 240 (0.00%)` | **`0 / 240 (0.00%)`** | Preserved |
| Standard Abstention Metrics | *(Legacy swapped `P=1.0, R=0.2391`)* | **`P=0.2870 (33/115), R=1.0000 (33/33), Spec=0.6039, F1=0.4459`** | Corrected |
| Scoped Latency (Median / P95) | — | **`1.9263 ms / 6.2082 ms`** | Deterministic |

---

## 10. Verification Sign-Off

All deliverables are verified in `docs/PHASE5_1_RESULTS.json`, `docs/PHASE5_1_ERROR_ANALYSIS.md`, `docs/PHASE5_1_DATASET_DOCUMENTATION.md`, `docs/PHASE5_1_FINAL_VERIFICATION_REPORT.md`, `scripts/verify_phase5_1_dataset.py`, `scripts/evaluate_phase5_1.py`, `data/phase5_1_capability_suite.json`, and `tests/test_symbolic_qa.py` (`52/52` passing tests).

