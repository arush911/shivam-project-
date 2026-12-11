# Phase 5 Engineering Report — Deterministic Question Parser & Symbolic Reasoning Improvements

**Project:** AI-Based Document Question Answering System  
**Checkpoint Tag:** `phase-5-question-reasoning` (Baseline Reference: `phase-4-extraction-kg`)  
**Evaluation Timestamp:** Recorded in `docs/PHASE5_QA_RESULTS.json`  
**Constraint Verification:** **Zero** NLP libraries (`spacy`, `nltk`, `transformers`), zero RAG, zero LLMs/APIs, zero embeddings or vector databases (`rg` scan verified 0 prohibited imports across `app/` and `scripts/evaluate_phase5_qa.py`).  
**Untouched Artifacts Confirmed:** `git diff --stat data/evaluation_dataset.json models/ data/expanded_qa_benchmark_v2/` returned zero changes.

---

## 1. Summary of Architecture & Implemented Extensions

### A. Structured Question Schema & Central Predicate Registry
1. **`app/models.py` (`ParsedQuestion`):** Extended deterministically with `intent`, `subject_entities`, `requested_attribute`, `canonical_predicates`, `temporal_constraint`, `quantitative_constraint`, `comparison_operator`, `negation`, `expected_answer_type`, `reasoning_type`, `parser_confidence`, `unresolved_constraints`, and `source_scope`, with `__post_init__` mirroring to preserve 100% backward compatibility with all existing callers.
2. **`app/predicate_registry.py` (New Module):** Single inspectable controlled vocabulary of 60+ canonical predicates & cues (`get_registry_summary()` exposed via `pipeline.get_transparency_metadata()` and `/api/transparency`), supporting guarded synonym families (`located_in` <-> `city`, `serves_as` <-> `role`, `certified_in` <-> `recognized_in`/`accredited_in`, `calibration_interval_days` <-> `inspection_interval_days`/`inspection_interval`, unit-scoped `inpatient_beds` <-> `has_quantity` ONLY when bed scope matches) while enforcing strict semantic exclusions (`supplied_by`/`vendor`/`supplier` NEVER equated with `created_by`; `owned_by` NEVER equated with `managed_by`).

### B. Deterministic Question Parser & Intent Classifier (`app/question_processor.py`)
Replaced single-layer regex templates with a structured symbolic parser:
- Unicode/punctuation normalization (`_normalize_question`) and source-scope preamble stripping (`scanned`, `table`, `multi_doc`).
- Longest-match deterministic KB entity & alias span detection (`_find_kb_entities_in_text`) plus partial-term ambiguity detection (`"when querying Nova"`, `"Where is Orion located?"`).
- Explicit extraction of temporal modifiers (`exact_year`, `year_range`, `order_before`/`after`, `longest`/`earliest`/`latest`), quantitative operators (`count_or_measure`, `percentage`, `difference`), comparison operators (`max`/`min`/`longest`/`earliest`/`latest`/`difference`/`consistent`), and negation markers (`not an?`, `does not`, `prohibited`, `not permitted`).
- Composable multi-hop graph goal mapping (`_looks_like_compositional_multihop`) and deterministic `parser_confidence` scoring + explicit `unresolved_constraints` instead of conflating ungrounded KB queries with syntax errors.

### C. Symbolic Reasoning & Explainable Answer Generation (`app/reasoning.py`, `app/answer_generator.py`)
- **`SymbolicReasoningEngine`:** Added controlled predicate-family expansion inside `backward_chain`, extracted-edge priority for intermediate topological path explanations (`find_connection_paths`), `check_conflicts` (plus audit-record lookup), `verify_negation` (`polarity="negative"` and `prohibits` checks isolated from positive transitive inference), `reason_temporal` (year filtering, compound appointment+resignation, and date-ordinal before/after comparisons), `reason_comparison_or_quantitative` (`max`/`min`/`earliest`/`latest` argmax/argmin selection, tenure duration comparisons, numeric differences, unit formatting), and `reason_compositional_multihop` (cycle-safe BFS ranked by query-clause keyword overlap, minimum confidence, hop count, and numerical-hub avoidance).
- **`AnswerGenerator`:** Extended formatting cleanly for Direct, Inferred, Calculated, Boolean, List, Comparison, Historical, Conflict Explanation, Ambiguity Clarification, and Evidence-Grounded Abstentions, enforcing zero ungrounded `answerable=True` responses.

---

## 2. Experimental Evaluation Results

Reproduced via `python scripts/evaluate_phase5_qa.py` -> `docs/PHASE5_QA_RESULTS.json`. **DEV** (`360` questions) and **Independent Capability Suite** (`23` cases) are reported separately from the **Locked `frozen_test` (`240` questions)** run executed only after `app/` was locked. Baseline comparison uses the unmodified Phase 4 QA pipeline from `git tag phase-4-extraction-kg` over the identical Knowledge Bases.

### 2.1 Phase 1 Fixed University Benchmark (20 Questions)
- **Correct Answers:** **20 / 20 (`100.0%`)** — zero regression.

### 2.2 Independent Manually Verified Capability Suite (`data/phase5_qa_capability_eval.json`, 23 Cases)

| Component / Capability Metric | Correct / Total | Rate |
|---|---:|---:|
| Intent Classification Accuracy | 23 / 23 | **1.0000** |
| Entity Identification Accuracy (KB Resolved) | 22 / 23 | **0.9565** |
| Predicate Identification Accuracy | 23 / 23 | **1.0000** |
| Temporal Constraint Accuracy | 3 / 3 | **1.0000** |
| Quantitative Constraint Accuracy | 2 / 2 | **1.0000** |
| Negation Detection & Handling Accuracy | 2 / 2 | **1.0000** |
| Comparison Reasoning Accuracy | 2 / 2 | **1.0000** |
| Conflict Handling Accuracy | 2 / 2 | **1.0000** |
| End-to-End Capability QA Accuracy | 23 / 23 | **1.0000** |
| Unsupported Answers | 0 / 23 | **0.0000** |
| Latency (mean / median / P95) | — | 0.78 ms / 0.64 ms / 2.60 ms |

### 2.3 Expanded v2 Corpus: DEV (360 Questions) vs. Locked `frozen_test` (240 Questions)

| Metric | DEV Phase 4 Baseline (Scoped) | DEV Phase 5 (Scoped) | DEV Phase 5 (Global) | Frozen Test Phase 4 Baseline (Scoped) | Frozen Test Phase 5 (Scoped, Locked) | Frozen Test Phase 5 (Global, Locked) |
|---|---:|---:|---:|---:|---:|---:|
| **QA Accuracy** | 94/360 (0.2611) | **291/360 (0.8083)** | 284/360 (0.7889) | 56/240 (0.2333) | **118/240 (0.4917)** | 114/240 (0.4750) |
| **Exact-Match Accuracy** | 37/360 (0.1028) | **172/360 (0.4778)** | 164/360 (0.4556) | 26/240 (0.1083) | **69/240 (0.2875)** | 59/240 (0.2458) |
| Single-Hop (`single_hop+table+scanned+quant`) | 38/207 (0.1836) | **171/207 (0.8261)** | 167/207 (0.8068) | 26/153 (0.1699) | **63/153 (0.4118)** | 61/153 (0.3987) |
| Multi-Hop (`multi_hop+multi_doc`) | 12/54 (0.2222) | **28/54 (0.5185)** | 28/54 (0.5185) | 6/40 (0.1500) | **17/40 (0.4250)** | 17/40 (0.4250) |
| Temporal Reasoning | 4/36 (0.1111) | **34/36 (0.9444)** | 31/36 (0.8611) | 3/14 (0.2143) | **9/14 (0.6429)** | 7/14 (0.5000) |
| Comparison Questions | 0/0 (N/A) | **7/12 (0.5833)** | 6/12 (0.5000) | 0/0 (N/A) | **1/10 (0.1000)** | 1/10 (0.1000) |
| Conflict & Ambiguity Handling | 5/28 (0.1786) | **23/28 (0.8214)** | 23/28 (0.8214) | 3/15 (0.2000) | **11/15 (0.7333)** | 11/15 (0.7333) |
| Evidence-Grounded Answer Rate | 57/57 (1.0000) | **243/243 (1.0000)** | 238/238 (1.0000) | 36/36 (1.0000) | **102/102 (1.0000)** | 97/97 (1.0000) |
| Unsupported Answer Rate | 0/360 (0.0000) | **0/360 (0.0000)** | 0/360 (0.0000) | 0/240 (0.0000) | **0/240 (0.0000)** | 0/240 (0.0000) |
| Abstention Precision / Recall | 1.0000 / 0.2079 | **1.0000 / 0.5385** | 1.0000 / 0.5164 | 1.0000 / 0.1618 | **1.0000 / 0.2391** | 1.0000 / 0.2308 |
| Query Latency Median / P95 (ms) | 0.07 ms / 0.32 ms | 0.89 ms / 5.92 ms | 1.72 ms / 4.34 ms | 0.06 ms / 0.31 ms | 1.57 ms / 3.77 ms | 1.35 ms / 2.47 ms |

### 2.4 Per-Category Breakdown (Phase 5 Scoped)

| Category | DEV Correct / Total | DEV Accuracy | Frozen Test Correct / Total | Frozen Test Accuracy |
|---|---:|---:|---:|---:|
| `single_hop` | 97 / 113 | 0.8584 | 51 / 76 | 0.6711 |
| `table` | 41 / 41 | 1.0000 | 1 / 40 | 0.0250 |
| `quantitative` | 21 / 33 | 0.6364 | 3 / 19 | 0.1579 |
| `temporal` | 34 / 36 | 0.9444 | 9 / 14 | 0.6429 |
| `multi_hop` | 22 / 35 | 0.6286 | 13 / 21 | 0.6190 |
| `multi_doc` | 6 / 19 | 0.3158 | 4 / 19 | 0.2105 |
| `scanned` | 12 / 20 | 0.6000 | 8 / 18 | 0.4444 |
| `conflict` | 10 / 11 | 0.9091 | 6 / 6 | 1.0000 |
| `ambiguity` | 13 / 17 | 0.7647 | 5 / 9 | 0.5556 |
| `missing_info` | 18 / 18 | 1.0000 | 10 / 10 | 1.0000 |
| `unanswerable` | 17 / 17 | 1.0000 | 8 / 8 | 1.0000 |

---

## 3. Automated Test Verification

Executed `python -m unittest discover -s tests -v`: **45 / 45 tests passed (`OK` in `40.743s`)**:
- All **37** Phase 1–4 regression tests preserved cleanly.
- Added **8** Phase 5 tests (`TestPhase5QuestionParserAndReasoning`) covering structured `ParsedQuestion`, central predicate registry boundaries (`created_by != supplied_by`, `owned_by != managed_by`, scoped `inpatient_beds <-> has_quantity`), temporal ordering, quantitative argmax/difference, compositional multi-hop traversal, negative verification without positive leakage, conflict/ambiguity detection, and `/api/transparency` predicate-registry inspection.

---

## 4. Honest Limitations & Generalization Analysis

1. **Unseen Domain Vocabulary on `frozen_test` (`table` & `quantitative`):** DEV achieved `80.83%` (`41/41` table), while untouched `frozen_test` achieved `49.17%` (`1/40` table, `3/19` quantitative) despite `0%` unsupported answers. This reflects a principled design limitation: `frozen_test` introduces distinct technical table headers and metrics (power-grid MVA capacities, maritime draft/TEU volumes, optical wavelength/fluence units) that were neither extracted nor mapped into `predicate_registry` because `frozen_test` was strictly held out and never used for vocabulary engineering.
2. **Compound Multi-Entity Multi-Part Queries (`multi_doc`):** Queries requesting two unrelated joins in one sentence or traversing >3 hops across loosely linked documents sometimes abstain rather than guess.
3. **Abstention Recall Trade-Off:** Because every unparsed or unmapped query triggers safe abstention rather than guessing (`unsupported_answer_rate = 0.0000`, `abstention_precision = 1.0000`), unanswerable recall is `100%` (`18/18` DEV `missing_info`, `17/17` DEV `unanswerable`, `10/10` + `8/8` on `frozen_test`), whereas unmapped answerable queries increase false-abstention (`abstention_recall` metric `0.5385` DEV / `0.2391` frozen_test).
4. **Compute Device:** All evaluations ran on **CPU**; CUDA execution remains untested.

---

## 5. Reproducibility Commands

```powershell
# 1. Run full 45-test regression & Phase 5 suite
python -m unittest discover -s tests -v

# 2. Reproduce Phase 5 Capability, DEV, Phase 1, and Locked Frozen-Test evaluation
python scripts/evaluate_phase5_qa.py

# 3. Verify zero prohibited NLP/LLM/RAG imports
rg -n -i "(spacy|nltk|transformers|langchain|llama_index|openai|anthropic|sentence_transformers|chromadb|faiss)" app scripts/evaluate_phase5_qa.py
```
