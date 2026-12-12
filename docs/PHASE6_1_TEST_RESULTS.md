# Phase 6.1 Automated Regression & Unit Test Results

**Execution Command:** `python -m unittest discover -s tests -v`  
**Working Directory:** `d:\projects using antigravity\Symbolic_Document_QA_Project`  
**Total Executed Tests:** `78` (`58` preserved baseline tests + `20` new Phase 6.1 tests)  
**Result:** **78 / 78 PASSED** (`0` failures, `0` errors, `0` skipped)

---

## 1. Preserved Baseline Test Suites (58 / 58 Unchanged & Passing)

All historical unit and integration test suites from Phases 1–5.1 remain intact without weakening assertions, removing fixtures, or skipping tests:

| Test Class | Count | Status |
|---|---:|---|
| `TestDocumentIngestion` | 6 | 6 / 6 PASS |
| `TestExtractionAndKnowledgeBase` | 3 | 3 / 3 PASS |
| `TestSymbolicReasoningEngine` | 5 | 5 / 5 PASS |
| `TestEvaluationAndWebAPI` | 2 | 2 / 2 PASS |
| `TestVisualResNetOCRAndMultiDoc` | 7 | 7 / 7 PASS |
| `TestPhase3OCRAndIngestionUpgrades` | 6 | 6 / 6 PASS |
| `TestPhase4ExtractionAndKGUpgrades` | 8 | 8 / 8 PASS |
| `TestPhase5QuestionParserAndReasoning` | 8 | 8 / 8 PASS |
| `TestPhase51GeneralizationAndQuantitative` | 7 | 7 / 7 PASS |
| `TestPhase51CorrectiveReliabilityAndDispatch` | 6 | 6 / 6 PASS |
| **Subtotal (Preserved Baseline)** | **58** | **58 / 58 PASS** |

---

## 2. New Phase 6.1 Test Suite (`TestPhase61ClauseUnderstanding` — 20 / 20 Passing)

Implemented in [`tests/test_symbolic_qa.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/tests/test_symbolic_qa.py), verifying all 20 required clause-understanding scenarios:

| # | Test Method Name | Requirement Verified | Outcome |
|---:|---|---|---|
| 1 | `test_01_simple_declarative_sentence` | Basic subject-predicate-object extraction with `ACCEPTED` diagnostic | PASS |
| 2 | `test_02_subordinate_clause` | Initial & trailing subordinate clauses rescued with nested-comma preservation | PASS |
| 3 | `test_03_introductory_framing_clause` | Framing opener stripped into `framing_qualifiers` while retaining main proposition | PASS |
| 4 | `test_04_multiple_coordinated_predicates` | Shared subject across multiple coordinated predicates (`serves as` + `chairman of`) | PASS |
| 5 | `test_05_shared_subject_with_different_objects` | Shared subject producing atomic facts for distinct objects without corruption | PASS |
| 6 | `test_06_shared_predicate_with_coordinated_objects_and_protected_compound` | Itemized list splits cleanly while `Asset and Liabilities Management` stays unified | PASS |
| 7 | `test_07_relative_clause_trimming_and_qualifier_preservation` | Non-essential `, which ...` handled safely without losing protected qualifiers | PASS |
| 8 | `test_08_long_valid_object_phrase_not_rejected_at_15_words` | Valid objects > 15 words (up to 32-word structured boundary) accepted cleanly | PASS |
| 9 | `test_09_multiple_independent_clauses` | Semicolon-separated independent clauses extracted independently | PASS |
| 10 | `test_10_multiple_clauses_with_different_subjects` | Distinct-subject `, and <Entity> <Verb>` split with separate subject binding | PASS |
| 11 | `test_11_nested_subordinate_clause` | Nested `, which ...,` inside subordinate opener does not prematurely split clause | PASS |
| 12 | `test_12_clause_containing_date` | Explicit year/date qualifiers preserved across normalization & extraction | PASS |
| 13 | `test_13_clause_containing_quantitative_value` | Quantitative measurements & units preserved identically without stripping | PASS |
| 14 | `test_14_clause_containing_negated_statement` | Negative polarity preserved accurately alongside evidence spans | PASS |
| 15 | `test_15_clause_containing_condition_is_guarded` | Conditional opener (`If` / `Unless`) guarded without turning condition into unconditional fact | PASS |
| 16 | `test_16_sentence_with_no_proposition_explicit_diagnostic` | Non-propositional text logged with explicit `REJECTED_NO_PATTERN` (zero silent drops) | PASS |
| 17 | `test_17_ambiguous_pronoun_clause` | Anaphoric/pronoun subject explicitly logged as `REJECTED_AMBIGUOUS` | PASS |
| 18 | `test_18_ocr_corrupted_and_low_conf_clause` | OCR punctuation normalization vs. low-confidence quarantine logged explicitly (`REJECTED_LOW_CONFIDENCE`) | PASS |
| 19 | `test_19_clause_with_punctuation_errors_and_unbalanced_delimiters` | Unbalanced delimiters safely caught (`REJECTED_BOUNDARY`) while benign spacing fixes normalize | PASS |
| 20 | `test_20_multiple_clauses_with_distinct_evidence_offsets` | Independent `start_offset` / `end_offset` spans accurate per split clause | PASS |

**Combined Total:** **78 / 78 PASSED** (`Ran 78 tests in 39.413s — OK`).
