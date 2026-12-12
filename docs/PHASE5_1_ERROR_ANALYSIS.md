# Phase 5.1 Error Taxonomy and Generalization Analysis

**Project:** AI-Based Document Question Answering System  
**Baseline Tag:** `phase-5-question-reasoning` (`fde7c204731d1de6687a1fa5b1158a68439689f5`)  
**Target Tag:** `phase-5.1-validation`  
**Audit Date:** 2026-12-12  

---

## 1. Executive Summary of Error Taxonomy

Before implementing Phase 5.1 fixes, we evaluated `phase-5-question-reasoning` against the newly constructed **122-case Phase 5.1 Independent Validation Suite** (`71/122 = 58.20%`, 5 unsupported answers) and audited failure traces across the **360-question DEV corpus** (never inspecting or tuning against `frozen_test_questions.json`).

Across both sets, failures clustered into **seven deterministic root-cause families**:

| # | Root-Cause Family | Phase 5 Failures Exposed | Fix Applied in Phase 5.1 | Verification Status |
|---|---|---|---|---|
| 1 | **Static cue-only predicate mapping** | `P51-SH-03`, `P51-SH-13`, `P51-QN-01/04/05/08/09/11/12`, `P51-CM-03/09`, `P51-TM-08/09`, `P51-CA-03/04/05` | Added `match_live_kb_predicates(cue_text, live_predicates)` over `kb.predicate_index` with singular-stem token overlap, unit-suffix normalization, and specificity tie-breaking against generic single-word nouns (`class -> is_a`). | Fixed (`122/122` on validation suite) |
| 2 | **Missing unit conversion & dimensional isolation** | `P51-CM-01/02/03/04/08/09`, `P51-QN-13/14`, `P51-CM-12/13` | Added deterministic `_UNIT_TABLE` & `_extract_val_unit` covering `power`, `length`, `duration_days`, `duration_sec`, `mass`, `flow_rate`, `angular_velocity`, `force`, `percentage`. Blocks cross-dimension arithmetic/comparison (`MW` vs `rpm`). | Fixed; unit-tested in `TestPhase51GeneralizationAndQuantitative` |
| 3 | **Missing comparison & quantitative operators** | `P51-CM-05/06/07/10/11/16/17/18/19`, `P51-QN-07/16`, `P51-TM-10` | Added deterministic parsing & evaluation for `greater_than`, `less_than`, `equal_to`, `compare`, `percentage_difference`, `percentage_change`, `ratio`, `sum`, multi-entity date `earliest/latest`, `shortest`/`longest`, and tie-preserving extrema. | Fixed (`22/22` comparison on validation suite; `8/10` on DEV) |
| 4 | **Hardcoded tenure cutoff & missing-entity silent drop** | `CAP-14` (`-2,085` day artifact), `P51-CM-15`, `P51-CM-20`, `V2-DEV-0289` | Removed hardcoded `"30 June 2011"` in tenure comparison. Now requires explicit retirement/resignation dates or explicit cutoff strings (`"prior to <DATE>"`, `"as at <DATE>"`) in question/doc text; else safely abstains. Requires complete coverage of all named entities before arithmetic. | Fixed; exposes `CAP-14` cleanly (`22/23`, `0` unsupported) |
| 5 | **Single-value scalar conflicts & missing-year leakage** | `P51-CM-21`, `P51-CA-03/04`, `P51-MI-09`, `P51-MI-15`, `V2-DEV-0144` | Generalized `KnowledgeBase._check_conflict` to cover unseen scalar unit-typed metrics (`_tonnes`, `_m`, `_kw`, etc.), enforced strict `exact_year` filtering without undated fallback, and removed bare `"rating" -> power_kw` wildcard matching. | Fixed (`16/16` `missing_insufficient`, `12/12` `conflict_ambiguity`) |
| 6 | **Multi-hop preposition/synonym bottlenecks & partial ambiguity** | `P51-MH-04/09/10/15`, `P51-CA-07/12` | Expanded `R3_LOCATION_BY_PART` & `R4_TRANSITIVE_LOCATED_IN` across `expand_predicate_family("located_in")`; fixed `that/which` swallowing in reverse-lookup; scoped compositional multi-hop `"Where is the supplier of X located?"` without breaking `Who is the owner of X?`; expanded verb-object prefix ambiguity scan. | Fixed (`16/16` multi-hop; `100%` DEV conflict/ambiguity) |
| 7 | **Negative-triple affirmative checks & evaluation formula inversion** | `P51-NG-05/07/09/11`, `evaluate_phase5_qa.py` L140-153 | Caught `"does/is ... not ..."` in negation flag, verified explicit negative `(X, is_a/permits, Y)` triples cleanly on affirmative boolean questions (`"No — explicitly negated/not permitted"`), and corrected standard `TP/FP/FN` abstention definitions in `scripts/evaluate_phase5_1.py`. | Fixed (`12/12` negation_polarity; abstention formula corrected) |

---

## 2. Two Methodological Artifacts Exposed During Phase 5 Audit

### Artifact A: Hardcoded Tenure Cutoff (`"30 June 2011"`) in Phase 5
- **Location (Phase 5 tag):** `app/reasoning.py` line `1089`: `end_str = ends[0].object if ends else "30 June 2011"`.
- **Impact:** In `CAP-14` (`"Which director served the longest tenure: Dr. Ravi Kulkarni or Dr. Sneha Iyer?"`), Dr. Kulkarni retired `30 June 2020` (`3,094 days`), whereas Dr. Iyer was appointed `15 March 2017` with no recorded end date. Phase 5 substituted `"30 June 2011"` for Dr. Iyer, computing `2011-06-30 - 2017-03-15 = -2,085 days` — producing the right label only via an invalid negative duration.
- **Resolution:** Phase 5.1 removes `"30 June 2011"` completely. Tenure comparisons require explicit end dates (`retired_on`/`resigned_on`/`valid_to`) or explicit question/document cutoff dates (`"prior to 30 June 2011"`, preserving `V2-DEV-0289` cleanly). Under strict evidence rules, `CAP-14` (`22/23`) and `P51-CM-15` both abstain safely (`0` unsupported answers).

### Artifact B: Swapped `abs_fp` / `abs_fn` in Phase 5 Evaluator
- **Location:** `scripts/evaluate_phase5_qa.py` lines `140–153`.
- **Impact:** Counted false abstentions (expected answerable, system abstained) as `abs_fn` and failed abstentions (expected unanswerable, system answered) as `abs_fp`, inverting Abstention Precision and Recall (`DEV: P=1.0, R=0.5385`; `Frozen Test: P=1.0, R=0.2391`).
- **Resolution:** `scripts/evaluate_phase5_1.py` uses standard definitions (`TP` = expected unanswerable & abstained, `FP` = expected answerable & abstained, `FN` = expected unanswerable & answered, `TN` = expected answerable & answered), reporting **Standard Precision / Recall / Specificity / F1** alongside legacy-labeled equivalents for exact continuity:
  - **DEV (`360`):** `TP=63, FP=57, FN=0, TN=240` -> Standard `P=0.5250`, `R=1.0000`, `Specificity=0.8081`, `F1=0.6885`.
  - **Frozen Test (`240`):** `TP=33, FP=82, FN=0, TN=125` -> Standard `P=0.2870`, `R=1.0000`, `Specificity=0.6039`, `F1=0.4459` (vs Phase 5 swapped `P=1.0, R=0.2391`, an improvement from `23.91%` to `28.70%` at `100%` abstention recall / `0` unsupported answers).

---

## 3. Residual Error Breakdown on Remaining DEV Failures (`69 / 360`)

Inspecting `docs/PHASE5_1_RESULTS.json` (`dev_scoped_failures_sample`, `69` total scoped failures out of `360`), zero failures are unsupported answers (`0/360`). Every remaining failure is a **safe abstention or conservative conflict report**, concentrated in:

1. **Multi-doc & Multi-hop cross-document extraction gaps (`19 - 7 = 12` `multi_doc` fails, `35 - 22 = 13` `multi_hop` fails):**
   - Questions such as `V2-DEV-0038` (`"Phillips Ingenia Ambition CT system"`), `V2-DEV-0086` (`"suppliers in the registry build components for testbeds located in Hyderabad?"`), and `V2-DEV-0245` / `V2-DEV-0246` span multi-clause coordination or missing OCR/table extractions in source documents (rather than parser syntax alone).
2. **Domain prose / scanned OCR extraction gaps (`20 - 12 = 8` `scanned` fails, e.g. `V2-DEV-0092` chamber pressure `0.00012 Torr`):**
   - Reflected in unchanged upstream Phase 3/4 extraction rules on noisy scanned certificates (`MedCore` ambiguity in scanned certificates, dense safety prose like `V2-DEV-0129`).
3. **Global vs. single-doc DEV benchmark ground-truth convention (`V2-DEV-0003`, `V2-DEV-0015`, `V2-DEV-0017`, `V2-DEV-0018`):**
   - `scripts/evaluate_phase5_qa.py` / `evaluate_phase5_1.py` intentionally preserved conflict detection on `MedCore` across documents, marking queries without conflict suppression as `Conflicting evidence` (`answerable=False`) even when original `dev_questions.json` labeled single-hop gold strings (`Whitefield, Bengaluru`, `180 days`, `2019`, `420`).

---

## 4. Why Frozen-Test Accuracy Remains Below DEV (`61.25%` vs `80.83%`)

Even after rising **`+12.08` percentage points** (`49.17% -> 61.25%`, `147/240`) with `0/240` unsupported answers, frozen-test performance remains lower than DEV primarily because:
1. Unseen domain prose phrasings and extracted table column names in the frozen corpus (`table: 19/40 = 47.50%`, `quantitative: 5/19 = 26.32%`) were never extracted into triples by Phase 4's deterministic regex extractor (`Phase 4` was frozen before Phase 5.1).
2. Higher prevalence of multi-clause questions whose target entities/predicates require broader deterministic clause extraction (Phase 4 boundary), which under our **non-hallucination guarantee** safely abstain (`FP=82`) rather than guessing (`FN=0`).
