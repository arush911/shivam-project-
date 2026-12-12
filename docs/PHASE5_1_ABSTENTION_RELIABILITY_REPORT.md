# Phase 5.1 Abstention Reliability Investigation and Error Report

**Project:** AI-Based Document Question Answering System  
**Baseline Audited:** `phase-5.1-validation` (`3ff55d2`)  
**Scope:** Abstention confusion-matrix audit, DEV false-positive abstention taxonomy, and structured abstention-reason / answer-state integration (`Part E`).

---

## 1. Canonical Abstention Definitions (`Part E5`)

Using the standard binary classification where **Positive = Should Abstain (`expected_answerable == False`)**:

- **True Positive ($\text{TP}$):** Unanswerable / ambiguous / conflicting question where the system rightly abstained (`not ans.answerable`).
- **False Positive ($\text{FP}$):** Answerable question where the system unnecessarily abstained (`not ans.answerable`).
- **False Negative ($\text{FN}$):** Unanswerable / ambiguous / conflicting question where the system wrongly returned `answerable == True` (**unsupported answer**).
- **True Negative ($\text{TN}$):** Answerable question where the system returned `answerable == True`.

Derived metrics:
- $\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$, $\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$, $\text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}}$, $F_1 = \frac{2PR}{P+R}$, $\text{Coverage} = \frac{\text{TN} + \text{FN}}{N}$.

---

## 2. Pre-Correction Baseline Confusion Counts (DEV `360` & Frozen Historical `240`)

After fixing the `doc_ids[0]` scoping lookup bug found during Step 1 (`evaluate_phase5_1.py` previously fell back to global KB for `scoped=True`):

| Split | $\text{TP}$ | $\text{FP}$ | $\text{FN}$ | $\text{TN}$ | Precision | Recall | Specificity | $F_1$ | Coverage | Covered Acc. | Unsupported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **122-Suite (Reg. Set)** | `40` | `0` | `0` | `82` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `67.21%` | `100.00%` | `0 / 122` |
| **DEV Scoped (`doc_ids[0]`, 360)** | `63` | `52` | `0` | `245` | `54.78%` | `100.00%` | `82.49%` | `70.79%` | `68.06%` | `95.10%` (`233/245`) | `0 / 360` |
| **DEV Global (360)** | `63` | `57` | `0` | `240` | `52.50%` | `100.00%` | `80.81%` | `68.85%` | `66.67%` | `95.00%` (`228/240`) | `0 / 360` |
| **Frozen Hist. (`240`)** | `33` | `82` | `0` | `125` | `28.70%` | `100.00%` | `60.39%` | `44.59%` | `52.08%` | — | `0 / 240` |

*(Note: No individual frozen-test failure items were inspected; DEV `FP=52` was audited in full to diagnose unnecessary abstentions.)*

---

## 3. Taxonomy of the `52` False-Positive Abstentions on DEV Scoped (`doc_ids[0]`)

Inspecting all `52` false-positive abstentions on DEV Scoped (`quantitative=9`, `multi_doc=9`, `scanned=10`, `temporal=3`, `single_hop=13`, `multi_hop=8`):

| Root Cause Group | Count (`DEV FP`) | Representative Questions & Root Causes | Recoverable Without Violating Constraints? |
|---|---:|---|---|
| **1. Upstream Phase 3/4 Extraction / OCR Gaps** | `~44 / 52` | `V2-DEV-0038` (`Phillips Ingenia Ambition CT`), `V2-DEV-0055/0092/0093` (noisy scan OCR misses `98.6 percent`, `0.00012 Torr`, `14 March 2024`), `V2-DEV-0020` (`three`), `V2-DEV-0128/0129/0137` (dense prose), `V2-DEV-0143/0144/0145` (OSHA prose clauses). Triples do not exist in the KB. | **No** — abstaining when KB facts are absent is required for `0` unsupported answers. |
| **2. Missing General Predicate Cue / Multi-hop Preposition** | `3 / 52` | `V2-DEV-0088` (`"inspection period"` + `"used at"` testbed), `V2-DEV-0086` (`"testbeds located in Hyderabad"` routed to `table` instead of multi-hop), `V2-DEV-0151` (`allocates` vs inverse `frees`). | **Yes** (general `"inspection period"` cue -> `calibration_interval_days` and `\bused\s+(?:at\|by\|in)\b` multi-hop trigger). |
| **3. Date Literal Matched as Person Entity in Tenure Comparison** | `1 / 52` | `V2-DEV-0289`: `"30 June 2011"` was stored as an object node (`retired_on -> 30 June 2011`), matched by `_find_kb_entities_in_text`, and caused `Case 1` to fail looking for `"30 June 2011"`'s appointment date. | **Yes** (exclude date/year strings from person-entity comparison list). |
| **4. Conservative Conflict / Multi-doc Isolation** | `4 / 52` | Unresolved multi-clause queries (`V2-DEV-0039` dual-clause repository + encryption, `V2-DEV-0245`). | **Partially / Limited** — left conservative where full multi-clause provenance cannot be guaranteed. |

---

## 4. Explicit Abstention Reasons & Answer States (`Part E2` & `Part E3`)

To make abstentions transparent for evaluators without breaking any existing `AnswerStatus` API contracts, `AnswerResult` (`app/models.py`) and `ReasoningOutcome` (`app/reasoning.py`) are extended with:

1. **`abstention_reason` (controlled taxonomy):**
   - `missing_entity` — target entity absent from KB.
   - `ambiguous_entity` — partial/prefix entity matches multiple canonical KB entities.
   - `missing_predicate` — attribute/relation could not be mapped cleanly to KB predicates.
   - `missing_evidence` / `insufficient_evidence` — entity and predicate exist, but no supporting path satisfies the goal.
   - `incomplete_reasoning_path` — intermediate multi-hop chain broke before reaching target predicate.
   - `conflicting_evidence` — competing extracted values or opposite polarities detected in KB.
   - `incompatible_units` — distinct physical dimensions (`m` vs `rpm`, `MW` vs `rpm`).
   - `unsupported_operation` — zero-denominator ratio or syntactically unsupported pattern.
   - `unresolved_temporal_constraint` — requested `exact_year` or tenure end date / cutoff absent.
   - `unresolved_comparison_scope` — `< 2` resolved entities or missing operand in multi-entity arithmetic.
   - `out_of_source_scope` — single-document scope does not contain the requested cross-document fact.
   - `low_ocr_confidence` — gated when upstream OCR segment confidence falls below threshold.

2. **`answer_state` (`Part E3`):**
   - `fully_answerable` | `partially_answerable` | `ambiguous` | `conflicting` | `unsupported` | `insufficient_evidence`

---

## 5. Post-Correction Measured Results (`docs/PHASE5_1_CORRECTIVE_RESULTS.json`)

| Dataset | $\text{TP}$ | $\text{FP}$ | $\text{FN}$ | $\text{TN}$ | Precision | Recall | Specificity | $F_1$ | Coverage | Covered Acc. | Unsupported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **122-Case Regression** | `40` | `0` | `0` | `82` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `67.21%` | `100.00%` | `0 / 122` |
| **DEV Scoped (`doc_ids[0]`, 360)** | `63` | `50` | `0` | `247` | **`55.75%`** | `100.00%` | **`83.16%`** | **`71.59%`** | `68.61%` | **`94.74%`** (`234/247`) | `0 / 360` |
| **DEV Global (360)** | `63` | `55` | `0` | `242` | `53.39%` | `100.00%` | `81.48%` | `69.61%` | `67.22%` | `94.63%` (`229/242`) | `0 / 360` |
| **Frozen Historical Reconciled Scoped (`240`)** | `33` | `77` | `0` | `130` | `30.00%` | `100.00%` | `62.80%` | `46.15%` | `54.17%` | `91.54%` (`119/130`) | `0 / 240` |
| **Post-Lock `100`-Case Verification** | `38` | `3` | `0` | `59` | `92.68%` | `100.00%` | `95.16%` | `96.20%` | `59.00%` | `100.00%` (`59/59`) | `0 / 100` |

### Observed `abstention_reason` Counts on DEV Scoped (`360`)
- `missing_entity`: `31`, `insufficient_evidence`: `22`, `missing_predicate`: `21`, `ambiguous_entity`: `14`, `conflicting_evidence`: `11`, `unsupported_operation`: `7`, `incomplete_reasoning_path`: `6`, `unresolved_temporal_constraint`: `1` (sum = `113` abstentions = `63 TP + 50 FP`). Noticeable remaining limitation: upstream Phase 4 extraction gaps continue to cap abstention precision (`55.75%` DEV / `30.00%` historical holdout) without generating any unsupported answers (`0` across all sets).

