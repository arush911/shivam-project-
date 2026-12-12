# Phase 5.1 Quantitative and Comparison Reliability Report

**Project:** AI-Based Document Question Answering System  
**Audited Tag:** `phase-5.1-validation` (`3ff55d2`)  
**Scope:** Audit of numeric extraction, unit dimensionality, entity-to-value binding, historical/date scoping, and all comparison operations (`Part F`).

---

## 1. Audit Findings on Quantitative & Comparison Logic (`3ff55d2`)

Inspecting `app/reasoning.py` (`_UNIT_TABLE`, `_extract_val_unit`, `reason_quantitative_and_comparison`) and running the `10` DEV canonical comparison items (`task-1789`) revealed **three concrete corrective defects** alongside **verified working guarantees**:

### Defects Found in Pre-Correction Code (`3ff55d2`)
1. **Bare Numeric Unit Suffix Dropped When Unit Was Inferred from Predicate (`V2-DEV-0036`, `0282`, `0283`, `0305`, `0306`):**
   - When table cells store bare numeric values (`"68.0"` under `power_kw`, `"10"`/`"18"` under `lead_time_weeks`, `"120.0"` under `thrust_kn`, `"1850"` under `isp_sec`), `_extract_val_unit(f.object, f.predicate)` populated `orig_u` from `f.predicate`.
   - `Case 5` checked `wpv[2] == ""` (expecting empty `orig_u`), so unit labels were omitted (`Inconel 718 Turbopump Impeller (18)` instead of `(18 weeks)`). Fix: check explicitly whether `f.object` itself already contains a unit token, and attach the predicate's original unit label cleanly when absent.
2. **Date Node Captured as Person in Tenure Comparison (`V2-DEV-0289`):**
   - In `dev_doc_11_real_asx_ilf_2011`, `(Kevin McCann, retired_on, "30 June 2011")` registers `"30 June 2011"` in `kb.entity_display`.
   - Parsing `"Which IML director served the longest tenure prior to 30 June 2011 retirement: Paul Scully or Kevin McCann?"` returned `target_entities = ['30 June 2011', 'Paul Scully', 'Kevin McCann']`.
   - `Case 1` tried to look up an `appointed_on` date for `'30 June 2011'` and falsely abstained (`"Missing appointment date for '30 June 2011'"`), even though both directors had complete `appointed_on` + `retired_on` facts (`Paul Scully`: `30 May 2002 -> 30 June 2011`, `3,318 days`; `Kevin McCann`: `23 Sep 2010 -> 30 June 2011`, `280 days`). Fix: exclude date/year literals (`\d{1,2} Month YYYY` / `YYYY`) from tenure candidate entities!
3. **`compare ... and ...` Intercepting Ambiguity Queries (`V2-TEST-0136`, `V2-TEST-0137`):**
   - `_enhance_comparison_operator` triggered `comp_op = "compare"` on any phrase containing `"compare ... and ..."`, routing Section 4 BEFORE ambiguity checks. When `<2` concrete KB entities resolved and the prompt contained an ambiguous prefix, `intent` was labeled `"comparison"` instead of `"ambiguous"`.

---

## 2. Verification of Quantitative & Comparison Guarantees (`Part F` Checklist)

| Requirement | Mechanism in `SymbolicReasoningEngine` | Status in Audit |
|---|---|---|
| Deterministic numeric parsing | `_parse_numeric_value` + `_extract_val_unit` | Verified (`45.0`, `2.5 MW`, `42000`, `0`) |
| Unit dimensionality & conversion | `_UNIT_TABLE` (`power`, `length`, `duration_days`, `duration_sec`, `mass`, `flow_rate`, `angular_velocity`, `force`, `percentage`) | Verified (`MW<->kW`, `km<->m`, `weeks<->days`) |
| Incompatible units blocked | Rejects cross-dimension arithmetic (`MW` vs `rpm`) and answers `"No — incompatible units"` on direct compatibility queries | Verified |
| Complete operand coverage | Multi-entity arithmetic abstains if ANY operand entity lacks the requested metric | Verified (prevents silent partial sums/diffs) |
| Zero vs. missing distinction | Explicit `0` and `0 tonnes` preserved via explicit length checks (`not facts`) instead of scalar truthiness | Verified |
| Year & period isolation | `exact_year` constraint filters `valid_from` strictly; never falls back to undated/other-year facts | Verified |
| Conflict non-suppression | Scalar metrics trigger `ConflictRecord` unless resolved by valid period differences; `argmax` aborts with `Conflicting evidence` if candidate pool has unresolved conflicts | Verified (`450 tonnes` vs `380 tonnes`) |
| Complete tenure cutoffs | Removed hardcoded `"30 June 2011"`; requires explicit end dates or explicit question/doc cutoff phrases, else abstains (`CAP-14`, `P51-CM-15`) | Verified (after fixing date-node entity filter for `V2-DEV-0289`) |
| Tie preservation | `Case 5` collects all candidates within `1e-6` of `best_val` | Verified |

---

## 3. DEV `10`-Item Canonical Comparison Breakdown (Pre- vs. Post-Step 6 Expected)

| ID | Question Summary | Pre-Fix Result (`task-1789`) | Defect Identified |
|---|---|---|---|
| `V2-DEV-0036` | Highest power rating in MedCore ledger | `GE SIGNA Architect 3T MRI (68.0)` *(Pass w/o unit label)* | Unit suffix `"kW"` omitted on bare float |
| `V2-DEV-0263` | Max chamber diameter Hall Thruster | `Abstained (Insufficient Evidence)` *(True Abs)* | Clean abstention |
| `V2-DEV-0281` | Shortest calibration interval MedCore | `Hologic 3Dimensions Mammography (60 days)` | Pass |
| `V2-DEV-0282` | Shortest lead time AeroVanguard | `Oxygen-Free Copper Liner (10)` *(Pass w/o unit)* | Unit suffix `"weeks"` omitted on bare int |
| `V2-DEV-0283` | Highest thrust rating AeroVanguard | `AV-120 Booster (120.0)` *(Pass w/o unit)* | Unit suffix `"kN"` omitted on bare float |
| `V2-DEV-0284` | Installed earliest MedCore ledger | `Siemens Biograph Horizon Scanner (2020)` | Pass |
| `V2-DEV-0285` | Qualified earliest AeroVanguard | `Inconel 718 Turbopump Impeller (2019)` | Pass |
| `V2-DEV-0289` | Longest IML tenure prior to 30 June 2011 | `Abstained` (**False Abstention**) | `'30 June 2011'` matched as person entity |
| `V2-DEV-0305` | Longest procurement lead time | `Inconel 718 Turbopump Impeller (18)` *(Pass w/o unit)* | Unit suffix `"weeks"` omitted on bare int |
| `V2-DEV-0306` | Highest Isp AeroVanguard | `AV-15 Thruster (1850)` *(Pass w/o unit)* | Unit suffix `"sec"` omitted on bare int |

---

## 4. Post-Correction Verification Results (`Step 6–8`)

- **DEV Scoped Canonical Comparison (`C_DEV-10`, `N = 10`):** **`9 / 10 (90.00%)`** (`V2-DEV-0289` now passes cleanly with `"Paul Scully"`, while `V2-DEV-0263` correctly abstains as unanswerable; bare table numeric items now preserve inferred unit labels such as `18 weeks`, `68.0 kW`, `120.0 kN`, `1850 sec`).
- **DEV Global Canonical Comparison (`N = 10`):** **`8 / 10 (80.00%)`**.
- **DEV Quantitative Category:** Improved from `22 / 33 (66.67%)` -> **`24 / 33 (72.73%)`** on DEV Scoped (`+6.06 pp`), with `0` unsupported answers.
- **122-Case Regression Comparison / Quantitative:** `22 / 22 (100.00%)` Comparison and `16 / 16 (100.00%)` Quantitative.
- **Post-Lock 100-Case Comparison / Quantitative:** `10 / 10 (100.00%)` Comparison and `10 / 10 (100.00%)` Quantitative.
- **Historical Frozen Reconciled Comparison (`C_TEST-10`, `N = 10`):** **`3 / 10 (30.00%)`** (remaining `7/10` reflects Phase 4 frozen extraction/table-schema limits rather than heuristic shortcuts; `0/240` unsupported answers).

