# Phase 6.1 Corrected Ablation & Validation Report

**Project:** AI-Based Document Question Answering System  
**Production Implementation Tag:** `phase-6.1-clause-understanding` (`188a3be952fd8eea97ffdf9e34caecd4de65b665`, UNCHANGED)  
**Evaluation Script:** [`scripts/evaluate_phase6_1.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/evaluate_phase6_1.py) (Single-pass per doc)  
**Corrected Machine-Readable Results:** [`docs/PHASE6_1_CORRECTED_RESULTS.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_CORRECTED_RESULTS.json)  
**Preserved Historical Snapshot:** [`docs/PHASE6_1_RESULTS.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_RESULTS.json) (UNTOUCHED)

---

## 1. Segment-Level Reconciliation (182 DEV Segments = 168 Eligible Prose + 14 Table Rows)

Every segment ingested across `dev_doc_01`..`dev_doc_15` is reconciled in [`docs/PHASE6_1_SEGMENT_RECONCILIATION.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_SEGMENT_RECONCILIATION.json):

| Segment Disposition Category (`/ 168` Prose) | `A` Baseline | `B` Norm Only | `C` Coord Only | `D` Rel/Bound | `E` Combined |
|---|---:|---:|---:|---:|---:|
| **1. Unaccounted segments** *(eligible - valid disp.)* | **0** | **0** | **0** | **0** | **0** |
| **2. Propositional segments rejected w/o extraction** | `19` | `19` | **`17`** | `18` | **`17`** |
| **3. Correctly rejected non-propositional headings/footers** | `25` | `25` | `25` | `25` | `25` |
| **4. Extracted propositional segments (valid)** | `117` | `117` | **`121`** | `117` | **`121`** |
| *(Subset: partial clause drop among sibling clauses)* | *(1)* | *(1)* | *(2)* | *(1)* | *(2)* |
| **5. Incorrectly extracted segments *(all facts defective)*** | `7` | `7` | **`5`** | `8` | **`5`** |
| **Check Total (`2 + 3 + 4 + 5`)** | **168** | **168** | **168** | **168** | **168** |

### Reconciliation of the 20 Genuine Phase 6.0 Propositional Drop Cases (`P60-DROP-01..20`)
- **`P60-DROP-12` (`dev_doc_11#p0_par1_s9`):** Unextracted (`0` facts) in A/B/D; **recovered partially (`1` fact: `Mr McCann chairman_of Allens Robinson`, Clause 1 `Partner from 1970 to 2004` still `REJECTED_NO_PATTERN`) in C and E.**
- **`P60-DROP-20` (`dev_doc_15#p0_par1_s7`):** Rejected (`REJECTED_BOUNDARY`, `16` words) in A/B; extracted as `1` bundled object in D (`incorrectly_extracted` `7 -> 8`); **fully recovered into `6` atomic topics (incl. `Asset and Liabilities Management`, `Liquidity Risk including ILAAP`, `ALMM`, `Intraday Liquidity Risk`, `Repos`, `Valuation Adjustments`) in C and E (`RECOVERED_FULL`).**
- **`P60-DROP-14` (`dev_doc_11#p0_par1_s12`):** Partial baseline (`1` fact `joined_in 1983`; Clause 2 `"now is Global Head..."` remains `REJECTED_NO_PATTERN` across A–E).
- **Remaining `17` cases (`P60-DROP-01..11, 13, 15..19`):** Remain `REJECTED_WITH_EXPLICIT_DISPOSITION` across A–E (`14` `REJECTED_NO_PATTERN`, `2` `REJECTED_AMBIGUOUS`, `1` `REJECTED_BOUNDARY`), awaiting out-of-scope Phase 6.2+ syntactic coverage (`passive voice`, `modals`, `word numbers`).

---

## 2. Corrected Extraction Precision & Gold Recovery (DEV Ablations A–E)

| Metric (Population Explicitly Shown) | `A` Baseline | `B` Norm | `C` Coord | `D` Rel/Bound | `E` Combined |
|---|---:|---:|---:|---:|---:|
| Raw Facts (`Prose + Table`) | `204 (149+55)` | `204 (149+55)` | `218 (163+55)` | `205 (150+55)` | **`218 (163+55)`** |
| Deduplicated KB Extracted / Total KB | `200 / 222` | `200 / 222` | `214 / 236` | `201 / 223` | **`214 / 236`** |
| **Known-Defect Heuristic Proxy** *(NOT general precision)* | `95.10% (194/204)` | `95.10% (194/204)` | `95.41% (208/218)` | `95.12% (195/205)` | `95.41% (208/218)` |
| **Stratified Audited Sample Precision *(Internal)*** | `92.77% (77/83)` | `92.77% (77/83)` | **`94.85% (92/97)`** | `91.67% (77/84)` | **`94.85% (92/97)`** |
| **Wilson 95% CI (Audited Sample)** | `[0.8511, 0.9664]` | `[0.8511, 0.9664]` | `[0.8850, 0.9778]` | `[0.8378, 0.9590]` | `[0.8850, 0.9778]` |
| **Independent Third-Party Precision** | **NOT IND. MEASURED** | **NOT IND. MEASURED** | **NOT IND. MEASURED** | **NOT IND. MEASURED** | **NOT IND. MEASURED** |
| **Direct Gold Strict Recovery (`/212`)** | `167 (78.77%)` | `167 (78.77%)` | `167 (78.77%)` | `167 (78.77%)` | `167 (78.77%)` |
| **Direct Gold Family Recovery (`/212`)** | `170 (80.19%)` | `170 (80.19%)` | `170 (80.19%)` | `170 (80.19%)` | `170 (80.19%)` |
| **Inferred-Only Additional Recovery (`/212`)** | `0 (0.00%)` | `0 (0.00%)` | `0 (0.00%)` | `0 (0.00%)` | `0 (0.00%)` |
| **Reasoning-Supported QA Gold Recovery (`/212`)** | `181 (85.38%)` | `181 (85.38%)` | `181 (85.38%)` | `181 (85.38%)` | `181 (85.38%)` |

- **New Phase 6.1 Delta Facts Precision (`C`/`E` vs `A`):** `15 / 16 = 93.75%` (Wilson 95% CI: `[0.7167, 0.9889]`); the single flagged `FP` is `AUD_001: ("Lot 1", "covers", "awareness courses on Accounting")` (`leading_qualifier_attached_to_first_list_item`).
- **`D` Dip Explanation (`91.67%`):** Enabling relative/boundary relaxation alone admitted `s7` (`Lot 3`) as a `16`-word bundled string (`AUD_042`, `FP`) before coordination splitting could decompose it into atomic topics (`94.85%` in `C`/`E`).

---

## 3. QA, Safety, Latency & Longitudinal Preservation (Variant E)

| Benchmark (Role Explicitly Disclosed) | Result | Unsupported | Determinism |
|---|---|---|---|
| **DEV Scoped QA (360 questions)** | **`297 / 360 (82.50%)`** | `0 / 360 (0.00%)` | Facts/QA/Diag two-run exact: **`True`** |
| **DEV Exact Match / Grounded (/360, /247)** | `175 / 360 (48.61%)` / `247 / 247 (100%)` | — | Latency Med `2.10 ms`, P95 `40.84 ms` |
| **Phase 1 Fixed 20** *(Historical Smoke Benchmark)* | **`20 / 20 (100.00%)`** (`Ext F1 = 1.0`) | `0 / 20` | Verified |
| **122-Case Suite** *(Development/Regression — NOT Independent)* | **`122 / 122 (100.00%)`** | `0 / 122` | Two-run exact: **`True`** |
| **Frozen Test 240** *(Longitudinal Aggregate-Only, Never Tuned)* | **`152 / 240 (63.33%)`** | `0 / 240` | Preserved identical to Phase 5.1 |

---

## 4. Decision

Recommended status: **`EVALUATION_METHODOLOGY_ACCEPTED_WITH_LIMITATIONS`**
- *Remaining methodological limitations honestly disclosed:* (1) Independent third-party human precision evaluation remains `NOT INDEPENDENTLY MEASURED` (session-audited `N=100` stratified sample with Wilson 95% CIs is reported transparently); (2) `13` non-propositional headings/footers ending in `.` or `> 10` words receive `REJECTED_NO_PATTERN` rather than `structural_heading_non_propositional`; (3) Direct strict gold count stays `167/212` due to `1` genuine recovery (`Kevin McCann -> Allens Robinson`) being numerically offset by `1` list-granularity split (`Lot 3` bundled gold string vs atomic topics), alongside `6` untouched annotation-surface mismatches (`180` vs `180 days`, `Milling machines`).
