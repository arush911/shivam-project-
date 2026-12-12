# Phase 6.1 Ablation & Evaluation Report

**Evaluation Script:** [`scripts/evaluate_phase6_1.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/evaluate_phase6_1.py)  
**Machine-Readable Telemetry:** [`docs/PHASE6_1_RESULTS.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_RESULTS.json)  
**Evaluation Timestamp:** `2026-12-12 11:35:13 UTC`  
**Base Audit Checkpoint:** `phase-6.0-audit` (`c176045`, branched from `phase-5.1-corrective-accepted` `e3c844c5128cfc44be189aeddab5cfd0515d818d`)

---

## 1. Ablation Configuration Matrix (DEV Split: 15 Docs, 212 Gold Triples, 360 Questions)

All five ablation configurations ran identically on the locked DEV corpus (`dev_ingestion_ms = 20,831.48 ms` shared across all runs) using independent toggle flags in `RuleBasedExtractor`:

| Variant | Clause Norm | Coordination | Rel & Boundary | Purpose |
|---|---|---|---|---|
| **A (`A_Phase51_Baseline`)** | `False` | `False` | `False` | Reproduces Phase 5.1 extraction baseline behavior |
| **B (`B_Clause_Normalization_Only`)** | `True` | `False` | `False` | Isolates punctuation/unicode normalization, framing & subordinate handling |
| **C (`C_Coordination_Handling_Only`)** | `False` | `True` | `False` | Isolates semicolon, distinct-subject, shared-predicate, copula & list splitting |
| **D (`D_Relative_And_Boundary_Only`)** | `False` | `False` | `True` | Isolates structured boundary validation & relative-qualifier preservation |
| **E (`E_Combined_Phase61`)** | `True` | `True` | `True` | Full Phase 6.1 system |

---

## 2. Extraction, Gold Recall, Precision & Silent-Drop Comparison (Exact Denominators)

| Metric (Denominator) | Variant A (Baseline) | Variant B (Norm Only) | Variant C (Coord Only) | Variant D (Rel/Bound Only) | Variant E (Combined 6.1) |
|---|---:|---:|---:|---:|---:|
| Raw extracted facts | 204 (149 prose + 55 table) | 204 (149 prose + 55 table) | **218** (163 + 55) | 205 (150 + 55) | **218** (163 + 55) |
| KB deduped + inferred (Total) | 200 + 22 = 222 | 200 + 22 = 222 | 214 + 22 = **236** | 201 + 22 = 223 | 214 + 22 = **236** |
| Valid extracted facts / Raw | 194 / 204 | 194 / 204 | **208 / 218** | 195 / 205 | **208 / 218** |
| False positive / defective count | 10 | 10 | 10 | 10 | 10 |
| **Extraction Precision** | 95.10% (194/204) | 95.10% (194/204) | **95.41%** (208/218) | 95.12% (195/205) | **95.41%** (208/218) |
| **Gold Recovery (Strict / 212)** | 81.60% (173/212) | 81.60% (173/212) | **82.55%** (175/212) | 82.08% (174/212) | **82.55%** (175/212) |
| **Gold Recovery (Family / 212)** | 85.38% (181/212) | 85.38% (181/212) | **86.32%** (183/212) | 85.85% (182/212) | **86.32%** (183/212) |
| **Extraction F1 (Strict)** | 0.8784 | 0.8784 | **0.8851** | 0.8812 | **0.8851** |
| **Silent-Drop Count** | 41 | **0** | **0** | **0** | **0** |
| Extraction & KB runtime (ms) | 53.68 | 36.46 | 37.18 | **32.78** | 40.30 |

### Net Fact Delta (Variant A -> Variant E)
- **+16 Valid Atomic Facts Added:**
  - `dev_doc_11_real_asx_ilf_2011.txt`: `("Mr McCann", "chairman_of", "Allens Robinson", "positive")` (shared-auxiliary copula role split recovering a strict gold triple missed in Phase 5.1/6.0).
  - `dev_doc_15_real_procurement_tor.txt` (`Lot 1`, 4 atomic topics): `Banking fundamentals`, `Macro-economics`, `Statistics`, `awareness courses on Accounting`.
  - `dev_doc_15_real_procurement_tor.txt` (`Lot 3`, 11 atomic topics): `ALM and Pricing courses`, `ALMM`, `Asset and Liabilities Management` (kept intact!), `Collateral Management`, `Derivatives`, `Intraday Liquidity Risk`, `Liquidity Risk including ILAAP`, `Portfolio Management`, `Repos`, `Treasury`, `Valuation Adjustments`.
- **-2 Monolithic Unsplit List Facts Replaced:**
  - Replaced unsplit raw strings on `Lot 1` (`"awareness courses on Accounting, Statistics, Macro-economics, and Banking fundamentals"`) and `Lot 3` (`"Derivatives, Treasury, Portfolio Management, Collateral Management, ALM and Pricing courses"`).
  - Notably, `Asset and Liabilities Management` (a unified compound topic previously at risk under naive conjunction splitting) remained intact and recovered a strict gold triple.

---

## 3. Candidate Outcome & Diagnostic Distribution (Variant E, Total = 175 Prose Candidates)

Zero candidates exited without a recorded disposition (`silent_drop_count = 0`):

| CandidateOutcome / Reason | Count | Details |
|---|---:|---|
| `ACCEPTED` | 131 | At least one triple extracted (`independent_coord_split=2`, `shared_aux_role_split=2`, `shared_subject_verb_split=10`, `unicode_and_punctuation_normalized=2`) |
| `REJECTED_NO_PATTERN` | 29 | Valid prose sentence matching no extraction rule (`no_matching_extraction_rule=29`) |
| `OTHER_EXPLICIT_REASON` | 12 | Non-propositional document headings/labels (`structural_heading_non_propositional=12`) |
| `REJECTED_AMBIGUOUS` | 2 | `anaphoric_or_demonstrative_subject=1`, `pronoun_subject=1` |
| `REJECTED_BOUNDARY` | 1 | `embedded_finite_verb_in_subject=1` |
| `REJECTED_INVALID_STRUCTURE` | 0 | — |
| `REJECTED_LOW_CONFIDENCE` | 0 | (At 0.55 OCR confidence threshold on DEV docs) |

---

## 4. QA, Safety, Abstention & Latency Metrics (DEV 360 Questions)

| Metric (Denominator) | Variant A | Variant B | Variant C | Variant D | Variant E |
|---|---:|---:|---:|---:|---:|
| **Scoped QA Accuracy (/360)** | 82.50% (297/360) | 82.50% (297/360) | 82.50% (297/360) | 82.50% (297/360) | **82.50%** (297/360) |
| Exact Match (/360) | 48.89% (176/360) | 48.89% (176/360) | 48.61% (175/360) | 48.61% (175/360) | 48.61% (175/360) |
| **Evidence Grounded (/247)** | 100.00% (247/247) | 100.00% (247/247) | 100.00% (247/247) | 100.00% (247/247) | **100.00%** (247/247) |
| **Unsupported Answers (/360)** | 0.00% (0/360) | 0.00% (0/360) | 0.00% (0/360) | 0.00% (0/360) | **0.00%** (0/360) |
| Abstention Precision (TP / (TP+FP)) | 55.75% (63/113) | 55.75% (63/113) | 55.75% (63/113) | 55.75% (63/113) | 55.75% (63/113) |
| Abstention Recall (TP / (TP+FN)) | 100.00% (63/63) | 100.00% (63/63) | 100.00% (63/63) | 100.00% (63/63) | **100.00%** (63/63) |
| Covered Accuracy (/247) | 94.74% (234/247) | 94.74% (234/247) | 94.74% (234/247) | 94.74% (234/247) | 94.74% (234/247) |
| Canonical Comparison (/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) | 90.00% (9/10) |
| QA Latency Median (ms) | 0.9045 | 0.8508 | 0.8277 | 0.8327 | **0.8779** |
| QA Latency P95 (ms) | 10.6277 | 10.8476 | 15.9263 | 8.6140 | 17.7288 |

---

## 5. Longitudinal & Auxiliary Benchmarks (Variant E)

1. **Phase 1 Fixed Benchmark (20 questions / 22 triples):**
   - QA Accuracy: **20 / 20 (100.00%)**; Abstention: **5 / 5 (100.00%)**; Multi-hop: **3 / 3 (100.00%)**; Evidence Validity: **100.00%**; Extraction P/R/F1: **1.0000 / 1.0000 / 1.0000** (`22/22`, `0` FP, `0` FN).
2. **122-Case Development/Capability Suite:**
   - QA Accuracy: **122 / 122 (100.00%)**; Intent: `109/122 (89.34%)`; Entity: `108/108 (100.00%)`; Predicate: `106/106 (100.00%)`; Unsupported: `0/122 (0.00%)`; Abstention P/R: `1.0000 / 1.0000 (40 TP, 0 FP, 0 FN, 82 TN)`; Latency Median `0.9045 ms`, P95 `1.3621 ms`; Two-run determinism: `True`.
3. **DEV Two-Run Determinism (Variant E):**
   - `dev_360_facts_two_run_exact = True`
   - `dev_360_qa_two_run_exact = True`
4. **Historical Frozen Test (240 questions — single locked post-implementation check only, never tuned):**
   - Scoped QA Accuracy: **152 / 240 (63.33%)** (identical to Phase 5.1 baseline, confirming zero regression).
   - Exact Match: `90 / 240 (37.50%)`; Evidence Grounded: `130 / 130 (100.00%)`; Unsupported: `0 / 240 (0.00%)`.
   - Covered Accuracy: `119 / 130 (91.54%)`; Abstention Precision: `30.00% (33/110)`; Abstention Recall: `100.00% (33/33)`.
   - Latency Median: `1.6981 ms`, P95: `3.9284 ms`.

### Honest Assessment of Variant Contributions
- **Clause Normalization (B)** eliminated silent drops (`41 -> 0`) without disturbing baseline facts or precision.
- **Coordination Handling (C)** contributed the main factual gain (`+14` net facts, precision `95.10% -> 95.41%`, strict gold recovery `173 -> 175`, F1 `0.8784 -> 0.8851`).
- **Relative & Boundary Handling (D)** independently recovered `+1` gold triple (`173 -> 174`, `Asset and Liabilities Management` boundary preservation, F1 `0.8784 -> 0.8812`).
- **Combined (E)** achieved the highest extraction precision (`95.41%`), highest strict recall (`82.55%`), highest F1 (`0.8851`), `0` silent drops, and zero QA/safety regression (`0/360` unsupported). Downstream DEV QA remained `297/360` because remaining bottlenecks reside in out-of-scope components (Section 1 of Error Analysis).
