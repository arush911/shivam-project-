# Phase 5.1 Freeze, Known Limitations, and Handover Document

**Project:** AI-Based Document Question Answering System  
**Frozen Checkpoint:** `phase-5.1-corrective-accepted` (`e3c844c5128cfc44be189aeddab5cfd0515d818d` / tag `5a9a8fe8f10d130cfa11aac5fb5d12f96c1692ea`)  
**Status:** `PHASE_5_1_ACCEPTED_WITH_LIMITATIONS`

---

## 1. Frozen Baseline Summary (`app/` Untouched)

All verified metrics from the frozen `e3c844c5128cfc44be189aeddab5cfd0515d818d` checkpoint ([PHASE5_1_CORRECTIVE_RESULTS.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE5_1_CORRECTIVE_RESULTS.json), [PHASE5_1_INDEPENDENT_VALIDATION_RESULTS.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE5_1_INDEPENDENT_VALIDATION_RESULTS.json)):

- **Automated Tests:** `58 / 58` passing (`40.85s`).
- **Phase 1 Fixed Regression (`20`):** `20 / 20 (100.00%)`, extraction F1 = `1.0`.
- **Phase 5 Controlled Suite (`23`):** `22 / 23 (95.65%)`, `0` unsupported (`CAP-14` safely abstains without hardcoded `"30 June 2011"` cutoff).
- **122-Case Regression Suite:** `122 / 122 (100.00%)`, `0 / 122` unsupported (reproducible `True` across 2 runs).
- **DEV Scoped QA (`doc_ids[0]`, `360`):** `297 / 360 (82.50%)`, canonical comparison `$C_{\text{DEV-10}}$` = `9 / 10 (90.00%)`, `0 / 360` unsupported, standard abstention `Precision = 55.75%`, `Recall = 100.00%`, `Specificity = 83.16%`, `Covered Accuracy = 94.74% (234/247)`.
- **DEV Global QA (`360`):** `292 / 360 (81.11%)`, canonical comparison `8 / 10 (80.00%)`, `0 / 360` unsupported.
- **Historical Frozen Scoped QA (`240` — prior holdout, reconciled aggregate only):** `152 / 240 (63.33%)`, canonical comparison `$C_{\text{TEST-10}}$` = `3 / 10 (30.00%)`, `0 / 240` unsupported (`Coverage = 54.17%`, `Covered Accuracy = 91.54% (119/130)`).
- **Post-Lock Internally Authored Verification (`100`):** `97 / 100 (97.00%)`, `0 / 100` unsupported, covered accuracy `100.00% (59/59)`, abstention `Precision = 92.68%`, `Recall = 100.00%`, `Specificity = 95.16%`.

---

## 2. Explicit Classification for Project Handover

### A. Resolved Problems (Verified in `phase-5.1-corrective-accepted`)
1. **Metric & Denominator Reconciliation:** Circular `parsed.intent == "comparison"` denominators reconciled cleanly onto fixed canonical IDs (`$C_{\text{DEV-10}}$` and `$C_{\text{TEST-10}}$`); `doc_ids[0]` single-document scoping bug fixed; swapped `abs_fp`/`abs_fn` in legacy reporting corrected cleanly.
2. **Unified Execution Dispatch:** Duplicate/orphaned `reason_comparison_or_quantitative` method unified as a direct delegation to `reason_quantitative_and_comparison` (proven single call via `patch.object`).
3. **Physical Dimensionality & Unit Conversions:** Convertible units (`power`, `length`, `duration_days`, `duration_sec`, `mass`, `flow_rate`, `angular_velocity`, `force`, `percentage`) compute cleanly while cross-dimension arithmetic/comparison is deterministically blocked.
4. **Hardcoded Date Removal & Zero Preservation:** `"30 June 2011"` cutoff removed cleanly; explicit `"0"` / `"0 tonnes"` preserved; `"30 June 2011"` date nodes excluded from person-entity comparison lists (`V2-DEV-0289`).
5. **Structured Abstention Reasons & Answer States:** Added `abstention_reason` (`12` codes) and `answer_state` (`fully_answerable`, `ambiguous`, `conflicting`, `insufficient_evidence`, etc.) without breaking API backward compatibility.

### B. Known Limitations (`7` Mandatory Disclosures)
1. **Non-Blind Single-Agent Post-Lock Suite:** The `100`-case validation set was authored within the same engineering session as the corrective code; it is **not** third-party blind validation.
2. **122-Case Regression Classification:** The `122`-case Phase 5.1 capability suite was used iteratively during development (`70/122 -> 122/122`) and is strictly a **development/regression dataset**.
3. **Prior Exposure of Historical Frozen Holdout:** `frozen_test_questions.json` (`240`) had already been evaluated in Phase 5 and Phase 5.1; it cannot serve as a fresh unseen benchmark.
4. **Conservative Abstention Precision (`DEV 55.75%`, `Frozen 30.00%`):** Many answerable questions still abstain safely (`50` DEV `FP`, `77` Frozen `FP`) to uphold `0` unsupported answers.
5. **Upstream Phase 4 Extraction Bottleneck:** Missing facts in dense prose, OSHA thresholds (`V2-DEV-0143/0144/0145`), noisy OCR (`V2-DEV-0055/0092/0093`), and unseen table/multi-clause prose (`scanned`, `multi_doc`, frozen `table`/`quantitative`) prevent downstream symbolic reasoning from answering.
6. **Three Documented Symbolic Parser Limitations (Exposed Post-Lock):**
   - *Object-anchored negation:* `"What actions are not permitted near <Object>?"` (`IV-NG-03`) searches negative triples by `subject` only rather than also matching `object`.
   - *Passive-voice prohibition:* `"Are <Obj> prohibited by <Subj>?"` (`IV-NG-10`) does not invert passive roles against active `prohibits(Subj, Obj)` triples.
   - *Unambiguous `"when querying <Term>"`:* (`IV-AM-10`) Section 2b strips/checks ambiguity only when `>=2` matches exist, leaving single-match suffixes inside unmapped attribute strings.
7. **Untested Hardware Acceleration:** ResNet-18 visual classification ran exclusively on `cpu`; **CUDA execution remains untested** in this environment.

### C. Unverified Claims (Deferred Out of Scope)
- **Broad third-party human generalization:** Requires an independent external human evaluator following [INDEPENDENT_EXTERNAL_VALIDATION_PROTOCOL.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/INDEPENDENT_EXTERNAL_VALIDATION_PROTOCOL.md).
- **Large-scale OCR robustness across varied scanner degradations & multi-column PDF tables:** Deferred to Phase 6 upstream extraction improvements and external test corpus.

### D. Future Research Opportunities (Phase 6)
- Staged deterministic extraction architecture linking visual layout (`DocumentSegment.visual_region_class`) to header-cell table binding, shallow clause/passive-voice normalization, finite-state negation scoping, and calibrated extraction confidence (`docs/PHASE6_*.md`).
