# Phase 5.1 Capability & Independent Validation Protocol (`Part C`)

**Project:** AI-Based Document Question Answering System  
**Date:** 2026-12-12  
**Locked Application Verified SHA-256:** `True` across all `15` `app/*.py` files (`docs/PHASE5_1_CORRECTIVE_RESULTS.json`)

---

## 1. Classification of Historical Datasets Under Audit Criteria (`Part C1–C2`)

| Dataset | Role & Usage History | Official Honest Classification | Disposition |
|---|---|---|---|
| [phase5_1_capability_suite.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/phase5_1_capability_suite.json) (`122` cases) | Evaluated iteratively during Phase 5.1 development (`70/122 -> 112/122 -> 122/122`) to diagnose parser, unit conversion, and scalar conflict defects. | **Development / Capability Regression Dataset** *(NOT an independent blind validation test)* | Preserved untouched (`122/122`, `0` unsupported) as permanent regression gate. |
| [dev_questions.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/expanded_qa_benchmark_v2/dev_questions.json) (`360` questions) | Used for Phase 5 and Phase 5.1 failure diagnosis, cue design, and scoping verification. | **Development Corpus** | Preserved untouched (`297/360 = 82.50%` scoped, `292/360 = 81.11%` global). |
| [frozen_test_questions.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/expanded_qa_benchmark_v2/frozen_test_questions.json) (`240` questions) | Previously evaluated during Phase 5 & Phase 5.1; re-run post-lock strictly for aggregate denominator/scoping reconciliation. | **Previously Evaluated Historical Holdout** *(NOT a fresh blind test)* | Preserved untouched; aggregate reconciled separately (`152/240 = 63.33%` scoped, `3/10` canonical comparison, `0` unsupported). |

---

## 2. Post-Lock Controlled Verification Protocol (`Part C3`)

To establish a post-lock check without tuning against it:

1. **Implementation Lock:** Passed `58/58` tests cleanly; recorded SHA-256 hashes for all `15` modules in `app/`.
2. **Post-Lock Dataset Construction:** Authored `100` fresh cases across `5` completely new synthetic domains (`offshore_wind_grid`, `pharma_gmp_coldchain`, `railway_signal_telemetry`, `municipal_water_treatment`, `optical_interferometer_array`; `60` triples) stored in [phase5_1_independent_validation.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/phase5_1_independent_validation.json), `10` cases in each of `10` categories.
3. **Dataset Integrity & Hash:**
   - **SHA-256:** `0565dfc8cbe39b8bdec9c6ffa8cd9da824bb8439ee480435d96ab3f35842b22c`
   - **Leakage Audit:** `0` duplicate questions inside the `100` cases, `0` entity overlaps with prior suites, `3` generic interrogative phrasing overlaps (`Which equipment model has the highest/lowest power rating?`, `What evidence supports this answer?`).
4. **Single Locked Execution:** Evaluated once post-lock via `locked_app_sha256_verified_identical = true`. No application edits were performed afterward regardless of score.

---

## 3. Single-Agent Blinding Limitation Disclosure (`Part C3` Requirement)

> Because [phase5_1_independent_validation.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/phase5_1_independent_validation.json) was authored by the same AI engineering session that implemented the corrective fixes, true **third-party human-team blindness cannot be claimed** in this environment. It is therefore reported conservatively as a **Post-Lock Controlled Verification Set** rather than an externally blinded third-party benchmark. Even under this conservative condition, running once strictly post-lock exposed **3 real un-tuned parser limitations** cleanly reported below rather than masked.

---

## 4. Post-Lock Verification Results (`docs/PHASE5_1_INDEPENDENT_VALIDATION_RESULTS.json`)

- **Overall Score:** **`97 / 100` (`97.00%`)**, **`0 / 100` unsupported answers**
- **Evidence-Grounded Rate:** **`100.00% (59 / 59)`**
- **Standard Abstention Metrics:** `TP=38, FP=3, FN=0, TN=59` -> `Precision=92.68%`, `Recall=100.00%`, `Specificity=95.16%`, `F1=96.20%`, `Coverage=59.00%`, `Covered Accuracy=100.00% (59/59)`
- **Latency:** Median **`3.0192 ms`**, P95 **`5.0974 ms`**
- **Category Breakdown:** `single_hop 10/10`, `multi_hop 10/10`, `quantitative 10/10`, `comparison 10/10`, `temporal 10/10`, `conflict 10/10`, `missing_info 10/10`, `insufficient_evidence 10/10`, `ambiguity 9/10`, `negation 8/10`.

### Honest Post-Lock Failures (`3 / 100`, No Post-Hoc Edits Applied)
1. **`IV-NG-03`** (`"What actions are not permitted near high-voltage offshore nacelles?"`): `verify_negation` matched `subj_keys` only, missing object-positioned anchors in negative triples (`insufficient_evidence`).
2. **`IV-NG-10`** (`"Are cardboard shipping cartons prohibited by cleanroom technicians?"`): Passive `"X prohibited by Y"` did not invert against active `prohibits(Y, X)` (`insufficient_evidence`).
3. **`IV-AM-10`** (`"What is the lead time when querying Chlorine?"`): Trailing `"when querying <Term>"` strips ambiguous matches (`len > 1`), leaving unambiguous single matches (`Chlorine Dosing Unit`) attached to the attribute string (`missing_entity`).
