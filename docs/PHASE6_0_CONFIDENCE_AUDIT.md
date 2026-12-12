# Phase 6.0 Confidence, Evidence Completeness & Quarantine Audit (`Part 5.6`)

**Project:** AI-Based Document Question Answering System  
**Anchor Checkpoint:** `e3c844c5128cfc44be189aeddab5cfd0515d818d` (`phase-5.1-corrective-accepted`)  
**Source Data:** [PHASE6_0_BASELINE_RESULTS.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_BASELINE_RESULTS.json) (`confidence_audit`), [extractor.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/extractor.py), [reasoning.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/reasoning.py)

---

## 1. Empirical Audit of Existing Confidence Scoring

Current score computation in [extractor.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/extractor.py#L1128) is purely heuristic:
- **Prose / Special rules:** `confidence = round(min(1.0, max(0.0, rule.reliability * ocr_mult)), 4)`, where `rule.reliability` is a hand-authored scalar constant in `[0.90, 0.96]`, and `ocr_mult` is the segment-average RapidOCR score if `ocr_extracted=True` else `1.0`.
- **Tables (`EXT_TABLE_CELL`):** Hardcoded `0.96` (`extractor.py:1224`), ignoring scanned-table confidence or numeric format validity.
- **Inferred Facts (`INF0001..INF0022`):** Defaults to `Fact.confidence = 1.0` (`reasoning.py:138-156`) instead of inheriting minimum premise confidence — **higher confidence (`1.0000`) than any extracted premise (`0.90–0.96`)!**

### Measured Score Distribution Across `204` DEV Raw Facts & `22` Inferred Facts

| Group / Metric | Count | Min | Max | Mean | Distinct Values | Audit Finding |
|---|---:|---:|---:|---:|---:|---|
| **Digital Text Facts (`TXT/DOCX/PDF`)** | `193` | `0.9000` | `0.9600` | `0.9393` | `7` | Arbitrary hand-tuned constants (`0.90`, `0.91`, `0.92`, `0.93`, `0.94`, `0.95`, `0.96`) |
| **Scanned OCR Facts (`dev_doc_08/09`)** | `11` | `0.8133` | `0.9000` | `0.8620` | `11` | `rule.reliability * segment.ocr_confidence` (e.g., `0.96 * 0.9375 = 0.9000`) |
| **Confidence Band `0.95 – 1.00`** | `84` | — | — | — | — | Entirely digital tables (`55`) + high-priority digital rules (`29`) |
| **Confidence Band `0.90 – 0.9499`** | `110` | — | — | — | — | Digital prose rules + `dev_doc_08` `0.90` fact |
| **Confidence Band `0.80 – 0.8999`** | `10` | — | — | — | — | Remaining `10` scanned OCR DEV facts |
| **Quarantined (`< 0.55` OCR)** | `0` | — | — | — | — | No DEV scan line fell below `0.55` (`min line conf = 0.8603` on footer, `0.8937` on body) |
| **Inferred Forward Chaining (`INF*`)** | `22` | `1.0000` | `1.0000` | `1.0000` | `1` | **Anomaly:** Inferred derived edges receive `1.0` instead of `<= min(premises)`! |

---

## 2. Calibration Assessment & Signal Decomposition

**Are existing scores calibrated probabilities?** **No.**
1. `EXT_NEG_PERMITTED` has hand-assigned `reliability = 0.93`, yet exhibits **`0%` strict direction/predicate validity (`0 / 2`)** on `dev_doc_12` due to reversed subject/predicate alignment.
2. `EXT_ALLOCATES_1` (`0.92`), `EXT_COVERS_1` (`0.91`), and `EXT_DECEASED_DATE` (`0.93`) share high heuristic constants while bundling multi-item objects or duplicating partial day-month temporal bounds.
3. Conversely, `EXT_TABLE_CELL` and `EXT_IS_A_2` (`0.90`) demonstrate `100%` factual accuracy on DEV digital sources despite scoring lower (`0.90` vs `0.93`) than `EXT_NEG_PERMITTED`.

### Required Separation of Orthogonal Reliability Factors (For Phase 6.5)
Phase 6.5 must decouple the single scalar into **7 inspectable fields** (and refrain from calling raw heuristics "probabilities" until binned/calibrated on DEV gold triples via `Zadrozny & Elkan 2002`):
1. `ocr_confidence` (`1.0` for digital; minimum line-token confidence across aligned OCR span for scans)
2. `layout_confidence` (ResNet-18 region probability when layout routing applies)
3. `entity_resolution_confidence` (`1.0` literal vs alias vs `<= 0.85` bounded carry-over vs `0.0` ambiguous)
4. `predicate_confidence` (normalized registry/header alignment status)
5. `relation_rule_precision` (DEV leave-one-doc-out empirical precision by rule family with Laplace smoothing)
6. `evidence_completeness` (`span_contained & doc_id & location & source_sentence & rule_id`)
7. `validation_status` (`ACCEPT | UNCERTAIN | REJECT`, verified by deterministic `FactValidator` against `PredicateSpec.value_type`)

---

## 3. Locked Policy Recommendation for `UNCERTAIN` Facts *(Deferred to Phase 6.5 — NOT Implemented Here)*

- **Strict Positive-Assertion Quarantine:** Any candidate triple receiving `validation_status == "UNCERTAIN"` (e.g., `ocr_confidence in [0.45, 0.55)`, borderline type warning `WARN`, or non-literal anaphoric resolution failure) **MUST NOT enter the active positive KG reasoning pool** (`run_forward_chaining()`, `backward_chain()`, quantitative aggregation, or `AnswerGenerator` direct claims).
- **Transparent Diagnostic Exposure:** Expose quarantined `UNCERTAIN` candidates via `extract_audit` telemetry / KB inspection endpoints explicitly flagged `"status": "uncertain_quarantined"` with the failing signal reason so human reviewers can inspect missed low-confidence OCR spans without violating the **`0` unsupported answers** invariant.
- **Inferred Confidence Bound Fix:** Forward chaining (`_make_inferred_fact()`) must propagate `confidence = min(premise1.confidence, premise2.confidence)` rather than defaulting to `1.0`.
