# Phase 6 Staged Implementation Roadmap (`Part F`)

**Project:** AI-Based Document Question Answering System  
**Precondition Before Starting Stage 6.0:** Explicit human approval + optional external validation baseline execution on `phase-5.1-corrective-accepted`.  
**Execution Rule:** Stages execute strictly sequentially (`6.0 -> 6.7`). No stage begins until previous stage tests & metrics pass.

---

### Stage 6.0 — Extraction Error Audit & DEV Triple Ground-Truth Annotation
- **Objective:** Build an audited gold triple set across the `15` DEV documents (`dev_doc_01`..`15`) and trace every remaining `DEV` false abstention (`FP=50`) to its exact upstream extraction stage.
- **Files Changed:** `data/phase6_dev_extraction_gold.json` (new), `scripts/audit_phase6_extraction.py` (new; **zero edits to `app/`**).
- **Dependencies:** Accepted checkpoint `phase-5.1-corrective-accepted`.
- **Tasks:** Annotate DEV prose/table gold triples; log all currently silent unmatched clauses; categorize misses (`subordinate`, `passive`, `boundary_trim`, `section_header`, `table_layout`, `ocr_noise`).
- **Tests / Metrics:** Annotation consistency audit + Baseline `A` extraction P/R/F1 recorded.
- **Acceptance Threshold:** `100%` of `dev_doc_01..15` audited with reproducible triple P/R/F1 script.
- **Deliverables:** `docs/PHASE6_EXTRACTION_AUDIT_REPORT.md`, `data/phase6_dev_extraction_gold.json`.
- **Rollback Checkpoint:** Tag `phase-5.1-corrective-accepted`.
- **Risks:** Overfitting regexes directly to individual DEV wording rather than general grammatical classes.

---

### Stage 6.1 — Sentence, Clause, Framing & List-Item Understanding
- **Objective:** Replace brittle single-clause truncation with general deterministic framing removal, subordinate-clause rescue, and list-item-to-heading binding.
- **Files Likely Changed:** `app/ingestion.py`, `app/extractor.py`, `tests/test_symbolic_qa.py`.
- **Dependencies:** Stage 6.0 audit.
- **Tasks:** Implement `_strip_framing_to_metadata()` (years/locations/sources retained cleanly rather than aborted by `_SUBORD_OPENER_RE`), modular finite-state clause splitter, and `List-item` inheritance under introductory stems.
- **Tests:** Targeted unit tests for framing qualifiers, semi-colon/coordinated clauses, and list binding; all `58` baseline tests passing.
- **Metrics:** DEV extraction recall + QA accuracy on `Ablation B` vs Baseline `A`.
- **Acceptance Threshold:** `0` unsupported answers; Extraction F1 strictly $\ge$ Baseline `A`; `58/58` + new tests passing.
- **Deliverables:** Updated `ingestion.py`/`extractor.py` + Ablation `B` metrics.
- **Rollback Checkpoint:** Git tag `phase-6.0-audit`.
- **Risks:** Over-splitting compound entity names containing internal `"and"` (e.g., `"Audit and Risk Committee"`).

---

### Stage 6.2 — Entity, Predicate, Passive-Voice & Negation Scope
- **Objective:** Implement deterministic passive-to-active relation normalization, `NegEx`-style negation windowing, and shallow `NP`/`VG` boundary guards (fixing `IV-NG-03` & `IV-NG-10` class limitations alongside DEV prose misses).
- **Files Likely Changed:** `app/extractor.py`, `app/reasoning.py` (if object-anchored negation lookup justified), `app/question_processor.py`, `app/predicate_registry.py`, `tests/`.
- **Dependencies:** Stage 6.1.
- **Tasks:** Canonical passive transformer (`NP1 be V_pp by NP2`), windowed pseudo-negation & scope termination (`NegEx` adaptation), relative-clause tail trimming replacing hard `o_words > 15` cliff rejection.
- **Tests:** Passive negation/affirmative symmetry tests, pseudo-negation (`"not only"`), and long-object boundary trimming tests.
- **Metrics:** Passive & negation extraction F1; `Ablation C` DEV scores.
- **Acceptance Threshold:** Higher extraction recall without drop in triple precision $\ge 0.92$; `0` positive leakage from negated facts.
- **Deliverables:** Passive/Negation extractor modules + Ablation `C` report.
- **Rollback Checkpoint:** Tag `phase-6.1-clauses`.
- **Risks:** Past participles functioning as adjectives (`"insulated coil"`) falsely triggering passive agent extraction.

---

### Stage 6.3 — Layout-Gated Table, Key-Value & Unit Understanding
- **Objective:** Connect ResNet-18 `visual_region_class` outputs (`Table`, `Section-header`, `Title`, `Caption`, `List-item`, `Paragraph`) to extraction routing, expand 2-column key-value/multi-header table extraction, and normalize inline units at extraction time.
- **Files Likely Changed:** `app/pipeline.py`, `app/extractor.py`, `app/ocr_extractor.py`, `tests/`.
- **Dependencies:** Stage 6.2.
- **Tasks:** Wire `DocumentSegment.visual_region_class` into extractor dispatch (with fallback on low visual confidence `< 0.55`); support transposed 2-col K-V tables & unit-in-header parsing (`Torr`, `kW`, `L/s`, `weeks`, `%`); normalize numeric spans during extraction.
- **Tests:** Transposed K-V PDF/DOCX tables, noisy scan numeric token repair, low visual confidence safe fallback.
- **Metrics:** Table cell extraction F1; DEV `scanned` & `table` accuracy (`Ablation D`).
- **Acceptance Threshold:** Table extraction F1 improves vs `Baseline A`; low visual confidence never crashes or degrades text fallback.
- **Deliverables:** Layout-gated & K-V table extraction + Ablation `D` results.
- **Rollback Checkpoint:** Tag `phase-6.2-relations`.
- **Risks:** Misclassified image crops causing ResNet-18 layout tags to route prose paragraphs into table heuristics — mitigated via confidence gating (`< 0.55` -> plain prose default).

---

### Stage 6.4 — Temporal Bounds & Section/Pronoun Context Resolution
- **Objective:** Bind prepositional temporal spans (`prior to YYYY`, `as at DD Month YYYY`) cleanly to extracted facts and allow bounded cross-sentence/section-header entity resolution under strict ambiguity guards.
- **Files Likely Changed:** `app/extractor.py`, `app/knowledge_base.py`, `tests/`.
- **Dependencies:** Stage 6.3.
- **Tasks:** Active section entity stack (`Section-header` -> sub-paragraphs); unique-antecedent-only pronoun/definite-NP binding (`"The observatory"` / `"It"` resolves ONLY if `len(candidates) == 1`, else abstains/logs `uncertain_reference`).
- **Tests:** Cross-sentence unique resolution vs two-entity ambiguous pronoun abstention (`0` hallucinated bindings!).
- **Metrics:** Temporal validity F1 + coreference precision (`Ablation E`).
- **Acceptance Threshold:** Coreference precision $\ge 95\%$ on DEV; `0` false conflict or wrong-entity merges.
- **Deliverables:** Section/Temporal tracker + Ablation `E` results.
- **Rollback Checkpoint:** Tag `phase-6.3-tables`.
- **Risks:** Wrong pronoun binding corrupting multi-hop chains — mitigated by enforcing strict uniqueness within active section scope.

---

### Stage 6.5 — Schema Validation, Empirical Confidence Calibration & Rejection Telemetry
- **Objective:** Implement `FactValidator` (`PredicateSpec.value_type` checks), replace uncalibrated `rule * ocr` multiplication with DEV-calibrated score binning/isotonic lookup (`Zadrozny & Elkan 2002`), and emit explicit reject/uncertain audit telemetry.
- **Files Likely Changed:** `app/models.py`, `app/extractor.py`, `app/pipeline.py`, `scripts/calibrate_phase6_confidence.py`, `tests/`.
- **Dependencies:** Stage 6.4.
- **Tasks:** Multi-factor reliability vector `{ocr, layout, entity_mode, calibrated_conf, validation_status}`; threshold calibration strictly on DEV; quarantine uncertain extracted triples cleanly from positive reasoning.
- **Tests:** Malformed year/numeric schema rejection, uncertain OCR band quarantining, audit telemetry API schema check.
- **Metrics:** Expected Calibration Error (ECE) on DEV; precision/recall trade-off across confidence cutoffs.
- **Acceptance Threshold:** `ECE` reduced vs naive baseline multiplication; `0` schema-invalid triples entering KB.
- **Deliverables:** Confidence calibration manifest + audit API fields.
- **Rollback Checkpoint:** Tag `phase-6.4-temporal`.
- **Risks:** Over-quarantining valid DEV facts due to overly tight `τ_accept`.

---

### Stage 6.6 — Integrated Evaluation & Full Ablation Study
- **Objective:** Lock Phase 6 `app/`, execute full Ablations `A–F` on Phase 1 (`20`), 122-suite, DEV (`360`), reproducibility 2-run check, single historical Frozen run (`240`, no tuning!), and submit locked system for **Independent External Validation (`200` unseen questions)**.
- **Files Changed:** `scripts/evaluate_phase6.py`, `docs/PHASE6_RESULTS.json`.
- **Dependencies:** Stages 6.1–6.5 locked cleanly.
- **Tests & Thresholds:** `100%` pass on all unit & regression tests; reproducible 2-run determinism = `True`; `0` unsupported answers on DEV, regression, and external blind set.
- **Rollback Checkpoint:** Tag `phase-6.5-calibration`.

---

### Stage 6.7 — Final Verification, Academic Reporting & Acceptance Tag
- **Objective:** Document full ablation deltas, extraction P/R/F1, external blind test results, updated IEEE research paper metrics, and tag `phase-6-extraction-v2`.
- **Deliverables:** `docs/PHASE6_FINAL_REPORT.md`, updated IEEE report draft, clean committed Git checkpoint.
