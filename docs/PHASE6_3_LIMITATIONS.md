# Phase 6.3 System Limitations & Caveats

**Project:** AI-Based Document Question Answering System  
**Phase:** 6.3 — Integrated System Completion

---

## 1. Visual Layout Classifier Scope
- The active ResNet-18 checkpoint (`models/visual_classifier.pt`) supports **5 DocLayNet visual classes** (`Paragraph/Text`, `Heading/Title`, `Table`, `Figure/Image`, `List/Structured Block`) plus low-confidence fallback (`0.55`). It was **not** retrained on the 9-class Phase 2 expanded dataset during Phase 6.3.

## 2. Uncalibrated Heuristic Confidence Caveats
- All confidence scores (`Fact.confidence`, inferred confidence `<= 0.90 * min(premise.confidence)`, and `AnswerResult.confidence`) are **deterministic heuristic scores** combining rule reliability priors, OCR confidence attenuation, and chained premise minima.
- They are **not** statistically calibrated empirical probabilities and must never be reported as calibrated posteriors (`confidence_note` explicitly states this limitation).

## 3. Compute Hardware (CUDA Untested)
- Verified execution environment is **CPU-only** (`device="cpu"`, `torch 2.15.0+cpu`, `cuda_available=False`). CUDA GPU acceleration paths exist in `app/visual_document_classifier.py` but remain **untested** on physical NVIDIA hardware.

## 4. Validation Independence & Known Benchmark Artifacts
- **Independent External Precision / QA Evaluation:** Remains **`NOT INDEPENDENTLY MEASURED`** (blind external evaluation is scheduled post-Phase 6.3 per `INDEPENDENT_EXTERNAL_VALIDATION_PROTOCOL.md`).
- **122-Case Capability Suite (`122/122`):** Internally authored during Phase 5.1; functions solely as a deterministic regression suite.
- **`V2-DEV-0253` Annotation Anomaly:** Preserved unmodified in `dev_questions.json` (`expected_answer="AUD-2025-MC09"`, `expected_answerable=false`). Requires independent human adjudication rather than local label alteration.

## 5. Technical Extraction, OCR & Query Boundaries
- **Deferred 10 Phase 6.0/6.1 Backlog Cases:** Cross-sentence anaphora (`"They"`, `"These"`), unstated cross-sentence years (`Ervin Graf` `"20 July"` without `"2002"`), and complex nominalized dense handbook clauses remain intentionally deferred.
- **Inherited Phase 5.1 Question Parser Gaps:** Object-anchored negation phrasing (`"not permitted"`) and `"when querying [term]"` ambiguity remain outside Phase 6.3 modification scope.
- **Scanned / Multi-Doc / Frozen Coverage:** Degraded noisy OCR scans (`10/20` DEV `scanned`, `8/18` Frozen `scanned`) and unseen frozen quantitative/table phrasing (`152/240 = 63.33%` overall Frozen; `3/10` canonical comparison; `19/40` Frozen `table`) remain bounded by OCR recognition fidelity and deterministic grammar template coverage.
- **UI Verification Scope in Phase 6.3:** Frontend HTML/JS/API integration (`renderAnswerCard`, conflict banners, heuristic confidence rendering) was verified via FastAPI `TestClient` API assertions and asset verification rather than re-running interactive headless browser visual inspection after these minimal additive JS text edits.
