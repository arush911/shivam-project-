# Phase 3 Final Verification Report

**Verified Tag & Commit Hash:** `phase-3-ocr-ingestion` -> `408212114e4cd15b48d9beaf8d4cc58259859ff1`  
**Audit Date:** 2026-12-11  

---

## 1. Dataset Isolation, Tagging & Non-Contamination Verification
- `git rev-parse phase-3-ocr-ingestion HEAD` confirmed identical hash `408212114e4cd15b48d9beaf8d4cc58259859ff1`.
- `git diff --name-only phase-2-datasets -- data/evaluation_dataset.json models/ data/expanded_qa_benchmark_v2/` returned **empty** (zero modifications to v1 evaluation benchmark, ResNet-18 weights, or Phase 2 dev/frozen-test datasets).
- All Phase 3 OCR preprocessing & segmentation tuning (`pad >= 16 px`, 1-iteration morphology, `20 px` quiet border, dim-only CLAHE `l_med < 205`, projection-profile deskewing, and `rawdict` PDF table column reconstruction) was conducted exclusively on `docs/sample_university_scanned.png` (v1) and `dev` split documents (`dev_doc_08`, `dev_doc_09`, `dev_doc_03`).
- `frozen_test` documents (`test_doc_07`, `test_doc_08`, `test_doc_02..04`) were evaluated **strictly once** after Phase 3 code/parameters were frozen.

## 2. Rationale for `0.55` OCR Confidence Threshold
- Across all evaluated valid clean and skewed-noisy English scans (`sample_university_scanned.png`, `dev_doc_08`, `dev_doc_09`, `test_doc_07`, `test_doc_08`), valid RapidOCR lines scored mean confidence `0.9138–0.9221` (with legibly recognized individual words generally exceeding `0.78`).
- Setting `min_line_confidence = 0.55` (in `OCRPreprocessingConfig` and `RuleBasedExtractor(min_ocr_confidence=0.55)`) provides a conservative artifact-rejection floor: it retains legible degraded lines (e.g., `0.70–0.85`) without risking recall loss while quarantining severe non-text / salt-and-pepper OCR hallucinations (`< 0.55`) before triple extraction. Because observed document scans achieved high line confidence, enforcement of the `< 0.55` quarantine gate was additionally verified via controlled synthetic segment testing (`test_ocr_confidence_gating_filters_low_confidence_noise`).

## 3. Preserved Baseline vs. Phase 3 Metrics (Raw Counts)
- **V1 Experiment A (Digital `.txt`, 20-Q)**: `20/20` (`100.0%`), extraction `22/22` (`P=1.000, R=1.000, F1=1.000`), `2.72 ms`.
- **V1 Experiment C (`docs/sample_university_scanned.png`)**:
  - Phase 1 baseline reported: `CER 0.2643`, `WER 0.2817`, Extraction `TP=14, FP=2, FN=8` (`P=0.8750, R=0.6364, F1=0.7368`), QA `11/20` (`55.0%`), Multi-hop `0/3` (`0.0%`), Abstention `5/5` (`100.0%`), standalone ingestion `31,400 ms` (`26,800 ms` eval ingest).
  - Phase 3 measured (`PHASE3_OCR_INGESTION_RESULTS.json`): `CER 0.0755`, `WER 0.0753`, Extraction `TP=18, FP=1, FN=4` (`P=0.9474, R=0.8182, F1=0.8780`), QA `16/20` (`80.0%`), Multi-hop `1/3` (`33.33%`), Abstention `5/5` (`100.0%`), standalone ingestion `11,592.99 ms`, end-to-end Exp C `26,120.92 ms`.
- **V2 Scanned Ablation & Explicit `frozen_test` Noisy-Scan Limitation**:
  - `dev_doc_08_scanned_medcore_clean` (`dev`): Raw `CER 0.1538 / WER 0.1186` -> Phase 3 `CER 0.0024 / WER 0.0169` (`8,938.42 ms`).
  - `dev_doc_09_scanned_aerovanguard_degraded` (`dev`, `+2.4°` skew+noise): Raw `0.0000 / 0.0000` (after pre-fix full pipeline was `0.5028 / 0.4167`) -> Phase 3 detected `-2.40°` and achieved `CER 0.0000 / WER 0.0000` (`7,563.39 ms`).
  - `test_doc_07_scanned_helios_clean` (`frozen_test`): `CER 0.0000 / WER 0.0000` (`4,792.17 ms`).
  - **`test_doc_08_scanned_biophotonics_noisy` (`frozen_test`, `-2.0°` skew+noise — Preserved Explicit Limitation)**: Raw `CER 0.1917 / WER 0.1957` -> Phase 3 detected `+2.00°` and reduced error to **`CER 0.1639, WER 0.1739`** (`6,991.53 ms`). Residual edge/punctuation loss under synthetic `-2.0°` bicubic resampling + noise remains an open limitation.
- **Automated Tests**: `29 / 29` passing (`Ran 29 tests in 50.750s OK`).
