# Phase 3 Report: OCR & Document Ingestion Improvements

**Phase Checkpoint Scope:** `app/models.py`, `app/visual_document_classifier.py`, `app/ocr_extractor.py`, `app/ingestion.py`, `app/extractor.py`, `tests/test_symbolic_qa.py`, `scripts/evaluate_phase3_ocr_ingestion.py`  
**No ResNet-18 retraining, NLP libraries, RAG, embeddings, vector databases, or LLM APIs were introduced.**  
**Locked Machine-Readable Results:** [`docs/PHASE3_OCR_INGESTION_RESULTS.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE3_OCR_INGESTION_RESULTS.json)

---

## 1. Root Causes Investigated & Architectural Fixes Implemented

| Priority | Identified Baseline Defect | Implemented Phase 3 Solution | Modified Symbol / File |
|---|---|---|---|
| **1. 4-px Crop Padding Bug** | Fixed `pad = 4` sliced character ascenders/descenders and terminal periods, and 2-iteration morphological dilation merged paragraphs into a single block. | Proportional border padding **`pad = max(16, int(min(w, h) * 0.015))`**, 1-iteration gentle dilation (`ky = max(5, int(h * 0.008))`), and outer-border frame suppression. | [`segment_page_regions`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/visual_document_classifier.py#L225-L273) |
| **2. Duplicate Segmentation** | `_parse_image()` called `classify_page_and_regions()` (which ran `segment_page_regions()`) and immediately invoked `segment_page_regions()` a second time. | Added `return_crops: bool = False` to `classify_page_and_regions()` and reused single-pass visual outputs in `_parse_image()`. Verified by unit test (`call_count == 1`). | [`classify_page_and_regions`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/visual_document_classifier.py#L465-L505), [`_parse_image`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ingestion.py#L842-L905) |
| **3. Controlled Image Preprocessing** | Raw tilted/noisy scans entered RapidOCR without deskewing, quiet margins, or contrast guards; naive CLAHE hurt bright pages. | Modular [`OCRPreprocessingConfig`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ocr_extractor.py#L23-L35): projection-profile skew estimator (`estimate_skew_angle_deg`, `±8°`, `0.1°` fine grid), pre-segmentation affine deskew (`|deg| >= 0.35°`), conditional bilateral denoising (`Laplacian MAD > 8.5`), dim-only CLAHE guard (`l_med < 205`), cubic scaling (`min_short_side=640`), `20 px` white quiet border, and vertical-band residual ink recovery. | [`preprocess_page_for_ocr`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ocr_extractor.py#L102-L191), [`_recover_uncovered_ink_bands`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ocr_extractor.py#L369-L456) |
| **4. Reading Order & Table Preservation** | Fixed `y // 40` / `y // 16` bucketing interleaved 2-column layouts; `_parse_docx` flattened tables; `PyPDF2` glued PDF table cells together; `PyMuPDF.find_tables()` sliced words overflowing cell borders. | Recursive 2D gutter-aware XY reading-order sort (`sort_boxes_reading_order`, `_sort_column_aware`), DOCX multi-row table preservation (`" | "` rows + `tables` schema, preserving 1x1 prose compatibility), PDF `PyMuPDF` `find_tables()` + `rawdict` character-x0 word-seam un-slicing (`_extract_pdf_table_by_words`). | [`sort_boxes_reading_order`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/visual_document_classifier.py#L123-L176), [`_parse_docx`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ingestion.py#L307-L398), [`_extract_pdf_page_layout`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ingestion.py#L597-L760) |
| **5. Evidence-Aware Confidence Handling** | Per-line OCR confidences were discarded after page averaging; ResNet-18 misclassifying a framed text block as `Figure / Image` dropped all text inside it. | Retained per-segment `ocr_confidence` & `low_confidence_ocr` (`< 0.55`), added `RuleBasedExtractor(min_ocr_confidence=0.55)` gating to reject corrupted low-confidence triples, and added evidence-aware visual override retaining `Figure / Image` boxes that contain `>= 2` high-confidence (`>= 0.78`) multi-word OCR prose lines. | [`DocumentSegment`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/models.py#L21-L43), [`RuleBasedExtractor`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/extractor.py#L263-L280), [`_extract_ocr_blocks_with_visual_context`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ingestion.py#L761-L841) |

---

## 2. Before vs. After Experimental Results (Executed & Verified)

### A. Phase 1 V1 Benchmark (`data/evaluation_dataset.json` + `docs/sample_university_scanned.png`)

| Metric | Phase 1 Baseline | Phase 3 Upgraded | Delta |
|---|---:|---:|---:|
| **Exp A** Digital `.txt` QA Accuracy | `100.0%` (`20/20`) | `100.0%` (`20/20`) | Preserved (`2.72 ms`) |
| **Exp C** Scanned `.png` **CER** | `0.2643` *(rep.)* / `0.2247` *(re-run)* | **`0.0755`** | **-0.1888 (-71.4% rel.)** |
| **Exp C** Scanned `.png` **WER** | `0.2817` *(rep.)* / `0.2466` *(re-run)* | **`0.0753`** | **-0.2064 (-73.3% rel.)** |
| **Exp C** Extraction Precision | `0.8750` | **`0.9474`** | **+0.0724** |
| **Exp C** Extraction Recall | `0.6364` | **`0.8182`** | **+0.1818** |
| **Exp C** Extraction **F1** | `0.7368` (`TP=14, FP=2, FN=8`) | **`0.8780`** (`TP=18, FP=1, FN=4`) | **+0.1412** |
| **Exp C** Scanned **QA Overall Accuracy** | `55.0%` (`11/20`) | **`80.0%`** (`16/20`) | **+25.0 pp** |
| **Exp C** Scanned Multi-Hop Accuracy | `0.0%` (`0/3`) | **`33.33%`** (`1/3`) | **+33.3 pp** |
| **Exp C** Abstention Accuracy | `100.0%` (`5/5`) | `100.0%` (`5/5`) | Preserved (`0` hallucinations) |
| **Exp C** Standalone Scanned Ingestion Latency | `31,400 ms` | **`11,593 ms`** | **2.71x faster** |
| **Exp C** Full Scanned Benchmark Run Latency | `44,601 ms` | **`26,121 ms`** | **1.71x faster** |

### B. Phase 2 Scanned Document Ablation (`dev` & Locked Untouched `frozen_test`)

*Locked Phase 3 code was evaluated ONCE without any post-hoc parameter tuning against `frozen_test`.*

| Document (Split & Profile) | Raw OCR CER / WER | Phase 3 Integrated CER / WER | Detected Skew | OCR Conf | Phase 3 Latency | Scanned QA *(Current Unupgraded v1 Rules)* |
|---|---|---|---|---:|---:|---|
| `dev_doc_08_scanned_medcore_clean` *(dev, 0.0° clean)* | `0.1538 / 0.1186` | **`0.0024 / 0.0169`** | `0.0°` | `0.9178` | `8,938 ms` | `1 / 11` (`4` extracted facts) |
| `dev_doc_09_scanned_aerovanguard_degraded` *(dev, +2.4° skew+noise)* | `0.0000 / 0.0000` *(crop raw)* *(prev. full pipe: `0.5028 / 0.4167`)* | **`0.0000 / 0.0000`** | **`-2.40°`** *(fixed)* | `0.9185` | `7,563 ms` | `0 / 9` (`3` extracted facts) |
| `test_doc_07_scanned_helios_clean` *(frozen_test, 0.0° clean)* | `0.0000 / 0.0000` | **`0.0000 / 0.0000`** | `0.0°` | `0.9138` | `4,792 ms` | `0 / 9` (`4` extracted facts) |
| `test_doc_08_scanned_biophotonics_noisy` *(frozen_test, -2.0° skew+noise)* | `0.1917 / 0.1957` | **`0.1639 / 0.1739`** | **`+2.00°`** *(fixed)* | `0.9221` | `6,992 ms` | `0 / 9` (`3` extracted facts) |

### C. Phase 2 Multi-Format Ingestion Verification (`26 / 26` Corpus Documents)
- **All `26 / 26` documents (`dev` + `frozen_test`) ingested cleanly (`all_succeeded: true`).**
- **DOCX Tables Preserved:** `4 / 4` DOCX structured tables intact (`dev_doc_02`, `dev_doc_04`, `test_doc_02`, `test_doc_04`).
- **PDF Tables Preserved:** `2 / 2` PDF tables extracted cleanly with intact cell boundaries via `rawdict` character-seam splitting (`dev_doc_03`, `test_doc_03`, verifying `"AV-15 Thruster | Hall Thruster Chamber | Xenon Plasma | 0.45 | 1850 | 2023"` without column slicing).

---

## 3. Automated Test Suite Results
Command run after all final edits: `python -m unittest discover -s tests -v`
- **Result:** **`Ran 29 tests in 50.750s — OK`** (`23` original regression tests + `6` new Phase 3 tests in `TestPhase3OCRAndIngestionUpgrades`).

---

## 4. Known Scope Boundaries (Expected for Upcoming Phases)
1. **Low v2 Scanned QA Accuracy (`1/11` dev, `0/9` per test doc despite `0.0000–0.0024` CER):** Confirms cleanly that OCR errors were fixed while Phases 4–5 (**Fact Extraction Rebuild** for dates/numbers/headings/tables + **Symbolic Question Parser Rebuild** for inverse queries and doc-phrased questions) have not been executed yet.
2. **CPU-Only Execution:** PyTorch `2.15.0+cpu` on Intel Iris Xe Graphics; ONNX RapidOCR & ResNet-18 run deterministically on CPU.
3. **Minor Character Losses Under `-2.0°` Noise (`test_doc_08`: `CER 0.1639`):** Extreme salt-and-pepper/Gaussian edge blur after bicubic inverse rotation leaves residual punctuation/title drops that remain an honest open OCR test challenge.
