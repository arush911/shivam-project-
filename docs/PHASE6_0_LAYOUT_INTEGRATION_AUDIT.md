# Phase 6.0 Layout-Aware Extraction & ResNet-18 Audit (`Part 5.1`)

**Project:** AI-Based Document Question Answering System  
**Anchor Checkpoint:** `e3c844c5128cfc44be189aeddab5cfd0515d818d` (`phase-5.1-corrective-accepted`)  
**Audited Modules:** [visual_document_classifier.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/visual_document_classifier.py), [ingestion.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ingestion.py), [extractor.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/extractor.py), [resnet18_config.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/models/resnet18_config.json)

---

## 1. Critical Model Inventory Finding (`5` Deployed Classes vs. `9`-Class Manifest)

Inspection of `models/resnet18_config.json` proves an essential technical reality:
- Although Phase 2 prepared `data/visual_layout_v2/` (`6,851` crops across **9** layout classes), **retraining ResNet-18 on that v2 dataset was never executed** (weights remain unmodified from Phase 1).
- The deployed checkpoint (`models/resnet18_doclaynet.pt`) loaded by `VisualDocumentClassifier` actually predicts **5 DocLayNet classes** + **`Other / Unknown` fallback (`< 0.45`)**:
  1. `Figure / Image` (`Test F1 = 1.0000`, support `18`)
  2. `Heading / Title` (`Test F1 = 0.7636`, support `22`, precision `0.6364`)
  3. `List / Structured Block` (`Test F1 = 0.8056`, support `40`)
  4. `Paragraph / Text` (`Test F1 = 0.7792`, support `40`)
  5. `Table` (`Test F1 = 1.0000`, support `34`)
  - Overall Phase 1 held-out accuracy: `0.8571` (`132 / 154`), macro-F1: `0.8697`, CPU execution (`CUDA` untested).

---

## 2. End-to-End Flow Trace of `visual_region_class`

1. **Generation:** `VisualDocumentClassifier.classify_page_and_regions()` classifies OpenCV morphological bounding-box crops (`segment_page_regions()`) for raster `.png/.jpg` pages and rendered `.pdf` pages. `.txt` and `.docx` documents bypass visual inference (`visual_region_class = None`, except `.docx` structured tables tagged `"Table"`).
2. **Ingestion Preservation:** `_build_segments_from_blocks()` (`app/ingestion.py:277-278`) faithfully stores `visual_region_class` and `visual_confidence` on every `DocumentSegment`. Notice `.pdf` prose overrides page regions cleanly, while `_extract_ocr_blocks_with_visual_context()` (`app/ingestion.py:900-1017`) contains an active `Figure / Image` suppression filter with an emergency `prose_inside >= 2` text override (`confidence >= 0.78`, `words >= 3`).
3. **Extractor Disconnection:** `RuleBasedExtractor.extract_from_segment()` and `extract_from_ingestion()` (`app/extractor.py:1049-1278`) **never inspect `segment.visual_region_class` or `segment.visual_confidence`**. All non-table-row segments undergo identical sentence regex matching.

---

## 3. Live Accuracy Audit of All `15` DEV Visual Region Predictions

Auditing every visual classification generated during DEV corpus ingestion reveals real misclassifications that MUST guide safe gating in Phase 6.3:

| Document | Region | ResNet-18 Prediction (Conf) | Actual Ground-Truth Content | Correct? |
|---|---|---|---|---|
| `dev_doc_03` (`.pdf`) | `page1_reg1` | `Heading / Title` (`0.8573`) | Document banner title (`AeroVanguard... Dossier`) | **Yes** |
| `dev_doc_03` (`.pdf`) | `page1_reg2` | **`List / Structured Block` (`0.9616`)** | **Multi-sentence prose paragraphs** | **No** (false `List` at `0.96`!) |
| `dev_doc_03` (`.pdf`) | `page1_reg3` | **`List / Structured Block` (`0.7254`)** | **Multi-sentence prose paragraphs** | **No** |
| `dev_doc_03` (`.pdf`) | `page1_reg4` | `Table` (`0.8627`) | Propulsion benchmark specifications table | **Yes** |
| `dev_doc_03` (`.pdf`) | `page1_reg5` | `Heading / Title` (`0.9215`) | `3. Structured Technical Specifications Table` | **Yes** |
| `dev_doc_08` (`.png`) | `page1_reg1` | `Heading / Title` (`0.8774`) | `MEDCORE CLINICAL NETWORK - SCANNED ACCREDITATION CERTIFICATE` | **Yes** |
| `dev_doc_08` (`.png`) | `page1_reg2` | **`Heading / Title` (`0.8531`)** | Declarative sentence (`MedCore Clinical Network is located in Bengaluru.`) | **No** *(period sentence)* |
| `dev_doc_08` (`.png`) | `page1_reg3..7` | `List / Structured Block` (`0.525..0.865`) | Individual declarative single-line prose sentences | Partial *(isolated single lines look visually list-like)* |
| `dev_doc_08` (`.png`) | `page1_reg8` | **`Figure / Image` (`0.8205`)** | Clean horizontal footer text (`Document ID: ... \| Verification Status: ...`) | **No** *(saved only by `prose_inside >= 2` override!)* |
| `dev_doc_09` (`.png`) | **`page1_reg1`** | **`Figure / Image` (`0.6675`)** | **ENTIRE BODY OF NOISY SCAN PAGE (`[0, 0, 1400, 918]`: title + 5 declarative body sentences!)** | **CRITICAL MISCLASSIFICATION** *(noisy background misled dilation + ResNet-18)* |
| `dev_doc_09` (`.png`) | `page1_reg2` | `Other / Unknown` (`0.3884`, fallback) | Footer line (`Verification Status...`) | **Fallback OK** |

---

## 4. Phase 6.3 Recommendation & Mandatory Anti-Suppression Safeguards

1. **Recommendation:** **Introduce conservative, additive layout-aware routing in Phase 6.3 — NEVER exclusive suppression gating.** Because ResNet-18 achieves `1.0000` held-out F1 on `Table` (`0.8627` on `dev_doc_03`), layout-aware routing can reliably guide section-heading stack pushes (`Heading / Title` when syntax also lacks a finite sentence terminator), table region parsing, and document-title triple emission (`has_heading`), **without** suppressing prose extraction on `List / Structured Block` or `Heading / Title` false positives.
2. **Mandatory Safeguards Against Visual Misclassification (`dev_doc_03/08/09` evidence):**
   - **Never suppress prose based solely on `List / Structured Block` (`reg2=0.96` on `dev_doc_03`)** — declarative sentence rules MUST still run on list items.
   - **Retain & generalize the OCR prose density guard for `Figure / Image`:** Never exclude any region containing `>= 1` high-confidence multi-word OCR lines from declarative extraction (preventing `dev_doc_09` catastrophic total loss).
   - **High-Confidence Visual Threshold Gating (`>= 0.70`) + Lexical Confirmation:** Only treat `visual_region_class == "Heading / Title"` as a section entity anchor when **both** visual confidence is high AND syntactic checks (`_is_heading_line()`) confirm it is not a full declarative sentence (`dev_doc_08` `reg2` guard).
   - **Fallback Neutrality:** When `visual_region_class` is `None` (`.txt`/`.docx`) or `Other / Unknown` (`< 0.45`), fall back smoothly to pure lexical/DOM rules.
