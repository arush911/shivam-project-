# Phase 6.3 Integration & Verification Report

**Project:** AI-Based Document Question Answering System  
**Artifacts Verified:** [`docs/PHASE6_3_RESULTS.json`](PHASE6_3_RESULTS.json), [`tests/test_phase6_3_integration.py`](../tests/test_phase6_3_integration.py)

---

## 1. Production Files Modified & Defects Fixed

| File | Defects Addressed | Summary of Verified Behaviour |
|---|---|---|
| [`app/models.py`](../app/models.py) | `D5` | Added optional backward-compatible `confidence: Optional[float] = None` and explicit uncalibrated `confidence_note` on `AnswerResult`. |
| [`app/reasoning.py`](../app/reasoning.py) | `D1`, `D4` | Bounded inferred fact confidence to `round(min(p1.confidence, p2.confidence) * 0.90, 4)`; propagated premise `ocr_confidence`, `section_context`, `voice="inferred"`, and `provenance_valid`; eliminated query-time `kb.facts` mutations in `_prove_goal()`. |
| [`app/ingestion.py`](../app/ingestion.py) | `D2`, `D3` | Tightened `_is_heading_line()` against bullet/lowercase noise; assigned explicit `section_title="Structured Data Table"` to table segments; skipped repeated headers in DOCX/PDF tables; reconstructed structured OCR tables with `ocr_confidence` from contiguous `is_table_row` blocks. |
| [`app/ocr_extractor.py`](../app/ocr_extractor.py) | `D9` | Guarded `_sort_column_aware()` against splitting horizontally row-aligned 3-column scanned tables underneath full-width prose. |
| [`app/extractor.py`](../app/extractor.py) | `D2` | Enforced `< min_ocr_confidence` (`0.55`) gating on OCR tables and scaled table fact confidence via `0.96 * ocr_confidence`. |
| [`app/pipeline.py`](../app/pipeline.py) | `D4` | Passed `doc_id` and Phase 6.2/6.3 entity/conflict flags into `ask(question, doc_id=...)` single-document KBs. |
| [`app/question_processor.py`](../app/question_processor.py) | `D7` | Ordered `equipped with`, `created by`, and `part of` templates before generic `What/Who is X?` inside `single_patterns`. |
| [`app/answer_generator.py`](../app/answer_generator.py) | `D5`, `D6`, `D8` | Added defensive uncertain/invalid-provenance guard (`D6`), negative-triple refutation for boolean queries (`D8`), and heuristic `confidence` propagation (`0.0` on abstention/conflict). |
| [`frontend/app.js`](../frontend/app.js) | `D5` | Displayed `answer_state`, `abstention_reason`, conflict descriptions (`ans.conflicts`), and per-triple heuristic confidence / OCR confidence / section context in `renderAnswerCard()`. |

---

## 2. End-to-End Representative Document & QA Scenarios (`4 / 4` Pass)

Measured cleanly by [`scripts/evaluate_phase6_3.py`](../scripts/evaluate_phase6_3.py) on **CPU (`torch 2.15.0+cpu`, CUDA untested)**:

| Scenario | Format | Ingestion+KB (ms) | QA Query & Grounded Answer | Heuristic Conf | Evidence Count | State |
|---|---|---:|---|---:|---:|---|
| `TXT_MultiSection_Temporal` | `.txt` | `1.28` | *"What does North Wing Lab use?"* -> **`"Cryo Pumps."`** (`Sec: 1. North Wing Operations`) | `0.93` | `1` | `fully_answerable` |
| `DOCX_RepeatedHeader_TableQA` | `.docx` | `28.24` | *"What is the power of VX-40 Pump?"* -> **`"28.5 kW."`** (`2` data rows after header dedup) | `0.96` | `1` | `fully_answerable` |
| `PDF_MultiPage_MultiHop_Negation_Conflict_Deletion` | `.pdf + .txt` | `2985.72` | Multi-hop **`"Pune."`** (`0.855`) -> Boolean negation **`"No — Nexus Sensor Wing does not use halogen lamps."`** -> Conflicted child multi-hop **abstained (`0.0`, `insufficient_evidence`)** -> Deleted conflict **restored `"Pune."` (`0.855`)** | `0.855` / `0.0` | `>= 1` | Conflict-safe Verified |
| `ScannedImage_ResNet18_OCR_Table_And_MultiHop` | `.png` | `4759.56` | Multi-hop **`"Chennai."`** (`conf=0.7871`, `ocr_prop=0.9206`); 3-col OCR table **`"19.5 kW."`** (`conf=0.7754`, `ocr_avg=0.8641`, `3` visual regions) | `0.7871` / `0.7754` | `>= 1` | `fully_answerable` |

---

## 3. Confidence, Provenance & KB Immutability Invariants

- **Bounded Inferred Confidence (`DEV 20/20` inferred facts checked):** `all_inferred_bounded_below_premises = True` (`0` violations; derived confidence never reaches `1.0` unless premises equal `1.0`, bounded at `<= 0.90 * min(premise.confidence)`).
- **KB Immutability Under Read-Only QA:** `kb_immutable_during_qa = True` (`247` KB facts remain unchanged before and after all `360` scoped and `360` global DEV queries).
- **Performance Telemetry (CPU):**
  - DEV 15-doc ingestion + ResNet-18 + RapidOCR: `15,128.94 ms` (scanned docs individually: `7,157.44 ms`, `6,484.08 ms`); extraction + KB build: `107.46 ms`.
  - DEV Scoped QA Latency: median **`0.9754 ms`**, P95 **`21.4381 ms`** (`mean 3.3824 ms`).
  - DEV Global QA Latency: median **`18.9213 ms`**, P95 **`26.8955 ms`**.
  - Frozen Holdout QA Latency (Scoped): median **`1.5305 ms`**, P95 **`4.1250 ms`**.
