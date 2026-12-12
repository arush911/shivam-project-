# Final Automated Test, Smoke Verification & Determinism Report

**Project:** AI-Based Document Question Answering System  
**Checkpoint:** `phase-6.4-final`  
**Verified Sources:** [`docs/PHASE6_3_RESULTS.json`](PHASE6_3_RESULTS.json), [`docs/PHASE6_4_SMOKE_RESULTS.json`](PHASE6_4_SMOKE_RESULTS.json)

---

## 1. Automated Unit, Adversarial & Integration Suite (`93 / 93` Pass)

Executed via `python -m unittest discover -s tests -v`:
- `tests/test_symbolic_qa.py` + `tests/test_phase5_question_reasoning.py` + `tests/test_phase6_1_clause_understanding.py`: **`78 / 78` passing** (ingestion errors, PDF/DOCX/TXT/OCR/ResNet-18, Phase 3 crop padding & reading order, Phase 4 KB/conflicts/deletion, Phase 5 parsing/reasoning/abstention, Phase 6.1 20 clause diagnostics).
- `tests/test_phase6_2_entities_relations.py`: **`10 / 10` passing** (entity boundaries, order-independent surname resolution permutations, active/passive directionality, modal prohibitions, all 8 conflict-safe inference checks).
- `tests/test_phase6_3_integration.py`: **`5 / 5` passing** (DOCX repeated-header deduplication, scanned 3-column OCR table recovery & low-conf quarantine, bullet-proof section isolation & yearless temporal safety, bounded inferred confidence & side-effect-free backward chaining, FastAPI multi-doc conflict/deletion workflow).
- **Total:** **`93 passed, 0 failed, 0 skipped` (`46.947s` on CPU)**.

---

## 2. Live Uvicorn Server Startup & 9-Point HTTP Smoke Verification (`9 / 9` Pass)

Verified against an independently spawned `python -m uvicorn app.main:app --host 127.0.0.1 --port 8097` server (`scripts/verify_phase6_4_smoke.py`, logged verbatim in `docs/PHASE6_4_SMOKE_RESULTS.json`):
- **Startup & Frontend Asset Serving:** `/api/health` (`200 OK`, `nlp_or_rag_used=false`, `device=cpu`), `/` (`200 OK`, HTML), `/static/app.js` (`200 OK`, `37,357` bytes), `/static/styles.css` (`200 OK`, `12,847` bytes).

| Smoke ID | Scenario Executed Over Live HTTP API | Observed Output Summary | Status |
|---|---|---|---|
| `SMOKE-1_TXT` | Upload `smoke.txt`, ask `"What does Meridian Research Center use?"` | `"Ion Traps."` (`conf=0.93`, `1` evidence triple) | **PASS** |
| `SMOKE-2_DOCX_TABLE` | Upload `smoke_table.docx` (with repeated header), ask table power query | `"28.5 kW."` (`conf=0.96`, `1` evidence triple) | **PASS** |
| `SMOKE-3_PDF_DIRECT` | Upload `smoke_helios.pdf`, ask founded year | `"2016."` (`conf=0.96`) | **PASS** |
| `SMOKE-4_SCANNED_PNG_OCR_TABLE` | Upload 3-column scanned `smoke_scan.png` (ResNet-18 + RapidOCR), ask table power | `"19.5 kW."` (`ocr_used=true`, `ocr_avg=0.8641`, `conf=0.7754`) | **PASS** |
| `SMOKE-5_CONFLICT_DETECTION` | Append conflicting `smoke_conflict.txt`, query `"Where is Helios Robotics Institute located?"` | `answerable=false`, `answer_state="conflicting"`, `abstention_reason="conflicting_evidence"`, `1` conflict record | **PASS** |
| `SMOKE-6_MULTIHOP` | Multi-hop query `"Where is Nexus Sensor Wing located?"` (`part_of` + `located_in`) | `"Pune."` (`status="Inferred"`, `conf=0.855`, `4` evidence facts) | **PASS** |
| `SMOKE-7_UNANSWERABLE_ABSTENTION` | Unanswerable CFO query on PDF | `answerable=false`, `answer_state="insufficient_evidence"`, `abstention_reason="missing_predicate"`, `conf=0.0` | **PASS** |
| `SMOKE-8_DELETE_AND_KG_UPDATE` | `DELETE /api/documents/smoke_conflict.txt`, re-query multi-hop location | HTTP `200`, restored `"Pune."` (`answerable=true`) | **PASS** |
| `SMOKE-9_API_ERRORS` | Empty `/api/ask`, empty `/api/upload`, missing `DELETE /api/documents/...` | HTTP `400`, `400`, `404` | **PASS** |

*Limitation Note:* Interactive client-side browser clicking in headless Chromium was not re-run in Phase 6.4; verification covers live `uvicorn` HTTP REST execution plus static HTML/JS/CSS asset delivery and FastAPI `TestClient` checks.

---

## 3. Reproducibility & Determinism (`10 / 10` Checks Exact)

Two identical runs across `DEV` (`360` questions) and `Capability` (`122` cases) in `PHASE6_3_RESULTS.json` confirmed 100% exact equality across extracted facts, entities, entity IDs, aliases, inferred facts, conflict records, scoped & global answers, `answer_state`, `abstention_reason`, heuristic `confidence`, evidence citations, and `kb_immutable_during_qa = True`.
