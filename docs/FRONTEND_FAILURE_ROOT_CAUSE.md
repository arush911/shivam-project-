# Frontend Failure Forensic Audit & Root-Cause Report

**Project:** AI-Based Document Question Answering System  
**Audited Baseline:** `phase-6.4-final` (`e24431e662635d8c306a1b007c685589d887f041`)  
**Audited Surface:** `frontend/index.html`, `frontend/app.js`, `app/main.py`, `app/answer_generator.py`, `app/pipeline.py`  
**Reproduction Method:** Live Uvicorn server (`http://127.0.0.1:8097`) tested via Chromium browser automation (`console`, `pageerror`, network status/payloads, DOM inspection, and screenshots).

---

## 1. Executive Summary

Reproducing the application in a clean Chromium browser on the fresh Phase 6.4 server confirmed that happy-path single-user interactions initially succeed (0 console errors, HTTP 200), which explains why simple unit tests and FastAPI `TestClient` checks did not catch the failure. However, deep browser edge-case testing plus code-level inspection of `frontend/app.js`, `app/main.py`, and `app/answer_generator.py` identified **six concrete defects** that explain both the user-reported stuck/inconsistent states and non-responsive controls:

1. **Missing `try / catch / finally`, timeout guards, non-JSON error handling, and submit locking in `frontend/app.js`:** Any network disconnect, multi-page OCR/visual processing timeout, server reload, non-JSON HTTP 500/413/422 error body, or FastAPI `{"detail": "..."}` validation response rejects unhandled in event listeners. The processing banner `"Ingesting document, classifying layout regions (if applicable), and running forward chaining..."` stays visible permanently (`loading_cleared = false`), buttons remain unprotected against double submits, and failures in `submitQuery` pass `{detail}` into `renderAnswerCard` causing silent `TypeError` failures.
2. **Stale Cache & Race Condition Across `Overview` / `Documents` / `Knowledge Base`:**
   - Neither `frontend/app.js` `fetch()` calls (`cache: "no-store"`) nor `app/main.py` `/api/*` GET responses / HTML index send `Cache-Control: no-store`. Cached responses or stale `/static/app.js?v=2.1` assets allow old telemetry (`sample_university_profile.txt`, `1` document) to persist alongside newer notice text.
   - `refreshCore()` invoked `Promise.all([loadOverview(), loadDocuments(), loadKB()])` concurrently, allowing `loadKB()` to query `/api/kb?doc_id=...` with a stale `#kbFilterDoc` option before `loadDocuments()` rebuilt the document selector.
   - `#ovActionNotice` (e.g., `"Loaded 'sample_university_scanned.png': ..."`) was never cleared or reconciled when subsequent `Documents` uploads, replacements (`append=false`), or deletions modified the Knowledge Base.
3. **Silent Empty/Whitespace Rejection in Ask Questions (`#askForm` & `/api/ask`):** Submitting whitespace (`"   "`) hit `if (!q) return;` with zero feedback banner and left stale previous answers on screen; calling `/api/ask` directly with empty text returned HTTP 400 `{"detail": "Question text must not be empty."}` without error rendering in `submitQuery()`.
4. **`Inspect Evidence` Metadata Defect (`app/answer_generator.py:101-119`):** Clicking `Inspect Evidence` in a live browser displayed `Fact Origin: extracted | State: insufficient_evidence | Confidence: —` even though `answerable=True` and supporting facts were returned, because `evidence_query` omitted `answer_state="fully_answerable"` and `confidence=prev.confidence`.
5. **HTML Entity Double-Escaping in KB Table (`&larr;` rendered literally):** Observed directly in live Chromium Step 5 (`R5_TAXONOMIC_INHERITANCE &larr; [F0016, F0017]`).
6. **Stale Static Pattern/Rule Counts in `frontend/index.html`:** System Information headings statically displayed `(15 Deterministic Patterns)` and `(11 Rules)` while backend `/api/transparency` and `/api/reasoning/explorer` serve `19` templates and `43` inference rules.

---

## 2. Reproduction Matrix (Live Chromium vs Failure Conditions)

| Scenario | Browser Action & Fixture | Observed Behaviour (Live Chromium at `http://127.0.0.1:8097`) | Root Cause / Defect Triggered |
|---|---|---|---|
| Fresh happy-path upload | Uploaded `browser_test_form.pdf` on `Documents` | HTTP 200; `#docUploadNotice` showed `"Ingested 'browser_test_form.pdf': 6 extracted facts, 1 inferred facts, 6 visual regions (3746.27 ms)."` | Works when single fast request returns valid JSON and server does not error/timeout. |
| Form PDF with no matching triples | Uploaded `form_no_triples.pdf` (`append=false`) | HTTP 200; `"Ingested 'form_no_triples.pdf': 0 extracted facts, 0 inferred facts, 1 visual regions (504.67 ms)."` rendered as green `notice-ok` | Misleading green `notice-ok` despite 0 usable KB facts extracted (should warn `notice-warn`). |
| Blank scanned PDF | Uploaded `blank_scan_form.pdf` (`append=true`) | HTTP 400; `notice-err`: `"Ingestion failed: No readable text could be extracted..."`; failed record added to `#docRegistryBody` | Works only when server returns valid JSON `error`; fails silently on network/500/non-JSON or timeout. |
| Corrupt PDF bytes | Uploaded `corrupt_form.pdf` (`append=true`) | HTTP 400; `notice-err`: `"Ingestion failed: Failed to parse PDF..."` | Same missing `try/catch/finally` vulnerability on slow/errored responses. |
| Slow/failed/non-JSON upload | Slow OCR (> browser timeout) or server error / invalid JSON | `#docUploadNotice` stays permanently stuck at `"Ingesting document, classifying layout regions (if applicable), and running forward chaining..."` | **No `try/catch/finally` or timeout in `docUploadForm` (`frontend/app.js:230-256`)**. |
| Overview sample vs Documents state | Load sample -> mutate via Documents | `#ovActionNotice` keeps previous sample banner text even after `Documents` replaces/deletes KB | Unscoped notice persistence + missing `Cache-Control: no-store` + `Promise.all` race in `refreshCore()`. |
| Ask Questions empty/whitespace | Entered `"   "` and clicked `Execute Query` | No `/api/ask` request sent, no error shown, stale previous answer remained visible | Silent `if (!q) return;` in `#askForm` + no error guard in `submitQuery()`. |
| Ask Questions `Inspect Evidence` | Clicked `#askEvidenceBtn` after valid query | Displayed `"Fact Origin: extracted | State: insufficient_evidence | Confidence: —"` | **Backend `app/answer_generator.py:101-119` (`evidence_query`) omitted `answer_state` & `confidence`.** |
| KB Table View filter | Filtered predicate `uses` -> rendered `Rule / Premises` | 6 rows rendered cleanly; literal `&larr;` text appeared in cells | `esc()` double-escaped `'&larr;'` instead of Unicode `←`. |

*Note on `impulse form.pdf`:* The external user file `impulse form.pdf` does not exist anywhere in the workspace (`d:\projects using antigravity`). Controlled PDF fixtures (`browser_test_form.pdf`, `form_no_triples.pdf`, `blank_scan_form.pdf`, `corrupt_form.pdf`) were constructed to test each real-world form failure mode honestly.
