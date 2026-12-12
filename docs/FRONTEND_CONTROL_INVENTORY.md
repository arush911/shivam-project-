# Frontend Interactive Control Inventory

**Application:** Hybrid Symbolic Document Question Answering System (`frontend/index.html`, `frontend/app.js`)  
**Browser Verified:** Live Chromium session at `http://127.0.0.1:8097/`

| Screen | Element ID / Selector | Event / Handler | Backend Endpoint | Verification Status (Live Chromium) |
|---|---|---|---|---|
| Global Nav | `#mainNav .nav-item[data-page]` | `click` -> `navigateTo(page)` | Page-specific GETs (`no-store`) | Verified (all 8 screens visited) |
| Overview | `#ovLoadSample` | `click` -> `loadSample("university")` | `POST /api/load-sample` | Verified (`22 extracted / 14 inferred`) |
| Overview | `#ovLoadScanned` | `click` -> `loadSample("scanned")` | `POST /api/load-sample` | Verified (`sample_university_scanned.png`, `16 extracted / 6 inferred / 6 visual`) |
| Overview | `#ovLoadConflict` | `click` -> `loadSample("conflict")` | `POST /api/load-sample` | Verified (`2 conflict(s)` surfaced) |
| Documents | `#docUploadForm` / `#docFileInput` | `submit` (button lock + 180s timeout + `try/catch/finally`) | `POST /api/upload` | Verified (OK, 0-triple warn, blank PDF 400, corrupt PDF 400) |
| Documents | `#docAppendCheck`, `#docVisualCheck`, `#docOcrCheck` | FormData flags on upload | `POST /api/upload` | Verified (`append=false` and `append=true`) |
| Documents | `.doc-inspect-btn` / `#docInspectorClose` | `click` -> show/hide `#docInspectorPanel` | `GET /api/documents/{doc_id}` | Verified |
| Documents | `.doc-delete-btn` | `click` -> delete & rebuild KB | `DELETE /api/documents/{doc_id}` | Verified (4 sequential deletes down to 0) |
| Knowledge Base | `#kbFilterText`, `#kbFilterType`, `#kbFilterPred`, `#kbFilterDoc`, `#kbApplyFilter` | `click` -> `loadKB()` | `GET /api/kb?...` | Verified (`uses` -> 6 rows, `inferred+Robotics` -> 5 rows, `←` rendered) |
| Knowledge Base | `#kbViewSwitch [data-view="table"\|"graph"]` | `click` -> toggle `#kbTableView` / `#kbGraphView` | `GET /api/kb/graph` | Verified |
| Knowledge Base | `#kbSvg` `.kg-node` / `#kbResetGraph` | `click` -> neighborhood details / reload graph | `GET /api/kb/graph` | Verified (`Robotics Laboratory (degree 11)`) |
| Knowledge Base | `a[href="/api/kb/export"]` | Anchor download link | `GET /api/kb/export` | Protected by `Cache-Control: no-store` middleware |
| Ask Questions | `#askForm` / `#askInput` / `#askDocScope` | `submit` (whitespace guard + button lock + `try/catch/finally`) | `POST /api/ask` | Verified (empty guard, valid answer, scoped query) |
| Ask Questions | `#askEvidenceBtn` | `click` -> `submitQuery("What evidence supports this answer?")` | `POST /api/ask` | Verified (`State: fully_answerable \| Confidence: 93%`) |
| Ask Questions | `#askPresets .preset-btn` | `click` -> `submitQuery(btn.dataset.q)` | `POST /api/ask` | Verified (`Where is Robotics Laboratory located?` -> `Bengaluru, India.`) |
| Reasoning Explorer | `#reTraceForm` / `#reTraceInput` | `submit` (empty warning + `try/catch/finally`) | `POST /api/ask` | Verified (`219` steps rendered) |
| Reasoning Explorer | `#reRefreshBtn` | `click` -> `loadReasoningExplorer()` | `GET /api/reasoning/explorer` | Verified (`22` extracted / `14` inferred / `5` rules) |
| Visual Analysis | `#visClassifyForm` / `#visFileInput` / `#visSegmentCheck` | `submit` (180s timeout + button lock + `try/catch/finally`) | `POST /api/visual/classify` | Verified (`vis_test_page.png`, 2 regions + annotated image) |
| Visual Analysis | `#visFromIngestedBtn` | `click` -> fetch stored visual pages | `GET /api/visual/results` | Verified (`notice-warn` when no visual docs loaded) |
| Evaluation | `#evRunBtn` | `click` -> `POST /api/evaluate` (`try/catch/finally` + lock) | `POST /api/evaluate` | Verified (Exp A `100%`, Exp B `85.7%`, Exp C `45.0%` scanned) |
| System Information | Lazy load on `system` nav | `loadSystemInfo()` | `GET /api/system-info` | Verified (`19 Deterministic Patterns`, `43 Rules`, manifest & limits) |
