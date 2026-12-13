# Cross-Document Knowledge Graph & 3D Explorer — Test Report

**Date:** 2026-12-13  
**Environment:** Local Python (`python -B -m unittest discover -s tests -p "test_*.py" -v`) + Local FastAPI/Uvicorn (`127.0.0.1:8097`) + Live Railway Production (`https://symbolic-dqa-production.up.railway.app/`)  
**Git & Deployment Status:** Pushed to `origin/master` (`be0a9b3`) and deployed live to Railway (`e86b2550`) with HTTPS, persistent `/app/storage` workspace volume, and Chromium smoke checks passing.

---

## 1. Automated Unit & Integration Suite Summary

| Test Command | Total Tests | Passed | Failed | Skipped | Runtime |
|---|---:|---:|---:|---:|---:|
| `python -B -m unittest discover -s tests -p "test_*.py" -v` | **142** | **142** | **0** | **0** | `72.901s` |

All **139 existing regression, ResNet-18, OCR, extraction, reasoning, theme, definition QA, and production-readiness tests** pass alongside **3 new end-to-end cross-document test cases** in `tests/test_cross_document_kg_3d.py`:

1. **`test_cross_document_chain_resolution_bfs_and_click_to_source`** — PASSED (`OK`):
   - Verified Doc A (`Controller X manages Motor Y` / `Controller-X is located in Bengaluru`), Doc B (`Motor Y is installed in Robotic System Z`), Doc C (`Robotic System Z uses Sensor W` / duplicate `Controller X manages Motor Y`) all index cleanly into one unified graph.
   - Confirmed safe punctuation fold (`Controller-X` -> `Controller X`), multi-doc corroborated relation (`supporting_doc_count >= 2`), cross-doc BFS path (`Controller X -> Motor Y -> Robotic System Z -> Sensor W` across 3 docs, depth 3), entity profile doc listing (`Robotic System Z` in `doc_b.txt` & `doc_c.txt`; single-doc `Sensor W` in `doc_c.txt` only), exact source offset navigation (`char_start`/`char_end` span verification), graph integrity (`0` structural errors), and clean disconnection upon deleting `doc_b.txt`.
2. **`test_uncertain_matches_not_auto_merged_and_contradictions_preserved`** — PASSED (`OK`):
   - Confirmed `Sensor W1` vs `Sensor W2` and `Delta Robotics` vs `Delta Robotic` stay separate in the graph (`status="pending"` in `possible_matches`).
   - Verified explicit `/api/kg/entity-match/reject` and `/api/kg/entity-match/confirm` flows, plus contradictory location preservation across `sim_a.txt` and `sim_b.txt`.
3. **`test_multipage_pdf_and_ocr_image_click_to_source_coordinates`** — PASSED (`OK`):
   - Generated a 2-page PDF (`spacecraft.pdf`) and verified page-2 fact resolves `page_number == 2`, non-empty `pdf_highlight_rects`, and `/api/documents/spacecraft.pdf/page/2` streams `image/png` (`200 OK`).
   - Generated a scanned PNG (`radar_scan.png`) and verified OCR `bbox` provenance coordinates + `page_image_available=True`.
   - Verified `WorkspaceManager` persistence across fresh restart restores cross-document BFS chains cleanly.

---

## 2. Live Browser E2E Verification (`http://127.0.0.1:8097/`)

Verified via real Chromium automation (`0` console errors, `0` HTTP responses `>= 400` across `50` requests):

- **3-Document Upload & Collection Registry (`02 Documents`):** Uploaded `doc_a.txt`, `doc_b.txt`, and `doc_c.txt` sequentially (`Append` checked on 2nd/3rd); `5` extracted triples indexed across `3` documents.
- **Three.js 3D WebGL Viewport (`09 3D Explorer`, `1280x800`):** `#x3dViewport canvas` rendered (`552x538`); mouse-drag orbit, `+`/`−` zoom, `Reset Camera`, `Pause/Resume Physics`, and Light/Dark theme switching all verified cleanly.
- **Search & Node Selection:** Searching `"Robotic System Z"` focused the node and populated `Mentioning Documents (2)` (`doc_c.txt`, `doc_b.txt`) and `Supporting Source Passages (2)`. Clicking `Open Exact Source` opened `#sourceViewerModal` with exact highlight (`"Robotic System Z uses Sensor W."`, offsets `[0..31]`, precision `exact_coordinates`) and Document-Centric shared entity summary.
- **Cross-Document BFS Path Highlighting:** Querying `Controller X -> Sensor W` reported `"Found 1 shortest path(s) of length 3 spanning 3 document(s)."` and clicking `Open Hop Source` on Hop 2 opened `doc_b.txt` with `"Motor Y is installed in Robotic System Z."` highlighted (`[0..41]`).
- **KB & Ask Questions Wiring:** `Open Source` buttons verified on `03 Knowledge Base` triple rows and `04 Ask Questions` evidence cards.
- **Mobile Responsive Fallback (`390x844`):** `2D / Card Mode` rendered interactive entity & edge source cards with **0 px horizontal overflow** (`.sidebar`, `.topbar`, `html`, `body`, `main` all `375.2px <= 390px`).

---

## 3. Known Limitations

- **Deterministic Regex Grammar Scope:** Extraction remains strictly rule-based (`RuleBasedExtractor`); arbitrary free-form English syntax outside supported sentence/clause patterns is indexed in `EvidenceRepository` for extractive QA rather than emitted as triples.
- **DOCX Page Breaks & Visual BBoxes:** Unlike PDFs (`pymupdf`) and scanned images (`RapidOCR`), `.txt` and `.docx` files have exact `char_start`/`char_end` text span highlighting rather than visual page bounding-box overlays (`precision_level` discloses exact span precision).
- **Scale Rendering Cap:** `09 3D Explorer` defaults to `max_nodes=120` (configurable up to `500`) ranked by search hit, cross-document bridge count, and degree to keep WebGL FPS smooth on large collections.
- **GitHub & Railway Sync:** Feature implementation and deployment completed in commit `be0a9b3` and Railway deployment `e86b2550` (`https://symbolic-dqa-production.up.railway.app/`).
