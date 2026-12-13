# Cross-Document Knowledge Graph, Integrity & 3D Explorer — Verification Report

**Environment:** Local Python (`python -B -m unittest discover -s tests -p "test_*.py" -v`) + Local FastAPI/Uvicorn (`127.0.0.1:8097`) + Live Railway Production (`https://symbolic-dqa-production.up.railway.app/`)  
**Git & Deployment Status:** Deployed live to Railway (`e86b2550`) with HTTPS and `/app/storage` volume persistence; repository synced on `origin/master`.

---

## 1. 12-Invariant Knowledge Graph Integrity Audit (`GET /api/kg/integrity`)

Implemented in `app/graph_analytics.py` (`GraphAnalytics.get_graph_integrity_report`):

| Integrity Check | Verification Criteria | Expected Healthy State | 3-Doc Result |
|---|---|---|---|
| `duplicate_entities` | Distinct `canonical_key`s collapsing under `normalize_key` | `0` | `0` |
| `possible_duplicate_entities` | Pending uncertain similarity/acronym candidates kept separate | Visible (`pending`) | Surfaced safely |
| `orphan_facts` | Every fact's subject & object resolve to `entity_display` keys | `0` | `0` |
| `edges_without_evidence` | Every edge has non-empty `source_sentence` and `doc_id` | `0` | `0` |
| `missing_source_references` | Extracted facts maintain `supporting_sources` | `0` | `0` |
| `broken_document_ids` | Every `supporting_sources[].doc_id` exists in active `pipeline.documents` | `0` | `0` |
| `invalid_page_references` | `1 <= page_number <= doc.page_count` when recorded | `0` | `0` |
| `duplicate_relationships` | `(subj_key, pred_key, obj_key, polarity)` uniqueness in `facts` | `0` | `0` |
| `conflicting_facts` | Value, quantitative, and polarity conflicts preserved visibly | Surfaced (`0` overwrites) | Preserved cleanly |
| `disconnected_components` | Deterministic BFS component partitioning across entities | Reported (`component_count`) | Verified |
| `disconnected_documents` | Documents sharing zero canonical entities when `docs >= 2` | Reported | `0` (connected chain) |
| `unresolved_entity_matches` | Pending uncertain candidates + `ambiguous_mentions` | Reported for human review | Reported cleanly |

- **3-Document Chain (`doc_a.txt`, `doc_b.txt`, `doc_c.txt`):** `7` canonical nodes, `5` extracted relationships, `2` cross-doc bridges (`Motor Y`, `Robotic System Z`), `integrity_passed = True` (`structural_error_count = 0`); `Sensor W ↔ Sensor W1` queued cleanly in `Matches` (`status="pending"`).
- **Post-Deletion Recalculation (`DELETE /api/documents/doc_b.txt`):** Removed bridge edge cleanly, disconnected `Controller X` from `Sensor W` (`BFS success=False`), retained remaining docs intact, and preserved `integrity_passed = True` (`0` broken document IDs or orphan facts).

---

## 2. Automated Unit & Integration Suite Summary

| Test Command | Total Tests | Passed | Failed | Skipped | Runtime |
|---|---:|---:|---:|---:|---:|
| `python -B -m unittest discover -s tests -p "test_*.py" -v` | **142** | **142** | **0** | **0** | `75.750s` |

All **139 existing regression, ResNet-18, OCR, extraction, reasoning, theme, definition QA, and production-readiness tests** pass alongside **3 end-to-end cross-document test cases** in `tests/test_cross_document_kg_3d.py`:

1. **`test_cross_document_chain_resolution_bfs_and_click_to_source`** (`OK`): Verified 3-document chain (`doc_a.txt`, `doc_b.txt`, `doc_c.txt`), punctuation fold (`Controller-X -> Controller X`), corroborated multi-doc triples (`supporting_doc_count >= 2`), depth-3 cross-doc BFS path (`Controller X -> Motor Y -> Robotic System Z -> Sensor W`), `char_start`/`char_end` span lookup, integrity checks (`0` structural errors), and clean disconnection on `doc_b.txt` deletion.
2. **`test_uncertain_matches_not_auto_merged_and_contradictions_preserved`** (`OK`): Verified `Sensor W1` vs. `Sensor W2` and `Delta Robotics` vs. `Delta Robotic` stay separate (`status="pending"`), verified explicit `/api/kg/entity-match/reject` & `/api/kg/entity-match/confirm`, and confirmed cross-doc contradiction preservation.
3. **`test_multipage_pdf_and_ocr_image_click_to_source_coordinates`** (`OK`): Verified 2-page PDF (`spacecraft.pdf`) page-2 `pdf_highlight_rects` + `/api/documents/spacecraft.pdf/page/2` PNG streaming, scanned image (`radar_scan.png`) OCR `bbox` provenance, and `WorkspaceManager` persistence across fresh restart.

---

## 3. Live Browser Verification (Local & Railway Production)

- **Local Chromium (`http://127.0.0.1:8097/`):** `0` console errors, `0` HTTP responses `>= 400` across `50` requests; verified `#x3dViewport` WebGL orbit/pan/zoom/drag/physics/themes, entity search focus, `Mentioning Documents` & `Supporting Source Passages` `Open Exact Source` modal, 3-doc BFS path (`Controller X -> Sensor W`) hop click-to-source (`doc_b.txt [0..41]`), `03 Knowledge Base` & `04 Ask Questions` `Open Source` buttons, and mobile (`390x844`) `2D / Card Mode` with `0 px` horizontal overflow.
- **Railway Live HTTPS (`https://symbolic-dqa-production.up.railway.app/`):** Verified persistent workspace isolation, sample load, `09 3D Explorer` WebGL rendering, search (`Robotics Laboratory`), `#sourceViewerModal` opening `sample_university_profile.txt [350..465]` (`exact_coordinates`), and mobile `2D / Card Mode` cleanliness (`0` console errors, `0` HTTP `>= 400`).

---

## 4. Known Limitations

- **Deterministic Regex Grammar Scope:** Extraction remains strictly rule-based (`RuleBasedExtractor`, `52` rules across `80` predicates); arbitrary free-form syntax outside supported grammars is indexed in `EvidenceRepository` for extractive QA rather than emitted as triples.
- **DOCX Page Breaks & Visual BBoxes:** Unlike PDFs (`pymupdf`) and scanned images (`RapidOCR`), `.txt` and `.docx` files highlight exact `char_start`/`char_end` text spans rather than visual page bounding boxes (`precision_level` discloses span precision explicitly).
- **Scale Rendering Cap:** `09 3D Explorer` defaults to `max_nodes=120` (configurable up to `500`) ranked by search hit, cross-document bridge count, and degree to keep WebGL FPS responsive.
