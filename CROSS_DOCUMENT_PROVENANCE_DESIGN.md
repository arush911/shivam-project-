# Cross-Document Provenance & Click-to-Source Navigation Design

**Module Scope:** `app/models.py`, `app/extractor.py`, `app/knowledge_base.py`, `app/graph_analytics.py`, `app/main.py`, `frontend/app.js`

---

## 1. Persistent Source Identifiers & Coordinate Preservation

Previously, `Fact` dropped fine-grained coordinates emitted by `DocumentIngestor` (`DocumentSegment`) and `EvidenceRepository` (`EvidenceUnit`). Every fact and `supporting_sources` record now preserves:

- `doc_id` & `filename`
- `fact_id` (`F0001..`, `INF0001..`)
- `segment_id` & `evidence_unit_id` (linked directly to `EvidenceRepository.units` & table unit suffixes `#row_{r}`, `#list_r{r}`, `#col_{c}`)
- `page_number` (`1`-indexed page integer for PDF/scanned/DOCX pages where available)
- `char_start` & `char_end` (exact slice indices inside `raw_text`)
- `bbox` (`[x1, y1, x2, y2]` OCR pixel box for images or PyMuPDF page point box for PDFs)
- `section_context` & human-readable `location`
- `original_predicate` & verbatim `source_sentence`

All provenance fields survive incremental document deletion (`KnowledgeBase.remove_document`), KB JSON serialization (`to_dict`/`load_json`), and `WorkspaceManager` restarts (`manifest.json` + stored file bytes).

---

## 2. Source Navigation Resolution Hierarchy

Implemented in `GraphAnalytics.get_source_navigation_payload()` (`app/graph_analytics.py`):

1. **Exact `doc_id`** (never falls back to filename-only lookup or redirects silently to another document).
2. **`fact_id` / `unit_id` / `segment_id`** lookup inside `supporting_sources`, `EvidenceRepository.units`, and `documents[doc_id]["segments"]`.
3. **Exact `page_number`** (`1` default only if format has no page boundary, e.g. `.txt`).
4. **`char_start` & `char_end`** offsets (with deterministic exact-substring index resolution against `raw_text` if only `source_sentence` was recorded).
5. **Visual Region Boxes (`pdf_highlight_rects` / `bbox`):**
   - For `.pdf` files with stored bytes in `pipeline._doc_raw_bytes`, `pymupdf` runs `page.search_for(snippet)` on target `page_number` (falling back to normalized `resolved_bbox / page.rect`) to emit normalized `[x0/w, y0/h, x1/w, y1/h]` highlight rectangles in `[0.0, 1.0]`.
   - For scanned image formats (`.png`, `.jpg`, `.bmp`, `.tiff`), pixel `bbox` overlays scale directly relative to `img.naturalWidth x img.naturalHeight`.
6. **Precision Disclosure (`precision_level`):** Every payload explicitly labels one of `"exact_coordinates"`, `"exact_span"`, `"section_passage"`, or `"best_available"`.

---

## 3. Document-Centric & Graph-Centric Convergence

Both views query the exact same `KnowledgeBase`, `EvidenceRepository`, and `_doc_raw_bytes` store:

- **Graph-Centric (`09 3D Explorer`, `03 Knowledge Base`, `04 Ask Questions`):** Clicking any node opens `/api/kg/entity/{ref}` with clickable **Open Document** and **Open Exact Source** buttons; clicking any edge or evidence card opens `#sourceViewerModal` directly on the supporting page and highlighted span.
- **Document-Centric (`#sourceViewerModal` right panel):** Displays all entities extracted from the opened document, shared cross-document entities (clickable to jump and focus the entity inside `09 3D Explorer`), and extracted triples within that document.
