# Unified Cross-Document Knowledge Graph Architecture

**Project:** AI-Based Document Question Answering System  
**Scope:** Local Implementation Upgrade (Phases 1–10; Zero NLP / Zero RAG / Zero LLMs)

---

## 1. Phase 1 Audit Summary & Root Deficiencies Resolved

Prior to this upgrade, `SymbolicQAPipeline` (`app/pipeline.py`) maintained a shared `KnowledgeBase` (`app/knowledge_base.py`), `EvidenceRepository` (`app/evidence_repository.py`), and `SymbolicReasoningEngine` (`app/reasoning.py`), yet suffered from four structural barriers to true cross-document graph intelligence:

1. **Provenance Loss at Triple Creation:** `DocumentSegment` (`app/models.py`) and `EvidenceUnit` recorded `segment_id`, `page_number`, `char_start`, `char_end`, and `bbox`, whereas `Fact` (`app/models.py`), `RuleBasedExtractor` (`app/extractor.py`), and `KnowledgeBase._build_source_record` (`app/knowledge_base.py`) retained only string `location` and `source_sentence`. Exact click-to-page / click-to-offset navigation was impossible without fragile text matching.
2. **Incomplete Engineering / System Relationship Coverage:** Statements such as `"Motor Y is installed in Robotic System Z"` (`installed_in`), `"X is connected to Y"` (`connected_to`), `"X communicates with Y"` (`communicates_with`), `"X controls Y"` (`controls`), `"X monitors Y"` (`monitors`), `"X depends on Y"` (`depends_on`), and `"X produces Y"` (`produces`) had no dedicated extraction grammars or canonical specs.
3. **Uncertain Match & Surface Variant Handling:** Minor formatting variants (`Controller-X` vs. `Controller X`) failed to resolve to one canonical node, while genuinely distinct near-matches (`Sensor W` vs. `Sensor W1`, `Delta Robotics` vs. `Delta Robotic`) had no inspectable candidate-review queue (`possible_matches`) with explicit confirmation/rejection.
4. **Absence of Unified Cross-Doc Graph Analytics, Integrity Validation & 3D Exploration:** There were no dedicated endpoints or UI tools for cross-document path discovery, component/disconnected-document analysis, structural integrity checks, interactive 3D WebGL graph exploration, or coordinate-accurate original source viewing.

---

## 2. Unified System Architecture

All existing deterministic subsystems remain intact and are unified through **`GraphAnalytics`** (`app/graph_analytics.py`):

- **Document Ingestion & Binary Source Store (`app/ingestion.py`, `app/pipeline.py`):**
  - `SymbolicQAPipeline` preserves uploaded/ingested raw file bytes in `_doc_raw_bytes[doc_id]` alongside `documents[doc_id]` metadata (`raw_text`, `segments`, `visual_pages`, `page_count`).
  - Disk persistence in `WorkspaceManager` (`app/workspace_manager.py`) stores raw documents and entity-match approvals (`match_actions`) in `manifest.json` per workspace so multi-document graphs restore cleanly across restarts.
- **Fact Extraction & Relation Normalization (`app/extractor.py`, `app/predicate_registry.py`):**
  - Added 7 deterministic regex rules at priorities `60–63` (`EXT_INSTALLED_IN_1`, `EXT_CONNECTED_TO_1`, `EXT_COMMUNICATES_WITH_1`, `EXT_CONTROLS_1`, `EXT_MONITORS_1`, `EXT_DEPENDS_ON_1`, `EXT_PRODUCES_1`), placed strictly after `EXT_IS_A_2` (priority `55`) so existing baselines (`Atlas Control Kernel is a deterministic control engine`) remain unchanged (`1.0` benchmark extraction F1 preserved).
  - Every `Fact` records `original_predicate` (verbatim clause relation wording) alongside normalized canonical `predicate`.
- **Unified Cross-Document Knowledge Graph (`app/knowledge_base.py`):**
  - Central entity registry (`entity_ids`: `ENT0001..`, `entity_display`, `canonical_to_aliases`, `entity_doc_mentions`, `possible_matches`).
  - Every canonical triple carries `supporting_sources` aggregating source provenance across all confirming documents, plus active conflict detection (`ConflictRecord`) across and within documents.
- **Cross-Document Analytics & BFS Engine (`app/graph_analytics.py`):**
  - Exposes `get_unified_graph`, `get_entity_profile`, `bfs_explore`, `get_cross_document_intelligence`, `get_graph_integrity_report`, and `get_source_navigation_payload`.
- **FastAPI Backend (`app/main.py`) & 3D WebGL Explorer (`frontend/explorer3d.js`, `frontend/vendor/three.min.js`, `frontend/app.js`):**
  - Locally vendored **Three.js r149** (`frontend/vendor/three.min.js`) powers the `09 3D Explorer` page with zero external CDN or build-tool dependencies.
  - Clicking any entity node, edge, BFS hop, KB triple, or QA evidence item opens `#sourceViewerModal` backed by `/api/documents/{doc_id}/source` and `/api/documents/{doc_id}/page/{page_num}`.

---

## 3. API Endpoints Added

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/kg/unified` | `GET` | Unified cross-document graph (`nodes`, `edges`, `possible_match_edges`, `documents`, `stats`) with `doc_id`, `entity_type`, `predicate`, `search`, and `max_nodes` filters |
| `/api/kg/entity/{entity_ref}` | `GET` | Full entity profile: canonical ID, type, aliases, mentioning documents, relationships, conflicts, uncertain matches, and evidence records |
| `/api/kg/path` | `GET` | Depth-limited BFS (`source`, optional `target`, `max_depth`) with `visited_order`, `queue_trace`, `traversed_edges`, `docs_spanned`, and `is_cross_document` |
| `/api/kg/cross-document` | `GET` | Shared bridge entities, document-pair overlap, corroborated multi-doc facts, 2-hop cross-doc chains, components, and disconnected documents |
| `/api/kg/integrity` | `GET` | 12-check structural & provenance validation report (`duplicate_entities`, `orphan_facts`, `broken_document_ids`, `invalid_page_references`, etc.) |
| `/api/kg/entity-match/confirm` | `POST` | Explicitly merge an uncertain candidate pair (`match_id`) while preserving provenance and recomputing inferences |
| `/api/kg/entity-match/reject` | `POST` | Mark an uncertain candidate pair distinct (`status="rejected"`) |
| `/api/documents/{doc_id}/source` | `GET` | Coordinate-hierarchical source locator returning `page_number`, `char_start`, `char_end`, `bbox`, `pdf_highlight_rects`, `precision_level`, and document context |
| `/api/documents/{doc_id}/page/{page_num}` | `GET` | Streams `image/png` rendering of target PDF page (PyMuPDF `dpi=150`) or scanned image document |
