# Unified Cross-Document Knowledge Graph, Entity Resolution & Provenance Architecture

**Project:** AI-Based Document Question Answering System  
**Module Scope:** `app/models.py`, `app/extractor.py`, `app/predicate_registry.py`, `app/knowledge_base.py`, `app/graph_analytics.py`, `app/workspace_manager.py`, `app/main.py`, `frontend/explorer3d.js`  
**Compliance:** Strictly Zero NLP / Zero RAG / Zero Embeddings / Zero Vector DBs / Zero LLMs

---

## 1. Root Deficiencies Resolved

Prior to this upgrade, `SymbolicQAPipeline` (`app/pipeline.py`) maintained a shared `KnowledgeBase`, `EvidenceRepository`, and `SymbolicReasoningEngine`, yet suffered from four structural barriers to cross-document graph intelligence:

1. **Provenance Loss at Triple Creation:** `DocumentSegment` (`app/models.py`) and `EvidenceUnit` recorded `segment_id`, `page_number`, `char_start`, `char_end`, and `bbox`, whereas `Fact` and `KnowledgeBase._build_source_record` retained only string `location` and `source_sentence`.
2. **Incomplete Engineering / System Relationship Coverage:** Statements such as `installed_in`, `connected_to`, `communicates_with`, `controls`, `monitors`, `depends_on`, and `produces` lacked dedicated extraction grammars and canonical predicates.
3. **Uncertain Match & Surface Variant Handling:** Minor formatting variants (`Controller-X` vs. `Controller X`) failed to resolve to one canonical node, while genuinely distinct near-matches (`Sensor W` vs. `Sensor W1`, `Delta Robotics` vs. `Delta Robotic`) needed a safe review queue (`possible_matches`) without risky auto-merging.
4. **Absence of Unified Cross-Doc Graph Analytics, Integrity Validation & 3D Exploration:** There were no endpoints or UI tools for cross-document BFS paths, disconnected-document detection, structural integrity checks, interactive 3D WebGL graph exploration, or coordinate-accurate Click-to-Source viewing.

---

## 2. Unified System Architecture & API Surface

- **Document Ingestion & Persistent Workspaces (`app/ingestion.py`, `app/pipeline.py`, `app/workspace_manager.py`):** Preserves raw uploaded file bytes in `_doc_raw_bytes[doc_id]` alongside `segments`, `visual_pages`, and `page_count`. `WorkspaceManager` isolates per-device workspaces (`X-Workspace-Id` / `dqa_workspace_id` cookie) atomically on disk (`/app/storage` or `DQA_STORAGE_DIR`), preserving documents and `match_actions` across container restarts.
- **Fact Extraction & Asymmetric Predicate Registry (`app/extractor.py`, `app/predicate_registry.py`):** Adds 7 deterministic regex patterns (`EXT_INSTALLED_IN_1`, `EXT_CONNECTED_TO_1`, `EXT_COMMUNICATES_WITH_1`, `EXT_CONTROLS_1`, `EXT_MONITORS_1`, `EXT_DEPENDS_ON_1`, `EXT_PRODUCES_1`, priorities `60–63`, totaling `52` rules across `80` canonical predicates), preserving verbatim `original_predicate` and `NON_EQUIVALENT_PAIRS` (`created_by != supplied_by`, `owns != manages`, `owned_by != managed_by`).
- **3D WebGL Explorer & Mobile Fallback (`frontend/explorer3d.js`, `frontend/vendor/three.min.js`, `frontend/app.js`):** Locally vendored **Three.js r149** powers workspace **`09 3D Explorer`** (`mobile 2D / Card Mode` under `@media (max-width: 860px)`), wired directly to backend KG, BFS, and `#sourceViewerModal` provenance APIs:

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/kg/unified` | `GET` | Unified cross-document graph (`nodes`, `edges`, `possible_match_edges`, `documents`, `stats`) with `doc_id`, `entity_type`, `predicate`, `search`, and `max_nodes` filters |
| `/api/kg/entity/{entity_ref}` | `GET` | Canonical entity profile: ID, type, aliases, mentioning documents, relationships, conflicts, uncertain matches, and evidence records |
| `/api/kg/path` | `GET` | Depth-limited BFS (`source`, optional `target`, `max_depth`) returning `visited_order`, `queue_trace`, `traversed_edges`, `docs_spanned`, and `is_cross_document` |
| `/api/kg/cross-document` | `GET` | Shared bridge entities, document-pair overlap, corroborated multi-doc facts, 2-hop cross-doc chains, components, and disconnected documents |
| `/api/kg/integrity` | `GET` | 12-invariant structural & provenance validation audit (`GraphAnalytics.get_graph_integrity_report`) |
| `/api/kg/entity-match/confirm` | `POST` | Explicitly merge an uncertain candidate pair (`match_id`), updating provenance & recomputing inferences |
| `/api/kg/entity-match/reject` | `POST` | Mark an uncertain candidate pair distinct (`status="rejected"`) |
| `/api/documents/{doc_id}/source` | `GET` | Coordinate-hierarchical source locator returning `page_number`, `char_start`, `char_end`, `bbox`, `pdf_highlight_rects`, `precision_level`, and Document-Centric entities/triples |
| `/api/documents/{doc_id}/page/{page_num}` | `GET` | Streams `image/png` rendering of target PDF page (PyMuPDF `dpi=150`) or scanned image document |

---

## 3. Deterministic Entity & Relation Resolution Cascade (`app/knowledge_base.py`)

Every canonical entity stores `canonical_key` (`normalize_key`), `entity_id` (`ENT0001..`), `label`, `entity_type` (`person`, `organization`, `location`, `system_device`, `concept_metric`, `entity`), `aliases`, `doc_mentions`, and `resolution_status` (`uncertain_candidate` | `multi_doc_resolved` | `single_doc_verified`):

1. **Exact Normalized Key (`normalize_key`):** Matches identical whitespace-collapsed lowercase NFKC strings across documents.
2. **Registered Acronym & Explicit Alias Lookup (`alias_to_canonical`):** Resolves explicit document-extracted parenthetical definitions unless flagged in `ambiguous_acronyms` / `ambiguous_mentions`.
3. **Conservative Punctuation-Fold Matching (`punctuation_fold_key`):** Folds hyphens/periods/slashes (`Controller-X` ↔ `Controller X`, `Motor-Y` ↔ `Motor Y`) only when normalized form is `>= 4` chars and maps uniquely (`len(fold_matches) == 1`).
4. **Order-Independent Honorific & Unambiguous Surname Resolution (`_record_surname_for_entity`):** Matches `"Mr Scully"` ↔ `"Paul Scully"` regardless of upload order, demoting back to ambiguity if another person shares the surname.
5. **Uncertain Similarity Guard (`refresh_possible_matches`):** Computes pure-Python `_jaro_winkler(fold_a, fold_b)` and token Jaccard. Pairs with distinct numeric/version suffixes (`Sensor W` vs. `Sensor W1`), distinct type heads (`Delta Systems` vs. `Delta Robotics`), or high similarity (`sim >= 0.87`) without exact identity are **never auto-merged**; they are queued as `MATCH::<key_a>::<key_b>` (`status="pending"`) for human confirmation or rejection.

---

## 4. Coordinate-Hierarchical Click-to-Source Provenance (`app/graph_analytics.py`)

Every `Fact` and `supporting_sources` entry retains `doc_id`, `filename`, `fact_id`, `segment_id`, `evidence_unit_id` (`#row_{r}`, `#list_r{r}`, `#col_{c}`), `page_number`, `char_start`, `char_end`, `bbox`, `section_context`, `location`, `original_predicate`, and verbatim `source_sentence`.

`GraphAnalytics.get_source_navigation_payload()` resolves clicked nodes, edges, BFS hops, KB triples, and QA evidence strictly without falling back to another document:
1. Exact `doc_id` lookup -> 2. `fact_id` / `unit_id` / `segment_id` lookup -> 3. Exact `page_number` -> 4. `char_start` & `char_end` offset slicing inside `raw_text` -> 5. Visual overlays (`pymupdf` `page.search_for(snippet)` -> normalized `pdf_highlight_rects` for PDFs; natural-dimension `bbox` for images) -> 6. Explicit `precision_level` disclosure (`exact_coordinates`, `exact_span`, `section_passage`, or `best_available`).

Inside `#sourceViewerModal`, users simultaneously inspect the exact source page/span on the left and a **Document-Centric** panel on the right showing all document entities, shared cross-document entities (clickable to focus in `09 3D Explorer`), and document triples.
