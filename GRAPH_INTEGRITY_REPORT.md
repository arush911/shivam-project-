# Knowledge Graph Integrity & Provenance Audit Report

**Implementation Module:** `app/graph_analytics.py` (`GraphAnalytics.get_graph_integrity_report`)  
**Endpoint:** `GET /api/kg/integrity`

---

## 1. Validation Rules Audited

Every active Knowledge Graph can be audited deterministically across 12 structural and provenance invariants:

| Integrity Check | Verification Criteria | Expected Healthy State |
|---|---|---|
| `duplicate_entities` | Checks whether distinct `canonical_key`s collapse under `normalize_key` | `0` |
| `possible_duplicate_entities` | Counts pending uncertain similarity/acronym candidates kept separate | Visible (`pending`) until confirmed/rejected |
| `orphan_facts` | Verifies every fact's subject & object resolve to registered `entity_display` keys | `0` |
| `edges_without_evidence` | Verifies every edge has non-empty `source_sentence` and `doc_id` | `0` |
| `missing_source_references` | Verifies extracted facts maintain `supporting_sources` | `0` |
| `broken_document_ids` | Verifies every `supporting_sources[].doc_id` exists in active `pipeline.documents` | `0` |
| `invalid_page_references` | Verifies `1 <= page_number <= doc.page_count` wherever `page_number` is recorded | `0` |
| `duplicate_relationships` | Verifies `(subj_key, pred_key, obj_key, polarity)` uniqueness in `facts` | `0` |
| `conflicting_facts` | Lists detected value, quantitative, and polarity conflicts (explicitly surfaced) | Preserved visibly (`0` silent overwrites) |
| `disconnected_components` | Deterministic BFS component partitioning across entities | Reported (`component_count`) |
| `disconnected_documents` | Documents sharing zero canonical entities with other documents when `docs >= 2` | Reported (`disconnected_documents`) |
| `unresolved_entity_matches` | Pending uncertain candidates + `ambiguous_mentions` | Reported for human review |

---

## 2. Observed Verification Results (Cross-Document Test Scenarios)

### A. 3-Document Chain (`doc_a.txt`, `doc_b.txt`, `doc_c.txt` — Verified in Unit Tests & Live Chromium)
- **Entities:** `7` canonical nodes (`Controller X`, `Motor Y`, `Robotic System Z`, `Gripper G`, `Sensor W`, `Sensor W1`, `Turbine Alpha` / `Bengaluru` in browser 3-doc upload), **Edges:** `5` extracted relationships (`2` cross-doc bridge entities: `Motor Y`, `Robotic System Z`).
- **`integrity_passed`:** `True` (`structural_error_count = 0`).
- All structural checks (`duplicate_entities`, `orphan_facts`, `edges_without_evidence`, `missing_source_references`, `broken_document_ids`, `invalid_page_references`, `duplicate_relationships`) reported **`0`**.
- Uncertain match guard flagged `Sensor W ↔ Sensor W1` (`Similarity: 97.8% · similar_name_distinct_index`) cleanly in `Matches` (`status="pending"`) without auto-merging.

### B. Post-Deletion Recalculation (`DELETE /api/documents/doc_b.txt`)
- Deleting bridge document `doc_b.txt` removed `Motor Y installed_in Robotic System Z`, disconnected `Controller X` from `Sensor W` (`BFS success=False`), kept `Controller X <-> Motor Y` (`doc_a.txt`) and `Robotic System Z <-> Sensor W` (`doc_c.txt`) intact, and maintained **`integrity_passed = True`** (`0` broken document IDs or orphan facts).
