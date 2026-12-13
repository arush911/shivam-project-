"""Cross-Document Knowledge Graph Analytics, Integrity Validation, BFS Exploration & Click-to-Source Locator.

All algorithms are deterministic, explainable, and strictly free of NLP/RAG/LLM/embedding dependencies.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from app.knowledge_base import normalize_key

if TYPE_CHECKING:
    from app.pipeline import SymbolicQAPipeline


class GraphAnalytics:
    """Provides unified cross-document graph exports, entity/path inspection, integrity audits, and source resolution."""

    def __init__(self, pipeline: "SymbolicQAPipeline") -> None:
        self.pipeline = pipeline

    def _compute_connected_components(self) -> List[List[str]]:
        """Deterministic BFS connected-component partitioning over active KB entities."""
        kb = self.pipeline.kb
        adj: Dict[str, Set[str]] = defaultdict(set)
        for k in kb.entity_display:
            adj[k]  # Ensure isolated entities appear
        for f in kb.facts.values():
            sk = normalize_key(f.subject)
            ok = normalize_key(f.object)
            if sk in kb.entity_display and ok in kb.entity_display:
                adj[sk].add(ok)
                adj[ok].add(sk)

        visited: Set[str] = set()
        components: List[List[str]] = []
        for start in sorted(kb.entity_display.keys()):
            if start in visited:
                continue
            comp: List[str] = []
            q: deque[str] = deque([start])
            visited.add(start)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nxt in sorted(adj.get(cur, set())):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            components.append(comp)
        components.sort(key=lambda c: (-len(c), c[0]))
        return components

    def get_unified_graph(
        self,
        doc_id: Optional[str] = None,
        entity_type: Optional[str] = None,
        predicate: Optional[str] = None,
        search: Optional[str] = None,
        max_nodes: int = 120,
        include_possible_matches: bool = True,
    ) -> Dict[str, Any]:
        """Return filtered or full unified cross-document graph payload for 3D and 2D exploration."""
        base = self.pipeline.kb.to_graph_data()
        all_nodes = base.get("nodes", [])
        all_edges = base.get("edges", [])
        possible_matches = base.get("possible_matches", [])

        components = self._compute_connected_components()
        comp_lookup: Dict[str, int] = {}
        for idx, comp in enumerate(components, start=1):
            for k in comp:
                comp_lookup[k] = idx

        for n in all_nodes:
            n["component_id"] = comp_lookup.get(n["id"], 0)
            n["doc_filenames"] = [
                (self.pipeline.documents.get(did) or {}).get("filename", did)
                for did in n.get("doc_ids", [])
            ]

        edges = list(all_edges)
        nodes_by_id = {n["id"]: n for n in all_nodes}

        if doc_id and doc_id != "all":
            edges = [e for e in edges if doc_id in (e.get("doc_ids") or []) or e.get("doc_id") == doc_id]

        if predicate and predicate != "all":
            p_norm = normalize_key(predicate)
            edges = [e for e in edges if e.get("predicate") == p_norm]

        if entity_type and entity_type != "all":
            allowed_keys = {n["id"] for n in all_nodes if n.get("entity_type") == entity_type}
            edges = [e for e in edges if e["source"] in allowed_keys or e["target"] in allowed_keys]
            active_keys = allowed_keys & ({e["source"] for e in edges} | {e["target"] for e in edges} | allowed_keys)
        elif (doc_id and doc_id != "all") or (predicate and predicate != "all"):
            active_keys = {e["source"] for e in edges} | {e["target"] for e in edges}
            if doc_id and doc_id != "all":
                for n in all_nodes:
                    if doc_id in (n.get("doc_ids") or []):
                        active_keys.add(n["id"])
        else:
            active_keys = set(nodes_by_id.keys())

        q_norm = normalize_key(search) if search else ""
        matched_ids: Set[str] = set()
        if q_norm:
            for n in all_nodes:
                blob = " ".join([n.get("label", ""), n.get("entity_id") or "", " ".join(n.get("aliases", []))])
                if q_norm in normalize_key(blob):
                    matched_ids.add(n["id"])
            # Expand 1-hop neighborhood of search matches when searching so context remains visible
            if matched_ids:
                active_keys = set(matched_ids)
                for e in all_edges:
                    if e["source"] in matched_ids or e["target"] in matched_ids:
                        active_keys.add(e["source"])
                        active_keys.add(e["target"])
                edges = [e for e in edges if e["source"] in active_keys and e["target"] in active_keys]

        filtered_nodes = [nodes_by_id[k] for k in active_keys if k in nodes_by_id]
        # Rank hubs + cross-document nodes + search hits first under max_nodes bound
        filtered_nodes.sort(
            key=lambda n: (
                0 if n["id"] in matched_ids else 1,
                0 if n.get("is_cross_doc") else 1,
                -int(n.get("degree", 0)),
                n.get("label", "").lower(),
            )
        )
        total_matching_nodes = len(filtered_nodes)
        truncated = False
        if max_nodes > 0 and len(filtered_nodes) > max_nodes:
            filtered_nodes = filtered_nodes[:max_nodes]
            truncated = True

        visible_keys = {n["id"] for n in filtered_nodes}
        filtered_edges = [e for e in edges if e["source"] in visible_keys and e["target"] in visible_keys]

        cand_edges = []
        if include_possible_matches:
            for m in possible_matches:
                if m.get("status") == "pending" and m["entity_a_key"] in visible_keys and m["entity_b_key"] in visible_keys:
                    cand_edges.append(m)

        doc_summaries = []
        for did, info in self.pipeline.documents.items():
            doc_nodes = [n for n in all_nodes if did in (n.get("doc_ids") or [])]
            shared_count = sum(1 for n in doc_nodes if n.get("is_cross_doc"))
            doc_summaries.append(
                {
                    "doc_id": did,
                    "filename": info.get("filename", did),
                    "file_type": info.get("file_type", ""),
                    "page_count": info.get("page_count", 1),
                    "entity_count": len(doc_nodes),
                    "shared_entity_count": shared_count,
                    "extracted_facts": info.get("extracted_facts", 0),
                }
            )

        return {
            "nodes": filtered_nodes,
            "edges": filtered_edges,
            "possible_match_edges": cand_edges,
            "possible_matches": possible_matches,
            "matched_node_ids": sorted(matched_ids),
            "documents": doc_summaries,
            "stats": {
                "total_nodes": len(all_nodes),
                "visible_nodes": len(filtered_nodes),
                "total_matching_nodes": total_matching_nodes,
                "total_edges": len(all_edges),
                "visible_edges": len(filtered_edges),
                "cross_doc_entities": sum(1 for n in all_nodes if n.get("is_cross_doc")),
                "pending_matches": sum(1 for m in possible_matches if m.get("status") == "pending"),
                "component_count": len(components),
                "truncated": truncated,
            },
        }

    def resolve_entity_key_any(self, entity_ref: str) -> Optional[str]:
        """Resolve canonical entity key by ENT ID, key, display name, or alias."""
        kb = self.pipeline.kb
        ref_clean = (entity_ref or "").strip()
        if not ref_clean:
            return None
        for k, eid in kb.entity_ids.items():
            if eid.lower() == ref_clean.lower():
                return k
        return kb.resolve_entity_key(ref_clean)

    def get_entity_profile(self, entity_ref: str) -> Optional[Dict[str, Any]]:
        """Return full entity provenance, mentioning docs, relationships, and clickable evidence records."""
        kb = self.pipeline.kb
        key = self.resolve_entity_key_any(entity_ref)
        if not key or key not in kb.entity_display:
            return None

        disp = kb.entity_display[key]
        eid = kb.entity_ids.get(key)
        e_type = kb._infer_entity_type(key)
        aliases = sorted(kb.canonical_to_aliases.get(key, set()))
        doc_mentions_map = {
            did: sorted(surfaces) for did, surfaces in kb.entity_doc_mentions.get(key, {}).items()
        }

        outgoing = []
        incoming = []
        citing_docs: Dict[str, Dict[str, Any]] = {}
        supporting_evidence: List[Dict[str, Any]] = []
        seen_ev_keys: Set[Tuple[str, str, str]] = set()
        connected_keys: Set[str] = set()

        def _register_doc_hit(did: str) -> Dict[str, Any]:
            if did not in citing_docs:
                doc_meta = self.pipeline.documents.get(did, {})
                citing_docs[did] = {
                    "doc_id": did,
                    "filename": doc_meta.get("filename", did),
                    "file_type": doc_meta.get("file_type", ""),
                    "page_count": doc_meta.get("page_count", 1),
                    "surface_mentions": doc_mentions_map.get(did, [disp]),
                    "fact_count": 0,
                    "evidence_count": 0,
                }
            return citing_docs[did]

        for fid in list(kb.outgoing.get(key, [])) + list(kb.incoming.get(key, [])):
            f = kb.facts[fid]
            is_out = normalize_key(f.subject) == key
            other_key = normalize_key(f.object if is_out else f.subject)
            connected_keys.add(other_key)
            rel_item = {
                "fact_id": f.fact_id,
                "direction": "outgoing" if is_out else "incoming",
                "subject": f.subject,
                "subject_key": normalize_key(f.subject),
                "predicate": f.predicate,
                "original_predicate": f.original_predicate or f.predicate,
                "object": f.object,
                "object_key": normalize_key(f.object),
                "polarity": f.polarity,
                "fact_type": f.fact_type,
                "confidence": f.confidence,
                "rule_id": f.rule_id,
                "doc_id": f.doc_id,
                "supporting_sources": list(f.supporting_sources),
            }
            if is_out:
                outgoing.append(rel_item)
            else:
                incoming.append(rel_item)

            sources = f.supporting_sources or [kb._build_source_record(f)]
            for src in sources:
                did = str(src.get("doc_id") or f.doc_id)
                d_entry = _register_doc_hit(did)
                d_entry["fact_count"] += 1
                ev_k = (did, str(src.get("location") or f.location), str(src.get("source_sentence") or f.source_sentence))
                if ev_k not in seen_ev_keys:
                    seen_ev_keys.add(ev_k)
                    d_entry["evidence_count"] += 1
                    supporting_evidence.append(
                        {
                            "fact_id": f.fact_id,
                            "predicate": f.predicate,
                            "original_predicate": src.get("original_predicate") or f.original_predicate or f.predicate,
                            "triple": f"({f.subject}, {f.predicate}, {f.object})",
                            "doc_id": did,
                            "filename": src.get("filename") or d_entry["filename"],
                            "segment_id": src.get("segment_id") or f.segment_id,
                            "evidence_unit_id": src.get("evidence_unit_id") or src.get("segment_id") or f.evidence_unit_id,
                            "page_number": src.get("page_number") or f.page_number,
                            "char_start": src.get("char_start") if src.get("char_start") is not None else f.char_start,
                            "char_end": src.get("char_end") if src.get("char_end") is not None else f.char_end,
                            "bbox": src.get("bbox") or f.bbox,
                            "location": src.get("location") or f.location,
                            "section_context": src.get("section_context") or f.section_context,
                            "source_sentence": src.get("source_sentence") or f.source_sentence,
                            "confidence": src.get("confidence", f.confidence),
                            "ocr_confidence": src.get("ocr_confidence", f.ocr_confidence),
                        }
                    )

        # Also check parallel EvidenceRepository for additional passages mentioning this entity/alias
        search_terms = {normalize_key(disp)} | {normalize_key(a) for a in aliases}
        for unit in self.pipeline.evidence_repo.units.values():
            if unit.unit_type == "paragraph":
                continue
            u_norm = unit.normalized_text or normalize_key(unit.text)
            if any(t and len(t) >= 3 and t in u_norm for t in search_terms):
                d_entry = _register_doc_hit(unit.doc_id)
                ev_k = (unit.doc_id, unit.location_label, unit.text)
                if ev_k not in seen_ev_keys:
                    seen_ev_keys.add(ev_k)
                    d_entry["evidence_count"] += 1
                    supporting_evidence.append(
                        {
                            "fact_id": unit.linked_fact_ids[0] if unit.linked_fact_ids else None,
                            "predicate": "mention",
                            "original_predicate": "mentioned in passage",
                            "triple": f"Evidence mention of {disp}",
                            "doc_id": unit.doc_id,
                            "filename": d_entry["filename"],
                            "segment_id": unit.unit_id,
                            "evidence_unit_id": unit.unit_id,
                            "page_number": unit.page_number,
                            "char_start": unit.char_start,
                            "char_end": unit.char_end,
                            "bbox": unit.bbox,
                            "location": unit.location_label,
                            "section_context": unit.section_title,
                            "source_sentence": unit.text,
                            "confidence": unit.ocr_confidence if unit.ocr_confidence is not None else 1.0,
                            "ocr_confidence": unit.ocr_confidence,
                        }
                    )

        matches = [
            m for m in kb.refresh_possible_matches()
            if m.get("entity_a_key") == key or m.get("entity_b_key") == key
        ]
        conflicts = [c.to_dict() for c in kb.get_conflicts_for(disp)]

        return {
            "entity": {
                "entity_id": eid,
                "canonical_key": key,
                "label": disp,
                "entity_type": e_type,
                "aliases": aliases,
                "doc_mentions": doc_mentions_map,
                "doc_count": len(citing_docs),
                "is_cross_doc": len(citing_docs) > 1,
                "has_conflict": bool(conflicts),
                "has_uncertain_match": any(m.get("status") == "pending" for m in matches),
                "resolution_status": (
                    "uncertain_candidate"
                    if any(m.get("status") == "pending" for m in matches)
                    else ("multi_doc_resolved" if len(citing_docs) > 1 else "single_doc_verified")
                ),
            },
            "documents": list(citing_docs.values()),
            "relationships": {"outgoing": outgoing, "incoming": incoming},
            "connected_entities": [
                {
                    "canonical_key": ck,
                    "entity_id": kb.entity_ids.get(ck),
                    "label": kb.entity_display.get(ck, ck),
                    "entity_type": kb._infer_entity_type(ck),
                }
                for ck in sorted(connected_keys)
                if ck in kb.entity_display
            ],
            "supporting_evidence": supporting_evidence,
            "conflicts": conflicts,
            "possible_matches": matches,
        }

    def bfs_explore(
        self,
        source: str,
        target: Optional[str] = None,
        max_depth: int = 4,
    ) -> Dict[str, Any]:
        """Deterministic BFS traversal across unified KG with full queue trace and edge provenance."""
        kb = self.pipeline.kb
        src_key = self.resolve_entity_key_any(source)
        if not src_key or src_key not in kb.entity_display:
            return {
                "success": False,
                "message": f"Source entity '{source}' was not found in the unified Knowledge Graph.",
                "paths": [],
                "visited_order": [],
                "queue_trace": [],
                "traversed_edges": [],
            }

        tgt_key: Optional[str] = None
        if target and target.strip():
            tgt_key = self.resolve_entity_key_any(target)
            if not tgt_key or tgt_key not in kb.entity_display:
                return {
                    "success": False,
                    "message": f"Target entity '{target}' was not found in the unified Knowledge Graph.",
                    "paths": [],
                    "visited_order": [kb.entity_display[src_key]],
                    "queue_trace": [],
                    "traversed_edges": [],
                }

        max_depth = max(1, min(6, int(max_depth)))
        queue: deque[Tuple[str, int, List[Dict[str, Any]]]] = deque([(src_key, 0, [])])
        visited_depth: Dict[str, int] = {src_key: 0}
        visited_order: List[Dict[str, Any]] = [
            {"key": src_key, "label": kb.entity_display[src_key], "entity_id": kb.entity_ids.get(src_key), "depth": 0}
        ]
        queue_trace: List[Dict[str, Any]] = []
        traversed_edges: Dict[str, Dict[str, Any]] = {}
        found_paths: List[List[Dict[str, Any]]] = []
        shortest_len: Optional[int] = None

        while queue:
            curr_key, depth, path = queue.popleft()
            queue_trace.append(
                {
                    "popped": kb.entity_display.get(curr_key, curr_key),
                    "depth": depth,
                    "queue_remaining": len(queue),
                }
            )
            if depth >= max_depth:
                continue
            if shortest_len is not None and depth >= shortest_len:
                continue

            neighbors: List[Tuple[str, Any, str]] = []
            for fid in kb.outgoing.get(curr_key, []):
                f = kb.facts[fid]
                if f.polarity == "positive" and f.fact_type == "extracted":
                    neighbors.append(("out", f, normalize_key(f.object)))
            for fid in kb.incoming.get(curr_key, []):
                f = kb.facts[fid]
                if f.polarity == "positive" and f.fact_type == "extracted":
                    neighbors.append(("in", f, normalize_key(f.subject)))
            if not neighbors:
                for fid in kb.outgoing.get(curr_key, []):
                    f = kb.facts[fid]
                    if f.polarity == "positive":
                        neighbors.append(("out", f, normalize_key(f.object)))
                for fid in kb.incoming.get(curr_key, []):
                    f = kb.facts[fid]
                    if f.polarity == "positive":
                        neighbors.append(("in", f, normalize_key(f.subject)))

            for direction, fact, next_key in neighbors:
                if next_key not in kb.entity_display:
                    continue
                edge_rec = {
                    "fact_id": fact.fact_id,
                    "direction": direction,
                    "from_key": curr_key,
                    "from_label": kb.entity_display[curr_key],
                    "to_key": next_key,
                    "to_label": kb.entity_display[next_key],
                    "subject": fact.subject,
                    "predicate": fact.predicate,
                    "original_predicate": fact.original_predicate or fact.predicate,
                    "object": fact.object,
                    "fact_type": fact.fact_type,
                    "doc_id": fact.doc_id,
                    "doc_ids": sorted({s.get("doc_id") for s in fact.supporting_sources if s.get("doc_id")} or {fact.doc_id}),
                    "page_number": fact.page_number,
                    "char_start": fact.char_start,
                    "char_end": fact.char_end,
                    "bbox": fact.bbox,
                    "segment_id": fact.segment_id,
                    "evidence_unit_id": fact.evidence_unit_id or fact.segment_id,
                    "location": fact.location,
                    "source_sentence": fact.source_sentence,
                }
                traversed_edges[fact.fact_id] = edge_rec
                new_path = path + [edge_rec]
                if tgt_key is not None and next_key == tgt_key:
                    shortest_len = len(new_path)
                    found_paths.append(new_path)
                    continue
                next_depth = depth + 1
                if next_key not in visited_depth:
                    visited_depth[next_key] = next_depth
                    visited_order.append(
                        {
                            "key": next_key,
                            "label": kb.entity_display[next_key],
                            "entity_id": kb.entity_ids.get(next_key),
                            "depth": next_depth,
                        }
                    )
                    queue.append((next_key, next_depth, new_path))

        if tgt_key is not None:
            if not found_paths:
                return {
                    "success": False,
                    "mode": "path_search",
                    "source": kb.entity_display[src_key],
                    "target": kb.entity_display[tgt_key],
                    "message": f"No supported relational path connects '{kb.entity_display[src_key]}' and '{kb.entity_display[tgt_key]}' within depth {max_depth}.",
                    "paths": [],
                    "highlighted_node_ids": [src_key, tgt_key],
                    "highlighted_edge_ids": [],
                    "docs_spanned": [],
                    "is_cross_document": False,
                    "visited_order": visited_order,
                    "queue_trace": queue_trace,
                    "traversed_edges": list(traversed_edges.values()),
                }

            primary_path = found_paths[0]
            h_nodes: List[str] = [src_key]
            h_edges: List[str] = []
            docs_spanned: Set[str] = set()
            for hop in primary_path:
                h_nodes.append(hop["to_key"])
                h_edges.append(hop["fact_id"])
                docs_spanned.update(hop["doc_ids"])
            return {
                "success": True,
                "mode": "path_search",
                "source": kb.entity_display[src_key],
                "target": kb.entity_display[tgt_key],
                "message": f"Found {len(found_paths)} shortest path(s) of length {len(primary_path)} spanning {len(docs_spanned)} document(s).",
                "paths": found_paths[:5],
                "highlighted_node_ids": list(dict.fromkeys(h_nodes)),
                "highlighted_edge_ids": h_edges,
                "docs_spanned": sorted(docs_spanned),
                "is_cross_document": len(docs_spanned) > 1,
                "visited_order": visited_order,
                "queue_trace": queue_trace,
                "traversed_edges": list(traversed_edges.values()),
            }

        return {
            "success": True,
            "mode": "neighborhood",
            "source": kb.entity_display[src_key],
            "target": None,
            "message": f"Explored {len(visited_order)} connected entities within depth {max_depth}.",
            "paths": [],
            "highlighted_node_ids": [v["key"] for v in visited_order],
            "highlighted_edge_ids": list(traversed_edges.keys()),
            "docs_spanned": sorted({d for e in traversed_edges.values() for d in e["doc_ids"]}),
            "is_cross_document": len({d for e in traversed_edges.values() for d in e["doc_ids"]}) > 1,
            "visited_order": visited_order,
            "queue_trace": queue_trace,
            "traversed_edges": list(traversed_edges.values()),
        }

    def get_cross_document_intelligence(self) -> Dict[str, Any]:
        """Compute shared entities, cross-doc chains, corroborated facts, and disconnected documents."""
        graph = self.get_unified_graph(max_nodes=500, include_possible_matches=True)
        nodes = graph["nodes"]
        edges = graph["edges"]
        kb = self.pipeline.kb

        common_entities = [n for n in nodes if n.get("is_cross_doc")]
        doc_to_entities: Dict[str, Set[str]] = defaultdict(set)
        for n in nodes:
            for did in n.get("doc_ids", []):
                doc_to_entities[did].add(n["id"])

        doc_ids = sorted(self.pipeline.documents.keys())
        doc_pairs = []
        connected_docs: Set[str] = set()
        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                d1, d2 = doc_ids[i], doc_ids[j]
                shared = sorted(doc_to_entities[d1] & doc_to_entities[d2])
                if shared:
                    connected_docs.add(d1)
                    connected_docs.add(d2)
                    doc_pairs.append(
                        {
                            "doc_a": d1,
                            "doc_b": d2,
                            "shared_count": len(shared),
                            "shared_entities": [
                                {"key": k, "label": kb.entity_display.get(k, k), "entity_id": kb.entity_ids.get(k)}
                                for k in shared
                            ],
                        }
                    )

        multi_doc_rels = [e for e in edges if e.get("supporting_doc_count", 0) > 1]

        # Discover 2-hop cross-document chains passing through bridge entities
        cross_doc_chains: List[Dict[str, Any]] = []
        seen_chains: Set[Tuple[str, str]] = set()
        for hub in common_entities[:30]:
            hk = hub["id"]
            inc = [e for e in edges if e["target"] == hk or e["source"] == hk]
            for i in range(len(inc)):
                for j in range(i + 1, len(inc)):
                    e1, e2 = inc[i], inc[j]
                    d1 = set(e1.get("doc_ids") or [])
                    d2 = set(e2.get("doc_ids") or [])
                    if d1 and d2 and d1 != d2:
                        sig = tuple(sorted([e1["id"], e2["id"]]))
                        if sig in seen_chains:
                            continue
                        seen_chains.add(sig)
                        cross_doc_chains.append(
                            {
                                "bridge_entity": hub["label"],
                                "bridge_key": hk,
                                "edge_a": {
                                    "fact_id": e1["id"],
                                    "triple": f"({e1['source_label']}, {e1['predicate']}, {e1['target_label']})",
                                    "doc_ids": e1["doc_ids"],
                                },
                                "edge_b": {
                                    "fact_id": e2["id"],
                                    "triple": f"({e2['source_label']}, {e2['predicate']}, {e2['target_label']})",
                                    "doc_ids": e2["doc_ids"],
                                },
                            }
                        )
                        if len(cross_doc_chains) >= 40:
                            break
                if len(cross_doc_chains) >= 40:
                    break

        components = self._compute_connected_components()
        disconnected_docs = [did for did in doc_ids if len(doc_ids) > 1 and did not in connected_docs]

        return {
            "total_documents": len(doc_ids),
            "common_entities": common_entities,
            "document_pairs": doc_pairs,
            "multi_doc_relationships": multi_doc_rels,
            "cross_doc_chains": cross_doc_chains,
            "single_doc_entity_count": sum(1 for n in nodes if not n.get("is_cross_doc")),
            "unresolved_matches": [m for m in kb.refresh_possible_matches() if m.get("status") == "pending"],
            "ambiguous_mentions": {k: sorted(v) for k, v in kb.ambiguous_mentions.items()},
            "conflicts": [c.to_dict() for c in kb.conflicts.values()],
            "component_count": len(components),
            "components": [
                {"component_id": idx, "size": len(comp), "entities": [kb.entity_display.get(k, k) for k in comp[:10]]}
                for idx, comp in enumerate(components, start=1)
            ],
            "disconnected_documents": disconnected_docs,
            "documents": graph["documents"],
        }

    def get_graph_integrity_report(self) -> Dict[str, Any]:
        """Run deterministic structural & provenance integrity validation over unified graph."""
        kb = self.pipeline.kb
        docs = self.pipeline.documents

        # 1. Duplicate entities check (normalized key collisions)
        norm_seen: Dict[str, List[str]] = defaultdict(list)
        for k, disp in kb.entity_display.items():
            norm_seen[normalize_key(disp)].append(k)
        duplicate_entities = [ks for ks in norm_seen.values() if len(ks) > 1]

        # 2. Possible duplicate entities (pending uncertain matches)
        matches = kb.refresh_possible_matches()
        pending_matches = [m for m in matches if m.get("status") == "pending"]

        # 3. Orphan facts, edges without evidence, missing sources, broken docs, invalid pages, duplicate relations
        orphan_facts: List[str] = []
        edges_without_evidence: List[str] = []
        missing_source_refs: List[str] = []
        broken_doc_ids: List[Dict[str, Any]] = []
        invalid_page_refs: List[Dict[str, Any]] = []
        seen_rel_keys: Dict[Tuple[str, str, str, str], str] = {}
        duplicate_relationships: List[Tuple[str, str]] = []

        for fid, f in kb.facts.items():
            sk = normalize_key(f.subject)
            ok = normalize_key(f.object)
            if sk not in kb.entity_display or ok not in kb.entity_display:
                orphan_facts.append(fid)
            if not (f.source_sentence and f.source_sentence.strip()) or not (f.doc_id and f.doc_id.strip()):
                edges_without_evidence.append(fid)
            if not f.supporting_sources and f.fact_type == "extracted":
                missing_source_refs.append(fid)

            rk = (sk, normalize_key(f.predicate), ok, f.polarity)
            if rk in seen_rel_keys:
                duplicate_relationships.append((seen_rel_keys[rk], fid))
            else:
                seen_rel_keys[rk] = fid

            sources = f.supporting_sources or [{"doc_id": f.doc_id, "page_number": f.page_number}]
            for src in sources:
                did = src.get("doc_id")
                if docs and did not in docs:
                    broken_doc_ids.append({"fact_id": fid, "doc_id": did})
                p_num = src.get("page_number")
                if p_num is not None and did in docs:
                    max_p = max(1, int(docs[did].get("page_count") or 1))
                    if p_num < 1 or p_num > max_p:
                        invalid_page_refs.append({"fact_id": fid, "doc_id": did, "page_number": p_num, "max_pages": max_p})

        components = self._compute_connected_components()
        cross_doc = self.get_cross_document_intelligence()
        structural_errors = (
            len(duplicate_entities)
            + len(orphan_facts)
            + len(edges_without_evidence)
            + len(broken_doc_ids)
            + len(invalid_page_refs)
            + len(duplicate_relationships)
        )

        return {
            "integrity_passed": structural_errors == 0,
            "structural_error_count": structural_errors,
            "total_entities": len(kb.entity_display),
            "total_relationships": len(kb.facts),
            "checks": {
                "duplicate_entities": {"count": len(duplicate_entities), "items": duplicate_entities},
                "possible_duplicate_entities": {"count": len(pending_matches), "items": pending_matches},
                "orphan_facts": {"count": len(orphan_facts), "items": orphan_facts},
                "edges_without_evidence": {"count": len(edges_without_evidence), "items": edges_without_evidence},
                "missing_source_references": {"count": len(missing_source_refs), "items": missing_source_refs},
                "broken_document_ids": {"count": len(broken_doc_ids), "items": broken_doc_ids},
                "invalid_page_references": {"count": len(invalid_page_refs), "items": invalid_page_refs},
                "duplicate_relationships": {"count": len(duplicate_relationships), "items": duplicate_relationships},
                "conflicting_facts": {"count": len(kb.conflicts), "items": [c.to_dict() for c in kb.conflicts.values()]},
                "disconnected_components": {"count": len(components), "multi_component": len(components) > 1},
                "disconnected_documents": {"count": len(cross_doc["disconnected_documents"]), "items": cross_doc["disconnected_documents"]},
                "unresolved_entity_matches": {"count": len(pending_matches) + len(kb.ambiguous_mentions), "items": pending_matches},
            },
        }

    def get_source_navigation_payload(
        self,
        doc_id: str,
        segment_id: Optional[str] = None,
        fact_id: Optional[str] = None,
        unit_id: Optional[str] = None,
        page_number: Optional[int] = None,
        char_start: Optional[int] = None,
        char_end: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Resolve exact Click-to-Source document view payload following the coordinate hierarchy."""
        doc_info = self.pipeline.documents.get(doc_id)
        if not doc_info:
            return None

        target_fact = self.pipeline.kb.get_fact(fact_id) if fact_id else None
        target_unit = self.pipeline.evidence_repo.units.get(unit_id or segment_id) if (unit_id or segment_id) else None

        resolved_seg_id = segment_id or (target_unit.unit_id if target_unit else None) or (target_fact.segment_id if target_fact else None)
        resolved_page = page_number
        resolved_cstart = char_start
        resolved_cend = char_end
        resolved_bbox: Optional[List[float]] = None
        resolved_snippet = ""
        resolved_section = None
        resolved_location = None

        if target_fact:
            src_rec = next(
                (s for s in target_fact.supporting_sources if s.get("doc_id") == doc_id),
                None,
            )
            if src_rec:
                resolved_seg_id = resolved_seg_id or src_rec.get("segment_id") or src_rec.get("evidence_unit_id")
                if resolved_page is None:
                    resolved_page = src_rec.get("page_number")
                if resolved_cstart is None:
                    resolved_cstart = src_rec.get("char_start")
                if resolved_cend is None:
                    resolved_cend = src_rec.get("char_end")
                resolved_bbox = src_rec.get("bbox")
                resolved_snippet = src_rec.get("source_sentence") or target_fact.source_sentence
                resolved_section = src_rec.get("section_context") or target_fact.section_context
                resolved_location = src_rec.get("location") or target_fact.location
            else:
                if resolved_page is None:
                    resolved_page = target_fact.page_number
                if resolved_cstart is None:
                    resolved_cstart = target_fact.char_start
                if resolved_cend is None:
                    resolved_cend = target_fact.char_end
                resolved_bbox = target_fact.bbox
                resolved_snippet = target_fact.source_sentence
                resolved_section = target_fact.section_context
                resolved_location = target_fact.location

        if target_unit:
            if resolved_page is None:
                resolved_page = target_unit.page_number
            if resolved_cstart is None:
                resolved_cstart = target_unit.char_start
            if resolved_cend is None:
                resolved_cend = target_unit.char_end
            if not resolved_bbox:
                resolved_bbox = target_unit.bbox
            if not resolved_snippet:
                resolved_snippet = target_unit.text
            resolved_section = resolved_section or target_unit.section_title
            resolved_location = resolved_location or target_unit.location_label

        # Fallback match against document segments if offsets still missing
        segments = doc_info.get("segments", [])
        if resolved_seg_id:
            for seg in segments:
                if seg.get("segment_id") == resolved_seg_id:
                    if resolved_page is None:
                        resolved_page = seg.get("page_number")
                    if resolved_cstart is None:
                        resolved_cstart = seg.get("char_start")
                    if resolved_cend is None:
                        resolved_cend = seg.get("char_end")
                    if not resolved_bbox:
                        resolved_bbox = seg.get("bbox")
                    if not resolved_snippet:
                        resolved_snippet = seg.get("text", "")
                    resolved_section = resolved_section or seg.get("section_title")
                    resolved_location = resolved_location or seg.get("location_label")
                    break

        if resolved_cstart is None and resolved_snippet and doc_info.get("raw_text"):
            idx = doc_info["raw_text"].find(resolved_snippet)
            if idx >= 0:
                resolved_cstart = idx
                resolved_cend = idx + len(resolved_snippet)

        if resolved_page is None:
            resolved_page = 1

        if resolved_page is not None and (resolved_bbox or (resolved_cstart is not None and resolved_cend is not None)):
            precision_level = "exact_coordinates"
        elif resolved_cstart is not None and resolved_cend is not None:
            precision_level = "exact_span"
        elif resolved_snippet:
            precision_level = "section_passage"
        else:
            precision_level = "best_available"

        # Compute PDF page visual highlight rects if PDF bytes available
        file_type = str(doc_info.get("file_type", "")).lower()
        raw_bytes = self.pipeline.get_raw_document_bytes(doc_id)
        pdf_highlight_rects: List[List[float]] = []
        page_image_available = False
        if file_type == ".pdf" and raw_bytes:
            page_image_available = True
            try:
                import pymupdf as fitz

                doc = fitz.open(stream=raw_bytes, filetype="pdf")
                p_idx = max(0, min(len(doc) - 1, int(resolved_page) - 1))
                page = doc[p_idx]
                pw, ph = float(page.rect.width or 1.0), float(page.rect.height or 1.0)
                if resolved_snippet:
                    needle = resolved_snippet[:96].strip()
                    rects = page.search_for(needle) or (page.search_for(resolved_snippet[:48].strip()) if len(needle) > 48 else [])
                    for r in rects[:6]:
                        pdf_highlight_rects.append([round(r.x0 / pw, 4), round(r.y0 / ph, 4), round(r.x1 / pw, 4), round(r.y1 / ph, 4)])
                if not pdf_highlight_rects and resolved_bbox and len(resolved_bbox) == 4:
                    bx0, by0, bx1, by1 = resolved_bbox
                    pdf_highlight_rects.append([round(bx0 / pw, 4), round(by0 / ph, 4), round(bx1 / pw, 4), round(by1 / ph, 4)])
                doc.close()
            except Exception:
                pass
        elif file_type in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"} and (raw_bytes or doc_info.get("visual_pages")):
            page_image_available = True

        # Gather document-centric view entities, facts, and cross-document shared entities
        doc_facts = []
        doc_entities_map: Dict[str, Dict[str, Any]] = {}
        for f in self.pipeline.kb.facts.values():
            f_docs = {s.get("doc_id") for s in f.supporting_sources if s.get("doc_id")} or {f.doc_id}
            if doc_id not in f_docs:
                continue
            doc_facts.append(f.to_dict())
            for name in (f.subject, f.object):
                k = normalize_key(name)
                if k not in doc_entities_map and k in self.pipeline.kb.entity_display:
                    all_d = sorted(self.pipeline.kb.entity_doc_mentions.get(k, {}).keys())
                    doc_entities_map[k] = {
                        "canonical_key": k,
                        "entity_id": self.pipeline.kb.entity_ids.get(k),
                        "label": self.pipeline.kb.entity_display[k],
                        "entity_type": self.pipeline.kb._infer_entity_type(k),
                        "shared_with_docs": [d for d in all_d if d != doc_id],
                    }

        return {
            "doc_id": doc_id,
            "filename": doc_info.get("filename", doc_id),
            "file_type": file_type,
            "page_count": max(1, int(doc_info.get("page_count") or 1)),
            "ocr_used": bool(doc_info.get("ocr_used", False)),
            "target": {
                "fact_id": fact_id,
                "segment_id": resolved_seg_id,
                "evidence_unit_id": unit_id or resolved_seg_id,
                "page_number": resolved_page,
                "char_start": resolved_cstart,
                "char_end": resolved_cend,
                "bbox": resolved_bbox,
                "pdf_highlight_rects": pdf_highlight_rects,
                "snippet": resolved_snippet,
                "section_context": resolved_section,
                "location": resolved_location or f"Page {resolved_page}",
                "precision_level": precision_level,
            },
            "page_image_available": page_image_available,
            "raw_text": doc_info.get("raw_text", ""),
            "segments": segments,
            "visual_pages": doc_info.get("visual_pages", []),
            "document_entities": sorted(doc_entities_map.values(), key=lambda x: x["label"].lower()),
            "document_facts": doc_facts,
            "shared_entities": [e for e in doc_entities_map.values() if e["shared_with_docs"]],
        }
