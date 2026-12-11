"""Symbolic Knowledge Base and Labeled Knowledge Graph store.

Stores Subject-Predicate-Object triples with full provenance, deduplication,
canonical entity indexing, graph adjacency lists, conflict detection, and JSON
serialization/visualization export.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.models import ConflictRecord, Fact


# Predicates expected to have a single canonical value per subject
SINGLE_VALUED_PREDICATES: Set[str] = {"located_in", "founded_in"}


def normalize_key(label: str) -> str:
    """Canonical lowercase key for entity matching and indexing."""
    return " ".join(label.strip().lower().split())


class KnowledgeBase:
    """In-memory symbolic triple store and directed labeled graph."""

    def __init__(self) -> None:
        self.facts: Dict[str, Fact] = {}
        self.triple_index: Dict[Tuple[str, str, str], str] = {}
        self.entity_display: Dict[str, str] = {}
        self.outgoing: Dict[str, List[str]] = defaultdict(list)
        self.incoming: Dict[str, List[str]] = defaultdict(list)
        self.predicate_index: Dict[str, List[str]] = defaultdict(list)
        self.conflicts: Dict[str, ConflictRecord] = {}
        self.duplicate_count: int = 0
        self._next_inferred_num: int = 1
        self._document_metadata: Dict[str, Dict[str, Any]] = {}

    def clear(self) -> None:
        """Reset the Knowledge Base."""
        self.facts.clear()
        self.triple_index.clear()
        self.entity_display.clear()
        self.outgoing.clear()
        self.incoming.clear()
        self.predicate_index.clear()
        self.conflicts.clear()
        self.duplicate_count = 0
        self._next_inferred_num = 1
        self._document_metadata.clear()

    def register_document_metadata(self, doc_id: str, metadata: Dict[str, Any]) -> None:
        self._document_metadata[doc_id] = dict(metadata)

    def _register_entity(self, label: str) -> str:
        key = normalize_key(label)
        if key not in self.entity_display:
            self.entity_display[key] = label.strip()
        return key

    def add_fact(self, fact: Fact) -> Tuple[bool, Optional[str]]:
        """Insert a fact with deduplication and conflict tracking.

        Returns (added, existing_or_new_fact_id).
        """
        subj_key = self._register_entity(fact.subject)
        obj_key = self._register_entity(fact.object)
        pred_key = normalize_key(fact.predicate)

        tkey = (subj_key, pred_key, obj_key)
        if tkey in self.triple_index:
            if fact.fact_type == "extracted":
                self.duplicate_count += 1
            return False, self.triple_index[tkey]

        # Ensure clean sequential fact_id (replace temporary INF_TMP_* ids)
        fid = fact.fact_id
        if fid in self.facts or fid.startswith("INF_TMP_"):
            if fact.fact_type == "inferred":
                fid = f"INF{self._next_inferred_num:04d}"
                while fid in self.facts:
                    self._next_inferred_num += 1
                    fid = f"INF{self._next_inferred_num:04d}"
                self._next_inferred_num += 1
            else:
                idx = len(self.facts) + 1
                fid = f"F{idx:04d}"
                while fid in self.facts:
                    idx += 1
                    fid = f"F{idx:04d}"
            fact = Fact(
                fact_id=fid,
                subject=self.entity_display[subj_key],
                predicate=pred_key,
                object=self.entity_display[obj_key],
                source_sentence=fact.source_sentence,
                doc_id=fact.doc_id,
                location=fact.location,
                rule_id=fact.rule_id,
                fact_type=fact.fact_type,
                premise_ids=list(fact.premise_ids),
                explanation=fact.explanation,
            )
        else:
            fact = Fact(
                fact_id=fid,
                subject=self.entity_display[subj_key],
                predicate=pred_key,
                object=self.entity_display[obj_key],
                source_sentence=fact.source_sentence,
                doc_id=fact.doc_id,
                location=fact.location,
                rule_id=fact.rule_id,
                fact_type=fact.fact_type,
                premise_ids=list(fact.premise_ids),
                explanation=fact.explanation,
            )

        self.facts[fid] = fact
        self.triple_index[tkey] = fid
        self.outgoing[subj_key].append(fid)
        self.incoming[obj_key].append(fid)
        self.predicate_index[pred_key].append(fid)

        # Check conflicts only among extracted facts or directly conflicting assertions
        if pred_key in SINGLE_VALUED_PREDICATES:
            self._check_conflict(subj_key, pred_key)

        return True, fid

    def _check_conflict(self, subj_key: str, pred_key: str) -> None:
        """Detect conflicting extracted assertions for single-valued predicates."""
        matching_facts = [
            self.facts[fid]
            for fid in self.outgoing.get(subj_key, [])
            if self.facts[fid].predicate == pred_key and self.facts[fid].fact_type == "extracted"
        ]
        # Only flag conflict if distinct extracted values are neither substring/superstring (e.g. 'Bengaluru' vs 'Bengaluru, India')
        distinct_vals: List[str] = []
        for f in matching_facts:
            val_norm = normalize_key(f.object)
            if not any(
                val_norm == normalize_key(existing)
                or val_norm in normalize_key(existing)
                or normalize_key(existing) in val_norm
                for existing in distinct_vals
            ):
                distinct_vals.append(f.object)

        if len(distinct_vals) > 1:
            cid = f"CONF::{subj_key}::{pred_key}"
            self.conflicts[cid] = ConflictRecord(
                conflict_id=cid,
                subject=self.entity_display[subj_key],
                predicate=pred_key,
                values=[f.object for f in matching_facts],
                fact_ids=[f.fact_id for f in matching_facts],
                description=(
                    f"Conflicting '{pred_key}' assertions for '{self.entity_display[subj_key]}': "
                    + ", ".join(f"'{f.object}' ({f.fact_id})" for f in matching_facts)
                ),
            )

    def add_facts(self, facts: List[Fact]) -> int:
        """Bulk insert facts and return count of newly added triples."""
        added = 0
        for fact in facts:
            ok, _ = self.add_fact(fact)
            if ok:
                added += 1
        return added

    def get_fact(self, fact_id: str) -> Optional[Fact]:
        return self.facts.get(fact_id)

    def get_all_facts(self, fact_type: Optional[str] = None) -> List[Fact]:
        if fact_type is None:
            return list(self.facts.values())
        return [f for f in self.facts.values() if f.fact_type == fact_type]

    def get_all_entities(self) -> List[str]:
        return sorted(self.entity_display.values(), key=lambda s: s.lower())

    def resolve_entity(self, name: str) -> Optional[str]:
        """Return canonical display name if exact normalized entity exists."""
        key = normalize_key(name)
        return self.entity_display.get(key)

    def query_facts(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        obj: Optional[str] = None,
    ) -> List[Fact]:
        """Indexed lookup over (subject, predicate, object) patterns."""
        pred_key = normalize_key(predicate) if predicate else None
        subj_key = normalize_key(subject) if subject else None
        obj_key = normalize_key(obj) if obj else None

        if subj_key is not None:
            candidate_ids = self.outgoing.get(subj_key, [])
        elif obj_key is not None:
            candidate_ids = self.incoming.get(obj_key, [])
        elif pred_key is not None:
            candidate_ids = self.predicate_index.get(pred_key, [])
        else:
            candidate_ids = list(self.facts.keys())

        results: List[Fact] = []
        for fid in candidate_ids:
            f = self.facts[fid]
            if subj_key is not None and normalize_key(f.subject) != subj_key:
                continue
            if pred_key is not None and f.predicate != pred_key:
                continue
            if obj_key is not None and normalize_key(f.object) != obj_key:
                continue
            results.append(f)
        return results

    def get_conflicts_for(self, subject: str, predicate: Optional[str] = None) -> List[ConflictRecord]:
        subj_key = normalize_key(subject)
        pred_key = normalize_key(predicate) if predicate else None
        matches: List[ConflictRecord] = []
        for conf in self.conflicts.values():
            if normalize_key(conf.subject) != subj_key:
                continue
            if pred_key is not None and conf.predicate != pred_key:
                continue
            matches.append(conf)
        return matches

    def search_entities(self, query: str) -> List[str]:
        """Deterministic case-insensitive substring search over KB entities."""
        q = normalize_key(query)
        if not q:
            return self.get_all_entities()
        return [disp for key, disp in sorted(self.entity_display.items()) if q in key]

    def get_stats(self) -> Dict[str, Any]:
        extracted_count = sum(1 for f in self.facts.values() if f.fact_type == "extracted")
        inferred_count = sum(1 for f in self.facts.values() if f.fact_type == "inferred")
        predicate_counts: Dict[str, int] = defaultdict(int)
        for f in self.facts.values():
            predicate_counts[f.predicate] += 1
        return {
            "total_facts": len(self.facts),
            "extracted_facts": extracted_count,
            "inferred_facts": inferred_count,
            "entity_count": len(self.entity_display),
            "predicate_counts": dict(sorted(predicate_counts.items())),
            "duplicate_skips": self.duplicate_count,
            "conflict_count": len(self.conflicts),
            "documents": list(self._document_metadata.values()),
        }

    def to_graph_data(self) -> Dict[str, Any]:
        """Export nodes and labeled directed edges for Knowledge Graph visualization."""
        degree: Dict[str, int] = defaultdict(int)
        edges: List[Dict[str, Any]] = []
        for f in self.facts.values():
            s_key = normalize_key(f.subject)
            o_key = normalize_key(f.object)
            degree[s_key] += 1
            degree[o_key] += 1
            edges.append(
                {
                    "id": f.fact_id,
                    "source": s_key,
                    "source_label": f.subject,
                    "target": o_key,
                    "target_label": f.object,
                    "predicate": f.predicate,
                    "fact_type": f.fact_type,
                    "rule_id": f.rule_id,
                    "source_sentence": f.source_sentence,
                    "location": f.location,
                }
            )

        nodes: List[Dict[str, Any]] = []
        for key, disp in sorted(self.entity_display.items()):
            # Infer coarse display role strictly from explicit is_a / part_of edges if present
            node_types = [
                self.facts[fid].object
                for fid in self.outgoing.get(key, [])
                if self.facts[fid].predicate == "is_a"
            ]
            nodes.append(
                {
                    "id": key,
                    "label": disp,
                    "degree": degree.get(key, 0),
                    "types": node_types,
                }
            )

        return {"nodes": nodes, "edges": edges}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stats": self.get_stats(),
            "entities": self.get_all_entities(),
            "facts": [f.to_dict() for f in self.facts.values()],
            "conflicts": [c.to_dict() for c in self.conflicts.values()],
            "graph": self.to_graph_data(),
        }

    def save_json(self, output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, input_path: str | Path) -> "KnowledgeBase":
        data = json.loads(Path(input_path).read_text(encoding="utf-8"))
        kb = cls()
        for doc_meta in data.get("stats", {}).get("documents", []):
            doc_id = doc_meta.get("doc_id")
            if doc_id:
                kb.register_document_metadata(doc_id, doc_meta)
        for item in data.get("facts", []):
            kb.add_fact(
                Fact(
                    fact_id=item["fact_id"],
                    subject=item["subject"],
                    predicate=item["predicate"],
                    object=item["object"],
                    source_sentence=item["source_sentence"],
                    doc_id=item["doc_id"],
                    location=item["location"],
                    rule_id=item["rule_id"],
                    fact_type=item.get("fact_type", "extracted"),
                    premise_ids=item.get("premise_ids", []),
                    explanation=item.get("explanation", ""),
                )
            )
        return kb
