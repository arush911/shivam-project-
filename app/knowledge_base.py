"""Symbolic Knowledge Base and Labeled Knowledge Graph store.

Stores Subject-Predicate-Object triples with:
- Canonical entity identifiers (ENT0001...) and deterministic alias resolution
- Multi-source provenance (supporting_sources across documents, sections, locations, OCR confidence)
- Explicit positive/negative polarity tracking
- Temporal validity metadata (valid_from, valid_to)
- Value and polarity contradiction detection (without silent overwrites)
- Native incremental document insertion/deletion and JSON roundtrip serialization
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.models import ConflictRecord, Fact


# Predicates expected to have a single canonical value per subject
SINGLE_VALUED_PREDICATES: Set[str] = {
    "located_in",
    "founded_in",
    "certified_in",
    "accredited_in",
    "recognized_in",
    "calibration_interval_days",
    "inpatient_beds",
    "peak_capacity",
    "uptime_sla",
    "reserve_ratio",
    "settlement_latency",
    "retired_on",
    "resigned_on",
    "audit_score",
}

_HONORIFIC_RE = re.compile(r"^(?:dr\.?|prof\.?|mr\.?|mrs\.?|ms\.?|sir)\s+", flags=re.IGNORECASE)
_HAS_DIGIT_RE = re.compile(r"\d")


def normalize_key(label: str) -> str:
    """Canonical lowercase key for entity matching and indexing."""
    norm = unicodedata.normalize("NFKC", str(label))
    return " ".join(norm.strip().lower().split())


def _strip_honorific(label: str) -> str:
    return _HONORIFIC_RE.sub("", label.strip()).strip()


class KnowledgeBase:
    """In-memory symbolic triple store and directed labeled graph."""

    def __init__(self) -> None:
        self.facts: Dict[str, Fact] = {}
        # Maps (subj_key, pred_key, obj_key, polarity) -> fact_id
        self.triple_index: Dict[Tuple[str, str, str, str], str] = {}
        self.entity_display: Dict[str, str] = {}
        self.entity_ids: Dict[str, str] = {}
        self._next_entity_num: int = 1
        self.alias_to_canonical: Dict[str, str] = {}
        self.canonical_to_aliases: Dict[str, Set[str]] = defaultdict(set)

        self.outgoing: Dict[str, List[str]] = defaultdict(list)
        self.incoming: Dict[str, List[str]] = defaultdict(list)
        self.predicate_index: Dict[str, List[str]] = defaultdict(list)
        self.conflicts: Dict[str, ConflictRecord] = {}
        self.duplicate_count: int = 0
        self._next_inferred_num: int = 1
        self._next_extracted_num: int = 1
        self._document_metadata: Dict[str, Dict[str, Any]] = {}

    def clear(self) -> None:
        """Reset the Knowledge Base."""
        self.facts.clear()
        self.triple_index.clear()
        self.entity_display.clear()
        self.entity_ids.clear()
        self._next_entity_num = 1
        self.alias_to_canonical.clear()
        self.canonical_to_aliases.clear()
        self.outgoing.clear()
        self.incoming.clear()
        self.predicate_index.clear()
        self.conflicts.clear()
        self.duplicate_count = 0
        self._next_inferred_num = 1
        self._next_extracted_num = 1
        self._document_metadata.clear()

    def register_document_metadata(self, doc_id: str, metadata: Dict[str, Any]) -> None:
        self._document_metadata[doc_id] = dict(metadata)

    def _register_entity(self, label: str) -> str:
        """Resolve an entity label via exact key or registered alias, else mint a canonical entity."""
        raw_clean = " ".join(unicodedata.normalize("NFKC", label).strip().split())
        key = normalize_key(raw_clean)
        if not key:
            return key

        # Resolve through known alias table first
        if key in self.alias_to_canonical:
            return self.alias_to_canonical[key]

        # Deterministic honorific alias resolution (e.g. 'Mr Kevin McCann' <-> 'Kevin McCann',
        # and unambiguous surname matching 'Mr Scully' -> 'Paul Scully')
        stripped = _strip_honorific(raw_clean)
        stripped_key = normalize_key(stripped)
        if stripped_key and stripped_key != key:
            if stripped_key in self.entity_display:
                self._bind_alias(key, stripped_key, raw_clean)
                return stripped_key
            if stripped_key in self.alias_to_canonical:
                canon_k = self.alias_to_canonical[stripped_key]
                self._bind_alias(key, canon_k, raw_clean)
                return canon_k

            # Single-token surname after honorific (e.g. 'Mr Scully' -> 'Paul Scully') when unambiguous
            stripped_tokens = stripped_key.split()
            if len(stripped_tokens) == 1 and len(stripped_tokens[0]) >= 3:
                target_surname = stripped_tokens[0]
                suffix_skip = {"am", "jr", "sr", "phd", "md", "ao", "ac", "obe"}
                non_person_words = {
                    "university", "center", "centre", "laboratory", "lab", "institute",
                    "system", "network", "authority", "group", "limited", "house",
                    "scanner", "rig", "engine", "trust", "fund", "bank", "wing",
                }
                matches: List[str] = []
                for cand_k in self.entity_display:
                    c_tokens = [t for t in cand_k.split() if t not in suffix_skip]
                    if len(c_tokens) >= 2 and not (set(c_tokens) & non_person_words):
                        if c_tokens[-1] == target_surname:
                            matches.append(cand_k)
                if len(matches) == 1:
                    canon_k = matches[0]
                    self._bind_alias(key, canon_k, raw_clean)
                    self._bind_alias(stripped_key, canon_k, stripped)
                    return canon_k

            # Courtesy prefix + full name ('Mr Ervin Graf') -> store clean 'Ervin Graf' as canonical
            if re.match(r"^(?:mr|mrs|ms)\.?\s+", raw_clean, flags=re.IGNORECASE) and len(stripped_tokens) >= 2:
                if stripped_key not in self.entity_display and stripped_key not in self.alias_to_canonical:
                    self.entity_display[stripped_key] = stripped
                    self.entity_ids[stripped_key] = f"ENT{self._next_entity_num:04d}"
                    self._next_entity_num += 1
                    self._bind_alias(key, stripped_key, raw_clean)
                    return stripped_key

        if key not in self.entity_display:
            # Check whether an already-registered honorific variant matches this stripped name
            existing_canon = self.alias_to_canonical.get(stripped_key)
            if existing_canon:
                self._bind_alias(key, existing_canon, raw_clean)
                return existing_canon

            self.entity_display[key] = raw_clean
            self.entity_ids[key] = f"ENT{self._next_entity_num:04d}"
            self._next_entity_num += 1
            if stripped_key and stripped_key != key and stripped_key not in self.entity_display:
                self._bind_alias(stripped_key, key, stripped)
        return key

    def _bind_alias(self, alias_key: str, canonical_key: str, display_alias: str) -> None:
        if not alias_key or alias_key == canonical_key:
            return
        self.alias_to_canonical[alias_key] = canonical_key
        self.canonical_to_aliases[canonical_key].add(display_alias.strip())

    def register_alias(self, alias: str, canonical_name: str) -> bool:
        """Explicitly register a deterministic alias for a canonical entity."""
        c_key = self._register_entity(canonical_name)
        a_key = normalize_key(alias)
        if not a_key or not c_key or a_key == c_key:
            return False
        if a_key in self.entity_display and a_key != c_key:
            return False
        self._bind_alias(a_key, c_key, alias)
        return True

    def get_entity_id(self, name: str) -> Optional[str]:
        canon_key = self.resolve_entity_key(name)
        return self.entity_ids.get(canon_key) if canon_key else None

    def get_aliases(self, name: str) -> List[str]:
        canon_key = self.resolve_entity_key(name)
        if not canon_key:
            return []
        return sorted(self.canonical_to_aliases.get(canon_key, set()))

    def resolve_entity_key(self, name: str) -> Optional[str]:
        key = normalize_key(name)
        if key in self.entity_display:
            return key
        if key in self.alias_to_canonical:
            return self.alias_to_canonical[key]
        stripped_key = normalize_key(_strip_honorific(name))
        if stripped_key in self.entity_display:
            return stripped_key
        if stripped_key in self.alias_to_canonical:
            return self.alias_to_canonical[stripped_key]
        return None

    def resolve_entity(self, name: str) -> Optional[str]:
        """Return canonical display name if exact entity or registered alias exists."""
        canon_key = self.resolve_entity_key(name)
        return self.entity_display.get(canon_key) if canon_key else None

    @staticmethod
    def _build_source_record(fact: Fact) -> Dict[str, Any]:
        return {
            "doc_id": fact.doc_id,
            "location": fact.location,
            "section_context": fact.section_context,
            "source_sentence": fact.source_sentence,
            "rule_id": fact.rule_id,
            "confidence": round(float(fact.confidence), 4),
            "ocr_confidence": fact.ocr_confidence,
        }

    def add_fact(self, fact: Fact) -> Tuple[bool, Optional[str]]:
        """Insert a fact with deduplication, multi-source provenance merge, and conflict tracking.

        Returns (added, existing_or_new_fact_id).
        """
        subj_key = self._register_entity(fact.subject)
        obj_key = self._register_entity(fact.object)
        pred_key = normalize_key(fact.predicate)
        polarity = fact.polarity if fact.polarity in ("positive", "negative") else "positive"

        tkey = (subj_key, pred_key, obj_key, polarity)
        if tkey in self.triple_index:
            existing_fid = self.triple_index[tkey]
            existing = self.facts[existing_fid]
            if fact.fact_type == "extracted":
                self.duplicate_count += 1
                new_src = self._build_source_record(fact)
                already_logged = any(
                    s.get("doc_id") == new_src["doc_id"]
                    and s.get("location") == new_src["location"]
                    and s.get("rule_id") == new_src["rule_id"]
                    for s in existing.supporting_sources
                )
                if not already_logged:
                    existing.supporting_sources.append(new_src)
                if fact.confidence > existing.confidence:
                    existing.confidence = round(float(fact.confidence), 4)
            return False, existing_fid

        # Ensure clean sequential fact_id (replace temporary or colliding ids)
        fid = fact.fact_id
        if fid in self.facts or fid.startswith("INF_TMP_"):
            if fact.fact_type == "inferred":
                fid = f"INF{self._next_inferred_num:04d}"
                while fid in self.facts:
                    self._next_inferred_num += 1
                    fid = f"INF{self._next_inferred_num:04d}"
                self._next_inferred_num += 1
            else:
                fid = f"F{self._next_extracted_num:04d}"
                while fid in self.facts:
                    self._next_extracted_num += 1
                    fid = f"F{self._next_extracted_num:04d}"
                self._next_extracted_num += 1

        sources = list(fact.supporting_sources) if fact.supporting_sources else [self._build_source_record(fact)]
        stored_fact = Fact(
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
            ocr_confidence=fact.ocr_confidence,
            polarity=polarity,
            confidence=round(float(fact.confidence), 4),
            section_context=fact.section_context,
            valid_from=fact.valid_from,
            valid_to=fact.valid_to,
            canonical_subject_id=self.entity_ids.get(subj_key),
            canonical_object_id=self.entity_ids.get(obj_key),
            supporting_sources=sources,
        )

        self.facts[fid] = stored_fact
        self.triple_index[tkey] = fid
        self.outgoing[subj_key].append(fid)
        self.incoming[obj_key].append(fid)
        self.predicate_index[pred_key].append(fid)

        # Conflict checks across extracted facts (functional value conflicts + polarity conflicts)
        self._check_polarity_conflict(subj_key, pred_key, obj_key)
        is_scalar_metric = (
            pred_key in SINGLE_VALUED_PREDICATES
            or pred_key.endswith((
                "_tonnes", "_m", "_km", "_kw", "_mw", "_rpm",
                "_days", "_weeks", "_class", "_score", "_count", "_ratio", "_latency",
            ))
        )
        if polarity == "positive" and is_scalar_metric:
            self._check_conflict(subj_key, pred_key)

        return True, fid

    def _check_polarity_conflict(self, subj_key: str, pred_key: str, obj_key: str) -> None:
        pos_fid = self.triple_index.get((subj_key, pred_key, obj_key, "positive"))
        neg_fid = self.triple_index.get((subj_key, pred_key, obj_key, "negative"))
        if pos_fid and neg_fid:
            f_pos = self.facts[pos_fid]
            f_neg = self.facts[neg_fid]
            cid = f"POLCONF::{subj_key}::{pred_key}::{obj_key}"
            doc_ids = sorted({f_pos.doc_id, f_neg.doc_id})
            self.conflicts[cid] = ConflictRecord(
                conflict_id=cid,
                subject=self.entity_display[subj_key],
                predicate=pred_key,
                values=[f"POSITIVE: {f_pos.object}", f"NEGATIVE: not {f_neg.object}"],
                fact_ids=[f_pos.fact_id, f_neg.fact_id],
                description=(
                    f"Contradictory positive vs. negative assertion for "
                    f"({self.entity_display[subj_key]}, {pred_key}, {self.entity_display[obj_key]}): "
                    f"'{f_pos.source_sentence}' vs. '{f_neg.source_sentence}'."
                ),
                conflict_type="polarity_conflict",
                doc_ids=doc_ids,
                source_sentences=[f_pos.source_sentence, f_neg.source_sentence],
            )

    @staticmethod
    def _values_compatible(val_a: str, val_b: str) -> bool:
        """Determine whether two strings are equivalent or substring refinements.

        Numeric/temporal strings (containing digits) are compared strictly so distinct
        quantities or years (e.g. '180 days' vs '90 days', '2019' vs '2021') never pass.
        """
        a_norm = normalize_key(val_a)
        b_norm = normalize_key(val_b)
        if a_norm == b_norm:
            return True
        if _HAS_DIGIT_RE.search(a_norm) or _HAS_DIGIT_RE.search(b_norm):
            a_num = re.sub(r"\s+", " ", re.sub(r"\bdays?\b", "", a_norm)).strip()
            b_num = re.sub(r"\s+", " ", re.sub(r"\bdays?\b", "", b_norm)).strip()
            return a_num == b_num
        return (a_norm in b_norm) or (b_norm in a_norm)

    def _check_conflict(self, subj_key: str, pred_key: str) -> None:
        """Detect conflicting extracted positive assertions for single-valued predicates."""
        matching_facts = [
            self.facts[fid]
            for fid in self.outgoing.get(subj_key, [])
            if (
                self.facts[fid].predicate == pred_key
                and self.facts[fid].fact_type == "extracted"
                and self.facts[fid].polarity == "positive"
            )
        ]
        distinct_vals: List[str] = []
        for f in matching_facts:
            if not any(self._values_compatible(f.object, existing) for existing in distinct_vals):
                distinct_vals.append(f.object)

        if len(distinct_vals) > 1:
            cid = f"CONF::{subj_key}::{pred_key}"
            has_num = any(_HAS_DIGIT_RE.search(v) for v in distinct_vals)
            doc_ids = sorted({s["doc_id"] for f in matching_facts for s in f.supporting_sources} or {f.doc_id for f in matching_facts})
            self.conflicts[cid] = ConflictRecord(
                conflict_id=cid,
                subject=self.entity_display[subj_key],
                predicate=pred_key,
                values=[f.object for f in matching_facts],
                fact_ids=[f.fact_id for f in matching_facts],
                description=(
                    f"Conflicting '{pred_key}' assertions for '{self.entity_display[subj_key]}': "
                    + ", ".join(f"'{f.object}' ({f.fact_id} @ {f.doc_id})" for f in matching_facts)
                ),
                conflict_type="quantitative_conflict" if has_num else "value_conflict",
                doc_ids=doc_ids,
                source_sentences=[f.source_sentence for f in matching_facts],
            )

    def add_facts(self, facts: List[Fact]) -> int:
        """Bulk insert facts and return count of newly added triples."""
        added = 0
        for fact in facts:
            ok, _ = self.add_fact(fact)
            if ok:
                added += 1
        return added

    def remove_document(self, doc_id: str) -> int:
        """Incrementally remove a document's provenance and orphaned facts without wiping remaining KBs."""
        self._document_metadata.pop(doc_id, None)
        removed_ids: Set[str] = set()

        for fid, fact in list(self.facts.items()):
            if fact.fact_type != "extracted":
                continue
            kept_sources = [s for s in fact.supporting_sources if s.get("doc_id") != doc_id]
            if not kept_sources:
                if fact.doc_id == doc_id:
                    removed_ids.add(fid)
            else:
                fact.supporting_sources = kept_sources
                fact.doc_id = str(kept_sources[0].get("doc_id", fact.doc_id))
                fact.location = str(kept_sources[0].get("location", fact.location))
                fact.source_sentence = str(kept_sources[0].get("source_sentence", fact.source_sentence))

        # Remove inferred facts whose premise dependency was removed
        changed = True
        while changed:
            changed = False
            for fid, fact in list(self.facts.items()):
                if fact.fact_type == "inferred" and fid not in removed_ids:
                    if any(pid in removed_ids for pid in fact.premise_ids):
                        removed_ids.add(fid)
                        changed = True

        if removed_ids:
            surviving = [f for fid, f in self.facts.items() if fid not in removed_ids]
            saved_docs = dict(self._document_metadata)
            saved_aliases = dict(self.alias_to_canonical)
            saved_dup = self.duplicate_count
            self.clear()
            self._document_metadata = saved_docs
            self.duplicate_count = saved_dup
            for f in surviving:
                self.add_fact(f)
            for a_k, c_k in saved_aliases.items():
                if c_k in self.entity_display:
                    self._bind_alias(a_k, c_k, a_k)

        return len(removed_ids)

    def get_fact(self, fact_id: str) -> Optional[Fact]:
        return self.facts.get(fact_id)

    def get_all_facts(self, fact_type: Optional[str] = None, include_negative: bool = True) -> List[Fact]:
        res = list(self.facts.values())
        if fact_type is not None:
            res = [f for f in res if f.fact_type == fact_type]
        if not include_negative:
            res = [f for f in res if f.polarity == "positive"]
        return res

    def get_negative_facts(self, subject: Optional[str] = None) -> List[Fact]:
        res = [f for f in self.facts.values() if f.polarity == "negative"]
        if subject is not None:
            subj_key = self.resolve_entity_key(subject) or normalize_key(subject)
            res = [f for f in res if normalize_key(f.subject) == subj_key]
        return res

    def get_all_entities(self) -> List[str]:
        return sorted(self.entity_display.values(), key=lambda s: s.lower())

    def query_facts(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        obj: Optional[str] = None,
        include_negative: bool = False,
    ) -> List[Fact]:
        """Indexed lookup over (subject, predicate, object) patterns with alias resolution."""
        pred_key = normalize_key(predicate) if predicate else None
        subj_key = (self.resolve_entity_key(subject) or normalize_key(subject)) if subject else None
        obj_key = (self.resolve_entity_key(obj) or normalize_key(obj)) if obj else None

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
            if not include_negative and f.polarity == "negative":
                continue
            if subj_key is not None and normalize_key(f.subject) != subj_key:
                continue
            if pred_key is not None and f.predicate != pred_key:
                continue
            if obj_key is not None and normalize_key(f.object) != obj_key:
                continue
            results.append(f)
        return results

    def get_conflicts_for(self, subject: str, predicate: Optional[str] = None) -> List[ConflictRecord]:
        subj_key = self.resolve_entity_key(subject) or normalize_key(subject)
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
        """Deterministic substring search over canonical entity labels and registered aliases."""
        q = normalize_key(query)
        if not q:
            return self.get_all_entities()
        matched_keys: Set[str] = {key for key in self.entity_display if q in key}
        for a_key, c_key in self.alias_to_canonical.items():
            if q in a_key:
                matched_keys.add(c_key)
        return sorted(self.entity_display[k] for k in matched_keys if k in self.entity_display)

    def get_stats(self) -> Dict[str, Any]:
        extracted_count = sum(1 for f in self.facts.values() if f.fact_type == "extracted")
        inferred_count = sum(1 for f in self.facts.values() if f.fact_type == "inferred")
        negative_count = sum(1 for f in self.facts.values() if f.polarity == "negative")
        multi_source_count = sum(
            1 for f in self.facts.values() if len({s.get("doc_id") for s in f.supporting_sources}) > 1
        )
        predicate_counts: Dict[str, int] = defaultdict(int)
        for f in self.facts.values():
            predicate_counts[f.predicate] += 1
        return {
            "total_facts": len(self.facts),
            "extracted_facts": extracted_count,
            "inferred_facts": inferred_count,
            "negative_facts": negative_count,
            "multi_source_facts": multi_source_count,
            "entity_count": len(self.entity_display),
            "alias_count": len(self.alias_to_canonical),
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
                    "polarity": f.polarity,
                    "confidence": f.confidence,
                    "fact_type": f.fact_type,
                    "rule_id": f.rule_id,
                    "section_context": f.section_context,
                    "source_sentence": f.source_sentence,
                    "location": f.location,
                    "supporting_doc_count": len({s.get("doc_id") for s in f.supporting_sources}),
                }
            )

        nodes: List[Dict[str, Any]] = []
        for key, disp in sorted(self.entity_display.items()):
            node_types = [
                self.facts[fid].object
                for fid in self.outgoing.get(key, [])
                if self.facts[fid].predicate == "is_a" and self.facts[fid].polarity == "positive"
            ]
            nodes.append(
                {
                    "id": key,
                    "entity_id": self.entity_ids.get(key),
                    "label": disp,
                    "aliases": sorted(self.canonical_to_aliases.get(key, set())),
                    "degree": degree.get(key, 0),
                    "types": node_types,
                }
            )

        return {"nodes": nodes, "edges": edges}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stats": self.get_stats(),
            "entities": self.get_all_entities(),
            "entity_ids": dict(sorted(self.entity_ids.items())),
            "aliases": {k: sorted(v) for k, v in sorted(self.canonical_to_aliases.items())},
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
                    ocr_confidence=item.get("ocr_confidence"),
                    polarity=item.get("polarity", "positive"),
                    confidence=item.get("confidence", 1.0),
                    section_context=item.get("section_context"),
                    valid_from=item.get("valid_from"),
                    valid_to=item.get("valid_to"),
                    canonical_subject_id=item.get("canonical_subject_id"),
                    canonical_object_id=item.get("canonical_object_id"),
                    supporting_sources=item.get("supporting_sources", []),
                )
            )
        for canon, alias_list in data.get("aliases", {}).items():
            canon_disp = kb.entity_display.get(canon, canon)
            for a in alias_list:
                kb.register_alias(a, canon_disp)
        return kb
