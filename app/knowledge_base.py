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
_NON_PERSON_TOKENS: Set[str] = {
    "university", "center", "centre", "laboratory", "lab", "institute", "system", "systems",
    "network", "authority", "group", "limited", "house", "scanner", "rig", "engine",
    "trust", "trusts", "fund", "bank", "wing", "school", "department", "dept", "division",
    "faculty", "subsidiary", "corp", "corporation", "inc", "ltd", "llc", "gmbh", "co",
    "hospital", "clinic", "diagnostics", "propulsion", "robotics", "clearing", "ventures",
    "technologies", "technology", "microelectronics", "metallurgy", "ceramics", "ceramic",
    "alloys", "superalloys", "optics", "photonics", "medical", "clinical", "oncology",
    "archive", "server", "gateway", "monitor", "stepper", "chamber", "testbed", "facility",
    "unit", "component", "channel", "liner", "housing", "impeller", "booster", "thruster",
    "spectrometer", "calorimeter", "interferometer", "chronometer", "microscope", "sensor",
    "operations", "welding", "machines", "grinders", "courses", "products", "management",
    "risk", "lot", "section", "record", "audit", "report", "ledger", "appendix", "chapter",
    "director", "chairman", "chair", "officer", "manager", "partner", "founder", "ceo",
    "president", "member", "committee", "board", "screening", "characterization",
    "function", "documentation", "tracking", "calibration", "testing", "verification",
    "acquisition", "security", "encryption", "fundamentals", "statistics", "accounting",
    "repos", "adjustments", "pricing", "treasury", "equipment", "tables", "ventilation",
    "storage", "tanks", "assemblies", "registry", "directory", "policy", "protocol",
    "framework", "summary", "firm", "company", "entity", "program", "programme",
    "of", "and", "for", "in", "at", "on", "to", "by", "from", "the", "a", "an",
}
_PERSON_SUFFIX_SKIP: Set[str] = {"am", "jr", "sr", "phd", "md", "ao", "ac", "obe", "ii", "iii"}


def normalize_key(label: str) -> str:
    """Canonical lowercase key for entity matching and indexing."""
    norm = unicodedata.normalize("NFKC", str(label))
    return " ".join(norm.strip().lower().split())


def punctuation_fold_key(label: str) -> str:
    """Fold separators (hyphens, dots, slashes) for conservative surface variant lookup."""
    norm = unicodedata.normalize("NFKC", str(label)).strip().lower()
    norm = re.sub(r"[./_-]+", " ", norm)
    return " ".join(norm.split())


def _jaro_winkler(s1: str, s2: str) -> float:
    """Pure-Python deterministic Jaro-Winkler string similarity in [0.0, 1.0]."""
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0
    match_dist = max(0, max(len1, len2) // 2 - 1)
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    for i in range(len1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    t = 0
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            t += 1
        k += 1
    jaro = (matches / len1 + matches / len2 + (matches - t / 2.0) / matches) / 3.0
    prefix = 0
    for c1, c2 in zip(s1, s2):
        if c1 == c2 and prefix < 4:
            prefix += 1
        else:
            break
    return jaro + 0.1 * prefix * (1.0 - jaro)


_SYSTEM_DEVICE_TOKENS: Set[str] = {
    "controller", "motor", "sensor", "robot", "robotic", "system", "device", "unit", "module",
    "machine", "scanner", "camera", "arm", "rig", "engine", "pump", "valve", "turbine",
    "plc", "gateway", "server", "actuator", "manipulator", "gripper", "lidar", "sonar",
    "interface", "platform", "bus", "hardware", "firmware", "software",
}
_ORG_TOKENS: Set[str] = {
    "university", "institute", "college", "school", "department", "dept", "laboratory", "lab",
    "center", "centre", "hospital", "clinic", "corporation", "corp", "company", "inc", "ltd",
    "llc", "group", "authority", "bank", "agency", "ministry", "faculty", "association", "consortium",
}
_PERSON_PREFIX_RE = re.compile(r"^(?:dr|prof|mr|mrs|ms|sir)\.?\s+", re.IGNORECASE)


def _strip_honorific(label: str) -> str:
    return _HONORIFIC_RE.sub("", label.strip()).strip()


def _is_person_full_name_tokens(tokens: List[str]) -> Optional[str]:
    """Return canonical surname token if tokens represent a multi-token personal name, else None."""
    cleaned = [t.strip(".,;:") for t in tokens if t.strip(".,;:")]
    core = [t for t in cleaned if t.lower() not in _PERSON_SUFFIX_SKIP]
    if not (2 <= len(core) <= 4):
        return None
    if any(_HAS_DIGIT_RE.search(t) for t in core):
        return None
    if any(not t or not t[0].isupper() for t in core):
        return None
    if any(t.lower() in _NON_PERSON_TOKENS for t in core):
        return None
    surname = core[-1].lower()
    if len(surname) < 3:
        return None
    return surname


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
        self._surname_to_canonicals: Dict[str, Set[str]] = defaultdict(set)
        self._auto_surname_aliases: Dict[str, Tuple[str, str]] = {}  # alias_key -> (surname, canon_key)
        self._pending_honorific_mentions: Dict[str, Set[str]] = defaultdict(set)  # surname -> set of unresolved mention keys
        self.ambiguous_mentions: Dict[str, Set[str]] = defaultdict(set)
        self.ambiguous_acronyms: Dict[str, Set[str]] = defaultdict(set)
        self._alias_sources: Dict[str, Set[str]] = defaultdict(set)  # alias_key -> doc_ids
        self.enable_entity_resolution_v2: bool = True
        self.enable_conflict_safe_inference: bool = True

        self.outgoing: Dict[str, List[str]] = defaultdict(list)
        self.incoming: Dict[str, List[str]] = defaultdict(list)
        self.predicate_index: Dict[str, List[str]] = defaultdict(list)
        self.conflicts: Dict[str, ConflictRecord] = {}
        self.duplicate_count: int = 0
        self._next_inferred_num: int = 1
        self._next_extracted_num: int = 1
        self._document_metadata: Dict[str, Dict[str, Any]] = {}
        self.entity_doc_mentions: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
        self.possible_matches: Dict[str, Dict[str, Any]] = {}
        self._rejected_match_pairs: Set[Tuple[str, str]] = set()
        self._confirmed_match_merges: List[Tuple[str, str]] = []

    def clear(self) -> None:
        """Reset the Knowledge Base."""
        self.facts.clear()
        self.triple_index.clear()
        self.entity_display.clear()
        self.entity_ids.clear()
        self._next_entity_num = 1
        self.alias_to_canonical.clear()
        self.canonical_to_aliases.clear()
        self._surname_to_canonicals.clear()
        self._auto_surname_aliases.clear()
        self._pending_honorific_mentions.clear()
        self.ambiguous_mentions.clear()
        self.ambiguous_acronyms.clear()
        self._alias_sources.clear()
        self.outgoing.clear()
        self.incoming.clear()
        self.predicate_index.clear()
        self.conflicts.clear()
        self.duplicate_count = 0
        self._next_inferred_num = 1
        self._next_extracted_num = 1
        self._document_metadata.clear()
        self.entity_doc_mentions.clear()
        self.possible_matches.clear()
        self._rejected_match_pairs.clear()
        self._confirmed_match_merges.clear()

    def register_document_metadata(self, doc_id: str, metadata: Dict[str, Any]) -> None:
        self._document_metadata[doc_id] = dict(metadata)

    def _record_surname_for_entity(self, canon_key: str) -> None:
        """Track full-name surnames for order-independent ambiguity & consolidation."""
        if not self.enable_entity_resolution_v2:
            return
        stripped_raw = " ".join(unicodedata.normalize("NFKC", _strip_honorific(self.entity_display.get(canon_key, canon_key))).strip().split())
        surname = _is_person_full_name_tokens(stripped_raw.split())
        if not surname:
            return
        prev_cands = set(self._surname_to_canonicals.get(surname, set()))
        self._surname_to_canonicals[surname].add(canon_key)
        all_cands = self._surname_to_canonicals[surname]

        if len(all_cands) == 1 and not prev_cands:
            # Consolidate any prior unresolved honorific-surname mentions (reverse arrival order)
            pending = sorted(self._pending_honorific_mentions.get(surname, set()))
            for old_key in pending:
                if old_key != canon_key and old_key in self.entity_display:
                    old_disp = self.entity_display[old_key]
                    self._consolidate_entity_into(old_key, canon_key, old_disp, surname)
        elif len(all_cands) > 1:
            # Collision detected! Record ambiguity and demote any earlier tentative surname merges
            cand_displays = {self.entity_display.get(c, c) for c in all_cands}
            self.ambiguous_mentions[surname] = cand_displays
            self._demote_collided_surname(surname, cand_displays)

    def _consolidate_entity_into(self, old_key: str, target_canon_key: str, old_disp: str, surname: str) -> None:
        """Deterministically merge an unambiguous pending honorific mention into a newly arrived full person."""
        if old_key == target_canon_key or target_canon_key not in self.entity_display:
            return
        target_disp = self.entity_display[target_canon_key]
        self._bind_alias(old_key, target_canon_key, old_disp)
        self._auto_surname_aliases[old_key] = (surname, target_canon_key)
        bare_s_disp = _strip_honorific(old_disp)
        bare_s_key = normalize_key(bare_s_disp)
        if bare_s_key and bare_s_key != target_canon_key and bare_s_key not in self.entity_display:
            self._bind_alias(bare_s_key, target_canon_key, bare_s_disp)
            self._auto_surname_aliases[bare_s_key] = (surname, target_canon_key)

        self.entity_display.pop(old_key, None)
        self.entity_ids.pop(old_key, None)
        for fid, fact in list(self.facts.items()):
            if normalize_key(fact.subject) == old_key:
                fact.subject = target_disp
                fact.canonical_subject_id = self.entity_ids.get(target_canon_key)
            if normalize_key(fact.object) == old_key:
                fact.object = target_disp
                fact.canonical_object_id = self.entity_ids.get(target_canon_key)
        self._rebuild_indices_and_conflicts()

    def _demote_collided_surname(self, surname: str, cand_displays: Set[str]) -> None:
        """Undo any earlier automatic surname alias if a second person with the same surname enters."""
        bound_keys = [
            ak for ak, (s_val, _) in list(self._auto_surname_aliases.items())
            if s_val == surname
        ]
        for ak in bound_keys:
            _, bound_canon = self._auto_surname_aliases.pop(ak)
            self.alias_to_canonical.pop(ak, None)
            self.ambiguous_mentions[ak] = set(cand_displays)
            if bound_canon in self.canonical_to_aliases:
                to_drop = {d for d in self.canonical_to_aliases[bound_canon] if normalize_key(d) == ak}
                self.canonical_to_aliases[bound_canon] -= to_drop

        if not bound_keys and not self._pending_honorific_mentions.get(surname):
            return

        # Re-home any stored facts whose surface_subject / surface_object came from this collided mention
        demoted_any = False
        collided_set = set(bound_keys)
        for fid, fact in list(self.facts.items()):
            if fact.fact_type != "extracted":
                continue
            surf_s = normalize_key(fact.surface_subject) if fact.surface_subject else None
            surf_o = normalize_key(fact.surface_object) if fact.surface_object else None
            if surf_s and surf_s in collided_set:
                if surf_s not in self.entity_display:
                    self.entity_display[surf_s] = fact.surface_subject.strip()
                    self.entity_ids[surf_s] = f"ENT{self._next_entity_num:04d}"
                    self._next_entity_num += 1
                self._pending_honorific_mentions[surname].add(surf_s)
                fact.subject = self.entity_display[surf_s]
                fact.canonical_subject_id = self.entity_ids[surf_s]
                demoted_any = True
            if surf_o and surf_o in collided_set:
                if surf_o not in self.entity_display:
                    self.entity_display[surf_o] = fact.surface_object.strip()
                    self.entity_ids[surf_o] = f"ENT{self._next_entity_num:04d}"
                    self._next_entity_num += 1
                self._pending_honorific_mentions[surname].add(surf_o)
                fact.object = self.entity_display[surf_o]
                fact.canonical_object_id = self.entity_ids[surf_o]
                demoted_any = True
        if demoted_any:
            self._rebuild_indices_and_conflicts()

    def _rebuild_indices_and_conflicts(self) -> None:
        """Reconstruct triple_index, adjacency lists, and conflicts deterministically from stored facts."""
        self.triple_index.clear()
        self.outgoing.clear()
        self.incoming.clear()
        self.predicate_index.clear()
        self.conflicts.clear()
        for fid in list(self.facts.keys()):
            fact = self.facts[fid]
            s_key = normalize_key(fact.subject)
            o_key = normalize_key(fact.object)
            p_key = normalize_key(fact.predicate)
            self.triple_index[(s_key, p_key, o_key, fact.polarity)] = fid
            self.outgoing[s_key].append(fid)
            self.incoming[o_key].append(fid)
            self.predicate_index[p_key].append(fid)
        for fid in list(self.facts.keys()):
            fact = self.facts[fid]
            s_key = normalize_key(fact.subject)
            o_key = normalize_key(fact.object)
            p_key = normalize_key(fact.predicate)
            self._check_polarity_conflict(s_key, p_key, o_key)
            is_scalar_metric = (
                p_key in SINGLE_VALUED_PREDICATES
                or p_key.endswith((
                    "_tonnes", "_m", "_km", "_kw", "_mw", "_rpm",
                    "_days", "_weeks", "_class", "_score", "_count", "_ratio", "_latency",
                ))
            )
            if fact.fact_type == "extracted" and fact.polarity == "positive" and is_scalar_metric:
                self._check_conflict(s_key, p_key)

    def _infer_entity_type(self, canon_key: str) -> str:
        """Deterministically infer coarse entity category from taxonomy facts and lexical cues."""
        disp = self.entity_display.get(canon_key, canon_key)
        toks = [t.strip(".,;:()").lower() for t in disp.split() if t.strip(".,;:()")]
        tok_set = set(toks)
        if _PERSON_PREFIX_RE.match(disp) or _is_person_full_name_tokens(disp.split()):
            return "person"
        for fid in self.outgoing.get(canon_key, []):
            f = self.facts[fid]
            if f.polarity != "positive":
                continue
            if f.predicate in {"serves_as", "appointed_on", "retired_on", "resigned_on", "affiliated_with"}:
                return "person"
            if f.predicate == "is_a":
                obj_l = f.object.lower()
                if any(w in obj_l for w in ("university", "hospital", "firm", "company", "laboratory", "center", "institute", "organization")):
                    return "organization"
                if any(w in obj_l for w in ("manipulator", "robot", "sensor", "motor", "controller", "device", "scanner", "system", "instrument")):
                    return "system_device"
        if any(self.facts[fid].predicate == "located_in" for fid in self.incoming.get(canon_key, [])):
            return "location"
        if tok_set & _ORG_TOKENS:
            return "organization"
        if tok_set & _SYSTEM_DEVICE_TOKENS:
            return "system_device"
        if _HAS_DIGIT_RE.search(disp) and len(toks) <= 3 and re.match(r"^[\d$€£%.,+\-\s]+(?:days|years|km|m|kw|mw|beds|kg|%|percent)?$", disp, re.IGNORECASE):
            return "concept_metric"
        return "entity"

    @staticmethod
    def _entities_type_compatible(type_a: str, type_b: str) -> bool:
        if type_a == "entity" or type_b == "entity":
            return True
        return type_a == type_b

    def refresh_possible_matches(self) -> List[Dict[str, Any]]:
        """Identify deterministic uncertain entity-match candidates without auto-merging."""
        keys = sorted(self.entity_display.keys())
        types_map = {k: self._infer_entity_type(k) for k in keys}
        new_matches: Dict[str, Dict[str, Any]] = {}

        # Preserve prior confirmed/rejected statuses across refreshes
        prior_status = {mid: rec.get("status", "pending") for mid, rec in self.possible_matches.items()}

        # 1. String/token near-matches across distinct canonical keys
        for i in range(len(keys)):
            k1 = keys[i]
            t1 = types_map[k1]
            f1 = punctuation_fold_key(self.entity_display[k1])
            tok1 = {w for w in f1.split() if len(w) >= 2}
            if len(f1) < 4:
                continue
            for j in range(i + 1, len(keys)):
                k2 = keys[j]
                t2 = types_map[k2]
                pair = (min(k1, k2), max(k1, k2))
                if pair in self._rejected_match_pairs:
                    mid = f"MATCH::{pair[0]}::{pair[1]}"
                    new_matches[mid] = {
                        "match_id": mid,
                        "entity_a_key": pair[0],
                        "entity_a_label": self.entity_display[pair[0]],
                        "entity_a_id": self.entity_ids.get(pair[0]),
                        "entity_b_key": pair[1],
                        "entity_b_label": self.entity_display[pair[1]],
                        "entity_b_id": self.entity_ids.get(pair[1]),
                        "similarity": 0.0,
                        "reason": "explicitly_rejected",
                        "compatible_types": False,
                        "status": "rejected",
                    }
                    continue

                f2 = punctuation_fold_key(self.entity_display[k2])
                if len(f2) < 4:
                    continue
                # Never merge numbers that differ only by identifier index unless flagged as uncertain
                nums1 = re.findall(r"\d+", f1)
                nums2 = re.findall(r"\d+", f2)
                sim = _jaro_winkler(f1, f2)
                tok2 = {w for w in f2.split() if len(w) >= 2}
                jaccard = len(tok1 & tok2) / len(tok1 | tok2) if (tok1 and tok2) else 0.0
                compat = self._entities_type_compatible(t1, t2)

                reason: Optional[str] = None
                if nums1 != nums2 and sim >= 0.86:
                    reason = f"similar_name_distinct_index ({t1} vs {t2})"
                elif sim >= 0.87 or (jaccard >= 0.6 and len(tok1 & tok2) >= 1 and sim >= 0.78):
                    reason = (
                        "high_lexical_overlap_different_types"
                        if not compat
                        else "high_lexical_similarity_requires_confirmation"
                    )
                if reason:
                    mid = f"MATCH::{pair[0]}::{pair[1]}"
                    new_matches[mid] = {
                        "match_id": mid,
                        "entity_a_key": pair[0],
                        "entity_a_label": self.entity_display[pair[0]],
                        "entity_a_id": self.entity_ids.get(pair[0]),
                        "entity_b_key": pair[1],
                        "entity_b_label": self.entity_display[pair[1]],
                        "entity_b_id": self.entity_ids.get(pair[1]),
                        "similarity": round(float(sim), 4),
                        "reason": reason,
                        "compatible_types": compat,
                        "status": prior_status.get(mid, "pending"),
                    }

        # 2. Ambiguous surname / acronym collision records
        for mention_k, cand_set in self.ambiguous_mentions.items():
            cand_keys = sorted(k for k in (self.resolve_entity_key(c) or normalize_key(c) for c in cand_set) if k in self.entity_display)
            if mention_k in self.entity_display:
                for ck in cand_keys:
                    if ck == mention_k:
                        continue
                    pair = (min(mention_k, ck), max(mention_k, ck))
                    mid = f"MATCH::{pair[0]}::{pair[1]}"
                    if mid not in new_matches:
                        new_matches[mid] = {
                            "match_id": mid,
                            "entity_a_key": pair[0],
                            "entity_a_label": self.entity_display[pair[0]],
                            "entity_a_id": self.entity_ids.get(pair[0]),
                            "entity_b_key": pair[1],
                            "entity_b_label": self.entity_display[pair[1]],
                            "entity_b_id": self.entity_ids.get(pair[1]),
                            "similarity": 0.85,
                            "reason": "ambiguous_honorific_or_surname_collision",
                            "compatible_types": True,
                            "status": "rejected" if pair in self._rejected_match_pairs else prior_status.get(mid, "pending"),
                        }

        self.possible_matches = new_matches
        return list(self.possible_matches.values())

    def confirm_entity_match(self, match_id: str) -> Dict[str, Any]:
        """Explicitly confirm and merge an uncertain candidate match while preserving provenance."""
        self.refresh_possible_matches()
        rec = self.possible_matches.get(match_id)
        if not rec:
            return {"success": False, "error": f"Match candidate '{match_id}' not found."}
        if rec["status"] == "confirmed":
            return {"success": True, "match": rec, "already_confirmed": True}

        k_a = rec["entity_a_key"]
        k_b = rec["entity_b_key"]
        if k_a not in self.entity_display or k_b not in self.entity_display:
            return {"success": False, "error": "One or both entities are no longer active in the Knowledge Base."}

        # Prefer longer/more specific canonical label as surviving target
        if len(self.entity_display[k_b]) > len(self.entity_display[k_a]):
            target_k, victim_k = k_b, k_a
        else:
            target_k, victim_k = k_a, k_b

        victim_disp = self.entity_display[victim_k]
        target_disp = self.entity_display[target_k]
        self._bind_alias(victim_k, target_k, victim_disp)
        for ak, ck in list(self.alias_to_canonical.items()):
            if ck == victim_k:
                self.alias_to_canonical[ak] = target_k
                self.canonical_to_aliases[target_k].add(ak)
        for d_id, m_set in self.entity_doc_mentions.get(victim_k, {}).items():
            self.entity_doc_mentions[target_k][d_id].update(m_set)
        self.entity_doc_mentions.pop(victim_k, None)

        self.entity_display.pop(victim_k, None)
        self.entity_ids.pop(victim_k, None)
        for fact in self.facts.values():
            if normalize_key(fact.subject) == victim_k:
                fact.subject = target_disp
                fact.canonical_subject_id = self.entity_ids.get(target_k)
            if normalize_key(fact.object) == victim_k:
                fact.object = target_disp
                fact.canonical_object_id = self.entity_ids.get(target_k)

        self._confirmed_match_merges.append((target_k, victim_k))
        self._rebuild_indices_and_conflicts()
        self.refresh_possible_matches()
        return {"success": True, "merged_into": target_disp, "merged_from": victim_disp, "match_id": match_id}

    def reject_entity_match(self, match_id: str) -> Dict[str, Any]:
        """Explicitly mark a candidate entity match as distinct (not equivalent)."""
        self.refresh_possible_matches()
        rec = self.possible_matches.get(match_id)
        if not rec:
            return {"success": False, "error": f"Match candidate '{match_id}' not found."}
        pair = (min(rec["entity_a_key"], rec["entity_b_key"]), max(rec["entity_a_key"], rec["entity_b_key"]))
        self._rejected_match_pairs.add(pair)
        rec["status"] = "rejected"
        return {"success": True, "match": rec}

    def _register_entity(self, label: str) -> str:
        """Resolve an entity label via exact key or registered alias, else mint a canonical entity."""
        raw_clean = " ".join(unicodedata.normalize("NFKC", label).strip().split())
        key = normalize_key(raw_clean)
        if not key:
            return key

        # Resolve through known alias table first (unless marked ambiguous)
        if key in self.alias_to_canonical and key not in self.ambiguous_mentions:
            return self.alias_to_canonical[key]

        # Conservative hyphen/dot punctuation fold match (e.g. "Motor-Y" <-> "Motor Y", "U.S." <-> "US")
        p_fold = punctuation_fold_key(raw_clean)
        if p_fold and len(p_fold) >= 4 and p_fold != key:
            fold_matches = [
                cand_k
                for cand_k in self.entity_display
                if punctuation_fold_key(self.entity_display[cand_k]) == p_fold
            ]
            if len(fold_matches) == 1:
                canon_k = fold_matches[0]
                self._bind_alias(key, canon_k, raw_clean)
                return canon_k

        # Deterministic honorific alias resolution (e.g. 'Mr Kevin McCann' <-> 'Kevin McCann',
        # and unambiguous surname matching 'Mr Scully' -> 'Paul Scully')
        stripped = _strip_honorific(raw_clean)
        stripped_key = normalize_key(stripped)
        if stripped_key and stripped_key != key:
            if stripped_key in self.entity_display:
                self._bind_alias(key, stripped_key, raw_clean)
                return stripped_key
            if stripped_key in self.alias_to_canonical and stripped_key not in self.ambiguous_mentions:
                canon_k = self.alias_to_canonical[stripped_key]
                self._bind_alias(key, canon_k, raw_clean)
                return canon_k

            # Single-token surname after honorific (e.g. 'Mr Scully' -> 'Paul Scully') when unambiguous
            stripped_tokens = stripped_key.split()
            if len(stripped_tokens) == 1 and len(stripped_tokens[0]) >= 3:
                target_surname = stripped_tokens[0]
                if target_surname not in _NON_PERSON_TOKENS and key not in self.ambiguous_mentions and target_surname not in self.ambiguous_mentions:
                    suffix_skip = _PERSON_SUFFIX_SKIP
                    matches: List[str] = []
                    for cand_k in self.entity_display:
                        c_tokens = [t.strip(".,;:") for t in cand_k.split() if t.strip(".,;:") and t.lower() not in suffix_skip]
                        if len(c_tokens) >= 2 and not (set(c_tokens) & _NON_PERSON_TOKENS):
                            if c_tokens[-1] == target_surname:
                                matches.append(cand_k)
                    if len(matches) == 1 and len(self._surname_to_canonicals.get(target_surname, {matches[0]})) == 1:
                        canon_k = matches[0]
                        self._bind_alias(key, canon_k, raw_clean)
                        self._bind_alias(stripped_key, canon_k, stripped)
                        self._auto_surname_aliases[key] = (target_surname, canon_k)
                        self._auto_surname_aliases[stripped_key] = (target_surname, canon_k)
                        return canon_k
                    if len(matches) > 1 or len(self._surname_to_canonicals.get(target_surname, set())) > 1:
                        cands = {self.entity_display.get(m, m) for m in matches}
                        self.ambiguous_mentions[key].update(cands)
                        self.ambiguous_mentions[target_surname].update(cands)
                    else:
                        # No full person known yet: remember as pending honorific mention for reverse arrival order
                        self._pending_honorific_mentions[target_surname].add(key)

            # Courtesy prefix + full name ('Mr Ervin Graf') -> store clean 'Ervin Graf' as canonical
            if re.match(r"^(?:mr|mrs|ms)\.?\s+", raw_clean, flags=re.IGNORECASE) and len(stripped_tokens) >= 2:
                if stripped_key not in self.entity_display and stripped_key not in self.alias_to_canonical:
                    self.entity_display[stripped_key] = stripped
                    self.entity_ids[stripped_key] = f"ENT{self._next_entity_num:04d}"
                    self._next_entity_num += 1
                    self._bind_alias(key, stripped_key, raw_clean)
                    self._record_surname_for_entity(stripped_key)
                    return stripped_key

        if key not in self.entity_display:
            # Check whether an already-registered honorific variant matches this stripped name
            existing_canon = self.alias_to_canonical.get(stripped_key)
            if existing_canon and stripped_key not in self.ambiguous_mentions:
                self._bind_alias(key, existing_canon, raw_clean)
                return existing_canon

            self.entity_display[key] = raw_clean
            self.entity_ids[key] = f"ENT{self._next_entity_num:04d}"
            self._next_entity_num += 1
            if stripped_key and stripped_key != key and stripped_key not in self.entity_display:
                self._bind_alias(stripped_key, key, stripped)
            self._record_surname_for_entity(key)
        return key

    def _bind_alias(self, alias_key: str, canonical_key: str, display_alias: str) -> None:
        if not alias_key or alias_key == canonical_key:
            return
        self.alias_to_canonical[alias_key] = canonical_key
        self.canonical_to_aliases[canonical_key].add(display_alias.strip())

    def register_alias(self, alias: str, canonical_name: str, doc_id: Optional[str] = None) -> bool:
        """Explicitly register a deterministic alias with collision & provenance safety."""
        c_key = self._register_entity(canonical_name)
        a_key = normalize_key(alias)
        if not a_key or not c_key or a_key == c_key:
            return False
        # Do not conflate department/organization or existing distinct entity names
        if a_key in self.entity_display and a_key != c_key:
            return False
        existing_c = self.alias_to_canonical.get(a_key)
        if self.enable_entity_resolution_v2 and (a_key in self.ambiguous_acronyms or (existing_c is not None and existing_c != c_key)):
            cands = set(self.ambiguous_acronyms.get(a_key, set()))
            if existing_c:
                cands.add(self.entity_display.get(existing_c, existing_c))
            cands.add(self.entity_display.get(c_key, c_key))
            self.ambiguous_acronyms[a_key] = cands
            self.ambiguous_mentions[a_key] = cands
            self.alias_to_canonical.pop(a_key, None)
            if existing_c and existing_c in self.canonical_to_aliases:
                self.canonical_to_aliases[existing_c] = {
                    d for d in self.canonical_to_aliases[existing_c] if normalize_key(d) != a_key
                }
            return False
        self._bind_alias(a_key, c_key, alias)
        if doc_id:
            self._alias_sources[a_key].add(doc_id)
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
            "fact_id": fact.fact_id,
            "doc_id": fact.doc_id,
            "filename": fact.filename or fact.doc_id,
            "segment_id": fact.segment_id,
            "evidence_unit_id": fact.evidence_unit_id or fact.segment_id,
            "page_number": fact.page_number,
            "char_start": fact.char_start,
            "char_end": fact.char_end,
            "bbox": list(fact.bbox) if fact.bbox else None,
            "location": fact.location,
            "section_context": fact.section_context,
            "source_sentence": fact.source_sentence,
            "rule_id": fact.rule_id,
            "original_predicate": fact.original_predicate or fact.predicate,
            "confidence": round(float(fact.confidence), 4),
            "ocr_confidence": fact.ocr_confidence,
        }

    def add_fact(self, fact: Fact) -> Tuple[bool, Optional[str]]:
        """Insert a fact with deduplication, multi-source provenance merge, and conflict tracking.

        Returns (added, existing_or_new_fact_id).
        """
        if getattr(fact, "uncertainty_status", "certain") == "uncertain" or not getattr(fact, "provenance_valid", True):
            return False, None
        surf_subj = fact.surface_subject or fact.subject
        surf_obj = fact.surface_object or fact.object
        subj_key = self._register_entity(fact.subject)
        obj_key = self._register_entity(fact.object)
        if fact.doc_id:
            if surf_subj:
                self.entity_doc_mentions[subj_key][fact.doc_id].add(surf_subj.strip())
            if surf_obj:
                self.entity_doc_mentions[obj_key][fact.doc_id].add(surf_obj.strip())
        pred_key = normalize_key(fact.predicate)
        polarity = fact.polarity if fact.polarity in ("positive", "negative") else "positive"

        tkey = (subj_key, pred_key, obj_key, polarity)
        if tkey in self.triple_index:
            existing_fid = self.triple_index[tkey]
            existing = self.facts[existing_fid]
            if fact.fact_type == "extracted":
                self.duplicate_count += 1
                new_src = self._build_source_record(fact)
                new_src["fact_id"] = existing_fid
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

        if fact.supporting_sources:
            sources = list(fact.supporting_sources)
        else:
            src_rec = self._build_source_record(fact)
            src_rec["fact_id"] = fid
            sources = [src_rec]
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
            surface_subject=surf_subj,
            surface_object=surf_obj,
            voice=getattr(fact, "voice", "active"),
            uncertainty_status=getattr(fact, "uncertainty_status", "certain"),
            provenance_valid=getattr(fact, "provenance_valid", True),
            segment_id=getattr(fact, "segment_id", None),
            evidence_unit_id=getattr(fact, "evidence_unit_id", None),
            page_number=getattr(fact, "page_number", None),
            char_start=getattr(fact, "char_start", None),
            char_end=getattr(fact, "char_end", None),
            bbox=list(fact.bbox) if getattr(fact, "bbox", None) else None,
            filename=getattr(fact, "filename", None) or fact.doc_id,
            original_predicate=getattr(fact, "original_predicate", None) or pred_key,
        )

        self.facts[fid] = stored_fact
        self.triple_index[tkey] = fid
        self.outgoing[subj_key].append(fid)
        self.incoming[obj_key].append(fid)
        self.predicate_index[pred_key].append(fid)

        prev_conf_fids = self.get_direct_conflicted_fact_ids()
        # Conflict checks (functional value conflicts across extracted facts + polarity conflicts)
        self._check_polarity_conflict(subj_key, pred_key, obj_key)
        is_scalar_metric = (
            pred_key in SINGLE_VALUED_PREDICATES
            or pred_key.endswith((
                "_tonnes", "_m", "_km", "_kw", "_mw", "_rpm",
                "_days", "_weeks", "_class", "_score", "_count", "_ratio", "_latency",
            ))
        )
        if fact.fact_type == "extracted" and polarity == "positive" and is_scalar_metric:
            self._check_conflict(subj_key, pred_key)

        if self.enable_conflict_safe_inference:
            new_conf_fids = self.get_direct_conflicted_fact_ids()
            if new_conf_fids != prev_conf_fids:
                self.prune_conflicted_inferences()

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
            saved_alias_sources = {
                ak: {d for d in docs if d != doc_id}
                for ak, docs in self._alias_sources.items()
            }
            saved_auto_keys = set(self._auto_surname_aliases.keys())
            saved_dup = self.duplicate_count
            self.clear()
            self._document_metadata = saved_docs
            self.duplicate_count = saved_dup
            for f in surviving:
                if f.fact_type == "extracted":
                    replay_f = Fact(
                        fact_id=f.fact_id,
                        subject=f.surface_subject or f.subject,
                        predicate=f.predicate,
                        object=f.surface_object or f.object,
                        source_sentence=f.source_sentence,
                        doc_id=f.doc_id,
                        location=f.location,
                        rule_id=f.rule_id,
                        fact_type=f.fact_type,
                        premise_ids=list(f.premise_ids),
                        explanation=f.explanation,
                        ocr_confidence=f.ocr_confidence,
                        polarity=f.polarity,
                        confidence=f.confidence,
                        section_context=f.section_context,
                        valid_from=f.valid_from,
                        valid_to=f.valid_to,
                        supporting_sources=list(f.supporting_sources),
                        surface_subject=f.surface_subject or f.subject,
                        surface_object=f.surface_object or f.object,
                        voice=getattr(f, "voice", "active"),
                        uncertainty_status=getattr(f, "uncertainty_status", "certain"),
                        provenance_valid=getattr(f, "provenance_valid", True),
                        segment_id=getattr(f, "segment_id", None),
                        evidence_unit_id=getattr(f, "evidence_unit_id", None),
                        page_number=getattr(f, "page_number", None),
                        char_start=getattr(f, "char_start", None),
                        char_end=getattr(f, "char_end", None),
                        bbox=list(f.bbox) if getattr(f, "bbox", None) else None,
                        filename=getattr(f, "filename", None),
                        original_predicate=getattr(f, "original_predicate", None),
                    )
                    self.add_fact(replay_f)
                else:
                    self.add_fact(f)
            for a_k, c_k in saved_aliases.items():
                if a_k in saved_auto_keys:
                    continue
                if a_k in saved_alias_sources and not saved_alias_sources[a_k]:
                    # Alias belonged exclusively to deleted document(s) -> do not leave orphaned alias
                    continue
                if c_k in self.entity_display and a_k not in self.entity_display:
                    self._bind_alias(a_k, c_k, a_k)
                    if saved_alias_sources.get(a_k):
                        self._alias_sources[a_k] = set(saved_alias_sources[a_k])

        return len(removed_ids)

    def get_direct_conflicted_fact_ids(self) -> Set[str]:
        """Return fact IDs directly participating in any active conflict record."""
        return {fid for c in self.conflicts.values() for fid in c.fact_ids}

    def is_fact_conflicted(self, fact_id: str) -> bool:
        """Return True if fact_id is directly in a conflict or transitively derived from one."""
        direct = self.get_direct_conflicted_fact_ids()
        if fact_id in direct:
            return True
        fact = self.facts.get(fact_id)
        if not fact or fact.fact_type != "inferred":
            return False
        visited: Set[str] = set()
        stack = list(fact.premise_ids)
        while stack:
            pid = stack.pop()
            if pid in direct:
                return True
            if pid in visited:
                continue
            visited.add(pid)
            pf = self.facts.get(pid)
            if pf and pf.fact_type == "inferred":
                stack.extend(pf.premise_ids)
        return False

    def prune_conflicted_inferences(self) -> int:
        """Remove any inferred facts whose premise chain includes an active conflicted fact."""
        tainted_ids: Set[str] = {
            fid for fid, f in self.facts.items()
            if f.fact_type == "inferred" and self.is_fact_conflicted(fid)
        }
        if not tainted_ids:
            return 0
        for fid in tainted_ids:
            self.facts.pop(fid, None)
        self._rebuild_indices_and_conflicts()
        return len(tainted_ids)

    def clear_inferred_facts(self) -> int:
        """Remove all inferred facts prior to clean recomputation."""
        inf_ids = [fid for fid, f in self.facts.items() if f.fact_type == "inferred"]
        if not inf_ids:
            return 0
        for fid in inf_ids:
            self.facts.pop(fid, None)
        self._next_inferred_num = 1
        self._rebuild_indices_and_conflicts()
        return len(inf_ids)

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
        """Export unified cross-document nodes, labeled directed edges, and uncertain candidate links."""
        matches = self.refresh_possible_matches()
        pending_keys: Set[str] = set()
        for m in matches:
            if m.get("status") == "pending":
                pending_keys.add(m["entity_a_key"])
                pending_keys.add(m["entity_b_key"])

        conflicted_fids = self.get_direct_conflicted_fact_ids()
        degree: Dict[str, int] = defaultdict(int)
        node_docs: Dict[str, Set[str]] = defaultdict(set)
        node_conflicted: Dict[str, bool] = defaultdict(bool)
        edges: List[Dict[str, Any]] = []

        for f in self.facts.values():
            s_key = normalize_key(f.subject)
            o_key = normalize_key(f.object)
            degree[s_key] += 1
            degree[o_key] += 1
            f_docs = sorted({s.get("doc_id") for s in f.supporting_sources if s.get("doc_id")} or ({f.doc_id} if f.doc_id else set()))
            node_docs[s_key].update(f_docs)
            node_docs[o_key].update(f_docs)
            is_conf = f.fact_id in conflicted_fids or self.is_fact_conflicted(f.fact_id)
            if is_conf:
                node_conflicted[s_key] = True
                node_conflicted[o_key] = True
            edges.append(
                {
                    "id": f.fact_id,
                    "source": s_key,
                    "source_label": f.subject,
                    "source_entity_id": f.canonical_subject_id or self.entity_ids.get(s_key),
                    "target": o_key,
                    "target_label": f.object,
                    "target_entity_id": f.canonical_object_id or self.entity_ids.get(o_key),
                    "predicate": f.predicate,
                    "original_predicate": f.original_predicate or f.predicate,
                    "polarity": f.polarity,
                    "confidence": f.confidence,
                    "fact_type": f.fact_type,
                    "rule_id": f.rule_id,
                    "doc_id": f.doc_id,
                    "doc_ids": f_docs,
                    "section_context": f.section_context,
                    "source_sentence": f.source_sentence,
                    "location": f.location,
                    "page_number": f.page_number,
                    "char_start": f.char_start,
                    "char_end": f.char_end,
                    "bbox": f.bbox,
                    "segment_id": f.segment_id,
                    "evidence_unit_id": f.evidence_unit_id or f.segment_id,
                    "supporting_doc_count": len(f_docs),
                    "is_cross_doc": len(f_docs) > 1 or (len(node_docs[s_key] | node_docs[o_key]) > 1),
                    "has_conflict": is_conf,
                    "supporting_sources": list(f.supporting_sources),
                }
            )

        nodes: List[Dict[str, Any]] = []
        for key, disp in sorted(self.entity_display.items()):
            node_types = [
                self.facts[fid].object
                for fid in self.outgoing.get(key, [])
                if self.facts[fid].predicate == "is_a" and self.facts[fid].polarity == "positive"
            ]
            d_ids = sorted(node_docs.get(key, set()))
            e_type = self._infer_entity_type(key)
            has_unc = key in pending_keys
            nodes.append(
                {
                    "id": key,
                    "entity_id": self.entity_ids.get(key),
                    "label": disp,
                    "entity_type": e_type,
                    "aliases": sorted(self.canonical_to_aliases.get(key, set())),
                    "doc_ids": d_ids,
                    "doc_count": len(d_ids),
                    "is_cross_doc": len(d_ids) > 1,
                    "has_conflict": bool(node_conflicted.get(key, False)),
                    "has_uncertain_match": has_unc,
                    "resolution_status": "uncertain_candidate" if has_unc else ("multi_doc_resolved" if len(d_ids) > 1 else "single_doc_verified"),
                    "degree": degree.get(key, 0),
                    "types": node_types,
                }
            )

        return {"nodes": nodes, "edges": edges, "possible_matches": matches}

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
                    segment_id=item.get("segment_id"),
                    evidence_unit_id=item.get("evidence_unit_id"),
                    page_number=item.get("page_number"),
                    char_start=item.get("char_start"),
                    char_end=item.get("char_end"),
                    bbox=item.get("bbox"),
                    filename=item.get("filename"),
                    original_predicate=item.get("original_predicate"),
                )
            )
        for canon, alias_list in data.get("aliases", {}).items():
            canon_disp = kb.entity_display.get(canon, canon)
            for a in alias_list:
                kb.register_alias(a, canon_disp)
        return kb
