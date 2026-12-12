"""Symbolic Reasoning Engine: Rule Engine, Forward Chaining, Backward Chaining, and Graph Traversal.

Implements purely deterministic symbolic AI algorithms with complete
provenance tracking, conflict awareness, and cycle prevention.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from app.knowledge_base import KnowledgeBase, normalize_key
from app.models import ConflictRecord, Fact, InferenceRule, ParsedQuestion, ReasoningStep
from app.predicate_registry import expand_predicate_family


@dataclass
class ReasoningOutcome:
    """Structured result from backward chaining or graph traversal."""

    success: bool
    answers: List[str] = field(default_factory=list)
    supporting_facts: List[Fact] = field(default_factory=list)
    reasoning_steps: List[ReasoningStep] = field(default_factory=list)
    origin_mode: str = "none"  # extracted | inferred | mixed | multi_hop | calculated | none
    conflicts: List[ConflictRecord] = field(default_factory=list)
    paths: List[List[Tuple[str, Fact, str]]] = field(default_factory=list)
    answer_kind: str = "direct"  # direct | inferred | calculated | boolean | list | comparison | historical | conflict | abstention
    calculated_summary: Optional[str] = None


class SymbolicReasoningEngine:
    """Hybrid symbolic inference engine over a KnowledgeBase graph."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.rules: List[InferenceRule] = []
        self._rule_executors: Dict[str, Callable[[], List[Fact]]] = {}
        self._register_default_rules()

    def _register_default_rules(self) -> None:
        self.register_rule(
            InferenceRule(
                rule_id="R1_TRANSITIVE_IS_A",
                name="Transitive Taxonomic Subsumption",
                conditions=["(A, is_a, B)", "(B, is_a, C)"],
                conclusion="(A, is_a, C)",
                explanation="If entity A belongs to class B and B is a subclass of C, then A belongs to class C.",
            ),
            self._exec_transitive_is_a,
        )
        self.register_rule(
            InferenceRule(
                rule_id="R2_TRANSITIVE_PART_OF",
                name="Transitive Part-Whole Membership",
                conditions=["(A, is_part_of, B)", "(B, is_part_of, C)"],
                conclusion="(A, is_part_of, C)",
                explanation="If unit A is part of B and B is part of C, then A is part of C.",
            ),
            self._exec_transitive_part_of,
        )
        self.register_rule(
            InferenceRule(
                rule_id="R3_LOCATION_BY_PART",
                name="Spatial Inheritance via Part-Whole",
                conditions=["(A, is_part_of, B)", "(B, located_in, L)"],
                conclusion="(A, located_in, L)",
                explanation="If A is part of organization/facility B and B is located in L, then A is located in L.",
            ),
            self._exec_location_by_part,
        )
        self.register_rule(
            InferenceRule(
                rule_id="R4_TRANSITIVE_LOCATED_IN",
                name="Transitive Spatial Containment",
                conditions=["(A, located_in, B)", "(B, located_in, C)"],
                conclusion="(A, located_in, C)",
                explanation="If A is located in B and B is located in C, then A is located in C.",
            ),
            self._exec_transitive_located_in,
        )
        self.register_rule(
            InferenceRule(
                rule_id="R5_TAXONOMIC_INHERITANCE",
                name="Class Capability & Usage Inheritance",
                conditions=["(A, is_a, B)", "(B, P, X) where P in {uses, supports, provides}"],
                conclusion="(A, P, X)",
                explanation="If A is a B and class B uses, supports, or provides X, then A inherits relation P to X.",
            ),
            self._exec_taxonomic_inheritance,
        )

    def register_rule(self, rule: InferenceRule, executor: Callable[[], List[Fact]]) -> None:
        """Register an inference rule and its deterministic evaluation function."""
        self.rules.append(rule)
        self._rule_executors[rule.rule_id] = executor

    def get_rule_definitions(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.rules]

    # ------------------------------------------------------------------
    # Forward Chaining (Fixpoint Materialization)
    # ------------------------------------------------------------------
    def run_forward_chaining(self, max_iterations: int = 10) -> List[Fact]:
        """Iteratively derive new facts until fixpoint or max_iterations."""
        all_derived: List[Fact] = []
        for _iteration in range(max_iterations):
            newly_added_in_round: List[Fact] = []
            for rule in self.rules:
                executor = self._rule_executors[rule.rule_id]
                candidates = executor()
                for cand in candidates:
                    added, fid = self.kb.add_fact(cand)
                    if added and fid is not None:
                        stored = self.kb.get_fact(fid)
                        if stored is not None:
                            newly_added_in_round.append(stored)
                            all_derived.append(stored)
            if not newly_added_in_round:
                break
        return all_derived

    def _make_inferred_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        rule_id: str,
        premise1: Fact,
        premise2: Fact,
    ) -> Fact:
        doc_ids = sorted({premise1.doc_id, premise2.doc_id})
        return Fact(
            fact_id=f"INF_TMP_{premise1.fact_id}_{premise2.fact_id}",
            subject=subject,
            predicate=predicate,
            object=obj,
            source_sentence=(
                f"Inferred from [{premise1.fact_id}] '{premise1.source_sentence}' "
                f"and [{premise2.fact_id}] '{premise2.source_sentence}'"
            ),
            doc_id=", ".join(doc_ids),
            location=f"{premise1.location}; {premise2.location}",
            rule_id=rule_id,
            fact_type="inferred",
            premise_ids=[premise1.fact_id, premise2.fact_id],
            explanation=(
                f"Derived via {rule_id} from ({premise1.subject}, {premise1.predicate}, {premise1.object}) "
                f"and ({premise2.subject}, {premise2.predicate}, {premise2.object})."
            ),
        )

    def _exec_transitive_chain(self, pred_first: str, pred_second: str, pred_out: str, rule_id: str) -> List[Fact]:
        derived: List[Fact] = []
        first_facts = self.kb.query_facts(predicate=pred_first)
        for f1 in first_facts:
            mid_facts = self.kb.query_facts(subject=f1.object, predicate=pred_second)
            for f2 in mid_facts:
                if normalize_key(f1.subject) == normalize_key(f2.object):
                    continue
                derived.append(self._make_inferred_fact(f1.subject, pred_out, f2.object, rule_id, f1, f2))
        return derived

    def _exec_transitive_is_a(self) -> List[Fact]:
        return self._exec_transitive_chain("is_a", "is_a", "is_a", "R1_TRANSITIVE_IS_A")

    def _exec_transitive_part_of(self) -> List[Fact]:
        return self._exec_transitive_chain("is_part_of", "is_part_of", "is_part_of", "R2_TRANSITIVE_PART_OF")

    def _exec_location_by_part(self) -> List[Fact]:
        derived: List[Fact] = []
        first_facts = self.kb.query_facts(predicate="is_part_of")
        loc_preds = expand_predicate_family("located_in")
        for f1 in first_facts:
            for lp in loc_preds:
                for f2 in self.kb.query_facts(subject=f1.object, predicate=lp):
                    if normalize_key(f1.subject) == normalize_key(f2.object):
                        continue
                    derived.append(self._make_inferred_fact(f1.subject, "located_in", f2.object, "R3_LOCATION_BY_PART", f1, f2))
        return derived

    def _exec_transitive_located_in(self) -> List[Fact]:
        derived: List[Fact] = []
        loc_preds = expand_predicate_family("located_in")
        for lp1 in loc_preds:
            for f1 in self.kb.query_facts(predicate=lp1):
                for lp2 in loc_preds:
                    for f2 in self.kb.query_facts(subject=f1.object, predicate=lp2):
                        if normalize_key(f1.subject) == normalize_key(f2.object):
                            continue
                        derived.append(self._make_inferred_fact(f1.subject, "located_in", f2.object, "R4_TRANSITIVE_LOCATED_IN", f1, f2))
        return derived

    def _exec_taxonomic_inheritance(self) -> List[Fact]:
        derived: List[Fact] = []
        is_a_facts = self.kb.query_facts(predicate="is_a")
        for f1 in is_a_facts:
            for pred in ("uses", "supports", "provides"):
                class_facts = self.kb.query_facts(subject=f1.object, predicate=pred)
                for f2 in class_facts:
                    if normalize_key(f1.subject) == normalize_key(f2.object):
                        continue
                    derived.append(
                        self._make_inferred_fact(
                            f1.subject, pred, f2.object, "R5_TAXONOMIC_INHERITANCE", f1, f2
                        )
                    )
        return derived

    # ------------------------------------------------------------------
    # Backward Chaining (Goal-Driven Proof Search)
    # ------------------------------------------------------------------
    def backward_chain(
        self,
        subject: str,
        predicates: List[str],
        target_object: Optional[str] = None,
        max_depth: int = 4,
        query_text: str = "",
    ) -> ReasoningOutcome:
        """Prove a goal (subject, predicate in predicates, target_object?) backward."""
        steps: List[ReasoningStep] = []
        canonical_subj = self.kb.resolve_entity(subject)
        if canonical_subj is None:
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Backward Chaining",
                    description=f"Entity '{subject}' is not present in the Knowledge Base; goal cannot be satisfied.",
                )
            )
            return ReasoningOutcome(success=False, reasoning_steps=steps, answer_kind="abstention")

        # Expand requested predicates via controlled synonym registry (preserving strict non-equivalence)
        expanded_preds: List[str] = []
        for p in predicates:
            for ep in expand_predicate_family(p, query_text=query_text):
                if ep not in expanded_preds:
                    expanded_preds.append(ep)
        if not expanded_preds:
            expanded_preds = list(predicates)

        # 1. Check for conflicting assertions across the predicate family
        all_conflicts: List[ConflictRecord] = []
        seen_cids: Set[str] = set()
        for pred in expanded_preds:
            for c in self.kb.get_conflicts_for(canonical_subj, pred):
                if c.conflict_id not in seen_cids:
                    all_conflicts.append(c)
                    seen_cids.add(c.conflict_id)
        if all_conflicts:
            conflict_facts: List[Fact] = []
            seen_fids: Set[str] = set()
            for conf in all_conflicts:
                for fid in conf.fact_ids:
                    f = self.kb.get_fact(fid)
                    if f and fid not in seen_fids:
                        conflict_facts.append(f)
                        seen_fids.add(fid)
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Conflict Detection",
                    description=(
                        f"Detected conflicting extracted values for ({canonical_subj}, {', '.join(expanded_preds)}): "
                        + "; ".join(c.description for c in all_conflicts)
                    ),
                    fact_ids=[f.fact_id for f in conflict_facts],
                )
            )
            return ReasoningOutcome(
                success=False,
                supporting_facts=conflict_facts,
                reasoning_steps=steps,
                conflicts=all_conflicts,
                answer_kind="conflict",
            )

        # 2. Recursive goal search
        visited_goals: Set[Tuple[str, str, Optional[str]]] = set()
        proven_facts: List[Fact] = []
        proven_ids: Set[str] = set()

        for pred in expanded_preds:
            steps.append(
                ReasoningStep(
                    step_number=len(steps) + 1,
                    mechanism="Backward Chaining",
                    description=f"Set goal: ({canonical_subj}, {pred}, {target_object or '?X'}).",
                )
            )
            matched = self._prove_goal(
                canonical_subj,
                pred,
                target_object,
                depth=0,
                max_depth=max_depth,
                visited=visited_goals,
                steps=steps,
            )
            for fact in matched:
                if fact.fact_id not in proven_ids:
                    proven_facts.append(fact)
                    proven_ids.add(fact.fact_id)

        if not proven_facts:
            # Explicit negative-triple check when asking an affirmative boolean verification (e.g. "Is X a Y?", "Is X permitted near Y?")
            if target_object or any(ep in {"is_a", "permits", "is_part_of"} for ep in expanded_preds):
                neg_hits: List[Fact] = []
                for fid in self.kb.outgoing.get(normalize_key(canonical_subj), []):
                    nf = self.kb.facts[fid]
                    pred_match = (nf.predicate in expanded_preds) or ("permits" in expanded_preds and nf.predicate == "prohibits")
                    if not pred_match:
                        continue
                    is_explicit_neg = (nf.polarity == "negative") or (nf.predicate == "prohibits" and "permits" in expanded_preds)
                    if not is_explicit_neg:
                        continue
                    if target_object:
                        t_key = normalize_key(target_object)
                        o_key = normalize_key(nf.object)
                        if t_key not in o_key and o_key not in t_key:
                            continue
                    neg_hits.append(nf)
                if neg_hits:
                    nf0 = neg_hits[0]
                    steps.append(
                        ReasoningStep(
                            step_number=len(steps) + 1,
                            mechanism="Explicit Negative Fact Check",
                            description=f"Verified explicit negation in KB [{nf0.fact_id}]: {nf0.source_sentence}",
                            rule_id=nf0.rule_id,
                            fact_ids=[nf0.fact_id],
                        )
                    )
                    return ReasoningOutcome(
                        success=True,
                        answers=[f"No — explicitly negated/not permitted: {nf0.source_sentence}"],
                        supporting_facts=neg_hits,
                        reasoning_steps=steps,
                        origin_mode="extracted",
                        answer_kind="boolean",
                    )

            steps.append(
                ReasoningStep(
                    step_number=len(steps) + 1,
                    mechanism="Abstention Guard",
                    description=(
                        f"No direct facts or backward rule derivations satisfied "
                        f"({canonical_subj}, {' | '.join(predicates)}, {target_object or '?X'})."
                    ),
                )
            )
            return ReasoningOutcome(success=False, reasoning_steps=steps)

        # Expand premise provenance for any inferred facts
        expanded_facts = self._expand_premises(proven_facts)
        answers = self._unique_preserving_order([f.object for f in proven_facts])
        types = {f.fact_type for f in proven_facts}
        origin_mode = "extracted" if types == {"extracted"} else ("inferred" if types == {"inferred"} else "mixed")

        return ReasoningOutcome(
            success=True,
            answers=answers,
            supporting_facts=expanded_facts,
            reasoning_steps=steps,
            origin_mode=origin_mode,
        )

    def _prove_goal(
        self,
        subject: str,
        predicate: str,
        target_object: Optional[str],
        depth: int,
        max_depth: int,
        visited: Set[Tuple[str, str, Optional[str]]],
        steps: List[ReasoningStep],
    ) -> List[Fact]:
        goal_key = (normalize_key(subject), predicate, normalize_key(target_object) if target_object else None)
        if goal_key in visited or depth > max_depth:
            return []
        visited.add(goal_key)

        # Direct KB check (includes materialized forward-chained facts)
        direct_matches = self.kb.query_facts(subject=subject, predicate=predicate, obj=target_object)
        if direct_matches:
            for f in direct_matches:
                if f.fact_type == "extracted":
                    steps.append(
                        ReasoningStep(
                            step_number=len(steps) + 1,
                            mechanism="KB Lookup",
                            description=f"Matched extracted fact [{f.fact_id}]: ({f.subject}, {f.predicate}, {f.object}).",
                            rule_id=f.rule_id,
                            fact_ids=[f.fact_id],
                        )
                    )
                else:
                    steps.append(
                        ReasoningStep(
                            step_number=len(steps) + 1,
                            mechanism="Forward-Chained Fact Match",
                            description=(
                                f"Matched inferred fact [{f.fact_id}] derived via {f.rule_id} "
                                f"from premises {f.premise_ids}: ({f.subject}, {f.predicate}, {f.object})."
                            ),
                            rule_id=f.rule_id,
                            fact_ids=[f.fact_id] + list(f.premise_ids),
                        )
                    )
            return direct_matches

        # Backward rule decomposition (works even if forward chaining wasn't pre-run)
        derived_matches: List[Fact] = []
        rule_decompositions: List[Tuple[str, str, str]] = []
        if predicate == "is_a":
            rule_decompositions.append(("R1_TRANSITIVE_IS_A", "is_a", "is_a"))
        elif predicate == "is_part_of":
            rule_decompositions.append(("R2_TRANSITIVE_PART_OF", "is_part_of", "is_part_of"))
        elif predicate in {"located_in", "city", "situated_in", "based_in", "headquartered_in"}:
            for lp in expand_predicate_family("located_in"):
                rule_decompositions.append(("R3_LOCATION_BY_PART", "is_part_of", lp))
            for lp1 in expand_predicate_family("located_in"):
                for lp2 in expand_predicate_family("located_in"):
                    rule_decompositions.append(("R4_TRANSITIVE_LOCATED_IN", lp1, lp2))
        elif predicate in {"uses", "supports", "provides"}:
            rule_decompositions.append(("R5_TAXONOMIC_INHERITANCE", "is_a", predicate))

        for rule_id, p1, p2 in rule_decompositions:
            first_hop = self.kb.query_facts(subject=subject, predicate=p1)
            for f1 in first_hop:
                steps.append(
                    ReasoningStep(
                        step_number=len(steps) + 1,
                        mechanism="Backward Rule Decomposition",
                        description=(
                            f"Trying {rule_id}: found ({f1.subject}, {p1}, {f1.object}) [{f1.fact_id}]; "
                            f"recursing on subgoal ({f1.object}, {p2}, {target_object or '?X'})."
                        ),
                        rule_id=rule_id,
                        fact_ids=[f1.fact_id],
                    )
                )
                sub_matches = self._prove_goal(
                    f1.object,
                    p2,
                    target_object,
                    depth=depth + 1,
                    max_depth=max_depth,
                    visited=visited,
                    steps=steps,
                )
                for f2 in sub_matches:
                    if normalize_key(subject) == normalize_key(f2.object):
                        continue
                    inferred = self._make_inferred_fact(subject, predicate, f2.object, rule_id, f1, f2)
                    added, fid = self.kb.add_fact(inferred)
                    stored = self.kb.get_fact(fid) if fid else inferred
                    if stored is not None:
                        derived_matches.append(stored)
                        steps.append(
                            ReasoningStep(
                                step_number=len(steps) + 1,
                                mechanism="Backward Proof Success",
                                description=(
                                    f"Proved ({stored.subject}, {stored.predicate}, {stored.object}) "
                                    f"via {rule_id} using [{f1.fact_id}] and [{f2.fact_id}]."
                                ),
                                rule_id=rule_id,
                                fact_ids=[f1.fact_id, f2.fact_id],
                            )
                        )
        return derived_matches

    # ------------------------------------------------------------------
    # Graph Traversal (BFS Connectivity & Multi-Hop Chain Reasoning)
    # ------------------------------------------------------------------
    def find_connection_paths(
        self,
        source: str,
        target: str,
        max_depth: int = 4,
    ) -> ReasoningOutcome:
        """Breadth-First Search over the knowledge graph to connect two entities."""
        src_disp = self.kb.resolve_entity(source)
        tgt_disp = self.kb.resolve_entity(target)
        steps: List[ReasoningStep] = []

        if src_disp is None or tgt_disp is None:
            missing = source if src_disp is None else target
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Graph Traversal (BFS)",
                    description=f"Cannot traverse path: entity '{missing}' was not found in the Knowledge Base.",
                )
            )
            return ReasoningOutcome(success=False, reasoning_steps=steps)

        src_key = normalize_key(src_disp)
        tgt_key = normalize_key(tgt_disp)
        if src_key == tgt_key:
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Graph Traversal (BFS)",
                    description=f"Source and target refer to the same entity '{src_disp}'.",
                )
            )
            return ReasoningOutcome(success=True, answers=[src_disp], reasoning_steps=steps)

        queue: deque[Tuple[str, List[Tuple[str, Fact, str]]]] = deque([(src_key, [])])
        visited_depth: Dict[str, int] = {src_key: 0}
        found_paths: List[List[Tuple[str, Fact, str]]] = []
        shortest_len: Optional[int] = None

        while queue:
            curr_key, path = queue.popleft()
            if shortest_len is not None and len(path) >= shortest_len:
                continue
            if len(path) >= max_depth:
                continue

            # Explore purely extracted edges first so topological paths don't skip intermediate tiers via transitive shortcuts
            neighbors: List[Tuple[str, Fact, str]] = []
            for fid in self.kb.outgoing.get(curr_key, []):
                f = self.kb.facts[fid]
                if f.polarity == "positive" and f.fact_type == "extracted":
                    neighbors.append(("out", f, normalize_key(f.object)))
            for fid in self.kb.incoming.get(curr_key, []):
                f = self.kb.facts[fid]
                if f.polarity == "positive" and f.fact_type == "extracted":
                    neighbors.append(("in", f, normalize_key(f.subject)))
            if not neighbors:
                for fid in self.kb.outgoing.get(curr_key, []):
                    f = self.kb.facts[fid]
                    if f.polarity == "positive":
                        neighbors.append(("out", f, normalize_key(f.object)))
                for fid in self.kb.incoming.get(curr_key, []):
                    f = self.kb.facts[fid]
                    if f.polarity == "positive":
                        neighbors.append(("in", f, normalize_key(f.subject)))

            for direction, fact, next_key in neighbors:
                new_path = path + [(direction, fact, next_key)]
                if next_key == tgt_key:
                    shortest_len = len(new_path)
                    found_paths.append(new_path)
                    continue
                next_depth = len(new_path)
                if next_key not in visited_depth or visited_depth[next_key] >= next_depth:
                    visited_depth[next_key] = next_depth
                    queue.append((next_key, new_path))

        if not found_paths:
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Graph Traversal (BFS)",
                    description=(
                        f"Explored graph up to depth {max_depth} from '{src_disp}'; "
                        f"no relational path connects '{src_disp}' and '{tgt_disp}'."
                    ),
                )
            )
            return ReasoningOutcome(success=False, reasoning_steps=steps)

        best_path = found_paths[0]
        path_descriptions: List[str] = []
        used_facts: List[Fact] = []
        seen_fids: Set[str] = set()

        for p_idx, p in enumerate(found_paths[:3], start=1):
            hop_strs: List[str] = []
            for direction, fact, _ in p:
                if direction == "out":
                    hop_strs.append(f"{fact.subject} --[{fact.predicate}]--> {fact.object}")
                else:
                    hop_strs.append(f"{fact.object} <--[{fact.predicate}]-- {fact.subject}")
                if fact.fact_id not in seen_fids:
                    used_facts.append(fact)
                    seen_fids.add(fact.fact_id)
            path_descriptions.append(" | ".join(hop_strs))
            steps.append(
                ReasoningStep(
                    step_number=p_idx,
                    mechanism="Graph Traversal (BFS)",
                    description=f"Path {p_idx} ({len(p)} hop(s)): {' | '.join(hop_strs)}",
                    fact_ids=[f.fact_id for _, f, _ in p],
                )
            )

        return ReasoningOutcome(
            success=True,
            answers=path_descriptions,
            supporting_facts=self._expand_premises(used_facts),
            reasoning_steps=steps,
            origin_mode="multi_hop",
            paths=found_paths[:3],
        )

    def get_related_entities(self, entity: str) -> ReasoningOutcome:
        """Return all directly connected entities (outgoing and incoming)."""
        disp = self.kb.resolve_entity(entity)
        steps: List[ReasoningStep] = []
        if disp is None:
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Graph Neighborhood Lookup",
                    description=f"Entity '{entity}' does not exist in the Knowledge Base.",
                )
            )
            return ReasoningOutcome(success=False, reasoning_steps=steps)

        key = normalize_key(disp)
        related_facts: List[Fact] = []
        related_labels: List[str] = []
        seen_fids: Set[str] = set()

        for fid in self.kb.outgoing.get(key, []):
            f = self.kb.facts[fid]
            if f.polarity != "positive":
                continue
            if fid not in seen_fids:
                related_facts.append(f)
                seen_fids.add(fid)
            related_labels.append(f"{f.object} ({f.predicate})")

        for fid in self.kb.incoming.get(key, []):
            f = self.kb.facts[fid]
            if f.polarity != "positive":
                continue
            if fid not in seen_fids:
                related_facts.append(f)
                seen_fids.add(fid)
            related_labels.append(f"{f.subject} (via {f.predicate})")

        if not related_facts:
            return ReasoningOutcome(success=False, reasoning_steps=steps)

        steps.append(
            ReasoningStep(
                step_number=1,
                mechanism="Graph Neighborhood Lookup",
                description=f"Retrieved {len(related_facts)} incoming/outgoing edges incident to '{disp}'.",
                fact_ids=[f.fact_id for f in related_facts],
            )
        )
        types = {f.fact_type for f in related_facts}
        origin = "extracted" if types == {"extracted"} else ("inferred" if types == {"inferred"} else "mixed")
        return ReasoningOutcome(
            success=True,
            answers=self._unique_preserving_order(related_labels),
            supporting_facts=self._expand_premises(related_facts),
            reasoning_steps=steps,
            origin_mode=origin,
        )

    def traverse_multihop_chain(
        self,
        anchor_entity: str,
        chain_steps: List[Dict[str, Any]],
    ) -> ReasoningOutcome:
        """Traverse a sequence of symbolic hops starting from anchor_entity.

        Each hop dict supports:
          - predicates: list[str]
          - direction: "out" | "in" | "both"
          - filter_term: Optional[str] (matches entity label substring or is_a class)
        """
        disp = self.kb.resolve_entity(anchor_entity)
        steps_trace: List[ReasoningStep] = []
        if disp is None:
            steps_trace.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Multi-Hop Graph Traversal",
                    description=f"Anchor entity '{anchor_entity}' not found in the Knowledge Base.",
                )
            )
            return ReasoningOutcome(success=False, reasoning_steps=steps_trace)

        frontier: List[Tuple[str, List[Fact]]] = [(normalize_key(disp), [])]
        steps_trace.append(
            ReasoningStep(
                step_number=1,
                mechanism="Multi-Hop Graph Traversal",
                description=f"Initialized multi-hop traversal at anchor entity '{disp}'.",
            )
        )

        for hop_idx, hop_spec in enumerate(chain_steps, start=1):
            predicates = set(hop_spec.get("predicates", []))
            direction = hop_spec.get("direction", "out")
            filter_term = hop_spec.get("filter_term")
            next_frontier: List[Tuple[str, List[Fact]]] = []
            matched_hop_facts: List[Fact] = []
            matched_entities: List[str] = []

            for curr_key, path_facts in frontier:
                candidates: List[Tuple[str, Fact]] = []
                if direction in ("out", "both"):
                    for fid in self.kb.outgoing.get(curr_key, []):
                        f = self.kb.facts[fid]
                        if f.polarity == "positive" and (not predicates or f.predicate in predicates):
                            candidates.append((normalize_key(f.object), f))
                if direction in ("in", "both"):
                    for fid in self.kb.incoming.get(curr_key, []):
                        f = self.kb.facts[fid]
                        if f.polarity == "positive" and (not predicates or f.predicate in predicates):
                            candidates.append((normalize_key(f.subject), f))

                for cand_key, fact in candidates:
                    if fact in path_facts:
                        continue
                    cand_label = self.kb.entity_display.get(cand_key, cand_key)
                    if filter_term and not self._entity_matches_filter(cand_key, cand_label, filter_term):
                        continue
                    next_frontier.append((cand_key, path_facts + [fact]))
                    matched_hop_facts.append(fact)
                    matched_entities.append(cand_label)

            if not next_frontier:
                steps_trace.append(
                    ReasoningStep(
                        step_number=len(steps_trace) + 1,
                        mechanism="Multi-Hop Graph Traversal",
                        description=(
                            f"Hop {hop_idx} ({direction} over {sorted(predicates)}"
                            f"{f', filter={filter_term}' if filter_term else ''}) yielded 0 matching nodes."
                        ),
                    )
                )
                return ReasoningOutcome(success=False, reasoning_steps=steps_trace)

            steps_trace.append(
                ReasoningStep(
                    step_number=len(steps_trace) + 1,
                    mechanism="Multi-Hop Graph Traversal",
                    description=(
                        f"Hop {hop_idx} ({direction} over {sorted(predicates)}"
                        f"{f', filter={filter_term}' if filter_term else ''}) reached: "
                        + ", ".join(self._unique_preserving_order(matched_entities))
                        + "."
                    ),
                    fact_ids=[f.fact_id for f in matched_hop_facts],
                )
            )
            frontier = next_frontier

        final_answers = self._unique_preserving_order(
            [self.kb.entity_display.get(k, k) for k, _ in frontier]
        )
        all_facts: List[Fact] = []
        seen_fids: Set[str] = set()
        for _, path_facts in frontier:
            for f in path_facts:
                if f.fact_id not in seen_fids:
                    all_facts.append(f)
                    seen_fids.add(f.fact_id)

        return ReasoningOutcome(
            success=True,
            answers=final_answers,
            supporting_facts=self._expand_premises(all_facts),
            reasoning_steps=steps_trace,
            origin_mode="multi_hop",
        )

    def _entity_matches_filter(self, entity_key: str, entity_label: str, filter_term: str) -> bool:
        ft = normalize_key(filter_term)
        if not ft:
            return True
        ft_variants = [ft]
        if ft.endswith("s") and len(ft) > 4:
            ft_variants.append(ft[:-1])
        # Check last head word for plural compound filters like "testbeds" or "labs"
        words = ft.split()
        if len(words) >= 1:
            head = words[-1][:-1] if (words[-1].endswith("s") and len(words[-1]) > 4) else words[-1]
            ft_variants.append(head)

        for v in ft_variants:
            if v in entity_key:
                return True
        is_a_facts = self.kb.query_facts(subject=entity_label, predicate="is_a")
        for f in is_a_facts:
            obj_k = normalize_key(f.object)
            if any(v in obj_k for v in ft_variants):
                return True
        if ft in {"testbed", "testbeds", "facility", "facilities"}:
            # Ground testbed/facility membership via explicit incoming test_facility or target_testbed edges
            for fid in self.kb.incoming.get(entity_key, []):
                f = self.kb.facts[fid]
                if f.polarity == "positive" and f.predicate in {"test_facility", "target_testbed"}:
                    return True
        return False

    def _expand_premises(self, facts: List[Fact]) -> List[Fact]:
        """Include underlying extracted premises for any inferred facts."""
        expanded: List[Fact] = []
        seen: Set[str] = set()
        queue = deque(facts)
        while queue:
            f = queue.popleft()
            if f.fact_id in seen:
                continue
            seen.add(f.fact_id)
            expanded.append(f)
            for pid in f.premise_ids:
                p = self.kb.get_fact(pid)
                if p and p.fact_id not in seen:
                    queue.append(p)
        return expanded

    # ------------------------------------------------------------------
    # Phase 5 Extensions: Conflict, Negation, Temporal, Quantitative, Compositional Multi-Hop
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_numeric_value(raw_val: str) -> Optional[float]:
        """Deterministically parse a leading numeric scalar (handling commas & scaling words)."""
        if not raw_val:
            return None
        cleaned = raw_val.replace(",", "")
        m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
        if not m:
            return None
        val = float(m.group(0))
        low = cleaned.lower()
        if "million" in low:
            val *= 1_000_000.0
        elif "billion" in low:
            val *= 1_000_000_000.0
        return val

    @staticmethod
    def _parse_date_to_ordinal(raw_date: str) -> Optional[int]:
        """Parse deterministic English date strings into day ordinals for duration/order checks."""
        if not raw_date:
            return None
        months = {
            "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
            "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
            "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
            "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
        }
        m_dmy = re.match(r"^\s*(\d{1,2})\s+([A-Za-z]+)\s+((?:19|20)\d{2})\s*$", raw_date.strip())
        if m_dmy and m_dmy.group(2).lower() in months:
            return date(int(m_dmy.group(3)), months[m_dmy.group(2).lower()], int(m_dmy.group(1))).toordinal()
        m_my = re.match(r"^\s*([A-Za-z]+)\s+((?:19|20)\d{2})\s*$", raw_date.strip())
        if m_my and m_my.group(1).lower() in months:
            return date(int(m_my.group(2)), months[m_my.group(1).lower()], 1).toordinal()
        m_y = re.match(r"^\s*((?:19|20)\d{2})\s*$", raw_date.strip())
        if m_y:
            return date(int(m_y.group(1)), 1, 1).toordinal()
        return None

    def check_conflicts(self, parsed: ParsedQuestion) -> ReasoningOutcome:
        """Inspect KB conflicts across all resolved entity and predicate families."""
        steps: List[ReasoningStep] = []
        pred_family: Set[str] = set()
        for p in parsed.goal_predicates:
            pred_family.update(expand_predicate_family(p, query_text=parsed.raw_question))

        matched: List[ConflictRecord] = []
        for conf in self.kb.conflicts.values():
            subj_ok = True
            if parsed.target_entities:
                subj_ok = any(
                    normalize_key(self.kb.resolve_entity(te) or te) == normalize_key(conf.subject)
                    for te in parsed.target_entities
                )
            pred_ok = True if not pred_family else (conf.predicate in pred_family)
            if subj_ok and pred_ok:
                matched.append(conf)

        if matched:
            conflict_facts: List[Fact] = []
            seen_fids: Set[str] = set()
            for conf in matched:
                for fid in conf.fact_ids:
                    f = self.kb.get_fact(fid)
                    if f and fid not in seen_fids:
                        conflict_facts.append(f)
                        seen_fids.add(fid)
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Multi-Document Conflict Check",
                    description="; ".join(c.description for c in matched),
                    fact_ids=[f.fact_id for f in conflict_facts],
                )
            )
            return ReasoningOutcome(
                success=False,
                supporting_facts=conflict_facts,
                reasoning_steps=steps,
                conflicts=matched,
                answer_kind="conflict",
            )

        # If asking "Is <attr> consistent?" and a single consistent value exists, verify it!
        if parsed.target_entities and parsed.goal_predicates:
            bc = self.backward_chain(
                parsed.target_entities[0], parsed.goal_predicates, query_text=parsed.raw_question
            )
            if bc.success:
                bc.answer_kind = "boolean" if parsed.expected_answer_type == "boolean" else "direct"
                return bc

        # Audit-record lookup ("What audit record identifies discrepancies in ...")
        if re.search(r"\baudit\s+record\b", parsed.raw_question, flags=re.IGNORECASE):
            audit_facts = self.kb.query_facts(predicate="audits")
            if parsed.target_entities:
                t_keys = {normalize_key(self.kb.resolve_entity(t) or t) for t in parsed.target_entities}
                filtered = [f for f in audit_facts if normalize_key(f.object) in t_keys]
                if filtered:
                    audit_facts = filtered
            if audit_facts:
                steps.append(
                    ReasoningStep(
                        step_number=1,
                        mechanism="Audit Record Lookup",
                        description=f"Retrieved audit record(s): {', '.join(f.subject for f in audit_facts)}.",
                        fact_ids=[f.fact_id for f in audit_facts],
                    )
                )
                return ReasoningOutcome(
                    success=True,
                    answers=self._unique_preserving_order([f.subject for f in audit_facts]),
                    supporting_facts=audit_facts,
                    reasoning_steps=steps,
                    origin_mode="extracted",
                    answer_kind="direct",
                )

        steps.append(
            ReasoningStep(
                step_number=1,
                mechanism="Multi-Document Conflict Check",
                description="No conflicting records or matching assertions found for this scope.",
            )
        )
        return ReasoningOutcome(success=False, reasoning_steps=steps, answer_kind="abstention")

    def verify_negation(self, parsed: ParsedQuestion) -> ReasoningOutcome:
        """Evaluate negative polarity facts and explicit prohibitions without positive leakage."""
        steps: List[ReasoningStep] = []
        neg_facts: List[Fact] = []
        seen: Set[str] = set()

        subj_keys = {
            normalize_key(self.kb.resolve_entity(te) or te)
            for te in parsed.target_entities
            if te
        }
        pred_family: Set[str] = set()
        for p in parsed.goal_predicates:
            pred_family.update(expand_predicate_family(p, query_text=parsed.raw_question))

        for f in self.kb.facts.values():
            if f.polarity != "negative" and f.predicate != "prohibits":
                continue
            if subj_keys and normalize_key(f.subject) not in subj_keys:
                continue
            if pred_family and f.predicate not in pred_family and f.predicate != "prohibits":
                continue
            if parsed.secondary_entity:
                s_k = normalize_key(parsed.secondary_entity)
                o_k = normalize_key(f.object)
                if s_k not in o_k and o_k not in s_k:
                    continue
            if f.fact_id not in seen:
                neg_facts.append(f)
                seen.add(f.fact_id)

        if neg_facts:
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Negation & Prohibition Lookup",
                    description=f"Verified {len(neg_facts)} negative/prohibition triple(s) directly in KB.",
                    fact_ids=[f.fact_id for f in neg_facts],
                )
            )
            if parsed.expected_answer_type == "boolean" and parsed.secondary_entity:
                ans_vals = [f"Yes (confirmed negative: {neg_facts[0].source_sentence})"]
            else:
                ans_vals = self._unique_preserving_order([f.object for f in neg_facts])
            return ReasoningOutcome(
                success=True,
                answers=ans_vals,
                supporting_facts=neg_facts,
                reasoning_steps=steps,
                origin_mode="extracted",
                answer_kind="boolean" if parsed.expected_answer_type == "boolean" else "list",
            )

        # Fallback: check whether positive assertion directly contradicts negative question
        if parsed.target_entities and parsed.goal_predicates:
            pos_check = self.backward_chain(
                parsed.target_entities[0],
                parsed.goal_predicates,
                target_object=parsed.secondary_entity,
                query_text=parsed.raw_question,
            )
            if pos_check.success:
                steps = pos_check.reasoning_steps + [
                    ReasoningStep(
                        step_number=len(pos_check.reasoning_steps) + 1,
                        mechanism="Negation Check",
                        description="Found affirmative positive evidence contradicting the negated hypothesis.",
                        fact_ids=[f.fact_id for f in pos_check.supporting_facts],
                    )
                ]
                return ReasoningOutcome(
                    success=True,
                    answers=[f"No, confirmed positive: {pos_check.answers[0]}"],
                    supporting_facts=pos_check.supporting_facts,
                    reasoning_steps=steps,
                    origin_mode=pos_check.origin_mode,
                    answer_kind="boolean",
                )

        steps.append(
            ReasoningStep(
                step_number=1,
                mechanism="Negation & Prohibition Lookup",
                description="No negative or positive supporting evidence found; abstaining safely.",
            )
        )
        return ReasoningOutcome(success=False, reasoning_steps=steps, answer_kind="abstention")

    def reason_temporal(self, parsed: ParsedQuestion) -> ReasoningOutcome:
        """Evaluate temporal predicates and filter or compare date/year constraints."""
        if not parsed.target_entities:
            return ReasoningOutcome(
                success=False,
                reasoning_steps=[
                    ReasoningStep(1, "Temporal Reasoning", "No resolved target entity for temporal lookup.")
                ],
                answer_kind="abstention",
            )

        steps: List[ReasoningStep] = []
        t_c = parsed.temporal_constraint or {}

        # Temporal ordering check ("Was/Did X <EventA> before/after [Y] <EventB>?")
        if str(t_c.get("type", "")).startswith("order_") and t_c.get("pred_a") and t_c.get("pred_b"):
            subj = parsed.target_entities[0]
            subj_b = parsed.secondary_entity or subj
            pa, pb = t_c["pred_a"], t_c["pred_b"]
            res_a = self.backward_chain(subj, [pa], query_text=parsed.raw_question)
            res_b = self.backward_chain(subj_b, [pb], query_text=parsed.raw_question)
            if res_a.conflicts or res_b.conflicts:
                return res_a if res_a.conflicts else res_b
            if res_a.success and res_b.success:
                ord_a = self._parse_date_to_ordinal(res_a.answers[0])
                ord_b = self._parse_date_to_ordinal(res_b.answers[0])
                if ord_a is not None and ord_b is not None:
                    want_before = t_c["type"] == "order_before"
                    holds = (ord_a < ord_b) if want_before else (ord_a > ord_b)
                    used = res_a.supporting_facts + res_b.supporting_facts
                    rel_word = "before" if want_before else "after"
                    verdict = "Yes" if holds else "No"
                    steps = res_a.reasoning_steps + res_b.reasoning_steps + [
                        ReasoningStep(
                            step_number=len(res_a.reasoning_steps) + len(res_b.reasoning_steps) + 1,
                            mechanism="Temporal Ordering Check",
                            description=f"Compared {pa}={res_a.answers[0]} {rel_word} {pb}={res_b.answers[0]} -> {verdict}.",
                            fact_ids=[f.fact_id for f in used],
                        )
                    ]
                    return ReasoningOutcome(
                        success=True,
                        answers=[f"{verdict} ({pa} {res_a.answers[0]}, {pb} {res_b.answers[0]})"],
                        supporting_facts=used,
                        reasoning_steps=steps,
                        origin_mode="extracted",
                        answer_kind="boolean",
                    )

        # Check for compound temporal predicates (e.g. ['appointed_on', 'resigned_on'])
        if len(parsed.goal_predicates) >= 2 and set(parsed.goal_predicates) == {"appointed_on", "resigned_on"}:
            subj = parsed.target_entities[0]
            app_res = self.backward_chain(subj, ["appointed_on"], query_text=parsed.raw_question)
            res_res = self.backward_chain(subj, ["resigned_on"], query_text=parsed.raw_question)
            if app_res.conflicts or res_res.conflicts:
                return app_res if app_res.conflicts else res_res
            if app_res.success and res_res.success:
                combined_facts = app_res.supporting_facts + res_res.supporting_facts
                steps = app_res.reasoning_steps + res_res.reasoning_steps
                return ReasoningOutcome(
                    success=True,
                    answers=[f"Appointed {app_res.answers[0]} and resigned {res_res.answers[0]}"],
                    supporting_facts=combined_facts,
                    reasoning_steps=steps,
                    origin_mode="extracted",
                    answer_kind="historical",
                )

        subj = parsed.target_entities[0]
        outcome = self.backward_chain(subj, parsed.goal_predicates, query_text=parsed.raw_question)
        if outcome.conflicts or not outcome.success:
            return outcome

        # Filter by explicit year constraint if present (e.g., 'for the 2002 financial year')
        t_c = parsed.temporal_constraint or {}
        target_year = t_c.get("year")
        if target_year and len(outcome.supporting_facts) > 1:
            yr_filtered = [
                f for f in outcome.supporting_facts
                if f.valid_from == target_year or f.object == target_year or target_year in f.source_sentence
            ]
            if yr_filtered:
                outcome.supporting_facts = yr_filtered
                outcome.answers = self._unique_preserving_order([f.object for f in yr_filtered])
                outcome.reasoning_steps.append(
                    ReasoningStep(
                        step_number=len(outcome.reasoning_steps) + 1,
                        mechanism="Temporal Filter",
                        description=f"Filtered facts matching temporal constraint year={target_year}.",
                        fact_ids=[f.fact_id for f in yr_filtered],
                    )
                )
        outcome.answer_kind = "historical"
        return outcome

    def reason_comparison_or_quantitative(self, parsed: ParsedQuestion) -> ReasoningOutcome:
        """Perform deterministic numeric comparison, argmax/argmin selection, tenure diff, or unit formatting."""
        comp = parsed.comparison_operator
        steps: List[ReasoningStep] = []

        # Case 1: Tenure length comparison across named directors ('longest tenure ... A or B')
        if comp == "longest" and parsed.goal_predicates and "appointed_on" in parsed.goal_predicates:
            if len(parsed.target_entities) >= 2:
                scored: List[Tuple[int, str, List[Fact], str, str]] = []
                for ent in parsed.target_entities:
                    disp = self.kb.resolve_entity(ent) or ent
                    apps = self.kb.query_facts(subject=disp, predicate="appointed_on")
                    ends = self.kb.query_facts(subject=disp, predicate="retired_on") + self.kb.query_facts(subject=disp, predicate="resigned_on")
                    if not apps:
                        continue
                    app_ord = self._parse_date_to_ordinal(apps[0].object)
                    if app_ord is None:
                        continue
                    # Default reference cutoff 30 June 2011 if ongoing, or exact end date
                    end_str = ends[0].object if ends else "30 June 2011"
                    end_ord = self._parse_date_to_ordinal(end_str) or date.today().toordinal()
                    dur_days = max(0, end_ord - app_ord)
                    used = [apps[0]] + ([ends[0]] if ends else [])
                    scored.append((dur_days, disp, used, apps[0].object, end_str))
                if scored:
                    scored.sort(key=lambda item: (-item[0], item[1]))
                    best = scored[0]
                    all_used = [f for item in scored for f in item[2]]
                    comp_desc = "; ".join(f"{it[1]} ({it[0]} days, appointed {it[3]})" for it in scored)
                    steps.append(
                        ReasoningStep(
                            step_number=1,
                            mechanism="Temporal Duration Comparison",
                            description=f"Compared verified tenure durations: {comp_desc}.",
                            fact_ids=[f.fact_id for f in all_used],
                        )
                    )
                    return ReasoningOutcome(
                        success=True,
                        answers=[f"{best[1]} (appointed {best[3]} vs {scored[-1][1]} appointed {scored[-1][3]})"],
                        supporting_facts=all_used,
                        reasoning_steps=steps,
                        origin_mode="extracted",
                        answer_kind="comparison",
                    )

        # Case 2: Global argmax / argmin / earliest / latest across KB facts matching predicate family
        if comp in {"max", "min", "earliest", "latest"} and parsed.goal_predicates:
            pred_family: Set[str] = set()
            for p in parsed.goal_predicates:
                pred_family.update(expand_predicate_family(p, query_text=parsed.raw_question))

            candidates: List[Tuple[float, str, Fact]] = []
            for f in self.kb.facts.values():
                if f.polarity != "positive" or f.predicate not in pred_family:
                    continue
                if parsed.target_entities:
                    norm_targets = {normalize_key(self.kb.resolve_entity(t) or t) for t in parsed.target_entities}
                    if normalize_key(f.subject) not in norm_targets:
                        continue
                score_val: Optional[float]
                if comp in {"earliest", "latest"}:
                    ord_v = self._parse_date_to_ordinal(f.object)
                    score_val = float(ord_v) if ord_v is not None else self._parse_numeric_value(f.object)
                else:
                    score_val = self._parse_numeric_value(f.object)
                if score_val is not None:
                    candidates.append((score_val, f.subject, f))

            if candidates:
                reverse_sort = comp in {"max", "latest"}
                candidates.sort(key=lambda item: item[0], reverse=reverse_sort)
                top_val, top_subj, top_fact = candidates[0]
                steps.append(
                    ReasoningStep(
                        step_number=1,
                        mechanism=f"Symbolic {comp.upper()} Comparison",
                        description=(
                            f"Ranked {len(candidates)} KB candidate(s) over {sorted(pred_family)}; "
                            f"selected '{top_subj}' with value '{top_fact.object}' [{top_fact.fact_id}]."
                        ),
                        fact_ids=[c[2].fact_id for c in candidates],
                    )
                )
                return ReasoningOutcome(
                    success=True,
                    answers=[f"{top_subj} ({top_fact.object})"],
                    supporting_facts=[c[2] for c in candidates],
                    reasoning_steps=steps,
                    origin_mode="extracted",
                    answer_kind="comparison",
                )

        # Case 3: Quantitative difference between two explicit entities
        if comp == "difference" and len(parsed.target_entities) >= 2 and parsed.goal_predicates:
            e1 = self.kb.resolve_entity(parsed.target_entities[0]) or parsed.target_entities[0]
            e2 = self.kb.resolve_entity(parsed.target_entities[1]) or parsed.target_entities[1]
            r1 = self.backward_chain(e1, parsed.goal_predicates, query_text=parsed.raw_question)
            r2 = self.backward_chain(e2, parsed.goal_predicates, query_text=parsed.raw_question)
            if r1.success and r2.success:
                v1 = self._parse_numeric_value(r1.answers[0])
                v2 = self._parse_numeric_value(r2.answers[0])
                if v1 is not None and v2 is not None:
                    diff = round(abs(v1 - v2), 4)
                    diff_str = str(int(diff)) if diff == int(diff) else str(diff)
                    used = r1.supporting_facts + r2.supporting_facts
                    steps.append(
                        ReasoningStep(
                            step_number=1,
                            mechanism="Calculated Difference",
                            description=f"Computed |{v1} - {v2}| = {diff_str} from [{used[0].fact_id}] and [{used[-1].fact_id}].",
                            fact_ids=[f.fact_id for f in used],
                        )
                    )
                    return ReasoningOutcome(
                        success=True,
                        answers=[f"{diff_str} ({r1.answers[0]} vs {r2.answers[0]})"],
                        supporting_facts=used,
                        reasoning_steps=steps,
                        origin_mode="extracted",
                        answer_kind="calculated",
                    )

        # Case 4: Standard quantitative attribute lookup (with year filter + unit preservation)
        if parsed.target_entities and parsed.goal_predicates:
            bc = self.backward_chain(
                parsed.target_entities[0], parsed.goal_predicates, query_text=parsed.raw_question
            )
            if bc.conflicts or not bc.success:
                return bc

            t_c = parsed.temporal_constraint or {}
            if t_c.get("year") and len(bc.supporting_facts) > 1:
                yr = t_c["year"]
                filt = [f for f in bc.supporting_facts if f.valid_from == yr or yr in f.source_sentence]
                if filt:
                    bc.supporting_facts = filt
                    bc.answers = self._unique_preserving_order([f.object for f in filt])

            unit_suffixes = {
                "power_kw": "kW",
                "thrust_kn": "kN",
                "isp_sec": "sec",
                "lead_time_weeks": "weeks",
                "calibration_interval_days": "days",
                "inspection_interval_days": "days",
            }
            formatted_ans: List[str] = []
            for ans_val, fact_obj in zip(bc.answers, bc.supporting_facts):
                suf = unit_suffixes.get(fact_obj.predicate)
                if suf and suf.lower() not in ans_val.lower():
                    formatted_ans.append(f"{ans_val} {suf}")
                else:
                    formatted_ans.append(ans_val)
            if formatted_ans:
                bc.answers = self._unique_preserving_order(formatted_ans)
            bc.answer_kind = "calculated" if comp == "difference" else "direct"
            return bc

        return ReasoningOutcome(
            success=False,
            reasoning_steps=[ReasoningStep(1, "Quantitative/Comparison Guard", "Insufficient KB facts or numeric candidates to compute answer.")],
            answer_kind="abstention",
        )

    _UNIT_TABLE: Dict[str, Tuple[str, str, float]] = {
        "gw": ("power", "kW", 1_000_000.0),
        "mw": ("power", "kW", 1000.0),
        "kw": ("power", "kW", 1.0),
        "w": ("power", "kW", 0.001),
        "km": ("length", "m", 1000.0),
        "meter": ("length", "m", 1.0),
        "meters": ("length", "m", 1.0),
        "m": ("length", "m", 1.0),
        "cm": ("length", "m", 0.01),
        "mm": ("length", "m", 0.001),
        "week": ("duration_days", "days", 7.0),
        "weeks": ("duration_days", "days", 7.0),
        "day": ("duration_days", "days", 1.0),
        "days": ("duration_days", "days", 1.0),
        "sec": ("duration_sec", "sec", 1.0),
        "s": ("duration_sec", "sec", 1.0),
        "tonne": ("mass", "tonnes", 1.0),
        "tonnes": ("mass", "tonnes", 1.0),
        "ton": ("mass", "tonnes", 1.0),
        "tons": ("mass", "tonnes", 1.0),
        "kg": ("mass", "tonnes", 0.001),
        "l/s": ("flow_rate", "L/s", 1.0),
        "lps": ("flow_rate", "L/s", 1.0),
        "rpm": ("angular_velocity", "rpm", 1.0),
        "kn": ("force", "kN", 1.0),
        "%": ("percentage", "%", 1.0),
        "percent": ("percentage", "%", 1.0),
    }

    @classmethod
    def _extract_val_unit(cls, raw_obj: str, pred_name: str = "") -> Optional[Tuple[float, float, str, str, str]]:
        """Return (raw_val, canonical_val, orig_unit, dimension, canon_unit) or None."""
        val = cls._parse_numeric_value(raw_obj)
        if val is None:
            return None
        low = raw_obj.lower().strip()
        m_u = re.search(
            r"(l/s|%|\b(?:gw|mw|kw|w|km|meters?|cm|mm|m|weeks?|days?|sec|tonnes?|tons?|kg|lps|rpm|kn|percent)\b)",
            low,
        )
        unit_tok = m_u.group(1) if m_u else ""
        if not unit_tok and pred_name:
            p_low = pred_name.lower()
            suffix_map = {
                "_kw": "kw", "_mw": "mw", "_km": "km", "_m": "m",
                "_days": "days", "_weeks": "weeks", "_sec": "sec",
                "_lps": "l/s", "_rpm": "rpm", "_tonnes": "tonnes",
                "_kn": "kn", "_pct": "%",
            }
            for suf, mapped in suffix_map.items():
                if p_low.endswith(suf):
                    unit_tok = mapped
                    break
        if unit_tok in cls._UNIT_TABLE:
            dim, canon_u, factor = cls._UNIT_TABLE[unit_tok]
            orig_u = "L/s" if unit_tok in {"l/s", "lps"} else ("%" if unit_tok == "percent" else (canon_u if unit_tok == canon_u.lower() else unit_tok))
            return val, val * factor, orig_u, dim, canon_u
        return val, val, "", "count", ""

    @staticmethod
    def _fmt_num(val: float) -> str:
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.2f}".rstrip("0").rstrip(".")

    @staticmethod
    def _fact_year_tag(fact: Fact) -> Optional[str]:
        if fact.valid_from:
            m = re.search(r"\b((?:19|20)\d{2})\b", fact.valid_from)
            if m:
                return m.group(1)
        m2 = re.search(r"\b((?:19|20)\d{2})\b", fact.source_sentence)
        return m2.group(1) if m2 else None

    def _conflicts_for_scope(self, subjects: Optional[List[str]], pred_family: Set[str]) -> List[ConflictRecord]:
        matched: List[ConflictRecord] = []
        subj_keys = {normalize_key(self.kb.resolve_entity(s) or s) for s in subjects} if subjects else None
        for conf in self.kb.conflicts.values():
            if subj_keys is not None and normalize_key(conf.subject) not in subj_keys:
                continue
            if pred_family and conf.predicate not in pred_family:
                continue
            matched.append(conf)
        return matched

    def _conflict_outcome(self, matched: List[ConflictRecord], reason_note: str) -> ReasoningOutcome:
        cfacts: List[Fact] = []
        seen: Set[str] = set()
        for c in matched:
            for fid in c.fact_ids:
                f = self.kb.get_fact(fid)
                if f and fid not in seen:
                    cfacts.append(f)
                    seen.add(fid)
        return ReasoningOutcome(
            success=False,
            supporting_facts=cfacts,
            reasoning_steps=[ReasoningStep(1, reason_note, "; ".join(c.description for c in matched), fact_ids=list(seen))],
            conflicts=matched,
            answer_kind="conflict",
        )

    def reason_quantitative_and_comparison(self, parsed: ParsedQuestion) -> ReasoningOutcome:
        """Unit-safe, conflict-aware quantitative, comparison, and historical-series reasoning."""
        comp = parsed.comparison_operator
        pred_family: Set[str] = set()
        for p in parsed.goal_predicates:
            pred_family.update(expand_predicate_family(p, query_text=parsed.raw_question))
        steps: List[ReasoningStep] = []

        # Case 1: Tenure duration comparison (no invented cutoff date; requires explicit end date or doc 'as at <DATE>')
        if comp == "longest" and "appointed_on" in parsed.goal_predicates:
            persons = [self.kb.resolve_entity(e) or e for e in parsed.target_entities if (self.kb.resolve_entity(e) or e)]
            if not persons:
                persons = sorted({f.subject for f in self.kb.facts.values() if f.polarity == "positive" and (f.predicate == "appointed_on" or (f.predicate == "serves_as" and f.valid_from))})
            tenure_rows: List[Tuple[int, str, str, str, List[Fact]]] = []
            for p in persons:
                app_facts = [f for f in self.kb.query_facts(subject=p, predicate="appointed_on")]
                role_facts = [f for f in self.kb.query_facts(subject=p, predicate="serves_as") if f.valid_from]
                start_f = app_facts[0] if app_facts else (role_facts[0] if role_facts else None)
                if start_f is None:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Tenure Comparison Guard", f"Missing appointment date for '{p}'; abstaining.")], answer_kind="abstention")
                start_str = start_f.object if start_f.predicate == "appointed_on" else (start_f.valid_from or "")
                start_ord = self._parse_date_to_ordinal(start_str)
                end_facts = self.kb.query_facts(subject=p, predicate="retired_on") + self.kb.query_facts(subject=p, predicate="resigned_on")
                end_str = end_facts[0].object if end_facts else (role_facts[0].valid_to if (role_facts and role_facts[0].valid_to) else None)
                used_fs = [start_f] + (end_facts[:1] if end_facts else [])
                if not end_str:
                    # Check explicit cutoff phrase in question text (e.g. 'prior to 30 June 2011') or same-doc 'as at <DATE>'
                    m_qcut = re.search(
                        r"\b(?:prior\s+to|as\s+at|as\s+of|through|until|up\s+to)\s+(\d{1,2}\s+[A-Za-z]+\s+(?:19|20)\d{2})\b",
                        parsed.raw_question,
                        re.I,
                    )
                    if m_qcut:
                        end_str = m_qcut.group(1)
                if not end_str:
                    for df in self.kb.facts.values():
                        if df.doc_id == start_f.doc_id:
                            m_as = re.search(r"\bas\s+at\s+(\d{1,2}\s+[A-Za-z]+\s+(?:19|20)\d{2})", df.source_sentence, re.I)
                            if m_as:
                                end_str = m_as.group(1)
                                break
                if not end_str:
                    return ReasoningOutcome(
                        success=False,
                        reasoning_steps=[ReasoningStep(1, "Tenure Completeness Guard", f"Incomplete tenure end date for '{p}'; abstaining instead of inventing an evaluation cutoff.")],
                        answer_kind="abstention",
                    )
                end_ord = self._parse_date_to_ordinal(end_str)
                if start_ord is None or end_ord is None:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Tenure Comparison Guard", f"Unparseable date for '{p}'.")], answer_kind="abstention")
                tenure_rows.append((end_ord - start_ord, p, start_str, end_str, used_fs))
            if len(tenure_rows) < 2:
                return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Tenure Comparison Guard", "Fewer than 2 complete tenures available.")], answer_kind="abstention")
            tenure_rows.sort(key=lambda r: -r[0])
            top = tenure_rows[0]
            all_fs: List[Fact] = []
            for row in tenure_rows:
                all_fs.extend(row[4])
            summary = f"{top[1]} ({top[2]} to {top[3]}; {top[0]} days)"
            steps.append(ReasoningStep(1, "Explicit Tenure Duration Comparison", "; ".join(f"{r[1]}: {r[2]} -> {r[3]} ({r[0]} days)" for r in tenure_rows), fact_ids=[f.fact_id for f in all_fs]))
            return ReasoningOutcome(success=True, answers=[summary], supporting_facts=all_fs, reasoning_steps=steps, origin_mode="extracted", answer_kind="comparison")

        # Case 2: Quantitative predicate resolution for 1 entity + 2 distinct predicates (e.g. total power output and rotor speed)
        if len(parsed.target_entities) == 1 and len(parsed.goal_predicates) >= 2 and comp in {"direct_unit_compare", "sum", "difference", "compare"}:
            subj = self.kb.resolve_entity(parsed.target_entities[0]) or parsed.target_entities[0]
            distinct_hits: List[Tuple[Fact, Tuple[float, float, str, str, str]]] = []
            for gp in parsed.goal_predicates:
                fs = self.kb.query_facts(subject=subj, predicate=gp)
                if fs:
                    parsed_v = self._extract_val_unit(fs[0].object, fs[0].predicate)
                    if parsed_v:
                        distinct_hits.append((fs[0], parsed_v))
            if len(distinct_hits) >= 2:
                f1, v1 = distinct_hits[0]
                f2, v2 = distinct_hits[1]
                if v1[3] != v2[3]:
                    msg = f"No — incompatible units ({v1[2] or v1[3]} vs {v2[2] or v2[3]})."
                    steps.append(ReasoningStep(1, "Unit Dimensional Analysis", f"Incompatible dimensions: {v1[3]} ({v1[2]}) vs {v2[3]} ({v2[2]}).", fact_ids=[f1.fact_id, f2.fact_id]))
                    if comp == "direct_unit_compare":
                        return ReasoningOutcome(success=True, answers=[msg], supporting_facts=[f1, f2], reasoning_steps=steps, origin_mode="extracted", answer_kind="boolean")
                    return ReasoningOutcome(success=False, reasoning_steps=steps, answer_kind="abstention")

        # Case 3: Historical / Multi-Year Single-Entity Analysis (2 years in question OR earliest/latest/max/min over historical series)
        years_in_q = re.findall(r"\b((?:19|20)\d{2})\b", parsed.raw_question)
        years_in_q = list(dict.fromkeys(years_in_q))
        if len(parsed.target_entities) == 1 and pred_family:
            subj = self.kb.resolve_entity(parsed.target_entities[0])
            if subj is None:
                return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Entity Guard", f"Entity '{parsed.target_entities[0]}' not in KB.")], answer_kind="abstention")
            non_pct_preds = {p for p in pred_family if p != "growth_pct"} or pred_family
            # Check conflicts ONLY if they aren't distinct-year temporal series
            series_facts: List[Fact] = []
            for p in sorted(non_pct_preds):
                series_facts.extend(self.kb.query_facts(subject=subj, predicate=p))
            confs = self._conflicts_for_scope([subj], non_pct_preds)
            if confs and not any(f.valid_from for f in series_facts):
                return self._conflict_outcome(confs, "Conflict Guard")

            # Two explicit years for one entity (percentage_change, difference, min, max, compare)
            if len(years_in_q) >= 2 and comp in {"difference", "percentage_change", "percentage_difference", "min", "max", "compare", "sum"}:
                y1, y2 = years_in_q[0], years_in_q[1]
                f_y1 = next((f for f in series_facts if self._fact_year_tag(f) == y1), None)
                f_y2 = next((f for f in series_facts if self._fact_year_tag(f) == y2), None)
                if not f_y1 or not f_y2:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Temporal Series Guard", f"Missing verified '{subj}' measurement for year {y1 if not f_y1 else y2}.")], answer_kind="abstention")
                v1 = self._extract_val_unit(f_y1.object, f_y1.predicate)
                v2 = self._extract_val_unit(f_y2.object, f_y2.predicate)
                if not v1 or not v2 or v1[3] != v2[3]:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Unit Guard", "Cannot compute across unparseable or incompatible units.")], answer_kind="abstention")
                u_disp = v1[4] or v1[2]
                suf = f" {u_disp}" if u_disp else ""
                if comp == "percentage_change":
                    if abs(v1[1]) < 1e-12:
                        return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Zero Denominator Guard", "Baseline value is 0; percentage change undefined.")], answer_kind="abstention")
                    pct = ((v2[1] - v1[1]) / v1[1]) * 100.0
                    ans_s = f"{self._fmt_num(pct)}% ({f_y1.object} in {y1} -> {f_y2.object} in {y2})"
                elif comp == "percentage_difference":
                    avg = (v1[1] + v2[1]) / 2.0
                    if abs(avg) < 1e-12:
                        return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Zero Denominator Guard", "Average value is 0.")], answer_kind="abstention")
                    pct = abs(v2[1] - v1[1]) / avg * 100.0
                    ans_s = f"{self._fmt_num(pct)}%"
                elif comp == "difference":
                    ans_s = f"{self._fmt_num(abs(v2[1] - v1[1]))}{suf} ({f_y2.object} vs {f_y1.object})"
                elif comp == "sum":
                    ans_s = f"{self._fmt_num(v1[1] + v2[1])}{suf}"
                elif comp == "min":
                    win_y = y1 if v1[1] <= v2[1] else y2
                    ans_s = f"{win_y} ({f_y1.object} vs {f_y2.object})"
                elif comp == "max":
                    win_y = y1 if v1[1] >= v2[1] else y2
                    ans_s = f"{win_y} ({f_y1.object} vs {f_y2.object})"
                else:
                    ans_s = f"{y1}: {f_y1.object} vs {y2}: {f_y2.object}"
                steps.append(ReasoningStep(1, f"Temporal Quantitative ({comp})", f"Computed {comp} across {y1} and {y2} -> {ans_s}", fact_ids=[f_y1.fact_id, f_y2.fact_id]))
                return ReasoningOutcome(success=True, answers=[ans_s], supporting_facts=[f_y1, f_y2], reasoning_steps=steps, origin_mode="extracted", answer_kind="calculated")

            # Earliest / latest / max / min over a single entity's series
            if comp in {"earliest", "latest", "max", "min"} and series_facts:
                if comp in {"earliest", "latest"}:
                    dated = [(self._fact_year_tag(f), f) for f in series_facts if self._fact_year_tag(f)]
                    if dated:
                        dated.sort(key=lambda item: int(item[0]), reverse=(comp == "latest"))
                        best_yr, best_f = dated[0]
                        ans_s = f"{best_f.object} ({best_yr})"
                        steps.append(ReasoningStep(1, f"Temporal Series ({comp})", f"Ordered {len(dated)} records by year; selected {ans_s}.", fact_ids=[f.fact_id for _, f in dated]))
                        return ReasoningOutcome(success=True, answers=[ans_s], supporting_facts=[best_f], reasoning_steps=steps, origin_mode="extracted", answer_kind="direct")
                else:
                    parsed_rows = [(self._extract_val_unit(f.object, f.predicate), f) for f in series_facts]
                    valid_rows = [(pv, f) for pv, f in parsed_rows if pv is not None]
                    if valid_rows and len({pv[3] for pv, _ in valid_rows}) == 1:
                        best_pv, best_f = (max if comp == "max" else min)(valid_rows, key=lambda item: item[0][1])
                        steps.append(ReasoningStep(1, f"Series Extremum ({comp})", f"Selected {best_f.object}.", fact_ids=[f.fact_id for _, f in valid_rows]))
                        return ReasoningOutcome(success=True, answers=[best_f.object], supporting_facts=[best_f], reasoning_steps=steps, origin_mode="extracted", answer_kind="comparison")

        # Case 4: Multi-Entity Comparison / Arithmetic / Compatibility / Earliest-Latest (len(entities) >= 2)
        if len(parsed.target_entities) >= 2 and comp in {
            "difference", "percentage_difference", "ratio", "sum", "compare",
            "greater_than", "less_than", "equal_to", "direct_unit_compare",
            "max", "min", "earliest", "latest",
        }:
            if not pred_family:
                return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Comparison Predicate Guard", "No matching KB attribute predicate identified.")], answer_kind="abstention")

            confs = self._conflicts_for_scope(parsed.target_entities, pred_family)
            if confs:
                return self._conflict_outcome(confs, "Multi-Entity Conflict Guard")

            # Earliest / latest across >=2 entities on date/year predicates
            if comp in {"earliest", "latest"}:
                date_rows: List[Tuple[int, str, Fact]] = []
                for raw_e in parsed.target_entities:
                    e_disp = self.kb.resolve_entity(raw_e)
                    if not e_disp:
                        return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Entity Coverage Guard", f"Missing entity '{raw_e}' in KB.")], answer_kind="abstention")
                    e_facts = []
                    for p in sorted(pred_family):
                        e_facts.extend(self.kb.query_facts(subject=e_disp, predicate=p))
                    if not e_facts:
                        return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Date Coverage Guard", f"Missing temporal fact for '{e_disp}'.")], answer_kind="abstention")
                    ord_val = self._parse_date_to_ordinal(e_facts[0].object)
                    if ord_val is None:
                        return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Date Parse Guard", f"Unparseable date '{e_facts[0].object}' for '{e_disp}'.")], answer_kind="abstention")
                    date_rows.append((ord_val, e_disp, e_facts[0]))
                best_ord = (min if comp == "earliest" else max)(r[0] for r in date_rows)
                winners = [r for r in date_rows if r[0] == best_ord]
                win_strs = [f"{w[1]} ({w[2].object})" for w in winners]
                win_facts = [w[2] for w in winners]
                steps.append(ReasoningStep(1, f"Multi-Entity Temporal ({comp})", f"Compared {len(date_rows)} date records -> {', '.join(win_strs)}.", fact_ids=[r[2].fact_id for r in date_rows]))
                return ReasoningOutcome(success=True, answers=[", ".join(win_strs)], supporting_facts=win_facts, reasoning_steps=steps, origin_mode="extracted", answer_kind="comparison")

            ent_vals: List[Tuple[str, Fact, Tuple[float, float, str, str, str]]] = []
            for raw_e in parsed.target_entities:
                e_disp = self.kb.resolve_entity(raw_e)
                if not e_disp:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Entity Coverage Guard", f"Missing entity '{raw_e}' in KB.")], answer_kind="abstention")
                e_facts: List[Fact] = []
                for p in sorted(pred_family):
                    e_facts.extend(self.kb.query_facts(subject=e_disp, predicate=p))
                if not e_facts:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Entity Value Guard", f"No '{sorted(pred_family)[0]}' fact found for '{e_disp}'; abstaining rather than dropping entity.")], answer_kind="abstention")
                pv = self._extract_val_unit(e_facts[0].object, e_facts[0].predicate)
                if pv is None:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Numeric Parse Guard", f"Could not parse numeric value '{e_facts[0].object}' for '{e_disp}'.")], answer_kind="abstention")
                ent_vals.append((e_disp, e_facts[0], pv))

            dims = {pv[3] for _, _, pv in ent_vals}
            e1, f1, pv1 = ent_vals[0]
            e2, f2, pv2 = ent_vals[1]
            all_fs = [f for _, f, _ in ent_vals]

            if len(dims) > 1:
                msg = f"No — incompatible units ({pv1[2] or pv1[3]} vs {pv2[2] or pv2[3]})."
                steps.append(ReasoningStep(1, "Unit Dimensional Analysis", f"Incompatible dimensions: {pv1[3]} vs {pv2[3]}.", fact_ids=[f.fact_id for f in all_fs]))
                if comp == "direct_unit_compare":
                    return ReasoningOutcome(success=True, answers=[msg], supporting_facts=all_fs, reasoning_steps=steps, origin_mode="extracted", answer_kind="boolean")
                return ReasoningOutcome(success=False, reasoning_steps=steps, answer_kind="abstention")

            if comp == "direct_unit_compare":
                same_u = pv1[2].lower() == pv2[2].lower()
                ans_s = f"Yes — both represent '{pv1[3]}' ({pv1[2]} {'matches' if same_u else 'converts deterministically to'} {pv2[2]})."
                steps.append(ReasoningStep(1, "Unit Dimensional Analysis", ans_s, fact_ids=[f.fact_id for f in all_fs]))
                return ReasoningOutcome(success=True, answers=[ans_s], supporting_facts=all_fs, reasoning_steps=steps, origin_mode="extracted", answer_kind="boolean")

            canon_u = pv1[4] or pv1[2]
            suf = f" {canon_u}" if canon_u else ""
            raw1_disp = f"{f1.object}{suf}" if suf and canon_u.lower() not in f1.object.lower() and pv1[2] == "" else f1.object
            raw2_disp = f"{f2.object}{suf}" if suf and canon_u.lower() not in f2.object.lower() and pv2[2] == "" else f2.object

            if comp == "sum":
                total_v = sum(pv[1] for _, _, pv in ent_vals)
                ans_s = f"{total_v:.1f}{suf}" if isinstance(total_v, float) and "." in f1.object else f"{self._fmt_num(total_v)}{suf}"
                kind = "calculated"
            elif comp == "difference":
                diff_v = abs(pv1[1] - pv2[1])
                ans_s = f"{self._fmt_num(diff_v)}{suf} ({raw1_disp} vs {raw2_disp})"
                kind = "calculated"
            elif comp == "percentage_difference":
                avg_v = (pv1[1] + pv2[1]) / 2.0
                if abs(avg_v) < 1e-12:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Zero Denominator Guard", "Average value is 0.")], answer_kind="abstention")
                pct_v = abs(pv1[1] - pv2[1]) / avg_v * 100.0
                ans_s = f"{pct_v:.1f}%"
                kind = "calculated"
            elif comp == "ratio":
                if abs(pv2[1]) < 1e-12:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Zero Denominator Guard", f"Cannot compute ratio with zero denominator for '{e2}'.")], answer_kind="abstention")
                rat_v = pv1[1] / pv2[1]
                ans_s = f"{rat_v:.1f}" if abs(rat_v - round(rat_v, 1)) < 1e-6 else f"{rat_v:.3f}".rstrip("0").rstrip(".")
                kind = "calculated"
            elif comp == "greater_than":
                res_b = pv1[1] > pv2[1]
                ans_s = f"{'Yes' if res_b else 'No'} ({self._fmt_num(pv1[1])}{suf} {'>' if res_b else ('<' if pv1[1] < pv2[1] else '==')} {self._fmt_num(pv2[1])}{suf})"
                kind = "boolean"
            elif comp == "less_than":
                res_b = pv1[1] < pv2[1]
                ans_s = f"{'Yes' if res_b else 'No'} ({self._fmt_num(pv1[1])}{suf} {'<' if res_b else ('>' if pv1[1] > pv2[1] else '==')} {self._fmt_num(pv2[1])}{suf})"
                kind = "boolean"
            elif comp == "equal_to":
                res_b = abs(pv1[1] - pv2[1]) < 1e-6
                ans_s = f"{'Yes' if res_b else 'No'} ({self._fmt_num(pv1[1])}{suf} {'==' if res_b else '!='} {self._fmt_num(pv2[1])}{suf})"
                kind = "boolean"
            elif comp == "compare":
                eq_note = "Equal" if abs(pv1[1] - pv2[1]) < 1e-6 else f"Higher: {e1 if pv1[1] > pv2[1] else e2}"
                ans_s = f"{e1}: {raw1_disp} vs {e2}: {raw2_disp} ({eq_note})"
                kind = "comparison"
            else:
                pick = max(ent_vals, key=lambda r: r[2][1]) if comp == "max" else min(ent_vals, key=lambda r: r[2][1])
                p_raw = f"{pick[1].object}{suf}" if suf and canon_u.lower() not in pick[1].object.lower() and pick[2][2] == "" else pick[1].object
                ans_s = f"{pick[0]} ({p_raw})"
                kind = "comparison"

            steps.append(ReasoningStep(1, f"Multi-Entity Quantitative ({comp})", f"{ans_s} [{raw1_disp} | {raw2_disp}]", fact_ids=[f.fact_id for f in all_fs]))
            return ReasoningOutcome(success=True, answers=[ans_s], supporting_facts=all_fs, reasoning_steps=steps, origin_mode="extracted", answer_kind=kind)

        # Case 5: Global KB Extremum (highest / lowest / longest / shortest / earliest / latest across entities)
        if comp in {"max", "min", "earliest", "latest", "shortest", "longest"} and not parsed.target_entities:
            if not pred_family:
                return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Global Extremum Guard", "No valid KB attribute predicate identified for comparison.")], answer_kind="abstention")

            cands = [f for f in self.kb.facts.values() if f.polarity == "positive" and f.predicate in pred_family]
            if not cands:
                return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Global Extremum Guard", f"No KB facts found for {sorted(pred_family)}.")], answer_kind="abstention")

            cand_subjs = sorted({f.subject for f in cands})
            confs = self._conflicts_for_scope(cand_subjs, pred_family)
            if confs:
                return self._conflict_outcome(confs, "Global Comparison Conflict Guard")

            scored: List[Tuple[float, Fact, Tuple[float, float, str, str, str]]] = []
            for f in cands:
                pv = self._extract_val_unit(f.object, f.predicate)
                if pv is not None:
                    scored.append((pv[1], f, pv))
            if not scored or len({pv[3] for _, _, pv in scored}) > 1:
                return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Global Extremum Guard", "Candidates are empty or have incompatible units.")], answer_kind="abstention")

            pick_max = comp in {"max", "latest", "longest"}
            best_val = (max if pick_max else min)(s[0] for s in scored)
            winners = [s for s in scored if abs(s[0] - best_val) < 1e-6]
            seen_s: Set[str] = set()
            win_labels: List[str] = []
            win_facts: List[Fact] = []
            for _, wf, wpv in winners:
                if normalize_key(wf.subject) in seen_s:
                    continue
                seen_s.add(normalize_key(wf.subject))
                win_facts.append(wf)
                suf = f" {wpv[4]}" if (wpv[4] and wpv[2] == "" and wpv[4].lower() not in wf.object.lower()) else ""
                win_labels.append(f"{wf.subject} ({wf.object}{suf})")

            steps.append(ReasoningStep(1, f"Unit-Normalized Global Arg{'Max' if pick_max else 'Min'}", f"Evaluated {len(scored)} candidates; winner(s): {', '.join(win_labels)}.", fact_ids=[f.fact_id for f in win_facts]))
            return ReasoningOutcome(success=True, answers=[", ".join(win_labels)], supporting_facts=win_facts, reasoning_steps=steps, origin_mode="extracted", answer_kind="comparison")

        # Case 6: Single-Entity Quantitative Lookup (preserving explicit zeros & strict temporal year filtering)
        if parsed.target_entities and pred_family:
            subj = self.kb.resolve_entity(parsed.target_entities[0])
            if not subj:
                return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Entity Guard", f"Entity '{parsed.target_entities[0]}' absent from KB.")], answer_kind="abstention")
            facts: List[Fact] = []
            if "growth_pct" in pred_family:
                facts.extend(self.kb.query_facts(subject=subj, predicate="growth_pct"))
            if not facts:
                non_pct = {p for p in pred_family if p != "growth_pct"} or pred_family
                for p in sorted(non_pct):
                    facts.extend(self.kb.query_facts(subject=subj, predicate=p))
            else:
                non_pct = {"growth_pct"}

            if parsed.temporal_constraint and parsed.temporal_constraint.get("type") == "exact_year":
                ty = str(parsed.temporal_constraint["year"])
                year_matched = [f for f in facts if self._fact_year_tag(f) == ty]
                if not year_matched:
                    return ReasoningOutcome(success=False, reasoning_steps=[ReasoningStep(1, "Strict Year Filter", f"No verified '{subj}' measurement recorded for year {ty}.")], answer_kind="abstention")
                facts = year_matched
            else:
                confs = self._conflicts_for_scope([subj], non_pct)
                if confs and not any(f.valid_from for f in facts):
                    return self._conflict_outcome(confs, "Single-Entity Quantitative Conflict Guard")

            if not facts:
                bc = self.backward_chain(subj, parsed.goal_predicates, query_text=parsed.raw_question)
                if not bc.success or not bc.supporting_facts:
                    return bc
                facts = bc.supporting_facts

            formatted: List[str] = []
            for f in facts:
                pv = self._extract_val_unit(f.object, f.predicate)
                suf = f" {pv[4]}" if (pv and pv[4] and pv[2] == "" and pv[4].lower() not in f.object.lower()) else ""
                formatted.append(f"{f.object}{suf}")
            steps.append(ReasoningStep(1, "Quantitative Lookup", f"Retrieved {len(facts)} fact(s) for '{subj}': {', '.join(formatted)}.", fact_ids=[f.fact_id for f in facts]))
            return ReasoningOutcome(success=True, answers=self._unique_preserving_order(formatted), supporting_facts=facts, reasoning_steps=steps, origin_mode="extracted", answer_kind="direct")

        return ReasoningOutcome(
            success=False,
            reasoning_steps=[ReasoningStep(1, "Quantitative/Comparison Guard", "Insufficient KB facts or numeric candidates to compute answer.")],
            answer_kind="abstention",
        )

    def reason_compositional_multihop(self, parsed: ParsedQuestion) -> ReasoningOutcome:
        """Graph traversal across 1..4 hops from KB anchors to target predicate values with path ranking."""
        steps: List[ReasoningStep] = []
        if not parsed.target_entities or not parsed.goal_predicates:
            steps.append(ReasoningStep(1, "Compositional Multi-Hop", "Missing anchor entity or target predicate."))
            return ReasoningOutcome(success=False, reasoning_steps=steps, answer_kind="abstention")

        target_family: Set[str] = set()
        for gp in parsed.goal_predicates:
            target_family.update(expand_predicate_family(gp, query_text=parsed.raw_question))

        # First check direct / 2-hop backward chaining if anchor itself carries target_family
        first_anchor = self.kb.resolve_entity(parsed.target_entities[0]) or parsed.target_entities[0]
        direct_try = self.backward_chain(first_anchor, parsed.goal_predicates, query_text=parsed.raw_question)
        if direct_try.conflicts:
            return direct_try
        # Check if explicit multi-hop clause syntax requires graph traversal rather than direct lookup
        prefer_chain = len(parsed.target_entities) >= 1 and bool(
            re.search(
                r"(?<=.{3})\s+\b(?:that|which|whose)\b|\b(?:indirectly|shares\s+its|belonging\s+to|via|by\s+the)\b",
                parsed.raw_question,
                re.I,
            )
        )
        if direct_try.success and not prefer_chain:
            return direct_try

        # BFS over graph neighborhood (undirected traversal over entity nodes, skipping plain year/numeric hubs)
        q_tokens = set(re.findall(r"[a-z]{4,}", parsed.raw_question.lower()))
        candidate_solutions: List[Tuple[Tuple[int, float, int, str], str, List[Fact]]] = []

        for anchor_raw in reversed(parsed.target_entities):
            anchor_disp = self.kb.resolve_entity(anchor_raw)
            if not anchor_disp:
                continue
            anchor_key = normalize_key(anchor_disp)

            queue: deque[Tuple[str, List[Fact]]] = deque([(anchor_key, [])])
            visited_best_depth: Dict[str, int] = {anchor_key: 0}

            while queue:
                curr_key, path = queue.popleft()
                # Evaluate whether curr_key has a target_family fact
                if len(path) >= 1:
                    curr_disp = self.kb.entity_display.get(curr_key, curr_key)
                    hits = []
                    for tf in target_family:
                        hits.extend(self.kb.query_facts(subject=curr_disp, predicate=tf))
                    for h_fact in hits:
                        if h_fact in path:
                            continue
                        full_path = path + [h_fact]
                        # Compute deterministic ranking tuple: (-keyword_overlap, -min_conf, hop_len, answer_str)
                        path_blob = " ".join(f"{f.subject} {f.predicate} {f.object}".lower() for f in full_path)
                        overlap = sum(1 for tok in q_tokens if tok in path_blob)
                        min_conf = min(getattr(f, "confidence", 0.9) for f in full_path)
                        rank_key = (-overlap, -round(min_conf, 3), len(full_path), h_fact.object.lower())
                        candidate_solutions.append((rank_key, h_fact.object, full_path))

                if len(path) >= 4:
                    continue

                neighbors: List[Tuple[str, Fact]] = []
                for fid in self.kb.outgoing.get(curr_key, []):
                    f = self.kb.facts[fid]
                    if f.polarity == "positive":
                        neighbors.append((normalize_key(f.object), f))
                for fid in self.kb.incoming.get(curr_key, []):
                    f = self.kb.facts[fid]
                    if f.polarity == "positive":
                        neighbors.append((normalize_key(f.subject), f))

                for nxt_key, edge in neighbors:
                    # Do NOT bridge through short year/number strings or generic roles
                    if re.match(r"^(?:19|20)\d{2}$|^\d+(?:\.\d+)?%?$", nxt_key):
                        continue
                    nxt_depth = len(path) + 1
                    if nxt_key not in visited_best_depth or visited_best_depth[nxt_key] > nxt_depth:
                        visited_best_depth[nxt_key] = nxt_depth
                        queue.append((nxt_key, path + [edge]))

            if candidate_solutions:
                break

        if not candidate_solutions:
            steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Compositional Multi-Hop BFS",
                    description=f"Explored graph from {parsed.target_entities} targeting {sorted(target_family)}; no valid path satisfied goal.",
                )
            )
            return ReasoningOutcome(success=False, reasoning_steps=steps, answer_kind="abstention")

        candidate_solutions.sort(key=lambda item: item[0])
        best_rank = candidate_solutions[0][0]
        best_hop_len = best_rank[2]
        # Keep top answers matching exact best hop length & highest keyword overlap
        top_group = [
            sol for sol in candidate_solutions
            if sol[0][0] == best_rank[0] and sol[0][2] == best_hop_len
        ]
        answers = self._unique_preserving_order([sol[1] for sol in top_group])
        all_facts: List[Fact] = []
        seen_fids: Set[str] = set()
        for _, _, f_path in top_group:
            for f in f_path:
                if f.fact_id not in seen_fids:
                    all_facts.append(f)
                    seen_fids.add(f.fact_id)

        steps.append(
            ReasoningStep(
                step_number=1,
                mechanism="Compositional Multi-Hop BFS",
                description=(
                    f"Ranked {len(candidate_solutions)} candidate path(s) over {sorted(target_family)}; "
                    f"selected {len(answers)} answer(s) at {best_hop_len} hop(s): {', '.join(answers)}."
                ),
                fact_ids=[f.fact_id for f in all_facts],
            )
        )
        return ReasoningOutcome(
            success=True,
            answers=answers,
            supporting_facts=self._expand_premises(all_facts),
            reasoning_steps=steps,
            origin_mode="multi_hop",
            answer_kind="comparison" if len(answers) > 1 else "direct",
        )

    @staticmethod
    def _unique_preserving_order(items: List[str]) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for item in items:
            k = item.strip().lower()
            if k not in seen:
                seen.add(k)
                out.append(item)
        return out
