"""Symbolic Reasoning Engine: Rule Engine, Forward Chaining, Backward Chaining, and Graph Traversal.

Implements purely deterministic symbolic AI algorithms with complete
provenance tracking, conflict awareness, and cycle prevention.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from app.knowledge_base import KnowledgeBase, normalize_key
from app.models import ConflictRecord, Fact, InferenceRule, ReasoningStep


@dataclass
class ReasoningOutcome:
    """Structured result from backward chaining or graph traversal."""

    success: bool
    answers: List[str] = field(default_factory=list)
    supporting_facts: List[Fact] = field(default_factory=list)
    reasoning_steps: List[ReasoningStep] = field(default_factory=list)
    origin_mode: str = "none"  # extracted | inferred | mixed | multi_hop | none
    conflicts: List[ConflictRecord] = field(default_factory=list)
    paths: List[List[Tuple[str, Fact, str]]] = field(default_factory=list)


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
        return self._exec_transitive_chain("is_part_of", "located_in", "located_in", "R3_LOCATION_BY_PART")

    def _exec_transitive_located_in(self) -> List[Fact]:
        return self._exec_transitive_chain("located_in", "located_in", "located_in", "R4_TRANSITIVE_LOCATED_IN")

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
            return ReasoningOutcome(success=False, reasoning_steps=steps)

        # 1. Check for conflicting assertions on any requested predicate
        all_conflicts: List[ConflictRecord] = []
        for pred in predicates:
            all_conflicts.extend(self.kb.get_conflicts_for(canonical_subj, pred))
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
                        f"Detected conflicting extracted values for ({canonical_subj}, {', '.join(predicates)}): "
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
            )

        # 2. Recursive goal search
        visited_goals: Set[Tuple[str, str, Optional[str]]] = set()
        proven_facts: List[Fact] = []
        proven_ids: Set[str] = set()

        for pred in predicates:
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
        elif predicate == "located_in":
            rule_decompositions.append(("R3_LOCATION_BY_PART", "is_part_of", "located_in"))
            rule_decompositions.append(("R4_TRANSITIVE_LOCATED_IN", "located_in", "located_in"))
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

            # Explore outgoing edges
            neighbors: List[Tuple[str, Fact, str]] = []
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
        if ft in entity_key:
            return True
        # Also check explicit is_a classes of this entity
        is_a_facts = self.kb.query_facts(subject=entity_label, predicate="is_a")
        for f in is_a_facts:
            if ft in normalize_key(f.object):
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
