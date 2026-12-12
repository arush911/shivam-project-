"""Deterministic template-based Answer Generator with full provenance.

Produces explainable answers strictly grounded in Knowledge Base triples and
symbolic reasoning traces. Never uses LLMs or generative models.
"""

from __future__ import annotations

from typing import List, Optional, Set

from app.knowledge_base import normalize_key
from app.models import AnswerResult, Fact, ParsedQuestion, ReasoningStep
from app.reasoning import ReasoningOutcome, SymbolicReasoningEngine


class AnswerGenerator:
    """Orchestrates symbolic reasoning and formats deterministic grounded answers."""

    def __init__(self, engine: SymbolicReasoningEngine) -> None:
        self.engine = engine
        self._last_answer: Optional[AnswerResult] = None

    def answer(self, parsed: ParsedQuestion) -> AnswerResult:
        """Execute reasoning for a ParsedQuestion and construct an AnswerResult."""
        q_text = parsed.raw_question

        # 0. Empty / unsupported template guard
        if not parsed.is_valid:
            result = AnswerResult(
                question=q_text,
                direct_answer=(
                    "Insufficient information / unsupported question structure: "
                    f"{parsed.error_reason or 'Could not map question to a symbolic goal.'}"
                ),
                status="Abstained (Insufficient Evidence)",
                answerable=False,
                reasoning_steps=[
                    ReasoningStep(
                        step_number=1,
                        mechanism="Question Parser",
                        description=parsed.error_reason or "Question did not match any supported template.",
                    ).to_dict()
                ],
                parsed_question=parsed.to_dict(),
                abstention_reason="unsupported_operation",
                answer_state="insufficient_evidence",
                confidence=0.0,
            )
            self._last_answer = result
            return result

        # 1. Ambiguity handling
        if parsed.question_type == "ambiguous":
            details = "; ".join(
                f"'{term}' matches multiple KB entities: {', '.join(cands)}"
                for term, cands in parsed.ambiguous_matches.items()
            )
            result = AnswerResult(
                question=q_text,
                direct_answer=(
                    f"Ambiguous entity reference. Please clarify which entity you mean ({details})."
                ),
                status="Ambiguous query",
                answerable=False,
                reasoning_steps=[
                    ReasoningStep(
                        step_number=1,
                        mechanism="Ambiguity Detection",
                        description=f"Abstained because entity resolution was ambiguous: {details}.",
                    ).to_dict()
                ],
                parsed_question=parsed.to_dict(),
                abstention_reason="ambiguous_entity",
                answer_state="ambiguous",
                confidence=0.0,
            )
            self._last_answer = result
            return result

        # 2. Evidence follow-up query ("What evidence supports this answer?")
        if parsed.question_type == "evidence_query":
            if self._last_answer is None or not self._last_answer.supporting_facts:
                result = AnswerResult(
                    question=q_text,
                    direct_answer="No prior supported answer is available in this session to inspect evidence for.",
                    status="Abstained (Insufficient Evidence)",
                    answerable=False,
                    reasoning_steps=[
                        ReasoningStep(
                            step_number=1,
                            mechanism="Provenance Lookup",
                            description="No prior supported answer with stored supporting facts exists.",
                        ).to_dict()
                    ],
                    parsed_question=parsed.to_dict(),
                )
                return result

            prev = self._last_answer
            ev_summary = "; ".join(
                f"[{f['fact_id']}] ({f['subject']}, {f['predicate']}, {f['object']}) — {f['location']}"
                for f in prev.supporting_facts
            )
            return AnswerResult(
                question=q_text,
                direct_answer=f"Evidence for previous question ('{prev.question}'): {ev_summary}",
                status=prev.status,
                answer_state="fully_answerable",
                confidence=prev.confidence,
                answerable=True,
                supporting_facts=prev.supporting_facts,
                source_sentences=prev.source_sentences,
                document_locations=prev.document_locations,
                reasoning_steps=[
                    ReasoningStep(
                        step_number=1,
                        mechanism="Provenance Lookup",
                        description=f"Retrieved {len(prev.supporting_facts)} supporting triple(s) from the previous answer.",
                        fact_ids=[f["fact_id"] for f in prev.supporting_facts],
                    ).to_dict()
                ],
                fact_origin=prev.fact_origin,
                parsed_question=parsed.to_dict(),
            )

        # 3. Dispatch to Symbolic Reasoning Engine (Phase 5 extended routing)
        outcome: ReasoningOutcome
        if parsed.question_type == "connection":
            src = parsed.target_entities[0]
            tgt = parsed.secondary_entity or ""
            outcome = self.engine.find_connection_paths(src, tgt)
        elif parsed.question_type == "related_entities":
            outcome = self.engine.get_related_entities(parsed.target_entities[0])
        elif parsed.question_type == "multihop_chain":
            outcome = self.engine.traverse_multihop_chain(parsed.target_entities[0], parsed.relation_chain)
        elif parsed.question_type == "compositional_multihop":
            outcome = self.engine.reason_compositional_multihop(parsed)
        elif parsed.reasoning_type == "conflict_check":
            outcome = self.engine.check_conflicts(parsed)
        elif parsed.reasoning_type == "negation_check":
            outcome = self.engine.verify_negation(parsed)
        elif parsed.reasoning_type in {"comparison", "quantitative"}:
            outcome = self.engine.reason_quantitative_and_comparison(parsed)
        elif parsed.reasoning_type == "temporal":
            outcome = self.engine.reason_temporal(parsed)
        elif parsed.question_type == "type_check":
            outcome = self.engine.backward_chain(
                subject=parsed.target_entities[0],
                predicates=parsed.goal_predicates or ["is_a"],
                target_object=parsed.secondary_entity,
                query_text=q_text,
            )
        elif parsed.question_type == "inverse_role_lookup" and parsed.secondary_entity:
            role_key = normalize_key(parsed.secondary_entity)
            exact_hits: List[Fact] = []
            prefix_hits: List[Fact] = []
            seen_ids: Set[str] = set()
            for pred in parsed.goal_predicates:
                for fact in self.engine.kb.query_facts(predicate=pred):
                    if getattr(fact, "polarity", "positive") != "positive" or fact.fact_id in seen_ids:
                        continue
                    obj_k = normalize_key(fact.object)
                    if obj_k == role_key:
                        exact_hits.append(fact)
                        seen_ids.add(fact.fact_id)
                    elif obj_k.startswith(role_key + " "):
                        prefix_hits.append(fact)
                        seen_ids.add(fact.fact_id)
            chosen_hits = exact_hits or prefix_hits
            if chosen_hits:
                outcome = ReasoningOutcome(
                    success=True,
                    answers=self._unique([f.subject for f in chosen_hits]),
                    supporting_facts=chosen_hits,
                    reasoning_steps=[
                        ReasoningStep(
                            step_number=1,
                            mechanism="Inverse Role Lookup",
                            description=f"Matched {len(chosen_hits)} profile role fact(s) for title '{parsed.secondary_entity}'.",
                            fact_ids=[f.fact_id for f in chosen_hits],
                        )
                    ],
                    origin_mode="extracted",
                )
            else:
                outcome = ReasoningOutcome(
                    success=False,
                    reasoning_steps=[
                        ReasoningStep(
                            step_number=1,
                            mechanism="Evidence Guard",
                            description=f"No entity holds role '{parsed.secondary_entity}' in the active Knowledge Base.",
                        )
                    ],
                    answer_kind="abstention",
                )
        elif parsed.question_type == "predicate_lookup" and parsed.goal_predicates:
            matched_facts = []
            seen_ids = set()
            for pred in parsed.goal_predicates:
                for fact in self.engine.kb.query_facts(predicate=pred):
                    if getattr(fact, "polarity", "positive") == "positive" and fact.fact_id not in seen_ids:
                        matched_facts.append(fact)
                        seen_ids.add(fact.fact_id)
            if matched_facts:
                outcome = ReasoningOutcome(
                    success=True,
                    answers=self._unique([f.object for f in matched_facts]),
                    supporting_facts=matched_facts,
                    reasoning_steps=[
                        ReasoningStep(
                            step_number=1,
                            mechanism="Predicate Lookup",
                            description=f"Matched {len(matched_facts)} active positive fact(s) for predicate(s) {', '.join(parsed.goal_predicates)}.",
                            fact_ids=[f.fact_id for f in matched_facts],
                        )
                    ],
                    origin_mode="extracted",
                )
            else:
                outcome = ReasoningOutcome(
                    success=False,
                    reasoning_steps=[
                        ReasoningStep(
                            step_number=1,
                            mechanism="Evidence Guard",
                            description=f"No active facts found for predicate(s) {', '.join(parsed.goal_predicates)}.",
                        )
                    ],
                    answer_kind="abstention",
                )
        elif not parsed.target_entities or not parsed.goal_predicates or parsed.reasoning_type == "abstention":
            reason_note = "; ".join(parsed.unresolved_constraints) if parsed.unresolved_constraints else "No matching facts in Knowledge Base."
            outcome = ReasoningOutcome(
                success=False,
                reasoning_steps=[
                    ReasoningStep(
                        step_number=1,
                        mechanism="Evidence Guard",
                        description=f"Abstained safely prior to inference ({reason_note}).",
                    )
                ],
                answer_kind="abstention",
            )
        else:
            outcome = self.engine.backward_chain(
                subject=parsed.target_entities[0],
                predicates=parsed.goal_predicates,
                query_text=q_text,
            )
            if (
                not outcome.conflicts
                and parsed.expected_answer_type == "boolean"
                and parsed.secondary_entity
                and not parsed.negation
            ):
                neg_out = self.engine.verify_negation(parsed)
                if neg_out.success and neg_out.supporting_facts:
                    neg_out.answers = [f"No — {neg_out.supporting_facts[0].source_sentence}"]
                    neg_out.answer_kind = "boolean"
                    outcome = neg_out

        # 4. Handle conflict detection
        if outcome.conflicts:
            conflict_desc = "; ".join(c.description for c in outcome.conflicts)
            prefix = "No — conflicting " if parsed.expected_answer_type == "boolean" else "Conflicting "
            result = AnswerResult(
                question=q_text,
                direct_answer=(
                    f"{prefix}facts found in the Knowledge Base: {conflict_desc}. "
                    "The system will not arbitrarily choose one value."
                ),
                status="Conflicting evidence",
                answerable=False,
                supporting_facts=[f.to_dict() for f in outcome.supporting_facts],
                source_sentences=self._unique([f.source_sentence for f in outcome.supporting_facts]),
                document_locations=self._unique([f.location for f in outcome.supporting_facts]),
                reasoning_steps=[s.to_dict() for s in outcome.reasoning_steps],
                fact_origin="extracted",
                conflicts=[c.to_dict() for c in outcome.conflicts],
                parsed_question=parsed.to_dict(),
                abstention_reason="conflicting_evidence",
                answer_state="conflicting",
                confidence=0.0,
            )
            self._last_answer = result
            return result

        # 5. Defensive D6 filter: reject uncertain or invalid-provenance supporting facts before positive formatting
        if outcome.supporting_facts:
            verified_facts = [
                f for f in outcome.supporting_facts
                if getattr(f, "uncertainty_status", "certain") == "certain"
                and getattr(f, "provenance_valid", True)
            ]
            if not verified_facts:
                outcome.supporting_facts = []
                outcome.answers = []
                outcome.success = False
                if not getattr(outcome, "reason_code", None):
                    outcome.reason_code = "insufficient_evidence"
            elif len(verified_facts) < len(outcome.supporting_facts):
                outcome.supporting_facts = verified_facts

        # 6. Handle abstention when evidence is missing (never mark ungrounded answer as answerable)
        is_self_connection = parsed.question_type == "connection" and outcome.success
        if not outcome.success or not outcome.answers or (not outcome.supporting_facts and not is_self_connection):
            if parsed.question_type == "type_check":
                msg = (
                    f"Cannot verify from the document whether '{parsed.target_entities[0]}' "
                    f"is associated with '{parsed.secondary_entity}'."
                )
            elif parsed.unresolved_constraints:
                msg = (
                    "The provided document does not contain sufficient information in the "
                    f"Knowledge Base to answer this question (unresolved: {', '.join(parsed.unresolved_constraints)})."
                )
            else:
                msg = (
                    "The provided document does not contain sufficient information in the "
                    "Knowledge Base to answer this question."
                )
            abs_reason = getattr(outcome, "reason_code", None)
            if not abs_reason:
                u_str = " ".join(parsed.unresolved_constraints or []).lower()
                step_blob = " ".join(s.description for s in outcome.reasoning_steps).lower()
                if "incompatible" in step_blob or "dimension" in step_blob:
                    abs_reason = "incompatible_units"
                elif "year" in step_blob or "cutoff" in step_blob or "incomplete tenure" in step_blob:
                    abs_reason = "unresolved_temporal_constraint"
                elif "entity_not_" in u_str or "absent from kb" in step_blob or "not present" in step_blob:
                    abs_reason = "missing_entity"
                elif "predicate_not_mapped" in u_str or "no_matching_kb_predicate" in u_str:
                    abs_reason = "missing_predicate"
                elif "zero" in step_blob or "unparseable" in step_blob:
                    abs_reason = "unsupported_operation"
                elif parsed.comparison_operator:
                    abs_reason = "unresolved_comparison_scope"
                elif parsed.question_type in {"multihop_chain", "compositional_multihop"}:
                    abs_reason = "incomplete_reasoning_path"
                else:
                    abs_reason = "insufficient_evidence"
            result = AnswerResult(
                question=q_text,
                direct_answer=msg,
                status="Abstained (Insufficient Evidence)",
                answerable=False,
                supporting_facts=[],
                source_sentences=[],
                document_locations=[],
                reasoning_steps=[s.to_dict() for s in outcome.reasoning_steps],
                fact_origin="none",
                parsed_question=parsed.to_dict(),
                abstention_reason=abs_reason,
                answer_state="insufficient_evidence",
                confidence=0.0,
            )
            self._last_answer = result
            return result

        # 6. Format grounded answer deterministically (Direct, Inferred, Calculated, Boolean, List, Comparison, Historical)
        if parsed.question_type == "type_check":
            ans0 = outcome.answers[0] if outcome.answers else ""
            if ans0.startswith("No"):
                direct_answer = ans0 if ans0.endswith(".") else f"{ans0}."
            elif parsed.goal_predicates == ["is_part_of"]:
                direct_answer = f"Yes, {parsed.target_entities[0]} is part of {parsed.secondary_entity}."
            else:
                direct_answer = f"Yes, {parsed.target_entities[0]} is a {parsed.secondary_entity}."
        elif parsed.question_type == "connection":
            direct_answer = f"Connected via: {outcome.answers[0]}"
        elif parsed.reasoning_type == "conflict_check" and parsed.expected_answer_type == "boolean":
            direct_answer = f"Yes, consistent across sources: {outcome.answers[0]}."
        elif parsed.reasoning_type == "negation_check" and parsed.expected_answer_type == "boolean":
            ans0 = outcome.answers[0]
            if ans0.startswith(("Yes", "No")):
                direct_answer = ans0 if ans0.endswith(".") else f"{ans0}."
            else:
                direct_answer = f"Yes (negation/prohibition verified): {ans0}."
        elif len(outcome.answers) == 1:
            ans0 = outcome.answers[0]
            if outcome.supporting_facts and outcome.answer_kind not in {"calculated", "comparison", "boolean"}:
                pred0 = outcome.supporting_facts[0].get("predicate", "") if isinstance(outcome.supporting_facts[0], dict) else getattr(outcome.supporting_facts[0], "predicate", "")
                unit_map = {
                    "power_kw": "kW",
                    "thrust_kn": "kN",
                    "isp_sec": "sec",
                    "lead_time_weeks": "weeks",
                    "calibration_interval_days": "days",
                    "inspection_interval_days": "days",
                }
                suf = unit_map.get(pred0)
                if suf and suf.lower() not in ans0.lower() and not parsed.comparison_operator:
                    ans0 = f"{ans0} {suf}"
            direct_answer = ans0 if ans0.endswith(".") else f"{ans0}."
        else:
            direct_answer = ", ".join(outcome.answers) + "."

        # Determine human-readable status (preserving exact AnswerStatus contract)
        if parsed.question_type in {"multihop_chain", "connection", "compositional_multihop"} or outcome.origin_mode == "multi_hop":
            status = "Multi-hop derived"
        elif outcome.origin_mode in {"inferred", "mixed"}:
            status = "Inferred"
        else:
            status = "Directly supported"

        # Separate original document source sentences (preferring extracted premises)
        extracted_premises = [f for f in outcome.supporting_facts if f.fact_type == "extracted"]
        sentence_pool = extracted_premises if extracted_premises else outcome.supporting_facts

        # Heuristic answer-level certainty bound: minimum over supporting facts (never exceeds weaker premise)
        supp_dicts = [f.to_dict() for f in outcome.supporting_facts]
        supp_confs = [float(f.get("confidence", 0.90)) for f in supp_dicts if f.get("confidence") is not None]
        ans_conf = round(min(supp_confs), 4) if supp_confs else (0.95 if is_self_connection else 0.0)

        result = AnswerResult(
            question=q_text,
            direct_answer=direct_answer,
            status=status,
            answerable=True,
            supporting_facts=supp_dicts,
            source_sentences=self._unique([f.source_sentence for f in sentence_pool]),
            document_locations=self._unique([f.location for f in sentence_pool]),
            reasoning_steps=[s.to_dict() for s in outcome.reasoning_steps],
            fact_origin=outcome.origin_mode,
            parsed_question=parsed.to_dict(),
            abstention_reason=None,
            answer_state=getattr(outcome, "answer_state", None) or "fully_answerable",
            confidence=ans_conf,
        )
        self._last_answer = result
        return result

    @staticmethod
    def _unique(items: List[str]) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for item in items:
            if item and item not in seen:
                seen.add(item)
                out.append(item)
        return out
