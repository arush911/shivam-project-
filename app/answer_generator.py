"""Deterministic template-based Answer Generator with full provenance.

Produces explainable answers strictly grounded in Knowledge Base triples and
symbolic reasoning traces. Never uses LLMs or generative models.
"""

from __future__ import annotations

from typing import List, Optional, Set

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

        # 3. Dispatch to Symbolic Reasoning Engine
        outcome: ReasoningOutcome
        if parsed.question_type == "connection":
            src = parsed.target_entities[0]
            tgt = parsed.secondary_entity or ""
            outcome = self.engine.find_connection_paths(src, tgt)
        elif parsed.question_type == "related_entities":
            outcome = self.engine.get_related_entities(parsed.target_entities[0])
        elif parsed.question_type == "multihop_chain":
            outcome = self.engine.traverse_multihop_chain(parsed.target_entities[0], parsed.relation_chain)
        elif parsed.question_type == "type_check":
            outcome = self.engine.backward_chain(
                subject=parsed.target_entities[0],
                predicates=["is_a"],
                target_object=parsed.secondary_entity,
            )
        else:
            outcome = self.engine.backward_chain(
                subject=parsed.target_entities[0],
                predicates=parsed.goal_predicates,
            )

        # 4. Handle conflict detection
        if outcome.conflicts:
            conflict_desc = "; ".join(c.description for c in outcome.conflicts)
            result = AnswerResult(
                question=q_text,
                direct_answer=(
                    f"Conflicting facts found in the Knowledge Base: {conflict_desc}. "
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
            )
            self._last_answer = result
            return result

        # 5. Handle abstention when evidence is missing
        if not outcome.success or not outcome.answers:
            if parsed.question_type == "type_check":
                msg = (
                    f"Cannot verify from the document whether '{parsed.target_entities[0]}' "
                    f"is a type of '{parsed.secondary_entity}'."
                )
            else:
                msg = (
                    "The provided document does not contain sufficient information in the "
                    "Knowledge Base to answer this question."
                )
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
            )
            self._last_answer = result
            return result

        # 6. Format grounded answer deterministically
        if parsed.question_type == "type_check":
            direct_answer = f"Yes, {parsed.target_entities[0]} is a {parsed.secondary_entity}."
        elif parsed.question_type == "connection":
            direct_answer = f"Connected via: {outcome.answers[0]}"
        elif len(outcome.answers) == 1:
            direct_answer = f"{outcome.answers[0]}."
        else:
            direct_answer = ", ".join(outcome.answers) + "."

        # Determine human-readable status
        if parsed.question_type in {"multihop_chain", "connection"}:
            status = "Multi-hop derived"
        elif outcome.origin_mode in {"inferred", "mixed"}:
            status = "Inferred"
        else:
            status = "Directly supported"

        # Separate original document source sentences (preferring extracted premises)
        extracted_premises = [f for f in outcome.supporting_facts if f.fact_type == "extracted"]
        sentence_pool = extracted_premises if extracted_premises else outcome.supporting_facts

        result = AnswerResult(
            question=q_text,
            direct_answer=direct_answer,
            status=status,
            answerable=True,
            supporting_facts=[f.to_dict() for f in outcome.supporting_facts],
            source_sentences=self._unique([f.source_sentence for f in sentence_pool]),
            document_locations=self._unique([f.location for f in sentence_pool]),
            reasoning_steps=[s.to_dict() for s in outcome.reasoning_steps],
            fact_origin=outcome.origin_mode,
            parsed_question=parsed.to_dict(),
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
