"""Deterministic Dual-Path Answer Arbitrator (Phase R3).

Combines Path A (Symbolic Knowledge Graph Reasoning) and Path B (Evidence-Based
Extractive Answering over the Parallel Original Evidence Repository) according
to the strict 5-tier priority hierarchy and detects cross-path discrepancies.
Zero NLP libraries, zero LLMs, zero RAG.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.extractive_qa import ExtractiveOutcome
from app.lexical_search import QuestionAnalysis, stem_token, tokenize_for_search
from app.models import AnswerResult, ReasoningStep


_HARD_SYMBOLIC_ABSTENTIONS = {
    "conflicting_evidence",
    "incompatible_units",
    "unresolved_temporal_constraint",
    "ambiguous_entity",
}


class AnswerArbitrator:
    """Arbitrates Path A (KG) and Path B (Extractive) deterministically."""

    @classmethod
    def arbitrate(
        cls,
        path_a: AnswerResult,
        path_b: Optional[ExtractiveOutcome],
        analysis: Optional[QuestionAnalysis] = None,
    ) -> AnswerResult:
        # Preserve evidence follow-up queries directly without alteration
        pq = path_a.parsed_question or {}
        if pq.get("question_type") == "evidence_query":
            return path_a

        # Preserve explicit KG conflicts, ambiguities, and hard constraint/unit refusals
        if (
            path_a.status in {"Conflicting evidence", "Ambiguous query"}
            or path_a.abstention_reason in _HARD_SYMBOLIC_ABSTENTIONS
        ):
            path_a.answer_source = "knowledge_graph" if path_a.supporting_facts or path_a.conflicts else "none"
            path_a.answer_type = (
                "conflict"
                if path_a.status == "Conflicting evidence"
                else ("ambiguous" if path_a.status == "Ambiguous query" else "abstention")
            )
            path_a.uncertainty_status = (
                "conflicted"
                if "conflict" in (path_a.abstention_reason or "").lower() or path_a.status == "Conflicting evidence"
                else ("ambiguous" if path_a.status == "Ambiguous query" else "insufficient_evidence")
            )
            return path_a

        # Priority 1 & Priority 2: Verified Path A answer (extracted or inferred/multi-hop)
        if path_a.answerable:
            discrepancy: Optional[Dict[str, Any]] = None
            passages: List[Dict[str, Any]] = []
            if path_b is not None and path_b.answerable:
                passages = list(path_b.supporting_passages)
                disagrees, reason = cls._detect_discrepancy(path_a.direct_answer, path_b.direct_answer, analysis)
                if disagrees and path_b.match_quality == "direct_extractive":
                    discrepancy = {
                        "detected": True,
                        "path_a_answer": path_a.direct_answer,
                        "path_b_answer": path_b.direct_answer,
                        "path_b_locations": list(path_b.document_locations),
                        "reason": reason,
                    }

            if path_a.fact_origin == "extracted":
                ans_type = "list_answer" if len(path_a.supporting_facts) > 1 else "direct_fact"
            elif path_a.status == "Multi-hop derived":
                ans_type = "multi_hop_fact"
            else:
                ans_type = "inferred_fact"

            path_a.answer_type = ans_type
            path_a.answer_source = "hybrid" if passages else "knowledge_graph"
            path_a.supporting_passages = passages
            path_a.uncertainty_status = "conflicted" if discrepancy else "certain"
            path_a.discrepancy_report = discrepancy
            if discrepancy:
                path_a.conflicts = list(path_a.conflicts) + [
                    {
                        "conflict_id": "CROSS_PATH_DISCREPANCY",
                        "conflict_type": "cross_path_discrepancy",
                        "description": (
                            f"Knowledge Graph answer ('{path_a.direct_answer}') differs from top Original Evidence passage "
                            f"('{path_b.direct_answer}'): {discrepancy['reason']}."
                        ),
                    }
                ]
                steps = list(path_a.reasoning_steps)
                steps.append(
                    ReasoningStep(
                        step_number=len(steps) + 1,
                        mechanism="Answer Arbitrator",
                        description=(
                            f"Priority {'1' if path_a.fact_origin == 'extracted' else '2'} (KG) retained, but cross-path "
                            f"discrepancy detected against Path B ('{path_b.direct_answer}')."
                        ),
                    ).to_dict()
                )
                path_a.reasoning_steps = steps
            return path_a

        # Priority 3 & Priority 4: Path A abstained -> promote grounded Path B extractive or passage answer
        if path_b is not None and path_b.answerable:
            is_direct = path_b.match_quality == "direct_extractive"
            merged_steps: List[Dict[str, Any]] = []
            # Record why Path A did not satisfy a structured triple before transitioning cleanly to Path B
            merged_steps.append(
                ReasoningStep(
                    step_number=1,
                    mechanism="Path A Fallback Transition",
                    description=(
                        f"Knowledge Graph did not hold a matching triple/rule ({path_a.abstention_reason or 'no_triple'}); "
                        "invoked Path B search over Parallel Original Evidence Repository."
                    ),
                ).to_dict()
            )
            for idx, st in enumerate(path_b.reasoning_steps, start=2):
                st_copy = dict(st)
                st_copy["step_number"] = idx
                merged_steps.append(st_copy)

            return AnswerResult(
                question=path_a.question,
                direct_answer=(
                    path_b.direct_answer
                    if is_direct
                    else f"Relevant passage (tentative — exact span not conclusively isolated): {path_b.direct_answer}"
                ),
                status="Directly supported" if is_direct else "Relevant passage (Tentative)",
                answerable=True,
                supporting_facts=[],
                source_sentences=list(path_b.source_sentences),
                document_locations=list(path_b.document_locations),
                reasoning_steps=merged_steps,
                fact_origin="evidence",
                conflicts=[],
                parsed_question=path_a.parsed_question,
                abstention_reason=None,
                answer_state="fully_answerable" if is_direct else "tentative_passage",
                confidence=path_b.confidence,
                confidence_note=(
                    "Heuristic extractive lexical match score (uncalibrated; bounded by OCR confidence)."
                ),
                answer_type=path_b.answer_type,
                answer_source="evidence_repository",
                supporting_passages=list(path_b.supporting_passages),
                uncertainty_status=path_b.uncertainty_status,
                discrepancy_report=None,
            )

        # Priority 5: Safe Abstention when neither Path A nor Path B has adequate evidence
        steps = list(path_a.reasoning_steps)
        if path_b is not None and path_b.reasoning_steps:
            for st in path_b.reasoning_steps:
                st_copy = dict(st)
                st_copy["step_number"] = len(steps) + 1
                steps.append(st_copy)
        path_a.reasoning_steps = steps
        path_a.answer_type = "abstention"
        path_a.answer_source = "none"
        path_a.uncertainty_status = "insufficient_evidence"
        return path_a

    @staticmethod
    def _detect_discrepancy(
        ans_a: str,
        ans_b: str,
        analysis: Optional[QuestionAnalysis],
    ) -> Tuple[bool, str]:
        a_norm = re.sub(r"[^a-z0-9\s]+", " ", (ans_a or "").lower()).strip()
        b_norm = re.sub(r"[^a-z0-9\s]+", " ", (ans_b or "").lower()).strip()
        if not a_norm or not b_norm:
            return False, ""
        if a_norm in b_norm or b_norm in a_norm:
            return False, ""

        # Scalar/year mismatch check on concise comparable answers
        nums_a = re.findall(r"\b\d+(?:\.\d+)?\b", a_norm)
        nums_b = re.findall(r"\b\d+(?:\.\d+)?\b", b_norm)
        if nums_a and nums_b and set(nums_a).isdisjoint(set(nums_b)):
            return True, f"Numeric mismatch ({nums_a[0]} vs {nums_b[0]})"

        stems_a = set(tokenize_for_search(ans_a, drop_stopwords=True))
        stems_b = set(tokenize_for_search(ans_b, drop_stopwords=True))
        if not stems_a or not stems_b:
            return False, ""
        overlap = len(stems_a & stems_b) / min(len(stems_a), len(stems_b))
        # Only flag concrete short-span entity disagreements on crisp lookup intents
        if (
            overlap == 0.0
            and analysis is not None
            and analysis.question_intent in {"location", "person_role", "temporal", "quantity", "definition"}
            and len(stems_a) <= 6
            and len(stems_b) <= 6
        ):
            return True, "Disjoint entity/value tokens across Path A and Path B"
        return False, ""
