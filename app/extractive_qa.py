"""Path B: Deterministic Evidence-Based Extractive Answerer (Phase R3).

Searches the Parallel Original Evidence Repository when symbolic Knowledge Graph
triples do not satisfy a question, selects verbatim answer spans or grounded passages
strictly preserving source wording and provenance, and refuses weak/ungrounded hits.
Zero NLP libraries, zero transformers, zero LLMs, zero RAG, zero embeddings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from app.evidence_repository import EvidenceRepository
from app.lexical_search import (
    _SYNONYM_LOOKUP,
    QuestionAnalysis,
    SearchCandidate,
    fold_spelling,
    stem_token,
    tokenize_for_search,
)
from app.models import EvidenceUnit, ReasoningStep


_PAREN_ACR_FWD_RE = re.compile(r"([A-Z][A-Za-z0-9&\-.,'\s]{6,110}?)\s*\(\s*([A-Z]{2,12})\s*\)")
_PAREN_ACR_REV_RE = re.compile(r"\b([A-Z]{2,12})\s*\(\s*([A-Z][A-Za-z0-9&\-.,'\s]{6,110}?)\s*\)")
_STANDS_FOR_RE = re.compile(r"\b([A-Z]{2,12})\s+(?:stands\s+for|means|denotes|refers\s+to)\s+([^.;!\n]{5,120})", re.I)

_DATE_SPAN_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(?:19|20)\d{2}"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+(?:19|20)\d{2}"
    r"|(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}"
    r"|(?:until|before|after|since|by)\s+(?:\d{1,2}\s+[A-Z][a-z]+\s+\d{4}|midnight|noon|[A-Z][a-z]+\s+\d{4}|(?:19|20)\d{2})"
    r"|(?:19|20)\d{2})\b",
    re.I,
)

_QUANT_SPAN_RE = re.compile(
    r"(?:at\s+least\s+|up\s+to\s+|minimum\s+|maximum\s+)?"
    r"(?:(?:INR|USD|EUR|GBP|Rs\.?|\$|₹)\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*(?:%|percent|CGPA|GPA|L/s|kW|MW|GW|kN|sec|months?|years?|weeks?|days?|hours?|rpm|kg|tonnes?|million|billion|lakh|crore)?)",
    re.I,
)

_YEAR_NUMBER_RE = re.compile(r"\b(?:19|20)\d{2}\b")


@dataclass
class ExtractiveOutcome:
    """Structured result emitted by Path B extractive retrieval."""

    answerable: bool
    match_quality: str  # direct_extractive | relevant_passage | insufficient
    direct_answer: str
    answer_type: str  # extractive_span | list_answer | relevant_passage | abstention
    uncertainty_status: str  # certain | tentative_passage | insufficient_evidence
    confidence: float
    supporting_passages: List[Dict[str, Any]] = field(default_factory=list)
    source_sentences: List[str] = field(default_factory=list)
    document_locations: List[str] = field(default_factory=list)
    reasoning_steps: List[Dict[str, Any]] = field(default_factory=list)


class ExtractiveEvidenceAnswerer:
    """Deterministic span and passage answerer backed strictly by EvidenceRepository."""

    def answer(
        self,
        analysis: QuestionAnalysis,
        candidates: List[SearchCandidate],
        evidence_repo: EvidenceRepository,
        doc_id: Optional[str] = None,
    ) -> ExtractiveOutcome:
        if not candidates:
            return self._insufficient("No indexed document evidence units matched the question terms.")

        # Separate grounded entity/subject stems from topic/attribute stems to block false entity-only matches.
        # Only count entities that actually occur in top candidates as given subject anchors;
        # ungrounded capitalized phrases remain part of topic_stems so missing roles/targets fail cleanly.
        entity_stems: Set[str] = set()
        for c in candidates[:4]:
            for ent in c.matched_entities:
                entity_stems.update(tokenize_for_search(ent, drop_stopwords=True))
        if analysis.requested_attribute:
            attr_stems = set(tokenize_for_search(analysis.requested_attribute, drop_stopwords=True))
            entity_stems -= attr_stems
        topic_stems = [st for st in analysis.focus_stems if st not in entity_stems]

        # Enforce entity presence when the user names a specific entity (unknown entities must abstain)
        top = candidates[0]
        if analysis.named_entities and not self._any_candidate_has_entity(candidates[:4], analysis):
            return self._insufficient(
                f"Named entity {', '.join(analysis.named_entities)} was not grounded in scoped evidence units."
            )

        # If asking for a specific role/attribute, ensure candidate actually evidences that attribute (not just the org name)
        if not topic_stems and analysis.requested_attribute:
            topic_stems = tokenize_for_search(analysis.requested_attribute, drop_stopwords=True)

        # Enforce attribute/topic coherence when topic_stems exist (blocks e.g. 'operating budget of Aster University')
        if topic_stems:
            best_topic_cand = self._select_best_topic_candidate(candidates, topic_stems, analysis)
            if best_topic_cand is None:
                return self._insufficient(
                    "Candidate passages mentioned entity terms without matching the requested attribute or topic."
                )
            top = best_topic_cand

        # Check explicit temporal year constraint in question (e.g. 'in 2010')
        q_years = set(_YEAR_NUMBER_RE.findall(analysis.raw_question))
        if q_years:
            year_matched = [c for c in candidates if any(yr in c.unit.text for yr in q_years)]
            if not year_matched:
                return self._insufficient(f"Requested year constraint {', '.join(sorted(q_years))} absent from evidence.")
            top = year_matched[0]

        # Score threshold guard so bare single-word echoes never become false answers
        if top.total_score < 0.72 and top.coverage_ratio < 0.50:
            return self._insufficient(
                f"Top lexical candidate score ({top.total_score:.2f}) and coverage ({top.coverage_ratio:.2f}) below safety floor."
            )

        span_res = self._extract_structured_or_span_answer(analysis, top, candidates, evidence_repo, doc_id)
        if span_res is not None:
            return span_res

        # Priority 4 candidate: Strong contextual passage when exact concise span cannot be isolated safely
        if (
            (top.total_score >= 1.15 and top.coverage_ratio >= 0.45)
            and top.unit.unit_type not in {"heading", "table_header"}
        ):
            return self._build_passage_outcome(
                analysis=analysis,
                cand=top,
                direct_text=top.unit.text,
                match_quality="relevant_passage",
                answer_type="relevant_passage",
                uncertainty_status="tentative_passage",
                confidence=self._bounded_confidence(top, base=0.68),
                extra_step=ReasoningStep(
                    step_number=2,
                    mechanism="Extractive Passage Retrieval",
                    description=(
                        f"Retrieved top relevant passage [{top.unit.unit_id}] (score={top.total_score:.2f}, "
                        f"coverage={top.coverage_ratio:.2f}) with explicit tentative label because no narrower span was isolated."
                    ),
                ),
            )

        return self._insufficient("No candidate passage met direct extractive or passage certainty thresholds.")

    @staticmethod
    def _any_candidate_has_entity(cands: List[SearchCandidate], analysis: QuestionAnalysis) -> bool:
        for c in cands:
            if c.matched_entities:
                return True
            folded = fold_spelling(c.unit.text + " " + (c.unit.section_title or ""))
            for ent in analysis.named_entities:
                ef = fold_spelling(ent)
                if len(ef) >= 3 and re.search(rf"(?<!\w){re.escape(ef)}(?!\w)", folded):
                    return True
        return False

    @staticmethod
    def _candidate_matches_entity(cand: SearchCandidate, analysis: QuestionAnalysis) -> bool:
        if not analysis.named_entities:
            return True
        folded = fold_spelling(cand.unit.text + " " + (cand.unit.section_title or ""))
        for ent in analysis.named_entities:
            ef = fold_spelling(ent)
            if len(ef) >= 3 and re.search(rf"(?<!\w){re.escape(ef)}(?!\w)", folded):
                return True
        # Also allow verified KB-entity matches when they cover every stem of a named entity
        cand_stems = set(tokenize_for_search(cand.unit.text + " " + (cand.unit.section_title or ""), drop_stopwords=True))
        for ent in analysis.named_entities:
            e_stems = tokenize_for_search(ent, drop_stopwords=True)
            if e_stems and all(s in cand_stems for s in e_stems):
                return True
        return False

    @classmethod
    def _select_best_topic_candidate(
        cls,
        candidates: List[SearchCandidate],
        topic_stems: List[str],
        analysis: QuestionAnalysis,
    ) -> Optional[SearchCandidate]:
        """Require SAME-UNIT coherence between any named entity and non-entity topic/attribute cue."""
        topic_syn_stems: Set[str] = set(topic_stems)
        for st in topic_stems:
            topic_syn_stems.update(_SYNONYM_LOOKUP.get(st, set()))

        for cand in candidates:
            if cand.unit.unit_type in {"heading", "table_header"} and len(candidates) > 1:
                continue
            if analysis.named_entities and not cls._candidate_matches_entity(cand, analysis):
                continue
            cand_text_stems = set(
                tokenize_for_search(
                    " ".join(
                        x
                        for x in (
                            cand.unit.text,
                            cand.unit.lead_in_context or "",
                            " ".join(cand.unit.col_headers),
                            cand.unit.key_label or "",
                        )
                        if x
                    ),
                    drop_stopwords=True,
                )
            )
            sec_stems = set(tokenize_for_search(cand.unit.section_title or "", drop_stopwords=True))

            direct_topic_hits = [st for st in topic_stems if st in cand_text_stems]
            syn_topic_hits = [st for st in topic_syn_stems if st in cand_text_stems or st in sec_stems]

            if analysis.requested_attribute:
                attr_stems = tokenize_for_search(analysis.requested_attribute, drop_stopwords=True)
                attr_syns: Set[str] = set(attr_stems)
                for a_s in attr_stems:
                    attr_syns.update(_SYNONYM_LOOKUP.get(a_s, set()))
                if attr_syns and not any(a in cand_text_stems or a in sec_stems for a in attr_syns):
                    continue

            if direct_topic_hits or syn_topic_hits:
                return cand
        return None

    def _extract_structured_or_span_answer(
        self,
        analysis: QuestionAnalysis,
        top: SearchCandidate,
        candidates: List[SearchCandidate],
        evidence_repo: EvidenceRepository,
        doc_id: Optional[str],
    ) -> Optional[ExtractiveOutcome]:
        unit = top.unit

        # 1. Acronym / Definition extraction
        if analysis.question_intent == "definition":
            defn = self._extract_definition_span(analysis, candidates)
            if defn is not None:
                cand_used, ans_span = defn
                return self._build_passage_outcome(
                    analysis=analysis,
                    cand=cand_used,
                    direct_text=f"{ans_span}.",
                    match_quality="direct_extractive",
                    answer_type="extractive_span",
                    uncertainty_status="certain",
                    confidence=self._bounded_confidence(cand_used, base=0.90),
                    extra_step=ReasoningStep(
                        step_number=2,
                        mechanism="Extractive Definition Span",
                        description=f"Extracted exact expansion '{ans_span}' from [{cand_used.unit.unit_id}].",
                    ),
                )

        # 2. Key-Value unit extraction (`Deadline: 30 June 2026`) — require key_label overlap with query stems/cues
        if unit.unit_type == "key_value" and unit.key_label and unit.value_text:
            key_stems = set(tokenize_for_search(unit.key_label, drop_stopwords=True))
            q_all = set(analysis.focus_stems) | set(analysis.expanded_cues.keys())
            if key_stems & q_all:
                return self._build_passage_outcome(
                    analysis=analysis,
                    cand=top,
                    direct_text=unit.value_text.rstrip(".") + ".",
                    match_quality="direct_extractive",
                    answer_type="extractive_span",
                    uncertainty_status="certain",
                    confidence=self._bounded_confidence(top, base=0.91),
                    extra_step=ReasoningStep(
                        step_number=2,
                        mechanism="Extractive Key-Value Lookup",
                        description=f"Extracted key-value '{unit.key_label}: {unit.value_text}' from [{unit.unit_id}].",
                    ),
                )

        # 3. Structured Table Row extraction preserving column headers
        if unit.unit_type == "table_row" and unit.col_headers and unit.cell_values:
            tbl_ans = self._extract_table_span(analysis, unit)
            if tbl_ans:
                return self._build_passage_outcome(
                    analysis=analysis,
                    cand=top,
                    direct_text=tbl_ans.rstrip(".") + ".",
                    match_quality="direct_extractive",
                    answer_type="extractive_span",
                    uncertainty_status="certain",
                    confidence=self._bounded_confidence(top, base=0.90),
                    extra_step=ReasoningStep(
                        step_number=2,
                        mechanism="Extractive Table Lookup",
                        description=f"Matched table row/headers {unit.col_headers} -> '{tbl_ans}' in [{unit.unit_id}].",
                    ),
                )

        # 4. List extraction (preserving ALL supported items cleanly)
        if analysis.question_intent == "list" or unit.unit_type == "list_item":
            list_res = self._extract_list_span(analysis, top, candidates, evidence_repo, doc_id)
            if list_res is not None:
                return list_res

        # 5. Entity / Role / Organization / University association span (e.g. 'Which university is associated with X?')
        if analysis.question_intent in {"person_role", "relationship", "attribute", "location"}:
            ent_span = self._extract_targeted_entity_span(analysis, top, candidates, evidence_repo)
            if ent_span is not None:
                cand_used, ans_span = ent_span
                return self._build_passage_outcome(
                    analysis=analysis,
                    cand=cand_used,
                    direct_text=ans_span.rstrip(".") + ".",
                    match_quality="direct_extractive",
                    answer_type="extractive_span",
                    uncertainty_status="certain",
                    confidence=self._bounded_confidence(cand_used, base=0.86),
                    extra_step=ReasoningStep(
                        step_number=2,
                        mechanism="Extractive Entity Span",
                        description=f"Extracted '{ans_span}' matching query focus '{analysis.requested_attribute or analysis.question_intent}' from [{cand_used.unit.unit_id}].",
                    ),
                )

        # 6. Quantitative span extraction preserving numbers + units + qualifiers
        if analysis.expected_answer_type == "quantity":
            q_span = self._extract_quantity_span(unit.text)
            if q_span:
                return self._build_passage_outcome(
                    analysis=analysis,
                    cand=top,
                    direct_text=f"{q_span} ({unit.text})",
                    match_quality="direct_extractive",
                    answer_type="extractive_span",
                    uncertainty_status="certain",
                    confidence=self._bounded_confidence(top, base=0.88),
                    extra_step=ReasoningStep(
                        step_number=2,
                        mechanism="Extractive Quantitative Span",
                        description=f"Extracted quantity '{q_span}' with original sentence context from [{unit.unit_id}].",
                    ),
                )

        # 7. Temporal / Date span extraction preserving qualifiers
        if analysis.expected_answer_type == "date":
            d_span = self._extract_date_span(unit.text)
            if d_span:
                return self._build_passage_outcome(
                    analysis=analysis,
                    cand=top,
                    direct_text=f"{d_span} ({unit.text})",
                    match_quality="direct_extractive",
                    answer_type="extractive_span",
                    uncertainty_status="certain",
                    confidence=self._bounded_confidence(top, base=0.88),
                    extra_step=ReasoningStep(
                        step_number=2,
                        mechanism="Extractive Temporal Span",
                        description=f"Extracted date/temporal expression '{d_span}' from [{unit.unit_id}].",
                    ),
                )

        # 8. Boolean verification (`Is/Does/Are/Can ...?`)
        if analysis.question_intent == "boolean_verification" and top.coverage_ratio >= 0.50:
            bool_res = self._extract_boolean_span(analysis, top)
            if bool_res is not None:
                return bool_res

        # 9. Direct sentence-level extractive match for Why / How / Describe / Explain / Attribute prose
        if (
            unit.unit_type in {"sentence", "paragraph"}
            and (top.coverage_ratio >= 0.55 or (top.total_score >= 1.45 and top.coverage_ratio >= 0.40))
        ):
            return self._build_passage_outcome(
                analysis=analysis,
                cand=top,
                direct_text=unit.text,
                match_quality="direct_extractive",
                answer_type="extractive_span",
                uncertainty_status="certain",
                confidence=self._bounded_confidence(top, base=0.82),
                extra_step=ReasoningStep(
                    step_number=2,
                    mechanism="Extractive Sentence Selection",
                    description=(
                        f"Selected grounded verbatim sentence [{unit.unit_id}] "
                        f"(score={top.total_score:.2f}, coverage={top.coverage_ratio:.2f})."
                    ),
                ),
            )

        return None

    @staticmethod
    def _extract_definition_span(
        analysis: QuestionAnalysis, candidates: List[SearchCandidate]
    ) -> Optional[Tuple[SearchCandidate, str]]:
        target_acrs = [e for e in analysis.named_entities if e.isupper() and 2 <= len(e) <= 12]
        for cand in candidates:
            txt = cand.unit.text
            for m in _PAREN_ACR_REV_RE.finditer(txt):
                acr, exp = m.group(1).strip(), m.group(2).strip()
                if not target_acrs or acr in target_acrs:
                    return cand, exp
            for m in _PAREN_ACR_FWD_RE.finditer(txt):
                exp, acr = m.group(1).strip(), m.group(2).strip()
                if not target_acrs or acr in target_acrs:
                    return cand, exp
            for m in _STANDS_FOR_RE.finditer(txt):
                acr, exp = m.group(1).strip(), m.group(2).strip()
                if not target_acrs or acr in target_acrs:
                    return cand, exp
        return None

    @staticmethod
    def _extract_table_span(analysis: QuestionAnalysis, unit: EvidenceUnit) -> Optional[str]:
        q_stems = set(analysis.focus_stems)
        for st in list(q_stems):
            q_stems.update(_SYNONYM_LOOKUP.get(st, set()))
        matched_pairs: List[str] = []
        for idx, hdr in enumerate(unit.col_headers):
            if idx >= len(unit.cell_values):
                continue
            val = unit.cell_values[idx].strip()
            if not val:
                continue
            hdr_stems = set(tokenize_for_search(hdr, drop_stopwords=True))
            if hdr_stems & q_stems:
                matched_pairs.append(f"{val}" if len(unit.col_headers) >= 2 else f"{hdr}: {val}")
        if matched_pairs:
            return "; ".join(matched_pairs)
        # Stacked profile column fallback (`Dr. M.C. Murugesh | Chief Faculty Mentor, ...`) — only for person queries
        if unit.metadata.get("table_kind") == "stacked_profile_columns" and unit.cell_values:
            if analysis.question_intent == "person_role" and not re.search(r"\b(?:university|institute|college)\b", analysis.raw_question, re.I):
                return unit.cell_values[0]
            return None
        if unit.cell_values:
            return " | ".join(
                f"{unit.col_headers[k]}: {unit.cell_values[k]}"
                for k in range(min(len(unit.col_headers), len(unit.cell_values)))
                if unit.cell_values[k]
            )
        return None

    def _extract_list_span(
        self,
        analysis: QuestionAnalysis,
        top: SearchCandidate,
        candidates: List[SearchCandidate],
        evidence_repo: EvidenceRepository,
        doc_id: Optional[str],
    ) -> Optional[ExtractiveOutcome]:
        unit = top.unit
        # 1. Consolidated list unit
        if unit.metadata.get("is_consolidated_list") and unit.cell_values:
            items = list(unit.cell_values)
            return self._build_passage_outcome(
                analysis=analysis,
                cand=top,
                direct_text=", ".join(items) + ".",
                match_quality="direct_extractive",
                answer_type="list_answer",
                uncertainty_status="certain",
                confidence=self._bounded_confidence(top, base=0.90),
                extra_step=ReasoningStep(
                    step_number=2,
                    mechanism="Extractive List Consolidation",
                    description=f"Retrieved all {len(items)} structured list item(s) from [{unit.unit_id}].",
                ),
            )

        # 2. If single list row matched, pull sibling consolidated list in EvidenceRepository when available
        if unit.list_id:
            cons = evidence_repo.get_unit(f"{unit.list_id}#list_summary")
            if cons is not None and cons.cell_values:
                cons_cand = SearchCandidate(
                    unit=cons,
                    total_score=top.total_score,
                    bm25_score=top.bm25_score,
                    coverage_ratio=top.coverage_ratio,
                    exact_phrase_bonus=top.exact_phrase_bonus,
                    bigram_bonus=top.bigram_bonus,
                    entity_bonus=top.entity_bonus,
                    heading_bonus=top.heading_bonus,
                    table_kv_bonus=top.table_kv_bonus,
                    ocr_factor=top.ocr_factor,
                    matched_terms=top.matched_terms,
                    matched_entities=top.matched_entities,
                )
                return self._build_passage_outcome(
                    analysis=analysis,
                    cand=cons_cand,
                    direct_text=", ".join(cons.cell_values) + ".",
                    match_quality="direct_extractive",
                    answer_type="list_answer",
                    uncertainty_status="certain",
                    confidence=self._bounded_confidence(cons_cand, base=0.90),
                    extra_step=ReasoningStep(
                        step_number=2,
                        mechanism="Extractive List Consolidation",
                        description=f"Consolidated {len(cons.cell_values)} list item(s) from {unit.list_id}.",
                    ),
                )

        # 3. Multiple sibling list_item units in same document / section
        siblings = [
            u for u in evidence_repo.get_units(doc_id=doc_id or unit.doc_id, unit_type="list_item", include_paragraphs=False)
            if u.section_title == unit.section_title and not u.metadata.get("is_consolidated_list")
        ]
        if len(siblings) >= 2 and unit.unit_type == "list_item":
            items = [re.sub(r"^(?:[-*•▪‣●\"']|—)+\s*", "", s.text).strip().rstrip(".") for s in siblings]
            out = self._build_passage_outcome(
                analysis=analysis,
                cand=top,
                direct_text="; ".join(items) + ".",
                match_quality="direct_extractive",
                answer_type="list_answer",
                uncertainty_status="certain",
                confidence=self._bounded_confidence(top, base=0.87),
                extra_step=ReasoningStep(
                    step_number=2,
                    mechanism="Extractive Section List",
                    description=f"Aggregated {len(items)} list items under section '{unit.section_title}'.",
                ),
            )
            out.source_sentences = [s.text for s in siblings]
            out.document_locations = [s.location_label for s in siblings]
            out.supporting_passages = [self._unit_to_passage_dict(s, top.total_score) for s in siblings]
            return out

        # 4. Inline coordinated list inside a prose sentence ("across A, B, C and D disciplines")
        m_inline = re.search(
            r"\b(?:across|including|covers?|offers?|provides?|such\s+as)\s+([A-Z][A-Za-z0-9\s,&\-]{5,140}?)(?:\s+(?:disciplines|fields|domains|items|areas|technologies))?(?:[.;]|$)",
            unit.text,
        )
        if m_inline:
            raw_list = m_inline.group(1).strip()
            parts = [p.strip(" ,.") for p in re.split(r"\s*,\s*|\s+and\s+", raw_list) if p.strip(" ,.")]
            if len(parts) >= 2:
                return self._build_passage_outcome(
                    analysis=analysis,
                    cand=top,
                    direct_text=", ".join(parts) + ".",
                    match_quality="direct_extractive",
                    answer_type="list_answer",
                    uncertainty_status="certain",
                    confidence=self._bounded_confidence(top, base=0.87),
                    extra_step=ReasoningStep(
                        step_number=2,
                        mechanism="Extractive Coordinated List",
                        description=f"Extracted {len(parts)} coordinated items from [{unit.unit_id}].",
                    ),
                )
        return None

    @staticmethod
    def _extract_targeted_entity_span(
        analysis: QuestionAnalysis,
        top: SearchCandidate,
        candidates: List[SearchCandidate],
        evidence_repo: Optional[EvidenceRepository] = None,
    ) -> Optional[Tuple[SearchCandidate, str]]:
        """Extract an organization/university/person/location phrase matching the requested type."""
        q_low = analysis.raw_question.lower()
        attr_low = (analysis.requested_attribute or "").lower()
        ent_low_joined = " ".join(e.lower() for e in analysis.named_entities)

        if analysis.question_intent == "location":
            for cand in [top] + [c for c in candidates[:3] if c is not top]:
                m_loc = re.search(
                    r"\b(?:is|was|are|were)?\s*(?:located|situated|based|headquartered)\s+(?:in|at)\s+([A-Z][A-Za-z0-9\s,\-]{1,60}?)(?=[.,;]|$)",
                    cand.unit.text,
                )
                if m_loc:
                    return cand, m_loc.group(1).strip()
            return None

        asks_for_university = bool(
            re.match(r"^(?:which|what)\s+(?:university|institute|institution|college)\b", q_low)
            or ("university" in attr_low)
            or ("university" in q_low and "university" not in ent_low_joined)
            or ("institute" in q_low and "institute" not in ent_low_joined)
        )
        if asks_for_university:
            univ_re = re.compile(
                r"\b((?:[A-Z]\.S\.|[A-Z][A-Za-z0-9&'.\-]+)(?:\s+(?:[A-Z][A-Za-z0-9&'.\-]+|of|and|for|the)){0,8}\s+"
                r"(?:University|Institute|College)(?:\s+of\s+[A-Z][A-Za-z0-9\s&]{2,40})?(?:\s*\([A-Z]{2,12}\))?)"
            )
            # First search direct/top candidates for the explicit institutional name
            for cand in [top] + [c for c in candidates if c is not top]:
                m = univ_re.search(cand.unit.text)
                if m:
                    return cand, m.group(1).strip()
            # If the verified entity appears in a header/reference line on the same document, check same-doc body sentences
            if evidence_repo is not None:
                doc_units = evidence_repo.get_units(doc_id=top.unit.doc_id, include_paragraphs=False)
                for u in doc_units:
                    if u.unit_type not in {"sentence", "paragraph", "key_value"}:
                        continue
                    m = univ_re.search(u.text)
                    if m:
                        syn_cand = SearchCandidate(
                            unit=u,
                            total_score=top.total_score,
                            bm25_score=top.bm25_score,
                            coverage_ratio=top.coverage_ratio,
                            exact_phrase_bonus=0.0,
                            bigram_bonus=0.0,
                            entity_bonus=top.entity_bonus,
                            heading_bonus=0.0,
                            table_kv_bonus=0.0,
                            ocr_factor=top.ocr_factor,
                            matched_terms=top.matched_terms,
                            matched_entities=top.matched_entities,
                        )
                        return syn_cand, m.group(1).strip()

        if analysis.question_intent == "person_role":
            for cand in [top] + [c for c in candidates[:3] if c is not top]:
                txt = cand.unit.text
                m_pers = re.search(r"\b((?:Dr\.|Prof\.|Mr\.|Ms\.)\s*[A-Z][A-Za-z.]+(?:\s+[A-Z][A-Za-z.]+){0,3})\b", txt)
                if m_pers:
                    return cand, m_pers.group(1).strip()
        return None

    @staticmethod
    def _extract_quantity_span(text: str) -> Optional[str]:
        matches = [m.group(0).strip() for m in _QUANT_SPAN_RE.finditer(text) if any(ch.isdigit() for ch in m.group(0))]
        # Filter out bare citation/year noise if currency/unit quantity exists
        rich = [m for m in matches if not re.fullmatch(r"(?:19|20)\d{2}", m)]
        chosen = rich[0] if rich else (matches[0] if matches else None)
        return chosen

    @staticmethod
    def _extract_date_span(text: str) -> Optional[str]:
        m = _DATE_SPAN_RE.search(text)
        return m.group(0).strip() if m else None

    def _extract_boolean_span(self, analysis: QuestionAnalysis, top: SearchCandidate) -> Optional[ExtractiveOutcome]:
        txt = top.unit.text
        cand_neg = bool(re.search(r"\b(?:not|never|no|prohibit\w*|forbidden|cannot|excluded|without)\b", txt, re.I))
        if analysis.negation:
            verdict = "Yes" if cand_neg else "No"
        else:
            verdict = "No" if cand_neg else "Yes"
        return self._build_passage_outcome(
            analysis=analysis,
            cand=top,
            direct_text=f"{verdict} — {txt}",
            match_quality="direct_extractive",
            answer_type="extractive_span",
            uncertainty_status="certain",
            confidence=self._bounded_confidence(top, base=0.83),
            extra_step=ReasoningStep(
                step_number=2,
                mechanism="Extractive Polarity Verification",
                description=f"Verified boolean alignment against verbatim unit [{top.unit.unit_id}] (negated_evidence={cand_neg}).",
            ),
        )

    @staticmethod
    def _bounded_confidence(cand: SearchCandidate, base: float) -> float:
        score_factor = min(1.0, 0.70 + 0.15 * cand.coverage_ratio + 0.10 * min(1.0, cand.total_score / 2.5))
        raw = base * score_factor
        if cand.unit.ocr_extracted and cand.unit.ocr_confidence is not None:
            raw = min(raw, float(cand.unit.ocr_confidence))
        return round(max(0.05, min(0.95, raw)), 4)

    @staticmethod
    def _unit_to_passage_dict(u: EvidenceUnit, score: float) -> Dict[str, Any]:
        return {
            "unit_id": u.unit_id,
            "doc_id": u.doc_id,
            "unit_type": u.unit_type,
            "text": u.text,
            "location": u.location_label,
            "page_number": u.page_number,
            "section_title": u.section_title,
            "parent_heading": u.parent_heading,
            "col_headers": list(u.col_headers),
            "key_label": u.key_label,
            "ocr_confidence": u.ocr_confidence,
            "linked_fact_ids": list(u.linked_fact_ids),
            "retrieval_score": round(score, 4),
        }

    def _build_passage_outcome(
        self,
        analysis: QuestionAnalysis,
        cand: SearchCandidate,
        direct_text: str,
        match_quality: str,
        answer_type: str,
        uncertainty_status: str,
        confidence: float,
        extra_step: ReasoningStep,
    ) -> ExtractiveOutcome:
        u = cand.unit
        step1 = ReasoningStep(
            step_number=1,
            mechanism="Lexical Evidence Search",
            description=(
                f"Analyzed query (intent={analysis.question_intent}, form={analysis.interrogative_form}); "
                f"top candidate [{u.unit_id}] scored {cand.total_score:.2f} (bm25={cand.bm25_score:.2f}, "
                f"coverage={cand.coverage_ratio:.2f}, matched={cand.matched_terms})."
            ),
        )
        extra_step.step_number = 2
        return ExtractiveOutcome(
            answerable=True,
            match_quality=match_quality,
            direct_answer=direct_text,
            answer_type=answer_type,
            uncertainty_status=uncertainty_status,
            confidence=confidence,
            supporting_passages=[self._unit_to_passage_dict(u, cand.total_score)],
            source_sentences=[u.text],
            document_locations=[u.location_label],
            reasoning_steps=[step1.to_dict(), extra_step.to_dict()],
        )

    @staticmethod
    def _insufficient(reason: str) -> ExtractiveOutcome:
        return ExtractiveOutcome(
            answerable=False,
            match_quality="insufficient",
            direct_answer="",
            answer_type="abstention",
            uncertainty_status="insufficient_evidence",
            confidence=0.0,
            reasoning_steps=[
                ReasoningStep(
                    step_number=1,
                    mechanism="Extractive Evidence Guard",
                    description=reason,
                ).to_dict()
            ],
        )
