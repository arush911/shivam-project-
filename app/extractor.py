"""Deterministic rule-based information extraction module.

Uses an ordered, extensible registry of explicit regular-expression rules.
No NLP libraries, POS taggers, statistical models, or embeddings are used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Pattern

from app.models import DocumentIngestionResult, DocumentSegment, Fact


@dataclass
class ExtractionRule:
    """Definition of a single deterministic extraction pattern."""

    rule_id: str
    predicate: str
    pattern: Pattern[str]
    description: str
    example: str
    split_conjunctions: bool = True
    priority: int = 100


def _clean_phrase(text: str, strip_leading_article: bool = True) -> str:
    """Normalize whitespace, surrounding quotes, and optional leading articles."""
    cleaned = re.sub(r"\s+", " ", text).strip(" \t\r\n.,;:\"'")
    if strip_leading_article:
        cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def _split_object_list(obj_text: str) -> List[str]:
    """Deterministically split conjunctive noun lists like 'A, B, and C'."""
    # Handle Oxford comma or simple 'and' lists
    normalized = re.sub(r",\s+and\s+", ", ", obj_text, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+and\s+", ", ", normalized, flags=re.IGNORECASE)
    parts = [p.strip() for p in normalized.split(",")]
    result = [_clean_phrase(p, strip_leading_article=True) for p in parts if _clean_phrase(p)]
    return result


class RuleBasedExtractor:
    """Extensible deterministic extractor producing SPO triples with provenance."""

    EXTRACTION_LIMITATIONS: List[str] = [
        "Recognizes only explicit, finite regular-expression sentence patterns; arbitrary English syntax is not parsed.",
        "Does not resolve cross-sentence pronouns (e.g., 'It uses...', 'They support...').",
        "Does not interpret implicit semantics, metaphors, negations outside explicit patterns, or tabular numeric layouts.",
        "Compound clauses containing nested relative clauses ('which', 'that') may extract partial phrases or be skipped.",
        "Entity normalization relies on deterministic string cleanup rather than statistical coreference.",
    ]

    def __init__(self, min_ocr_confidence: float = 0.55) -> None:
        self._rules: List[ExtractionRule] = []
        self.min_ocr_confidence = min_ocr_confidence
        self.skipped_low_confidence_segments: int = 0
        self._register_default_rules()

    def _register_default_rules(self) -> None:
        # Subject capture: non-greedy sequence starting with alphanumeric, avoiding cross-clause greediness
        subj = r"(?P<subject>[A-Za-z0-9][A-Za-z0-9\s\-&'()./]{1,90}?)"
        obj = r"(?P<object>[A-Za-z0-9][A-Za-z0-9\s\-&'()/,.:]{1,140}?)"
        end = r"\s*[.!?;]?\s*$"

        default_specs = [
            # Specific relation rules MUST precede generic is_a rules
            (
                "EXT_LOCATED_IN_1",
                "located_in",
                rf"^{subj}\s+(?:is|are)\s+(?:located|situated|based|headquartered)\s+(?:in|at)\s+{obj}{end}",
                "Matches explicit location statements ('X is located/situated/based/headquartered in/at Y').",
                "Aster University is located in Bengaluru, India.",
                False,
                10,
            ),
            (
                "EXT_PART_OF_1",
                "is_part_of",
                rf"^{subj}\s+(?:is|are)\s+(?:a\s+)?(?:part|division|unit|department|school|faculty|center|centre|laboratory|component|subset)\s+of\s+{obj}{end}",
                "Matches explicit organizational or structural membership ('X is part/division/unit of Y').",
                "Robotics Laboratory is part of School of Engineering.",
                True,
                15,
            ),
            (
                "EXT_PART_OF_2",
                "is_part_of",
                rf"^{subj}\s+(?:belongs|belong)\s+to\s+{obj}{end}",
                "Matches explicit belonging statements ('X belongs to Y').",
                "Robotics Laboratory belongs to Aster University.",
                True,
                16,
            ),
            (
                "EXT_FOUNDED_IN_1",
                "founded_in",
                rf"^{subj}\s+(?:was|were)\s+(?:founded|established|chartered)\s+in\s+{obj}{end}",
                "Matches founding year or place statements ('X was founded/established in Y').",
                "Aster University was founded in 2012.",
                False,
                20,
            ),
            (
                "EXT_CREATED_BY_1",
                "created_by",
                rf"^{subj}\s+(?:was|were)\s+(?:created|developed|designed|built|authored|founded)\s+by\s+{obj}{end}",
                "Matches creation or authorship statements ('X was created/developed/designed by Y').",
                "Atlas Control Kernel was created by Dr. Kavita Rao.",
                True,
                25,
            ),
            (
                "EXT_USES_1",
                "uses",
                rf"^{subj}\s+(?:uses|use|utilizes|utilize|employs|employ|operates|operate|relies\s+on|rely\s+on)\s+{obj}{end}",
                "Matches tool, system, or resource usage ('X uses/utilizes/operates/relies on Y').",
                "Robotics Laboratory uses Industrial Robotic Arms.",
                True,
                30,
            ),
            (
                "EXT_SUPPORTS_1",
                "supports",
                rf"^{subj}\s+(?:supports|support|enables|enable|assists|assist)\s+{obj}{end}",
                "Matches capability or functional support ('X supports/enables Y').",
                "Vision Pipeline supports Real-Time Object Inspection.",
                True,
                35,
            ),
            (
                "EXT_PROVIDES_1",
                "provides",
                rf"^{subj}\s+(?:provides|provide|offers|offer|delivers|deliver|supplies|supply)\s+{obj}{end}",
                "Matches services, outputs, or provisions ('X provides/offers/delivers Y').",
                "Robotics Laboratory provides Motion Calibration Testing.",
                True,
                40,
            ),
            (
                "EXT_HAS_1",
                "has",
                rf"^{subj}\s+(?:has|have|contains|contain|includes|include|comprises|comprise|possesses|possess)\s+{obj}{end}",
                "Matches possession or containment ('X has/contains/includes Y').",
                "Aster University has School of Engineering.",
                True,
                45,
            ),
            (
                "EXT_IS_A_TYPE_1",
                "is_a",
                rf"^{subj}\s+(?:is|are)\s+(?:a\s+type\s+of|a\s+kind\s+of|a\s+category\s+of|a\s+subclass\s+of)\s+{obj}{end}",
                "Matches explicit taxonomic subtype statements ('X is a type/kind/subclass of Y').",
                "Industrial Robotic Arm is a type of Articulated Manipulator.",
                False,
                50,
            ),
            (
                "EXT_IS_A_2",
                "is_a",
                rf"^{subj}\s+(?:is|are)\s+(?:a|an)\s+{obj}{end}",
                "Matches class or role definition statements ('X is a/an Y').",
                "Aster University is a Private Research University.",
                False,
                55,
            ),
        ]

        for rule_id, predicate, regex_str, desc, example, split_conj, priority in default_specs:
            self.register_rule(
                ExtractionRule(
                    rule_id=rule_id,
                    predicate=predicate,
                    pattern=re.compile(regex_str, flags=re.IGNORECASE),
                    description=desc,
                    example=example,
                    split_conjunctions=split_conj,
                    priority=priority,
                )
            )

    def register_rule(self, rule: ExtractionRule) -> None:
        """Register a custom extraction rule and keep rules ordered by priority."""
        self._rules.append(rule)
        self._rules.sort(key=lambda r: r.priority)

    def get_rule_definitions(self) -> List[Dict[str, str]]:
        """Return metadata for all active deterministic extraction rules."""
        return [
            {
                "rule_id": r.rule_id,
                "predicate": r.predicate,
                "pattern": r.pattern.pattern,
                "description": r.description,
                "example": r.example,
            }
            for r in self._rules
        ]

    def extract_from_segment(self, segment: DocumentSegment, fact_counter_start: int = 1) -> List[Fact]:
        """Apply ordered deterministic rules to one segmented sentence."""
        sentence = segment.text.strip()
        if not sentence:
            return []

        # Strip optional leading clause connectors like 'Additionally, ' or 'Moreover, '
        normalized_sentence = re.sub(
            r"^(?:additionally|moreover|furthermore|in\s+addition|specifically|notably),\s+",
            "",
            sentence,
            flags=re.IGNORECASE,
        ).strip()

        extracted: List[Fact] = []
        counter = fact_counter_start

        for rule in self._rules:
            match = rule.pattern.match(normalized_sentence)
            if not match:
                continue

            raw_subj = match.group("subject")
            raw_obj = match.group("object")

            subject = _clean_phrase(raw_subj, strip_leading_article=True)
            if not subject or self._looks_like_pronoun(subject):
                # Do not guess coreference for unresolved pronouns
                break

            if rule.split_conjunctions:
                objects = _split_object_list(raw_obj)
            else:
                cleaned_obj = _clean_phrase(raw_obj, strip_leading_article=True)
                objects = [cleaned_obj] if cleaned_obj else []

            for obj_val in objects:
                if not obj_val or obj_val.lower() == subject.lower():
                    continue
                fact_id = f"F{counter:04d}"
                counter += 1
                extracted.append(
                    Fact(
                        fact_id=fact_id,
                        subject=subject,
                        predicate=rule.predicate,
                        object=obj_val,
                        source_sentence=sentence,
                        doc_id=segment.doc_id,
                        location=segment.location_label,
                        rule_id=rule.rule_id,
                        fact_type="extracted",
                        premise_ids=[],
                        explanation=f"Extracted via rule {rule.rule_id} ({rule.predicate}).",
                        ocr_confidence=segment.ocr_confidence,
                    )
                )
            # Stop after the highest-priority matching rule for this simple declarative sentence
            break

        return extracted

    def extract_from_ingestion(self, ingestion: DocumentIngestionResult) -> List[Fact]:
        """Extract all facts from an ingested document result with OCR confidence gating."""
        if not ingestion.success:
            return []

        all_facts: List[Fact] = []
        next_idx = 1
        self.skipped_low_confidence_segments = 0
        for segment in ingestion.segments:
            if segment.ocr_extracted and (
                segment.low_confidence_ocr
                or (segment.ocr_confidence is not None and segment.ocr_confidence < self.min_ocr_confidence)
            ):
                self.skipped_low_confidence_segments += 1
                continue
            seg_facts = self.extract_from_segment(segment, fact_counter_start=next_idx)
            all_facts.extend(seg_facts)
            next_idx += len(seg_facts)
        return all_facts

    @staticmethod
    def _looks_like_pronoun(subject: str) -> bool:
        return subject.strip().lower() in {
            "it",
            "they",
            "he",
            "she",
            "this",
            "that",
            "these",
            "those",
            "there",
            "which",
        }
