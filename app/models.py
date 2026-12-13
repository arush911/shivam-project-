"""Core data structures for the Symbolic Document QA System."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Literal, Optional


FactType = Literal["extracted", "inferred"]
Polarity = Literal["positive", "negative"]
CandidateOutcome = Literal[
    "ACCEPTED",
    "REJECTED_NO_PATTERN",
    "REJECTED_BOUNDARY",
    "REJECTED_AMBIGUOUS",
    "REJECTED_LOW_CONFIDENCE",
    "REJECTED_INVALID_STRUCTURE",
    "OTHER_EXPLICIT_REASON",
]
AnswerStatus = Literal[
    "Directly supported",
    "Inferred",
    "Multi-hop derived",
    "Relevant passage (Tentative)",
    "Conflicting evidence",
    "Ambiguous query",
    "Abstained (Insufficient Evidence)",
]


@dataclass
class DocumentSegment:
    """Represents a segmented sentence with full structural provenance."""

    segment_id: str
    doc_id: str
    text: str
    page_number: Optional[int]
    paragraph_number: int
    sentence_index: int
    visual_region_class: Optional[str] = None
    visual_confidence: Optional[float] = None
    ocr_extracted: bool = False
    ocr_confidence: Optional[float] = None
    low_confidence_ocr: bool = False
    is_table_row: bool = False
    section_title: Optional[str] = None
    bbox: Optional[List[float]] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    unit_kind: str = "sentence"

    @property
    def location_label(self) -> str:
        if self.page_number is not None:
            return f"Page {self.page_number}, Paragraph {self.paragraph_number}, Sentence {self.sentence_index}"
        return f"Paragraph {self.paragraph_number}, Sentence {self.sentence_index}"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["location_label"] = self.location_label
        return data


@dataclass
class EvidenceUnit:
    """Parallel searchable source unit stored independently of structured triple extraction."""

    unit_id: str
    doc_id: str
    unit_type: str  # sentence | heading | list_item | table_row | key_value | paragraph
    text: str
    normalized_text: str
    page_number: Optional[int] = None
    paragraph_number: Optional[int] = None
    sentence_index: Optional[int] = None
    section_title: Optional[str] = None
    parent_heading: Optional[str] = None
    table_id: Optional[str] = None
    row_index: Optional[int] = None
    col_headers: List[str] = field(default_factory=list)
    cell_values: List[str] = field(default_factory=list)
    list_id: Optional[str] = None
    lead_in_context: Optional[str] = None
    key_label: Optional[str] = None
    value_text: Optional[str] = None
    bbox: Optional[List[float]] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    ocr_extracted: bool = False
    ocr_confidence: Optional[float] = None
    low_confidence_ocr: bool = False
    location_label: str = ""
    linked_fact_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentIngestionResult:
    """Result of ingesting a TXT, DOCX, or PDF document."""

    doc_id: str
    filename: str
    file_type: str
    success: bool
    raw_text: str = ""
    segments: List[DocumentSegment] = field(default_factory=list)
    page_count: int = 0
    paragraph_count: int = 0
    char_count: int = 0
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    ocr_used: bool = False
    ocr_avg_confidence: Optional[float] = None
    visual_pages: List[Dict[str, Any]] = field(default_factory=list)
    visual_summary: Dict[str, Any] = field(default_factory=dict)
    tables: List[Dict[str, Any]] = field(default_factory=list)
    preprocessing_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "success": self.success,
            "raw_text": self.raw_text,
            "segments": [s.to_dict() for s in self.segments],
            "page_count": self.page_count,
            "paragraph_count": self.paragraph_count,
            "char_count": self.char_count,
            "sentence_count": len(self.segments),
            "warnings": list(self.warnings),
            "error": self.error,
            "ocr_used": self.ocr_used,
            "ocr_avg_confidence": self.ocr_avg_confidence,
            "visual_pages": list(self.visual_pages),
            "visual_summary": dict(self.visual_summary),
            "tables": list(self.tables),
            "preprocessing_metadata": dict(self.preprocessing_metadata),
        }


@dataclass
class Fact:
    """A structured Subject-Predicate-Object triple with provenance."""

    fact_id: str
    subject: str
    predicate: str
    object: str
    source_sentence: str
    doc_id: str
    location: str
    rule_id: str
    fact_type: FactType = "extracted"
    premise_ids: List[str] = field(default_factory=list)
    explanation: str = ""
    ocr_confidence: Optional[float] = None
    polarity: Polarity = "positive"
    confidence: float = 1.0
    section_context: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    canonical_subject_id: Optional[str] = None
    canonical_object_id: Optional[str] = None
    supporting_sources: List[Dict[str, Any]] = field(default_factory=list)
    surface_subject: Optional[str] = None
    surface_object: Optional[str] = None
    voice: str = "active"
    uncertainty_status: str = "certain"
    provenance_valid: bool = True
    segment_id: Optional[str] = None
    evidence_unit_id: Optional[str] = None
    page_number: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    bbox: Optional[List[float]] = None
    filename: Optional[str] = None
    original_predicate: Optional[str] = None

    def triple_key(self) -> tuple[str, str, str]:
        return (
            self.subject.strip().lower(),
            self.predicate.strip().lower(),
            self.object.strip().lower(),
        )

    def canonical_triple_key(self) -> tuple[str, str, str, str]:
        return (
            self.subject.strip().lower(),
            self.predicate.strip().lower(),
            self.object.strip().lower(),
            self.polarity,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConflictRecord:
    """Represents conflicting facts detected for a functional relation."""

    conflict_id: str
    subject: str
    predicate: str
    values: List[str]
    fact_ids: List[str]
    description: str
    conflict_type: str = "value_conflict"
    doc_ids: List[str] = field(default_factory=list)
    source_sentences: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceRule:
    """Declarative symbolic rule definition with conditions and explanation."""

    rule_id: str
    name: str
    conditions: List[str]
    conclusion: str
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReasoningStep:
    """A single auditable step in the symbolic reasoning trace."""

    step_number: int
    mechanism: str
    description: str
    rule_id: Optional[str] = None
    fact_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateClause:
    """Explicit deterministic representation of a candidate clause during Phase 6.1 extraction."""

    clause_id: str
    original_sentence: str
    normalized_sentence: str
    candidate_clause: str
    start_offset: int
    end_offset: int
    clause_type: str = "main"  # main | subordinate | coordinated | relative | framing | independent
    parent_clause_id: Optional[str] = None
    coordination_relationship: Optional[str] = None
    candidate_subject: Optional[str] = None
    candidate_predicate: Optional[str] = None
    candidate_object: Optional[str] = None
    normalization_operations: List[str] = field(default_factory=list)
    framing_qualifiers: List[str] = field(default_factory=list)
    outcome: CandidateOutcome = "REJECTED_NO_PATTERN"
    rejection_reason: Optional[str] = None
    rule_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedQuestion:
    """Structured deterministic representation of a user question (Phase 5 extended)."""

    raw_question: str
    question_type: str
    target_entities: List[str] = field(default_factory=list)
    goal_predicates: List[str] = field(default_factory=list)
    secondary_entity: Optional[str] = None
    relation_chain: List[Dict[str, Any]] = field(default_factory=list)
    ambiguous_matches: Dict[str, List[str]] = field(default_factory=dict)
    matched_template: str = ""
    is_valid: bool = True
    error_reason: Optional[str] = None

    # Phase 5 structured intent & symbolic constraints
    intent: str = "entity_identification"
    subject_entities: List[str] = field(default_factory=list)
    requested_attribute: Optional[str] = None
    canonical_predicates: List[str] = field(default_factory=list)
    temporal_constraint: Optional[Dict[str, Any]] = None
    quantitative_constraint: Optional[Dict[str, Any]] = None
    comparison_operator: Optional[str] = None
    negation: bool = False
    expected_answer_type: str = "entity"
    reasoning_type: str = "single_hop"
    parser_confidence: float = 0.0
    unresolved_constraints: List[str] = field(default_factory=list)
    source_scope: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.subject_entities and self.target_entities:
            self.subject_entities = list(self.target_entities)
        elif not self.target_entities and self.subject_entities:
            self.target_entities = list(self.subject_entities)
        if not self.canonical_predicates and self.goal_predicates:
            self.canonical_predicates = list(self.goal_predicates)
        elif not self.goal_predicates and self.canonical_predicates:
            self.goal_predicates = list(self.canonical_predicates)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnswerResult:
    """Complete explainable answer payload returned to the user."""

    question: str
    direct_answer: str
    status: AnswerStatus
    answerable: bool
    supporting_facts: List[Dict[str, Any]] = field(default_factory=list)
    source_sentences: List[str] = field(default_factory=list)
    document_locations: List[str] = field(default_factory=list)
    reasoning_steps: List[Dict[str, Any]] = field(default_factory=list)
    fact_origin: str = "none"  # extracted | inferred | mixed | evidence | none
    conflicts: List[Dict[str, Any]] = field(default_factory=list)
    parsed_question: Optional[Dict[str, Any]] = None
    abstention_reason: Optional[str] = None
    answer_state: str = "insufficient_evidence"
    confidence: Optional[float] = None
    confidence_note: str = "Heuristic symbolic score (uncalibrated; bounded <= min supporting premise confidence)."
    answer_type: Optional[str] = None
    answer_source: str = "none"  # knowledge_graph | evidence_repository | hybrid | none
    supporting_passages: List[Dict[str, Any]] = field(default_factory=list)
    uncertainty_status: str = "none"  # certain | tentative_passage | conflicted | ambiguous | insufficient_evidence
    discrepancy_report: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
