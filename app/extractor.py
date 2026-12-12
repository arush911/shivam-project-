"""Deterministic rule-based information extraction module (Phase 4 Upgraded).

Uses an ordered, extensible registry of explicit deterministic grammar & regex rules,
Unicode/punctuation/OCR normalization, boundary-safe clause handling, explicit positive vs.
negative polarity tracking, temporal/quantitative extraction, structured table row extraction,
rule reliability & evidence confidence scoring, and audit logging.

No NLP libraries, POS taggers, statistical models, or embeddings are used.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Pattern, Tuple

from app.models import (
    CandidateClause,
    CandidateOutcome,
    DocumentIngestionResult,
    DocumentSegment,
    Fact,
    Polarity,
)

logger = logging.getLogger(__name__)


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
    polarity: Polarity = "positive"
    reliability: float = 0.92
    strip_qualifiers: bool = True
    temporal_field: Optional[str] = None  # "valid_from" | "valid_to" | "year_object" | None
    object_suffix: str = ""


def normalize_text_for_extraction(text: str, repair_punctuation: bool = True) -> str:
    """Normalize Unicode compatibility forms, curly punctuation, dashes, and common OCR edge artifacts."""
    norm = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
    for src, dst in replacements.items():
        norm = norm.replace(src, dst)
    # Strip leading bullet/pipe OCR noise in prose sentences
    norm = re.sub(r"^[•·\-\*\|]+\s*", "", norm.strip())
    norm = re.sub(r"\s+", " ", norm).strip()
    if repair_punctuation:
        norm = re.sub(r"\s*,\s*,+", ", ", norm)
        norm = re.sub(r"\s+([.,;:])", r"\1", norm)
        norm = re.sub(r"(?<!\.)\.\.(?!\.)", ".", norm)
        norm = re.sub(r"\.,\s*$", ".", norm)
    # Clean trailing stray OCR comma when closing a declarative sentence
    if norm.endswith(",") and not norm.endswith(".,"):
        norm = norm[:-1].rstrip() + "."
    return norm


def _clean_phrase(text: str, strip_leading_article: bool = True) -> str:
    """Normalize whitespace, surrounding quotes, and optional leading articles."""
    cleaned = re.sub(r"\s+", " ", text).strip(" \t\r\n.,;:\"'")
    if strip_leading_article:
        cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


_QUALIFIER_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(r"\s+according\s+to\s+.+$", flags=re.IGNORECASE),
    re.compile(r"\s+under\s+(?:revised|current|state|legacy)\s+.+$", flags=re.IGNORECASE),
    re.compile(r"\s+as\s+recorded\s+in\s+.+$", flags=re.IGNORECASE),
    re.compile(r",\s+(?:namely|which|where)\s+.+$", flags=re.IGNORECASE),
)

_FOR_TARGET_QUALIFIER = re.compile(r"\s+for\s+(?:the\s+)?[A-Z][A-Za-z0-9\s\-]{2,60}$")

_PROTECTED_QUALIFIER_RE = re.compile(
    r"(?:\b(?:1[89]\d{2}|20\d{2})\b"
    r"|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:%|percent|kw|mw|gw|kn|torr|ms|us|s|sec|days?|weeks?|years?|km|cm|mm|m|l/s|rpm|million|billion|feet|ft)?\b"
    r"|\b(?:in|at)\s+[A-Z][A-Za-z0-9\-]+"
    r"|\b(?:only|except|unless|must|not|minimum|maximum|if|under|approved)\b"
    r"|\b(?:ISO|IEEE|AS9100D|AUD)\b)",
    flags=re.IGNORECASE,
)


def _has_protected_qualifier(text: str) -> bool:
    """True when a trailing qualifier carries a date, location, quantity, restriction, or ID."""
    return bool(_PROTECTED_QUALIFIER_RE.search(text))


def _has_balanced_delimiters(text: str) -> bool:
    """Check balanced parentheses and double quotes inside a candidate span."""
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False
    if text.count('"') % 2 != 0:
        return False
    return True


def _split_top_level_commas(text: str) -> List[str]:
    """Split on commas outside parentheses."""
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return parts


def _strip_trailing_qualifiers(
    raw_obj: str,
    allow_for_strip: bool = False,
    preserve_protected: bool = True,
) -> str:
    out = raw_obj.strip()
    for idx, pat in enumerate(_QUALIFIER_PATTERNS):
        m = pat.search(out)
        if not m:
            continue
        tail = m.group(0)
        # Preserve relative / prepositional tails that encode dates, locations, quantities, restrictions, or IDs
        if preserve_protected and idx == 3 and _has_protected_qualifier(tail):
            continue
        out = pat.sub("", out).strip()
    if allow_for_strip:
        out = _FOR_TARGET_QUALIFIER.sub("", out).strip()
    return out


def _split_object_list(obj_text: str, smart_serial: bool = True) -> List[str]:
    """Deterministically split conjunctive lists while protecting intra-item compounds and modifier lists."""
    text = obj_text.strip()
    if not smart_serial or "," not in text:
        normalized = re.sub(r",\s+and\s+", ", ", text, flags=re.IGNORECASE)
        normalized = re.sub(r"\s+and\s+", ", ", normalized, flags=re.IGNORECASE)
        parts = [p.strip() for p in normalized.split(",")]
        return [_clean_phrase(p, strip_leading_article=True) for p in parts if _clean_phrase(p)]

    # Protect lowercase pre-modifier adjective lists sharing a head noun (e.g. "General economic, banking and finance courses")
    raw_parts = _split_top_level_commas(re.sub(r",\s+and\s+", ", ", text, flags=re.IGNORECASE))
    if len(raw_parts) >= 2 and any(
        p.strip() and not re.match(r"^and\s+", p.strip(), flags=re.IGNORECASE) and p.strip()[0].islower()
        for p in raw_parts[1:]
    ):
        cleaned = _clean_phrase(text, strip_leading_article=True)
        return [cleaned] if cleaned else []

    final_parts: List[str] = []
    for p in raw_parts:
        chunk = re.sub(r"^and\s+", "", p.strip(), flags=re.IGNORECASE).strip()
        if not chunk:
            continue
        # Only split intra-chunk 'and' when both sides look like separate multi-word entities (protecting 'Asset and Liabilities Management')
        m_and = re.match(r"^(?P<left>.+?)\s+and\s+(?P<right>.+)$", chunk, flags=re.IGNORECASE)
        if m_and:
            lw = m_and.group("left").split()
            rw = m_and.group("right").split()
            if len(lw) >= 2 and len(rw) >= 2 and m_and.group("left")[0].isupper() and m_and.group("right")[0].isupper():
                final_parts.extend([m_and.group("left").strip(), m_and.group("right").strip()])
                continue
        final_parts.append(chunk)
    return [_clean_phrase(p, strip_leading_article=True) for p in final_parts if _clean_phrase(p)]


def _normalize_table_predicate(header: str) -> str:
    """Convert a structured table column header deterministically into a normalized predicate."""
    cleaned = normalize_text_for_extraction(header).lower()
    cleaned = cleaned.replace("(days)", "days").replace("(kw)", "kw").replace("(kn)", "kn")
    cleaned = cleaned.replace("(weeks)", "weeks").replace("(mva)", "mva").replace("(nm)", "nm").replace("(um)", "um").replace("(sec)", "sec")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    aliases = {
        "calibration_interval_days": "calibration_interval_days",
        "supplier_name": "supplier",
        "vendor": "vendor",
        "installed_year": "installed_year",
        "qualification_year": "qualification_year",
        "commissioned_year": "commissioned_year",
        "test_year": "test_year",
        "start_year": "start_year",
        "rated_capacity_mva": "rated_capacity_mva",
        "power_kw": "power_kw",
        "lead_time_weeks": "lead_time_weeks",
        "alloy_grade": "alloy_grade",
        "assigned_lab": "assigned_lab",
        "target_testbed": "target_testbed",
        "test_facility": "test_facility",
        "supervisor_hub": "supervisor_hub",
        "optical_instrument": "optical_instrument",
        "partner_hospital": "partner_hospital",
        "primary_transformer": "primary_transformer",
        "cohort_size": "cohort_size",
        "target_tissue": "target_tissue",
        "wavelength_nm": "wavelength_nm",
        "resolution_nm": "resolution_nm",
        "penetration_um": "penetration_um",
        "detector_type": "detector_type",
        "city": "located_in",
    }
    return aliases.get(cleaned, cleaned or "table_attribute")


_SUBORD_OPENER_RE = re.compile(
    r"^(?:although|though|because|since|while|whereas|unless)\b",
    flags=re.IGNORECASE,
)

_CONDITIONAL_OPENER_RE = re.compile(
    r"^(?:if|unless|provided\s+that|in\s+the\s+event\s+that)\b",
    flags=re.IGNORECASE,
)

_FINITE_VERBS_STR = (
    r"is|are|was|were|has|have|maintains|operates|achieved|obtained|processes|employs|"
    r"started|worked|joined|allocates|uses|use|utilizes|utilize|employ|operate|"
    r"supports|support|enables|enable|provides|provide|offers|offer|"
    r"delivers|deliver|supplies|supply|manufactures|manufacture|creates|create|created|"
    r"developed|designed|built|founded|established|retired|resigned|serves|serve|served|"
    r"covers|cover|returns|return|zeroes|identifies|identify|"
    r"grew|increased|rose|declined|decreased|drank"
)
_FINITE_VERB_SEARCH_RE = re.compile(rf"\b(?:{_FINITE_VERBS_STR})\b", flags=re.IGNORECASE)

_FRAMING_OPENER_RE = re.compile(
    r"^(?P<frame>(?:According\s+to|Based\s+on|Per|Under|In\s+accordance\s+with|Pursuant\s+to|As\s+reported\s+in|"
    r"Prior\s+to|Following|Since|As\s+(?:of|at)|In\s+(?:the\s+)?(?:1[89]\d{2}|20\d{2})s?|"
    r"For\s+the\s+(?:1[89]\d{2}|20\d{2})\s+financial\s+year|On\s+\d{1,2}\s+[A-Za-z]+(?:\s+(?:1[89]\d{2}|20\d{2}))?)"
    r"[^,;]{0,65}),\s+(?P<core>.+)$",
    flags=re.IGNORECASE,
)

# Deterministic coordinated main-verb clause splitter (avoids splitting object noun lists)
_COORD_VERB_CLAUSE_RE = re.compile(
    r"^(?P<subj>(?:[A-Z][A-Za-z0-9\s\-&'.()]{1,75}|[a-z][a-z0-9_]{1,35}))\s+"
    r"(?P<clause1>(?:is|are|was|were|has|have|maintains|operates|achieved|processes|employs|started|worked|joined|allocates)\s+[^,;]+?)"
    r",?\s+and\s+"
    r"(?P<clause2>(?:is|are|was|were|has|have|maintains|operates|achieved|processes|employs|provides|supports|uses|retired|resigned|is\s+part\s+of|now\s+is|zeroes)\s+.+)$",
    flags=re.IGNORECASE,
)

_COORD_VERB_CLAUSE_V2_RE = re.compile(
    rf"^(?P<subj>(?:[A-Z][A-Za-z0-9\s\-&'.()]{{1,75}}|[a-z][a-z0-9_]{{1,35}}))\s+"
    rf"(?P<clause1>(?:{_FINITE_VERBS_STR})\s+[^,;]+?)"
    rf",?\s+and\s+"
    rf"(?P<clause2>(?:(?:now|also)\s+)?(?:{_FINITE_VERBS_STR})\s+.+)$",
    flags=re.IGNORECASE,
)

_INDEPENDENT_COORD_RE = re.compile(
    rf"^(?P<left>.+?\b(?:{_FINITE_VERBS_STR})\b[^,;]+?),?\s+and\s+"
    rf"(?P<right>[A-Z][A-Za-z0-9\s\-&'.()]{{1,65}}?\s+(?:(?:now|also)\s+)?\b(?:{_FINITE_VERBS_STR})\b.+)$",
    flags=re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
_ACRONYM_DEF_RE = re.compile(
    r"\b(?P<full>[A-Z][A-Za-z0-9\-\s]{3,65}?)\s*\(\s*(?:noted as (?:the )?)?(?P<alias>[A-Za-z0-9\-\s]{2,30}?)\s*(?:hereafter)?\s*\)"
)


class RuleBasedExtractor:
    """Extensible deterministic extractor producing provenance-tracked SPO triples."""

    EXTRACTION_LIMITATIONS: List[str] = [
        "Recognizes only explicit, finite regular-expression grammar patterns; arbitrary English syntax is not parsed.",
        "Does not resolve cross-sentence pronouns (e.g., 'It uses...', 'They support...') except explicit honorific/acronym aliases.",
        "Negated sentences emit explicit negative polarity triples (not fed into positive transitive chaining).",
        "Conditional clauses ('if', 'unless', 'provided that') are guarded rather than asserted as unconditional facts.",
        "Low-confidence OCR segments (< min_ocr_confidence) are quarantined instead of emitting unverified triples.",
    ]

    def __init__(
        self,
        min_ocr_confidence: float = 0.55,
        enable_clause_normalization: bool = True,
        enable_coordination_handling: bool = True,
        enable_relative_boundary_handling: bool = True,
        diagnostic_mode: bool = False,
    ) -> None:
        self._rules: List[ExtractionRule] = []
        self.min_ocr_confidence = min_ocr_confidence
        self.enable_clause_normalization = enable_clause_normalization
        self.enable_coordination_handling = enable_coordination_handling
        self.enable_relative_boundary_handling = enable_relative_boundary_handling
        self.diagnostic_mode = diagnostic_mode
        self.skipped_low_confidence_segments: int = 0
        self.audit_log: List[Dict[str, Any]] = []
        self.candidate_diagnostics: List[CandidateClause] = []
        self._register_default_rules()

    def _register_default_rules(self) -> None:
        subj = r"(?P<subject>[A-Za-z0-9][A-Za-z0-9\s\-&'()./]{1,85}?)"
        obj = r"(?P<object>[A-Za-z0-9$][A-Za-z0-9\s\-&'()/,.:$%]{1,240}?)"
        end = r"\s*[.!?;]?\s*$"

        default_specs: List[Tuple[Any, ...]] = [
            # ------------------------------------------------------------------
            # 1. Explicit Negation Rules (Polarity = "negative", highest priority)
            # ------------------------------------------------------------------
            (
                "EXT_NEG_LOCATED_IN",
                "located_in",
                rf"^{subj}\s+(?:is|are|was|were)\s+not\s+(?:located|situated|based|headquartered)\s+(?:in|at)\s+{obj}{end}",
                "Explicit negated location assertion ('X is not located in Y').",
                "Robotics Laboratory is not located in Mysuru.",
                False,
                4,
                "negative",
                0.96,
                True,
                None,
                "",
            ),
            (
                "EXT_NEG_PART_OF",
                "is_part_of",
                rf"^{subj}\s+(?:is|are|was|were)\s+not\s+(?:a\s+)?(?:part|division|unit|department|school|faculty|center|centre|laboratory|component|subset)\s+of\s+{obj}{end}",
                "Explicit negated membership assertion ('X is not part of Y').",
                "Vision Laboratory is not part of Medical School.",
                False,
                5,
                "negative",
                0.96,
                True,
                None,
                "",
            ),
            (
                "EXT_NEG_IS_A",
                "is_a",
                rf"^{subj}\s+(?:is|are|was|were)\s+not\s+(?:a\s+type\s+of|a\s+kind\s+of|a|an)\s+{obj}{end}",
                "Explicit negated class assertion ('X is not a/an Y').",
                "Robotics Laboratory is not a Factory.",
                False,
                6,
                "negative",
                0.95,
                True,
                None,
                "",
            ),
            (
                "EXT_NEG_VERB",
                "uses",
                rf"^{subj}\s+(?:does|do|did)\s+not\s+(?P<verb>use|utilize|employ|operate|support|enable|provide|offer|have|contain|include|cover)\s+{obj}{end}",
                "Explicit negated verb relation ('X does not use/support/provide/have Y').",
                "Cryogenic Valve Testbed does not use Optical Lasers.",
                True,
                7,
                "negative",
                0.95,
                True,
                None,
                "",
            ),
            (
                "EXT_NEG_PERMITTED",
                "permits",
                rf"^(?:During|Under)\s+{subj},\s+{obj}\s+(?:is|are)\s+not\s+(?:permitted|allowed){end}",
                "Explicit negated operational permission ('During X, Y is not permitted').",
                "During welding operations, open fuel tanks are not permitted.",
                True,
                8,
                "negative",
                0.93,
                False,
                None,
                "",
            ),
            # ------------------------------------------------------------------
            # 2. Quantitative & Temporal Rules (precede generic has / is_a)
            # ------------------------------------------------------------------
            (
                "EXT_QUANT_INPATIENT_BEDS",
                "inpatient_beds",
                rf"^{subj}\s+(?:has|have|operates|maintains)\s+(?P<object>\d[\d,]*)\s+inpatient\s+beds(?:\s+.*)?{end}",
                "Quantitative hospital bed capacity ('X has N inpatient beds').",
                "MedCore Clinical Network has 420 inpatient beds.",
                False,
                10,
                "positive",
                0.96,
                False,
                None,
                "",
            ),
            (
                "EXT_QUANT_CAL_INTERVAL",
                "calibration_interval_days",
                rf"^(?:Preventive\s+maintenance\s+for\s+)?{subj}\s+(?:enforces|requires)\s+(?:a\s+)?(?:calibration\s+interval\s+of|inspection\s+every)\s+(?P<object>\d+(?:\.\d+)?\s+days?)(?:\s+.*)?{end}",
                "Quantitative calibration/inspection interval in days.",
                "Siemens Biograph Horizon Scanner requires a calibration interval of 90 days.",
                False,
                11,
                "positive",
                0.95,
                False,
                None,
                "",
            ),
            (
                "EXT_QUANT_UPTIME_SLA",
                "uptime_sla",
                rf"^{subj}\s+maintains\s+an\s+uptime\s+SLA\s+of\s+(?P<object>\d+(?:\.\d+)?%)(?:\s+.*)?{end}",
                "Quantitative uptime SLA percentage.",
                "MedCore Clinical Network maintains an uptime SLA of 99.4%.",
                False,
                12,
                "positive",
                0.95,
                False,
                None,
                "",
            ),
            (
                "EXT_QUANT_PEAK_CAPACITY",
                "peak_capacity",
                rf"^{subj}\s+operates\s+at\s+(?P<object>\d+(?:\.\d+)?\s*MW)\s+peak\s+dispatch\s+capacity(?:\s+.*)?{end}",
                "Quantitative peak electrical dispatch capacity.",
                "Helios Smart Grid Authority operates at 850 MW peak dispatch capacity.",
                False,
                13,
                "positive",
                0.95,
                False,
                None,
                "",
            ),
            (
                "EXT_QUANT_RESERVE_RATIO",
                "reserve_ratio",
                rf"^{subj}\s+maintains\s+a\s+statutory\s+reserve\s+ratio\s+of\s+(?P<object>\d+(?:\.\d+)?%){end}",
                "Quantitative statutory reserve ratio percentage.",
                "Veritas Clearing House maintains a statutory reserve ratio of 18.5%.",
                False,
                14,
                "positive",
                0.95,
                False,
                None,
                "",
            ),
            (
                "EXT_QUANT_LATENCY",
                "settlement_latency",
                rf"^{subj}\s+has\s+a\s+settlement\s+latency\s+of\s+(?P<object>\d+(?:\.\d+)?\s*(?:ms|s|us)){end}",
                "Quantitative settlement latency metric.",
                "Basel III Liquidity Engine has a settlement latency of 45 ms.",
                False,
                15,
                "positive",
                0.95,
                False,
                None,
                "",
            ),
            (
                "EXT_QUANT_THROUGHPUT",
                "daily_transactions",
                rf"^{subj}\s+processes\s+(?P<object>[\d,]+)\s+transactions\s+per\s+day{end}",
                "Quantitative daily transaction volume.",
                "Veritas Clearing House processes 1,450,000 transactions per day.",
                False,
                16,
                "positive",
                0.94,
                False,
                None,
                "",
            ),
            (
                "EXT_QUANT_EMPLOYS",
                "engineer_count",
                rf"^{subj}\s+employs\s+(?P<object>\d[\d,]*)\s+(?:robotics\s+)?engineers(?:\s+.*)?{end}",
                "Quantitative engineering headcount.",
                "Tactile Perception Wing employs 28 robotics engineers.",
                False,
                17,
                "positive",
                0.94,
                False,
                None,
                "",
            ),
            (
                "EXT_QUANT_BERTHS",
                "deep_water_berths",
                rf"^{subj}\s+operates\s+(?P<object>\d[\d,]*)\s+deep-water\s+berths(?:\s+.*)?{end}",
                "Quantitative port berth count.",
                "Neptune Port Authority operates 12 deep-water berths.",
                False,
                18,
                "positive",
                0.94,
                False,
                None,
                "",
            ),
            (
                "EXT_TEMPORAL_CERTIFIED",
                "certified_in",
                rf"^{subj}\s+(?:achieved|obtained)\s+[A-Za-z0-9\s\-]+?(?:certification|accreditation|recognition)\s+in\s+(?P<object>(?:19|20)\d{{2}}){end}",
                "Temporal certification or regulatory recognition year.",
                "MedCore Clinical Network achieved ISO 13485 certification in 2019.",
                False,
                19,
                "positive",
                0.94,
                False,
                "valid_from",
                "",
            ),
            (
                "EXT_TEMPORAL_ADOPTED",
                "adopted_protocol",
                rf"^{subj}\s+adopted\s+{obj}\s+in\s+(?P<year>(?:19|20)\d{{2}}){end}",
                "Protocol or standard adoption with temporal year.",
                "Helios Smart Grid Authority adopted IEC 61850 substation protocol in 2019.",
                False,
                20,
                "positive",
                0.93,
                False,
                "valid_from",
                "",
            ),
            # ------------------------------------------------------------------
            # 3. Core Baseline 9 Predicates + Deterministic Extensions
            # ------------------------------------------------------------------
            (
                "EXT_LOCATED_IN_1",
                "located_in",
                rf"^{subj}\s+(?:is|are)\s+(?:located|situated|based|headquartered)\s+(?:in|at)\s+{obj}{end}",
                "Matches explicit location statements ('X is located/situated/based/headquartered in/at Y').",
                "Aster University is located in Bengaluru, India.",
                False,
                25,
                "positive",
                0.96,
                True,
                None,
                "",
            ),
            (
                "EXT_PART_OF_1",
                "is_part_of",
                rf"^{subj}\s+(?:is|are)\s+(?:a\s+)?(?:part|division|unit|department|school|faculty|center|centre|laboratory|component|subset)\s+of\s+{obj}{end}",
                "Matches explicit organizational or structural membership ('X is part/division/unit of Y').",
                "Robotics Laboratory is part of School of Engineering.",
                True,
                26,
                "positive",
                0.95,
                True,
                None,
                "",
            ),
            (
                "EXT_PART_OF_2",
                "is_part_of",
                rf"^{subj}\s+(?:belongs|belong)\s+to\s+{obj}{end}",
                "Matches explicit belonging statements ('X belongs to Y').",
                "Robotics Laboratory belongs to Aster University.",
                True,
                27,
                "positive",
                0.95,
                True,
                None,
                "",
            ),
            (
                "EXT_FOUNDED_IN_1",
                "founded_in",
                rf"^{subj}\s+(?:was|were)\s+(?:founded|established|chartered)\s+in\s+{obj}{end}",
                "Matches founding year or place statements ('X was founded/established in Y').",
                "Aster University was founded in 2012.",
                False,
                28,
                "positive",
                0.96,
                True,
                "year_object",
                "",
            ),
            (
                "EXT_STARTED_IN_1",
                "started_in",
                rf"^{subj}\s+started\s+(?:operations\s+)?in\s+{obj}{end}",
                "Matches operational start year/decade ('X started operations in Y').",
                "Housley Communications started operations in the 1980s.",
                False,
                29,
                "positive",
                0.92,
                True,
                "valid_from",
                "",
            ),
            (
                "EXT_CREATED_BY_1",
                "created_by",
                rf"^{subj}\s+(?:was|were)\s+(?:created|developed|designed|built|authored|founded)\s+by\s+{obj}{end}",
                "Matches creation or authorship statements ('X was created/developed/designed by Y').",
                "Atlas Control Kernel was created by Dr. Kavita Rao.",
                True,
                30,
                "positive",
                0.95,
                True,
                None,
                "",
            ),
            (
                "EXT_MANUFACTURED_BY_1",
                "supplied_by",
                rf"^{subj}\s+(?:is|are|was|were)\s+(?:manufactured|supplied)\s+by\s+{obj}{end}",
                "Matches supplier/manufacturing attribution ('X is manufactured/supplied by Y').",
                "Oxygen-Free Copper Liner is supplied by Bharat Vacuum Alloys for the Hall Thruster Chamber.",
                False,
                31,
                "positive",
                0.93,
                True,
                None,
                "",
            ),
            (
                "EXT_SERVES_AS_1",
                "serves_as",
                rf"^{subj}\s+(?:serves|served)\s+as\s+{obj}{end}",
                "Matches executive/leadership role statements ('X serves as Role of Org').",
                "Dr. Meera Nair serves as Chief Medical Informatics Officer of MedCore Clinical Network.",
                False,
                32,
                "positive",
                0.92,
                False,
                None,
                "",
            ),
            (
                "EXT_USES_1",
                "uses",
                rf"^{subj}\s+(?:uses|use|utilizes|utilize|employs|employ|operates|operate|relies\s+on|rely\s+on)\s+{obj}{end}",
                "Matches tool, system, or resource usage ('X uses/utilizes/operates/relies on Y').",
                "Robotics Laboratory uses Industrial Robotic Arms.",
                True,
                35,
                "positive",
                0.93,
                True,
                None,
                "",
            ),
            (
                "EXT_USED_FOR_1",
                "used_for",
                rf"^{subj}\s+(?:is|are)\s+used\s+(?:in|to|for)\s+{obj}{end}",
                "Matches passive functional usage ('X are used in/to/for Y').",
                "Lathes are used in turning work of a cylindrical nature.",
                False,
                36,
                "positive",
                0.90,
                False,
                None,
                "",
            ),
            (
                "EXT_SUPPORTS_1",
                "supports",
                rf"^{subj}\s+(?:supports|support|enables|enable|assists|assist)\s+{obj}{end}",
                "Matches capability or functional support ('X supports/enables Y').",
                "Vision Pipeline supports Real-Time Object Inspection.",
                True,
                38,
                "positive",
                0.93,
                True,
                None,
                "",
            ),
            (
                "EXT_INTERFACE_TO",
                "interfaces_with",
                r"^(?P<subject>[A-Za-z_][A-Za-z0-9_]{1,35})\s+is\s+(?:the\s+)?[A-Za-z0-9_\-\s]*interface\s+to\s+(?:the\s+)?(?P<object>[^.;]+?)" + end,
                "Technical API wrapper or interface binding ('X is the interface to Y').",
                "New is the XSUB-writer interface to the C malloc function.",
                False,
                24,
                "positive",
                0.93,
                False,
                None,
                "",
            ),
            (
                "EXT_RETURNS_1",
                "returns",
                r"^(?P<subject>[A-Za-z_][A-Za-z0-9_]{1,35})\s+returns\s+(?:a\s+pointer\s+to\s+(?:a|an)\s+(?:newly\s+allocated\s+)?)?(?P<object>[^.;]+?)" + end,
                "Function or API return specification.",
                "savepvn returns a pointer to a newly allocated duplicate of the first len bytes from pv.",
                False,
                24,
                "positive",
                0.92,
                False,
                None,
                "",
            ),
            (
                "EXT_ALLOCATES_1",
                "allocates",
                r"^(?P<subject>[A-Za-z_][A-Za-z0-9_]{1,35})\s+allocates\s+(?:a\s+)?(?P<object>[^.;]+?)" + end,
                "Memory or resource allocation statement.",
                "savesharedpv allocates a duplicate string in memory which is shared between threads.",
                False,
                24,
                "positive",
                0.92,
                False,
                None,
                "",
            ),
            (
                "EXT_CHAIRMAN_MULTI_1",
                "chairman_of",
                rf"^{subj}\s+(?:is|was)\s+(?:also\s+)?(?:Executive\s+)?Chairman\s+of\s+{obj}{end}",
                "Matches corporate chairpersonship statements ('X is Chairman of Y').",
                "Peter Daly is Chairman of Stockland Trust Group.",
                True,
                24,
                "positive",
                0.94,
                False,
                None,
                "",
            ),
            (
                "EXT_CEO_OF_1",
                "ceo_of",
                rf"^{subj}\s+(?:is|was)\s+(?:Managing\s+Partner\s+and\s+)?(?:CEO|Chief\s+Executive\s+Officer)\s+of\s+{obj}{end}",
                "Matches chief executive leadership statements ('X is/was CEO of Y').",
                "Philip Clark was Managing Partner and CEO of Minter Ellison.",
                False,
                24,
                "positive",
                0.94,
                False,
                None,
                "",
            ),
            (
                "EXT_JOINED_IN_1",
                "joined_in",
                rf"^{subj}\s+joined\s+(?:[A-Z][A-Za-z0-9&\s]{{1,35}}?)\s+in\s+(?P<object>(?:19|20)\d{{2}}){end}",
                "Matches career start or organization join year.",
                "Mr Brand joined ING in 1983.",
                False,
                26,
                "positive",
                0.92,
                False,
                "valid_from",
                "",
            ),
            (
                "EXT_EXPERIENCE_YEARS",
                "experience_years",
                rf"^{subj}\s+has\s+(?P<object>(?:over\s+)?\d+\s+years)\s+experience(?:\s+in\s+[^.;]+)?{end}",
                "Matches quantitative years of professional experience.",
                "Mr Scully has over 30 years experience in investment management.",
                False,
                26,
                "positive",
                0.93,
                False,
                None,
                "",
            ),
            (
                "EXT_VISITING_LECTURER",
                "visiting_lecturer_at",
                rf"^{subj}\s+is\s+(?:a\s+)?visiting\s+lecturer\s+at\s+{obj}{end}",
                "Matches academic visiting lecturer affiliation.",
                "Mr Scully is a visiting lecturer at Macquarie University.",
                False,
                26,
                "positive",
                0.93,
                False,
                None,
                "",
            ),
            (
                "EXT_ZEROES_WITH",
                "zeroes_with",
                r"^(?P<subject>[A-Za-z_][A-Za-z0-9_]{1,35})\s+zeroes\s+(?:it|memory)\s+with\s+(?P<object>[A-Za-z0-9_]+)" + end,
                "Matches zero-initialization routine binding.",
                "Newz zeroes it with memzero.",
                False,
                24,
                "positive",
                0.92,
                False,
                None,
                "",
            ),
            (
                "EXT_PROVIDES_1",
                "provides",
                rf"^{subj}\s+(?:provides|provide|offers|offer|delivers|deliver|supplies|supply)\s+{obj}{end}",
                "Matches services, outputs, or provisions ('X provides/offers/delivers Y').",
                "Robotics Laboratory provides Motion Calibration Testing.",
                True,
                40,
                "positive",
                0.93,
                True,
                None,
                "",
            ),
            (
                "EXT_COVERS_1",
                "covers",
                rf"^(?:Services\s+provided\s+under\s+)?{subj}\s+(?:shall\s+)?cover(?:s)?\s+{obj}{end}",
                "Matches scope coverage ('Lot 1 covers ...' / 'Services provided under Lot 1 shall cover ...').",
                "Lot 1 covers General economic, banking and finance courses.",
                False,
                42,
                "positive",
                0.91,
                False,
                None,
                "",
            ),
            (
                "EXT_HAS_1",
                "has",
                rf"^{subj}\s+(?:has|have|contains|contain|includes|include|comprises|comprise|possesses|possess)\s+{obj}{end}",
                "Matches possession or containment ('X has/contains/includes Y').",
                "Aster University has School of Engineering.",
                True,
                45,
                "positive",
                0.92,
                True,
                None,
                "",
            ),
            (
                "EXT_IS_A_TYPE_1",
                "is_a",
                rf"^{subj}\s+(?:is|are)\s+(?:a\s+type\s+of|a\s+kind\s+of|a\s+category\s+of|a\s+subclass\s+of)\s+{obj}{end}",
                "Matches explicit taxonomic subtype statements ('X is a type/kind/subclass of Y').",
                "Industrial Robotic Arm is a type of Articulated Manipulator.",
                False,
                50,
                "positive",
                0.95,
                True,
                None,
                "",
            ),
            (
                "EXT_IS_A_2",
                "is_a",
                rf"^{subj}\s+(?:is|are)\s+(?:a|an)\s+{obj}{end}",
                "Matches class or role definition statements ('X is a/an Y').",
                "Aster University is a Private Research University.",
                False,
                55,
                "positive",
                0.90,
                True,
                None,
                "",
            ),
        ]

        for spec in default_specs:
            (
                rule_id,
                predicate,
                regex_str,
                desc,
                example,
                split_conj,
                priority,
                polarity,
                reliability,
                strip_qual,
                temporal_field,
                obj_suffix,
            ) = spec
            self.register_rule(
                ExtractionRule(
                    rule_id=rule_id,
                    predicate=predicate,
                    pattern=re.compile(regex_str, flags=re.IGNORECASE),
                    description=desc,
                    example=example,
                    split_conjunctions=split_conj,
                    priority=priority,
                    polarity=polarity,
                    reliability=reliability,
                    strip_qualifiers=strip_qual,
                    temporal_field=temporal_field,
                    object_suffix=obj_suffix,
                )
            )

    def register_rule(self, rule: ExtractionRule) -> None:
        """Register a custom extraction rule and keep rules ordered by priority."""
        self._rules.append(rule)
        self._rules.sort(key=lambda r: r.priority)

    def get_rule_definitions(self) -> List[Dict[str, Any]]:
        """Return metadata for all active deterministic extraction rules."""
        rules_meta = [
            {
                "rule_id": r.rule_id,
                "predicate": r.predicate,
                "polarity": r.polarity,
                "reliability": r.reliability,
                "pattern": r.pattern.pattern,
                "description": r.description,
                "example": r.example,
            }
            for r in self._rules
        ]
        rules_meta.append(
            {
                "rule_id": "EXT_TABLE_CELL",
                "predicate": "<normalized_column_header>",
                "polarity": "positive",
                "reliability": 0.96,
                "pattern": "table_row[0] + normalized header -> table_row[col]",
                "description": "Structured DOCX/PDF table extraction preserving row/column/header bindings.",
                "example": "Siemens Biograph Horizon Scanner | Vendor -> Siemens Healthineers",
            }
        )
        return rules_meta

    @staticmethod
    def _build_clause_candidates(
        sentence: str,
        enable_clause_normalization: bool = True,
        enable_coordination_handling: bool = True,
    ) -> List[CandidateClause]:
        """Decompose a normalized sentence into traceable CandidateClause objects cleanly."""
        orig = sentence.strip()
        cleaned = normalize_text_for_extraction(orig, repair_punctuation=enable_clause_normalization)
        ops: List[str] = []
        if cleaned != orig:
            ops.append("unicode_and_punctuation_normalized")

        discourse_match = re.match(
            r"^(?:additionally|moreover|furthermore|in\s+addition|specifically|notably),\s+(?P<rest>.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if discourse_match:
            cleaned = discourse_match.group("rest").strip()
            ops.append("discourse_connective_stripped")

        if not cleaned:
            return [
                CandidateClause(
                    clause_id="C001",
                    original_sentence=orig,
                    normalized_sentence="",
                    candidate_clause="",
                    start_offset=0,
                    end_offset=0,
                    clause_type="unmatched",
                    normalization_operations=ops,
                    outcome="REJECTED_INVALID_STRUCTURE",
                    rejection_reason="empty_after_normalization",
                )
            ]

        # Conditional safety gate (Part 4 #15): never drop 'If/Unless' conditions to assert unconditional truth
        if enable_clause_normalization and (
            _CONDITIONAL_OPENER_RE.match(cleaned)
            or re.search(r"\b(?:unless|provided\s+that|in\s+the\s+event\s+that)\b", cleaned, flags=re.IGNORECASE)
        ):
            return [
                CandidateClause(
                    clause_id="C001",
                    original_sentence=orig,
                    normalized_sentence=cleaned,
                    candidate_clause=cleaned,
                    start_offset=0,
                    end_offset=len(cleaned),
                    clause_type="subordinate",
                    coordination_relationship="conditional_guarded",
                    normalization_operations=ops + ["conditional_guard_triggered"],
                    outcome="REJECTED_INVALID_STRUCTURE",
                    rejection_reason="conditional_clause_not_asserted_unconditionally",
                )
            ]

        # Legacy Phase 5.1 behavior when Clause Normalization is disabled (Ablation Baseline A/C/D)
        if not enable_clause_normalization and _SUBORD_OPENER_RE.match(cleaned):
            return []

        def _locate_span(sub_text: str, search_from: int = 0) -> Tuple[int, int]:
            probe = re.sub(r"[.]+$", "", sub_text).strip()
            idx = cleaned.lower().find(probe.lower(), search_from) if probe else -1
            if idx < 0 and probe:
                idx = cleaned.lower().find(probe[: min(24, len(probe))].lower(), search_from)
            if idx < 0:
                return (0, len(cleaned))
            return (idx, min(len(cleaned), idx + len(probe)))

        # Step 1: Clause normalization — Subordinate rescue, Introductory Framing, & Subject Appositives
        seed_items: List[Tuple[str, str, Optional[str], Optional[str], List[str], List[str]]] = []
        # tuple: (text, clause_type, parent_idx_marker, coord_rel, extra_ops, framing_quals)
        work_text = cleaned
        base_framing: List[str] = []

        if enable_clause_normalization:
            m_sub_kw = re.match(
                r"^(?P<kw>although|though|while|whereas|because|since)\s+(?P<rest>.+)$",
                work_text,
                flags=re.IGNORECASE,
            )
            handled_sub = False
            if m_sub_kw:
                kw = m_sub_kw.group("kw").strip()
                rest_txt = m_sub_kw.group("rest").strip()
                # Walk top-level commas to skip nested ', which ...,' clauses cleanly
                for m_comma in re.finditer(r",\s+", rest_txt):
                    dep_cand = rest_txt[: m_comma.start()].strip()
                    main_cand = rest_txt[m_comma.end() :].strip()
                    if not dep_cand or not main_cand:
                        continue
                    if re.match(r"^(?:which|who|where|whose)\b", main_cand, flags=re.IGNORECASE):
                        continue
                    if _FINITE_VERB_SEARCH_RE.search(dep_cand) and re.match(
                        rf"^[A-Z][A-Za-z0-9\s\-&'().]{{1,75}}?\s+(?:{_FINITE_VERBS_STR})\b",
                        main_cand,
                    ):
                        seed_items.append((main_cand, "main", None, "subordinate_rescuable", ops + ["subordinate_main_extracted"], []))
                        seed_items.append((dep_cand, "subordinate", "PARENT_MAIN", "subordinate_rescuable", ops + [f"subordinate_{kw.lower()}_extracted"], []))
                        handled_sub = True
                        break
                    elif not _FINITE_VERB_SEARCH_RE.search(dep_cand) and "," not in dep_cand and len(main_cand.split()) >= 3:
                        base_framing.append(f"{kw} {dep_cand}")
                        seed_items.append((main_cand, "main", None, "framing_stripped", ops + ["subordinate_preamble_to_framing"], list(base_framing)))
                        handled_sub = True
                        break
            if not handled_sub:
                # Trailing non-conditional subordinate clause ("Main clause, although/because Sub clause")
                m_trail_sub = re.match(
                    rf"^(?P<main>[^,;]{{6,}}?\b(?:{_FINITE_VERBS_STR})\b[^,;]+?),\s+(?P<kw>although|though|while|whereas|because)\s+(?P<dep>.+)$",
                    work_text,
                    flags=re.IGNORECASE,
                )
                if m_trail_sub and _FINITE_VERB_SEARCH_RE.search(m_trail_sub.group("dep")):
                    kw = m_trail_sub.group("kw").strip()
                    main = m_trail_sub.group("main").strip()
                    dep = m_trail_sub.group("dep").strip()
                    seed_items.append((main, "main", None, "subordinate_rescuable", ops + ["trailing_subordinate_split"], []))
                    seed_items.append((dep, "subordinate", "PARENT_MAIN", "subordinate_rescuable", ops + [f"trailing_{kw.lower()}_extracted"], []))
                else:
                    # Preserve exact special-rule openers ('During X, Y is not permitted', 'On 20 July, ... passed away')
                    preserve_full = bool(
                        re.search(r"\bnot\s+(?:permitted|allowed)\b|\bpassed\s+away\b", work_text, flags=re.IGNORECASE)
                    )
                    m_frame = None if preserve_full else _FRAMING_OPENER_RE.match(work_text)
                    if m_frame and len(m_frame.group("core").split()) >= 3:
                        frame_txt = m_frame.group("frame").strip()
                        core_txt = m_frame.group("core").strip()
                        base_framing.append(frame_txt)
                        seed_items.append((core_txt, "main", None, "framing_stripped", ops + ["intro_framing_to_qualifier"], list(base_framing)))
                    else:
                        seed_items.append((work_text, "main", None, None, list(ops), []))
        else:
            seed_items.append((work_text, "main", None, None, list(ops), []))

        # Expand subject appositives & embedded middle relative clauses inside any seed item
        expanded_seeds: List[Tuple[str, str, Optional[str], Optional[str], List[str], List[str]]] = []
        for item_txt, c_type, p_ref, c_rel, i_ops, f_quals in seed_items:
            if enable_clause_normalization:
                m_app = re.match(
                    rf"^(?P<subj>[A-Z][A-Za-z0-9\s\-&'().]{{2,65}}?),\s+(?P<mid>(?:(?:an?|the)\s+[^,]{{3,75}}|(?:which|who)\s+[^,]{{3,75}})),\s+(?P<rest>(?:{_FINITE_VERBS_STR})\b.+)$",
                    item_txt,
                )
                if m_app:
                    s_txt = m_app.group("subj").strip()
                    mid_txt = m_app.group("mid").strip()
                    r_txt = m_app.group("rest").strip()
                    expanded_seeds.append(
                        (f"{s_txt} {r_txt}", c_type, p_ref, c_rel, i_ops + ["middle_appositive_stripped"], f_quals + [mid_txt])
                    )
                    if re.match(r"^(?:an?|the)\s+", mid_txt, flags=re.IGNORECASE):
                        expanded_seeds.append(
                            (f"{s_txt} is {mid_txt}", "subordinate", p_ref, "subordinate_rescuable", i_ops + ["appositive_promoted"], list(f_quals))
                        )
                    continue
            expanded_seeds.append((item_txt, c_type, p_ref, c_rel, i_ops, f_quals))

        # Step 2: Coordination Handling (semicolons, independent subjects, shared-subject verbs/roles)
        final_items: List[Tuple[str, str, Optional[str], Optional[str], List[str], List[str]]] = []
        for s_txt, c_type, p_ref, c_rel, i_ops, f_quals in expanded_seeds:
            if not enable_coordination_handling:
                # Legacy Baseline Coordination
                m_coord = _COORD_VERB_CLAUSE_RE.match(s_txt)
                if m_coord:
                    subj = m_coord.group("subj").strip()
                    c1 = m_coord.group("clause1").strip()
                    c2 = re.sub(r"^now\s+", "", m_coord.group("clause2").strip(), flags=re.IGNORECASE)
                    final_items.append((f"{subj} {c1}", "coordinated", p_ref, "shared_subject", i_ops, f_quals))
                    final_items.append((f"{subj} {c2}", "coordinated", p_ref, "shared_subject", i_ops, f_quals))
                    continue
                m_fin_coord = re.match(
                    r"^(?P<c1>.+?\b(?:grew|increased|rose|declined|decreased)\s+by\s+[^,;]+?\s+to\s+\$?[\d,.]+(?:\s*(?:million|billion|cents(?:\s+per\s+security)?|%))?)"
                    r"\s+and\s+(?P<c2>.+?\b(?:grew|increased|rose|declined|decreased)\s+by\s+.+)$",
                    s_txt,
                    flags=re.IGNORECASE,
                )
                if m_fin_coord:
                    c1 = m_fin_coord.group("c1").strip()
                    c2 = m_fin_coord.group("c2").strip()
                    final_items.append((c1, "coordinated", p_ref, "independent", i_ops, f_quals))
                    final_items.append((c2[0].upper() + c2[1:] if c2 else c2, "coordinated", p_ref, "independent", i_ops, f_quals))
                    continue
                final_items.append((s_txt, c_type, p_ref, c_rel, i_ops, f_quals))
                continue

            # Split top-level semicolons cleanly (e.g., "Lab A uses X; Lab B uses Y.")
            semi_parts = [sp.strip() for sp in re.split(r"\s*;\s*", s_txt) if sp.strip()]
            if len(semi_parts) > 1 and all(len(sp.split()) >= 3 for sp in semi_parts):
                for sp in semi_parts:
                    final_items.append((sp, "independent", p_ref, "independent", i_ops + ["semicolon_split"], list(f_quals)))
                continue

            # Financial dual-clause coordination
            m_fin_coord = re.match(
                r"^(?P<c1>.+?\b(?:grew|increased|rose|declined|decreased)\s+by\s+[^,;]+?\s+to\s+\$?[\d,.]+(?:\s*(?:million|billion|cents(?:\s+per\s+security)?|%))?)"
                r"\s+and\s+(?P<c2>.+?\b(?:grew|increased|rose|declined|decreased)\s+by\s+.+)$",
                s_txt,
                flags=re.IGNORECASE,
            )
            if m_fin_coord:
                c1 = m_fin_coord.group("c1").strip()
                c2 = m_fin_coord.group("c2").strip()
                final_items.append((c1, "independent", p_ref, "independent", i_ops + ["independent_coord_split"], list(f_quals)))
                final_items.append((c2[0].upper() + c2[1:] if c2 else c2, "independent", p_ref, "independent", i_ops + ["independent_coord_split"], list(f_quals)))
                continue

            # General Shared-Subject Coordinated Finite Predicates ("X manufactures A and supplies B")
            m_coord2 = _COORD_VERB_CLAUSE_V2_RE.match(s_txt)
            if m_coord2:
                subj = m_coord2.group("subj").strip()
                c1 = m_coord2.group("clause1").strip()
                c2 = re.sub(r"^(?:now|also)\s+", "", m_coord2.group("clause2").strip(), flags=re.IGNORECASE)
                # Ensure subj does not swallow a sentence verb (protect multi-subject independent clauses)
                if not _FINITE_VERB_SEARCH_RE.search(subj):
                    final_items.append((f"{subj} {c1}", "coordinated", p_ref, "shared_subject", i_ops + ["shared_subject_verb_split"], list(f_quals)))
                    final_items.append((f"{subj} {c2}", "coordinated", p_ref, "shared_subject", i_ops + ["shared_subject_verb_split"], list(f_quals)))
                    continue

            # Independent Coordinated Clauses with Distinct Subjects ("Subj1 Verb1 Obj1, and Subj2 Verb2 Obj2")
            m_ind = _INDEPENDENT_COORD_RE.match(s_txt)
            if m_ind:
                left = m_ind.group("left").strip()
                right = m_ind.group("right").strip()
                # Confirm right starts with a true capitalized entity subject and left/right have >= 3 words
                if right and right[0].isupper() and len(left.split()) >= 3 and len(right.split()) >= 3:
                    final_items.append((left, "independent", p_ref, "independent", i_ops + ["distinct_subject_coord_split"], list(f_quals)))
                    final_items.append((right, "independent", p_ref, "independent", i_ops + ["distinct_subject_coord_split"], list(f_quals)))
                    continue

            # Shared-Auxiliary Coordinated Copula Role ("Mr McCann was Partner from 1970 to 2004 and Chairman of Allens Robinson")
            m_cop_role = re.match(
                r"^(?P<subj>[A-Z][A-Za-z0-9\s\-&'.()]{1,65}?)\s+(?P<aux>is|are|was|were)\s+"
                r"(?P<c1>[^,;]*?\b(?:from|in|of|at|until)\s+[^,;]+?)\s+and\s+"
                r"(?P<c2>(?:also\s+)?(?:(?:Executive|Non-Executive|Independent|Global)\s+)?(?:Chairman|Director|CEO|President|Partner|Head|Member|Vice\s+Chairman)\s+of\s+.+)$",
                s_txt,
                flags=re.IGNORECASE,
            )
            if m_cop_role and not _FINITE_VERB_SEARCH_RE.search(m_cop_role.group("subj")):
                subj = m_cop_role.group("subj").strip()
                aux = m_cop_role.group("aux").strip()
                c1 = m_cop_role.group("c1").strip()
                c2 = re.sub(r"^also\s+", "", m_cop_role.group("c2").strip(), flags=re.IGNORECASE)
                final_items.append((f"{subj} {aux} {c1}", "coordinated", p_ref, "shared_subject", i_ops + ["shared_aux_role_split"], list(f_quals)))
                final_items.append((f"{subj} {aux} {c2}", "coordinated", p_ref, "shared_subject", i_ops + ["shared_aux_role_split"], list(f_quals)))
                continue

            final_items.append((s_txt, c_type, p_ref, c_rel, i_ops, f_quals))

        # Materialize explicit CandidateClause records with monotonic non-fabricated character offsets
        results: List[CandidateClause] = []
        cursor = 0
        main_clause_id: Optional[str] = None
        for idx, (c_txt, c_type, p_ref, c_rel, c_ops, c_quals) in enumerate(final_items, start=1):
            cid = f"C{idx:03d}"
            if c_type == "main" and main_clause_id is None:
                main_clause_id = cid
            resolved_parent = main_clause_id if p_ref == "PARENT_MAIN" else p_ref
            s_off, e_off = _locate_span(c_txt, cursor if len(final_items) > 1 and c_rel == "independent" else 0)
            if c_rel == "independent" and e_off > cursor:
                cursor = e_off
            results.append(
                CandidateClause(
                    clause_id=cid,
                    original_sentence=orig,
                    normalized_sentence=cleaned,
                    candidate_clause=c_txt,
                    start_offset=s_off,
                    end_offset=e_off,
                    clause_type=c_type,
                    parent_clause_id=resolved_parent,
                    coordination_relationship=c_rel,
                    normalization_operations=c_ops,
                    framing_qualifiers=c_quals,
                )
            )
        return results

    @staticmethod
    def _prepare_candidate_clauses(
        sentence: str,
        enable_clause_normalization: bool = True,
        enable_coordination_handling: bool = True,
    ) -> List[str]:
        """Backward-compatible helper returning normalized clause text strings."""
        objs = RuleBasedExtractor._build_clause_candidates(
            sentence,
            enable_clause_normalization=enable_clause_normalization,
            enable_coordination_handling=enable_coordination_handling,
        )
        return [
            c.candidate_clause
            for c in objs
            if c.outcome != "REJECTED_INVALID_STRUCTURE" and c.candidate_clause
        ]

    @staticmethod
    def _validate_boundary_with_reason(
        subject: str,
        obj_val: str,
        allow_structured_long: bool = True,
    ) -> Tuple[bool, Optional[str]]:
        """Validate subject/object boundaries structurally and return explicit rejection code on failure."""
        if not subject or not obj_val:
            return False, "empty_subject_or_object"
        s_words = subject.split()
        o_words = obj_val.split()
        if len(s_words) > 10:
            return False, f"subject_length_exceeded:{len(s_words)}>10"
        if subject.lower() == obj_val.lower():
            return False, "identical_subject_and_object"
        if re.search(r"^(?:not|never)\b", obj_val.lower()):
            return False, "leading_negation_token_in_object"
        if re.search(r"^(?:which|whose)\b", obj_val.lower()):
            return False, "dangling_relative_pronoun_in_object"
        # Reject OCR-merged banner prefixes or embedded finite verbs inside captured subjects
        if re.match(r"^[A-Z]{2,}(?:\s+[A-Z0-9\-&]+){2,}\s+[A-Z][a-z]+", subject):
            return False, "ocr_banner_prefix_in_subject"
        if re.search(
            r"\b(?:is|are|was|were|uses|supports|provides|has|have|maintains|requires)\b",
            subject.lower(),
        ):
            return False, "embedded_finite_verb_in_subject"
        if subject.lower() in {"all suppliers", "each substation", "this ledger", "this model"}:
            return False, "vague_boilerplate_subject"

        if not allow_structured_long:
            if len(o_words) > 15:
                return False, f"object_length_exceeded:{len(o_words)}>15"
            return True, None

        # Phase 6.1 structured coherence validation (instead of arbitrary 15-word cutoff)
        if not _has_balanced_delimiters(subject) or not _has_balanced_delimiters(obj_val):
            return False, "unbalanced_delimiters"
        # Detect multi-sentence spillover without false-triggering on common honorific/company abbreviations ('Dr.', 'St.', 'Ltd.')
        for m_sent in re.finditer(r"\b([A-Za-z0-9]+)[.!?]\s+[A-Z]", obj_val):
            tok_before = m_sent.group(1)
            if tok_before.lower() not in {"dr", "mr", "mrs", "ms", "prof", "st", "ltd", "inc", "corp", "co", "no", "fig", "vol", "eq", "rev"} and len(tok_before) >= 4:
                return False, "internal_sentence_boundary_in_object"
        if re.search(r",\s*(?:however|therefore|moreover|furthermore|nevertheless)\b", obj_val, flags=re.IGNORECASE):
            return False, "runaway_discourse_splice_in_object"
        if len(o_words) > 32:
            return False, f"object_hard_limit_exceeded:{len(o_words)}>32"
        return True, None

    @staticmethod
    def _is_boundary_safe(
        subject: str,
        obj_val: str,
        allow_structured_long: bool = False,
    ) -> bool:
        """Reject runaway clauses, unbalanced delimiters, or embedded subject verbs (backward-compatible)."""
        ok, _ = RuleBasedExtractor._validate_boundary_with_reason(
            subject, obj_val, allow_structured_long=allow_structured_long
        )
        return ok

    @staticmethod
    def _extract_special_temporal_facts(
        segment: DocumentSegment,
        cleaned_sentence: str,
        counter: int,
    ) -> Tuple[List[Fact], bool]:
        """Handle rich multi-date governance, financial growth, audit score, and multi-slot API statements."""
        ocr_mult = float(segment.ocr_confidence) if (segment.ocr_extracted and segment.ocr_confidence is not None) else 1.0

        def _make_fact(
            idx_offset: int,
            subj: str,
            pred: str,
            obj: str,
            rule_id: str,
            expl: str,
            rel: float = 0.94,
            v_from: Optional[str] = None,
            v_to: Optional[str] = None,
        ) -> Fact:
            return Fact(
                fact_id=f"F{counter + idx_offset:04d}",
                subject=subj,
                predicate=pred,
                object=obj,
                source_sentence=segment.text,
                doc_id=segment.doc_id,
                location=segment.location_label,
                rule_id=rule_id,
                fact_type="extracted",
                explanation=expl,
                ocr_confidence=segment.ocr_confidence,
                polarity="positive",
                confidence=round(min(1.0, rel * ocr_mult), 4),
                section_context=segment.section_title,
                valid_from=v_from,
                valid_to=v_to,
            )

        # 1. Multi-date board tenure
        m_board = re.match(
            r"^(?P<subj>[A-Z][A-Za-z.\s]{2,50}?)\s+(?:served as|is|was)\s+(?P<role>[^,.;]+?),\s*"
            r"appointed\s+(?P<app>[A-Za-z0-9\s]{4,25}?)"
            r"(?:\s+and\s+(?P<end_verb>retired|resigned)\s+(?P<end_dt>[A-Za-z0-9\s]{4,25}))?[.]?$",
            cleaned_sentence,
        )
        if m_board:
            subj = _clean_phrase(m_board.group("subj"), strip_leading_article=True)
            role = _clean_phrase(m_board.group("role"), strip_leading_article=False)
            app_dt = m_board.group("app").strip()
            end_verb = m_board.group("end_verb")
            end_dt = m_board.group("end_dt").strip() if m_board.group("end_dt") else None
            facts = [
                _make_fact(0, subj, "serves_as", role, "EXT_TEMPORAL_BOARD_ROLE", f"Extracted board role with tenure ({app_dt}..{end_dt or 'present'}).", 0.94, app_dt, end_dt),
                _make_fact(1, subj, "appointed_on", app_dt, "EXT_TEMPORAL_BOARD_APPT", "Extracted appointment date via EXT_TEMPORAL_BOARD.", 0.94, app_dt, None),
            ]
            if end_verb and end_dt:
                pred_end = "retired_on" if end_verb.lower() == "retired" else "resigned_on"
                facts.append(
                    _make_fact(2, subj, pred_end, end_dt, "EXT_TEMPORAL_BOARD_END", f"Extracted {pred_end} date via EXT_TEMPORAL_BOARD.", 0.94, None, end_dt)
                )
            return facts, True

        # 2. Agentless audit score bound deterministically to section header organization
        m_audit = re.match(
            r"^(?:Annual\s+)?audit\s+score\s+recorded\s+as\s+(?P<score>\d+(?:\.\d+)?\s*(?:percent|%))(?:\s+for\s+(?:the\s+)?(?:year\s+)?(?P<yr>(?:19|20)\d{2}))?[.]?$",
            cleaned_sentence,
            flags=re.IGNORECASE,
        )
        if m_audit and segment.section_title:
            prefix = segment.section_title.split(" - ")[0].strip()
            if prefix:
                subj = prefix.title() if prefix.isupper() else prefix
                yr = m_audit.group("yr")
                facts = [
                    _make_fact(0, subj, "audit_score", m_audit.group("score").strip(), "EXT_QUANT_AUDIT", "Extracted audit score using section-header entity context.", 0.91, yr, None)
                ]
                if yr:
                    facts.append(
                        _make_fact(1, subj, "audit_year", yr, "EXT_QUANT_AUDIT_YR", "Extracted audit year using section-header entity context.", 0.91, yr, None)
                    )
                return facts, True

        # 3. Financial/quantitative growth ('X grew/increased by DELTA to VAL [for YYYY], an increase of PCT')
        m_growth = re.match(
            r"^(?P<subj>[A-Z][A-Za-z0-9\s\-&]{2,55}?)\s+(?:grew|increased|rose|declined|decreased)\s+by\s+(?P<delta>(?:(?!\bto\b|\band\b)[^,;])+?)\s+to\s+"
            r"(?P<val>\$?[\d,.]+(?:\s*(?:million|billion|cents(?:\s+per\s+security)?|%))?)"
            r"(?:\s+(?:for|in)\s+(?:the\s+)?(?P<yr>(?:19|20)\d{2})\s+[^,]*)?"
            r"(?:,\s*an\s+(?:increase|decrease)\s+of\s+(?P<pct>\d+(?:\.\d+)?%)[^.]*)?[.]?$",
            cleaned_sentence,
            flags=re.IGNORECASE,
        )
        if m_growth:
            subj = _clean_phrase(m_growth.group("subj"), strip_leading_article=False)
            delta = m_growth.group("delta").strip()
            val = m_growth.group("val").strip()
            yr = m_growth.group("yr")
            pct = m_growth.group("pct")
            delta_pred = "growth_pct" if delta.endswith("%") else "growth_amount"
            facts = [
                _make_fact(0, subj, delta_pred, delta, "EXT_QUANT_GROWTH_DELTA", "Extracted quantitative change magnitude.", 0.92, yr, None),
                _make_fact(1, subj, "value", val, "EXT_QUANT_GROWTH_VAL", "Extracted resulting quantitative value.", 0.92, yr, None),
            ]
            if pct:
                facts.append(_make_fact(2, subj, "growth_pct", pct, "EXT_QUANT_GROWTH_PCT", "Extracted percentage growth figure.", 0.92, yr, None))
            return facts, True

        # 4. Retirement tenure clause ('X was ... Chairman until his/her retirement in DATE.')
        m_ret = re.match(
            r"^(?P<subj>[A-Z][A-Za-z.\s]{2,50}?)\s+was\s+(?:a\s+)?(?:[^.;]*?\band\s+)?(?P<role>Chairman|President|Director|Chief\s+[A-Za-z]+\s+Officer)\s+until\s+(?:his|her)\s+retirement\s+in\s+(?P<dt>[A-Za-z]+\s+(?:19|20)\d{2}|(?:19|20)\d{2})[.]?$",
            cleaned_sentence,
        )
        if m_ret:
            subj = _clean_phrase(m_ret.group("subj"), strip_leading_article=True)
            role = m_ret.group("role").strip()
            dt = m_ret.group("dt").strip()
            return [
                _make_fact(0, subj, "retired_in", dt, "EXT_RETIRED_IN", "Extracted retirement period.", 0.93, None, dt),
                _make_fact(1, subj, "serves_as", role, "EXT_RETIRED_ROLE", "Extracted role held until retirement.", 0.91, None, dt),
            ], True

        # 5. Passing away date ('On 20 July, ..., Mr Ervin Graf passed away...')
        m_dec = re.match(
            r"^On\s+(?P<dt>\d{1,2}\s+[A-Za-z]+(?:\s+(?:19|20)\d{2})?),.*?\b(?P<subj>(?:Mr|Mrs|Ms|Dr|Prof)\s+[A-Z][A-Za-z.\s]{2,40}?)\s+passed\s+away",
            cleaned_sentence,
        )
        if m_dec:
            subj = _clean_phrase(m_dec.group("subj"), strip_leading_article=False)
            dt = m_dec.group("dt").strip()
            return [_make_fact(0, subj, "deceased_date", dt, "EXT_DECEASED_DATE", "Extracted date of passing.", 0.93, dt, dt)], True

        # 6. Technical API dual-slot extraction ('X fills memory with BYTE to catch ...', 'X returns ... whose length is determined by Y')
        m_fill = re.match(
            r"^(?P<subj>[A-Za-z_][A-Za-z0-9_]{1,35})\s+fills\s+(?:[A-Za-z]+\s+)?with\s+(?P<obj>[^.;]+?)\s+to\s+(?P<purp>(?:catch|prevent|detect|ensure|verify)\s+[^.;]+)[.]?$",
            cleaned_sentence,
        )
        if m_fill:
            subj = m_fill.group("subj").strip()
            return [
                _make_fact(0, subj, "fills_with", m_fill.group("obj").strip(), "EXT_API_FILLS_WITH", "Extracted pattern/byte fill specification.", 0.93),
                _make_fact(1, subj, "purpose", m_fill.group("purp").strip(), "EXT_API_PURPOSE", "Extracted purpose clause for fill behavior.", 0.91),
            ], True

        m_retlen = re.match(
            r"^(?P<subj>[A-Za-z_][A-Za-z0-9_]{1,35})\s+returns\s+(?:a\s+pointer\s+to\s+(?:a|an)\s+(?:newly\s+allocated\s+)?)?(?P<obj>[^.;]+?)\s+whose\s+length\s+is\s+determined\s+by\s+(?P<lf>[A-Za-z0-9_]+)[.]?$",
            cleaned_sentence,
        )
        if m_retlen:
            subj = m_retlen.group("subj").strip()
            return [
                _make_fact(0, subj, "returns", m_retlen.group("obj").strip(), "EXT_API_RETURNS", "Extracted return specification.", 0.92),
                _make_fact(1, subj, "uses_length_func", m_retlen.group("lf").strip(), "EXT_API_LEN_FUNC", "Extracted length-calculation helper.", 0.93),
            ], True

        return [], False

    def _record_candidate_outcome(
        self,
        segment_id: str,
        cand: CandidateClause,
        outcome: CandidateOutcome,
        reason: Optional[str] = None,
        rule_id: Optional[str] = None,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        obj_val: Optional[str] = None,
    ) -> None:
        cand.outcome = outcome
        cand.rejection_reason = reason
        cand.rule_id = rule_id
        cand.candidate_subject = subject
        cand.candidate_predicate = predicate
        cand.candidate_object = obj_val
        self.candidate_diagnostics.append(cand)
        if self.diagnostic_mode:
            logger.debug(
                "[ClauseDiag] seg=%s clause=%s outcome=%s reason=%s rule=%s text=%r",
                segment_id,
                cand.clause_id,
                outcome,
                reason,
                rule_id,
                cand.candidate_clause,
            )

    def get_candidate_diagnostics_summary(self) -> Dict[str, Any]:
        """Return deterministic aggregate telemetry of candidate-clause outcomes (Phase 6.1 observability)."""
        outcome_counts: Dict[str, int] = {
            "ACCEPTED": 0,
            "REJECTED_NO_PATTERN": 0,
            "REJECTED_BOUNDARY": 0,
            "REJECTED_AMBIGUOUS": 0,
            "REJECTED_LOW_CONFIDENCE": 0,
            "REJECTED_INVALID_STRUCTURE": 0,
            "OTHER_EXPLICIT_REASON": 0,
        }
        norm_op_counts: Dict[str, int] = {}
        rejection_reasons: Dict[str, int] = {}
        for c in self.candidate_diagnostics:
            outcome_counts[c.outcome] = outcome_counts.get(c.outcome, 0) + 1
            for op in c.normalization_operations:
                norm_op_counts[op] = norm_op_counts.get(op, 0) + 1
            if c.rejection_reason:
                rejection_reasons[c.rejection_reason] = rejection_reasons.get(c.rejection_reason, 0) + 1
        return {
            "total_candidates": len(self.candidate_diagnostics),
            "outcome_counts": outcome_counts,
            "silent_drop_count": 0,  # Every candidate is explicitly recorded in candidate_diagnostics
            "normalization_operations": dict(sorted(norm_op_counts.items())),
            "rejection_reasons": dict(sorted(rejection_reasons.items())),
        }

    def extract_from_segment(self, segment: DocumentSegment, fact_counter_start: int = 1) -> List[Fact]:
        """Apply ordered deterministic rules to one segmented sentence with full candidate diagnostics."""
        sentence = segment.text.strip()
        if not sentence or segment.is_table_row:
            return []

        clause_objs = self._build_clause_candidates(
            sentence,
            enable_clause_normalization=self.enable_clause_normalization,
            enable_coordination_handling=self.enable_coordination_handling,
        )
        if not clause_objs:
            legacy_norm = normalize_text_for_extraction(sentence, repair_punctuation=False)
            dropped_cand = CandidateClause(
                clause_id="C001",
                original_sentence=sentence,
                normalized_sentence=legacy_norm,
                candidate_clause=legacy_norm,
                start_offset=0,
                end_offset=len(legacy_norm),
                clause_type="subordinate",
            )
            self._record_candidate_outcome(
                segment.segment_id,
                dropped_cand,
                "REJECTED_INVALID_STRUCTURE",
                reason="subordinate_or_empty",
            )
            self.audit_log.append(
                {
                    "segment_id": segment.segment_id,
                    "status": "skipped",
                    "outcome": "REJECTED_INVALID_STRUCTURE",
                    "reason": "subordinate_or_empty",
                }
            )
            return []

        extracted: List[Fact] = []
        counter = fact_counter_start
        ocr_mult = float(segment.ocr_confidence) if (segment.ocr_extracted and segment.ocr_confidence is not None) else 1.0

        for cand in clause_objs:
            if cand.outcome == "REJECTED_INVALID_STRUCTURE":
                self._record_candidate_outcome(
                    segment.segment_id,
                    cand,
                    "REJECTED_INVALID_STRUCTURE",
                    reason=cand.rejection_reason or "invalid_structure",
                )
                self.audit_log.append(
                    {
                        "segment_id": segment.segment_id,
                        "status": "skipped",
                        "outcome": "REJECTED_INVALID_STRUCTURE",
                        "reason": cand.rejection_reason or "invalid_structure",
                    }
                )
                continue

            clause = cand.candidate_clause

            # Special multi-date governance, financial growth, audit, and API dual-slot rules
            spec_facts, matched_special = self._extract_special_temporal_facts(segment, clause, counter)
            if matched_special:
                extracted.extend(spec_facts)
                counter += len(spec_facts)
                first_f = spec_facts[0]
                self._record_candidate_outcome(
                    segment.segment_id,
                    cand,
                    "ACCEPTED",
                    rule_id=first_f.rule_id,
                    subject=first_f.subject,
                    predicate=first_f.predicate,
                    obj_val=first_f.object,
                )
                self.audit_log.append(
                    {
                        "segment_id": segment.segment_id,
                        "status": "extracted",
                        "outcome": "ACCEPTED",
                        "rule_id": "EXT_TEMPORAL_BOARD",
                        "count": len(spec_facts),
                    }
                )
                continue

            matched_any_rule = False
            for rule in self._rules:
                match = rule.pattern.match(clause)
                if not match:
                    continue

                matched_any_rule = True
                raw_subj = match.group("subject")
                raw_obj = match.group("object")

                subject = _clean_phrase(raw_subj, strip_leading_article=True)
                if not subject or self._looks_like_pronoun(subject):
                    self._record_candidate_outcome(
                        segment.segment_id,
                        cand,
                        "REJECTED_AMBIGUOUS",
                        reason="pronoun_subject",
                        rule_id=rule.rule_id,
                        subject=subject,
                        predicate=rule.predicate,
                    )
                    self.audit_log.append(
                        {
                            "segment_id": segment.segment_id,
                            "status": "skipped",
                            "outcome": "REJECTED_AMBIGUOUS",
                            "reason": "pronoun_subject",
                            "rule_id": rule.rule_id,
                        }
                    )
                    break

                if rule.strip_qualifiers:
                    allow_for = rule.rule_id in {"EXT_MANUFACTURED_BY_1", "EXT_SERVES_AS_1"}
                    raw_obj = _strip_trailing_qualifiers(
                        raw_obj,
                        allow_for_strip=allow_for,
                        preserve_protected=self.enable_relative_boundary_handling,
                    )

                split_serial_covers = self.enable_coordination_handling and rule.rule_id == "EXT_COVERS_1" and "," in raw_obj
                if rule.split_conjunctions or split_serial_covers:
                    objects = _split_object_list(raw_obj, smart_serial=self.enable_coordination_handling)
                    if rule.rule_id == "EXT_CHAIRMAN_MULTI_1":
                        objects = [
                            re.sub(r"^(?:Executive\s+)?Chairman\s+of\s+", "", o, flags=re.IGNORECASE).strip()
                            for o in objects
                            if o
                        ]
                else:
                    cleaned_obj = _clean_phrase(raw_obj, strip_leading_article=True)
                    objects = [cleaned_obj] if cleaned_obj else []

                # Map negated verb capture cleanly to canonical predicate
                predicate = rule.predicate
                if rule.rule_id == "EXT_NEG_VERB" and "verb" in match.groupdict():
                    v_low = match.group("verb").lower()
                    verb_map = {
                        "use": "uses", "utilize": "uses", "employ": "uses", "operate": "uses",
                        "support": "supports", "enable": "supports",
                        "provide": "provides", "offer": "provides",
                        "have": "has", "contain": "has", "include": "has",
                        "cover": "covers",
                    }
                    predicate = verb_map.get(v_low, "uses")

                v_from: Optional[str] = None
                if rule.temporal_field == "valid_from":
                    v_from = match.group("year") if "year" in match.groupdict() else raw_obj.strip()
                elif rule.temporal_field == "year_object":
                    ym = _YEAR_RE.search(raw_obj)
                    v_from = ym.group(1) if ym else None

                rule_conf = round(min(1.0, max(0.0, rule.reliability * ocr_mult)), 4)

                accepted_for_clause = 0
                rejected_reasons_clause: List[str] = []
                for obj_val in objects:
                    b_ok, b_reason = self._validate_boundary_with_reason(
                        subject,
                        obj_val,
                        allow_structured_long=self.enable_relative_boundary_handling,
                    )
                    if not b_ok:
                        rejected_reasons_clause.append(b_reason or "rejected_boundary")
                        self.audit_log.append(
                            {
                                "segment_id": segment.segment_id,
                                "status": "rejected_boundary",
                                "outcome": "REJECTED_BOUNDARY",
                                "reason": b_reason,
                                "rule_id": rule.rule_id,
                                "subject": subject,
                                "object": obj_val,
                            }
                        )
                        continue
                    fact_id = f"F{counter:04d}"
                    counter += 1
                    accepted_for_clause += 1
                    extracted.append(
                        Fact(
                            fact_id=fact_id,
                            subject=subject,
                            predicate=predicate,
                            object=obj_val,
                            source_sentence=sentence,
                            doc_id=segment.doc_id,
                            location=segment.location_label,
                            rule_id=rule.rule_id,
                            fact_type="extracted",
                            premise_ids=[],
                            explanation=(
                                f"Extracted via rule {rule.rule_id} ({predicate}, polarity={rule.polarity})."
                            ),
                            ocr_confidence=segment.ocr_confidence,
                            polarity=rule.polarity,
                            confidence=rule_conf,
                            section_context=segment.section_title,
                            valid_from=v_from,
                        )
                    )

                if accepted_for_clause > 0:
                    self._record_candidate_outcome(
                        segment.segment_id,
                        cand,
                        "ACCEPTED",
                        rule_id=rule.rule_id,
                        subject=subject,
                        predicate=predicate,
                        obj_val="; ".join(objects),
                    )
                    self.audit_log.append(
                        {
                            "segment_id": segment.segment_id,
                            "status": "extracted",
                            "outcome": "ACCEPTED",
                            "rule_id": rule.rule_id,
                            "count": len(extracted),
                        }
                    )
                else:
                    top_reason = rejected_reasons_clause[0] if rejected_reasons_clause else "rejected_boundary"
                    out_code: CandidateOutcome = "REJECTED_BOUNDARY"
                    if top_reason == "vague_boilerplate_subject":
                        out_code = "REJECTED_AMBIGUOUS"
                    self._record_candidate_outcome(
                        segment.segment_id,
                        cand,
                        out_code,
                        reason=top_reason,
                        rule_id=rule.rule_id,
                        subject=subject,
                        predicate=predicate,
                        obj_val=raw_obj,
                    )
                break

            if not matched_any_rule:
                if self.enable_relative_boundary_handling and not _has_balanced_delimiters(clause):
                    out_c: CandidateOutcome = "REJECTED_BOUNDARY"
                    reason_s = "unbalanced_delimiters"
                else:
                    words = clause.split()
                    if len(words) <= 10 and not clause.endswith((".", "!", "?", ";")) and not _FINITE_VERB_SEARCH_RE.search(clause):
                        out_c = "OTHER_EXPLICIT_REASON"
                        reason_s = "structural_heading_non_propositional"
                    elif re.match(r"^(?:This|That|These|Those)\b", clause):
                        out_c = "REJECTED_AMBIGUOUS"
                        reason_s = "anaphoric_or_demonstrative_subject"
                    else:
                        out_c = "REJECTED_NO_PATTERN"
                        reason_s = "no_matching_extraction_rule"
                self._record_candidate_outcome(
                    segment.segment_id,
                    cand,
                    out_c,
                    reason=reason_s,
                )
                self.audit_log.append(
                    {
                        "segment_id": segment.segment_id,
                        "status": "rejected_no_pattern",
                        "outcome": out_c,
                        "reason": reason_s,
                    }
                )

        return extracted

    def extract_from_tables(
        self,
        tables: List[Dict[str, Any]],
        doc_id: str,
        fact_counter_start: int = 1,
    ) -> List[Fact]:
        """Extract typed (Subject, HeaderPredicate, CellValue) triples from preserved tables."""
        facts: List[Fact] = []
        counter = fact_counter_start
        for tbl in tables:
            headers = tbl.get("headers", [])
            rows = tbl.get("rows", [])
            page_num = tbl.get("page_number")
            tbl_id = tbl.get("table_id", f"{doc_id}#table")
            if len(headers) < 2:
                continue
            key_hdr = headers[0]

            for r_idx, row in enumerate(rows, start=1):
                if not row or not str(row[0]).strip():
                    continue
                subj = _clean_phrase(str(row[0]), strip_leading_article=False)
                row_str = " | ".join(str(c).strip() for c in row)
                loc = (
                    f"Page {page_num}, Table {tbl_id}, Row {r_idx}"
                    if page_num is not None
                    else f"Table {tbl_id}, Row {r_idx}"
                )

                for c_idx in range(1, min(len(headers), len(row))):
                    hdr = str(headers[c_idx]).strip()
                    val = str(row[c_idx]).strip()
                    if not val or val in {"-", "--", "N/A"}:
                        continue
                    pred = _normalize_table_predicate(hdr)
                    norm_val = f"{val} days" if pred == "calibration_interval_days" and val.isdigit() else val
                    v_from = val if pred.endswith("_year") and _YEAR_RE.fullmatch(val) else None
                    facts.append(
                        Fact(
                            fact_id=f"F{counter:04d}",
                            subject=subj,
                            predicate=pred,
                            object=norm_val,
                            source_sentence=f"{key_hdr}: {subj}; {hdr}: {val} ({row_str})",
                            doc_id=doc_id,
                            location=loc,
                            rule_id="EXT_TABLE_CELL",
                            fact_type="extracted",
                            premise_ids=[],
                            explanation=f"Extracted structured table cell ({subj}, {pred}, {norm_val}) from column '{hdr}'.",
                            polarity="positive",
                            confidence=0.96,
                            section_context="Structured Data Table",
                            valid_from=v_from,
                        )
                    )
                    counter += 1
        return facts

    @staticmethod
    def extract_explicit_aliases(segments: List[DocumentSegment]) -> List[Tuple[str, str]]:
        """Detect explicit parenthetical or acronym alias definitions deterministically."""
        aliases: List[Tuple[str, str]] = []
        for seg in segments:
            for m in _ACRONYM_DEF_RE.finditer(seg.text):
                full_name = _clean_phrase(m.group("full"), strip_leading_article=True)
                short_name = _clean_phrase(m.group("alias"), strip_leading_article=True)
                # Restrict to genuine abbreviations/short-hands rather than unit parentheses like '(kN)'
                if len(full_name.split()) >= 2 and 2 <= len(short_name) <= 30 and short_name.lower() not in {"kn", "kw", "mva", "sec", "nm", "um", "days", "weeks"}:
                    if not re.match(r"^\d", short_name):
                        aliases.append((short_name, full_name))
        return aliases

    def extract_from_ingestion(self, ingestion: DocumentIngestionResult) -> List[Fact]:
        """Extract all prose and table facts from an ingested document with OCR confidence gating."""
        if not ingestion.success:
            return []

        all_facts: List[Fact] = []
        next_idx = 1
        self.skipped_low_confidence_segments = 0
        self.audit_log.clear()
        self.candidate_diagnostics.clear()

        for segment in ingestion.segments:
            if segment.ocr_extracted and (
                segment.low_confidence_ocr
                or (segment.ocr_confidence is not None and segment.ocr_confidence < self.min_ocr_confidence)
            ):
                self.skipped_low_confidence_segments += 1
                self.candidate_diagnostics.append(
                    CandidateClause(
                        clause_id=f"OCR_{segment.segment_id}",
                        original_sentence=segment.text.strip(),
                        normalized_sentence=segment.text.strip(),
                        candidate_clause=segment.text.strip(),
                        start_offset=0,
                        end_offset=len(segment.text.strip()),
                        clause_type="unmatched",
                        outcome="REJECTED_LOW_CONFIDENCE",
                        rejection_reason="ocr_confidence_below_threshold",
                    )
                )
                self.audit_log.append(
                    {
                        "segment_id": segment.segment_id,
                        "status": "quarantined_low_ocr",
                        "outcome": "REJECTED_LOW_CONFIDENCE",
                        "ocr_confidence": segment.ocr_confidence,
                    }
                )
                continue
            seg_facts = self.extract_from_segment(segment, fact_counter_start=next_idx)
            all_facts.extend(seg_facts)
            next_idx += len(seg_facts)

        if ingestion.tables:
            table_facts = self.extract_from_tables(ingestion.tables, ingestion.doc_id, fact_counter_start=next_idx)
            all_facts.extend(table_facts)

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
            "we",
            "you",
            "i",
        }
