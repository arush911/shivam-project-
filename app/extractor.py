"""Deterministic rule-based information extraction module (Phase 4 Upgraded).

Uses an ordered, extensible registry of explicit deterministic grammar & regex rules,
Unicode/punctuation/OCR normalization, boundary-safe clause handling, explicit positive vs.
negative polarity tracking, temporal/quantitative extraction, structured table row extraction,
rule reliability & evidence confidence scoring, and audit logging.

No NLP libraries, POS taggers, statistical models, or embeddings are used.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Pattern, Tuple

from app.models import DocumentIngestionResult, DocumentSegment, Fact, Polarity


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


def normalize_text_for_extraction(text: str) -> str:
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
    norm = re.sub(r"^[•·\-\*\|]+\s+", "", norm.strip())
    norm = re.sub(r"\s+", " ", norm).strip()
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


def _strip_trailing_qualifiers(raw_obj: str, allow_for_strip: bool = False) -> str:
    out = raw_obj.strip()
    for pat in _QUALIFIER_PATTERNS:
        out = pat.sub("", out).strip()
    if allow_for_strip:
        out = _FOR_TARGET_QUALIFIER.sub("", out).strip()
    return out


def _split_object_list(obj_text: str) -> List[str]:
    """Deterministically split conjunctive noun lists like 'A, B, and C'."""
    normalized = re.sub(r",\s+and\s+", ", ", obj_text, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+and\s+", ", ", normalized, flags=re.IGNORECASE)
    parts = [p.strip() for p in normalized.split(",")]
    return [_clean_phrase(p, strip_leading_article=True) for p in parts if _clean_phrase(p)]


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

# Deterministic coordinated main-verb clause splitter (avoids splitting object noun lists)
_COORD_VERB_CLAUSE_RE = re.compile(
    r"^(?P<subj>(?:[A-Z][A-Za-z0-9\s\-&'.()]{1,75}|[a-z][a-z0-9_]{1,35}))\s+"
    r"(?P<clause1>(?:is|are|was|were|has|have|maintains|operates|achieved|processes|employs|started|worked|joined|allocates)\s+[^,;]+?)"
    r",?\s+and\s+"
    r"(?P<clause2>(?:is|are|was|were|has|have|maintains|operates|achieved|processes|employs|provides|supports|uses|retired|resigned|is\s+part\s+of|now\s+is|zeroes)\s+.+)$",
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
        "Complex multi-clause prose outside coordinated main-verb clauses is skipped to avoid hallucinated objects.",
        "Low-confidence OCR segments (< min_ocr_confidence) are quarantined instead of emitting unverified triples.",
    ]

    def __init__(self, min_ocr_confidence: float = 0.55) -> None:
        self._rules: List[ExtractionRule] = []
        self.min_ocr_confidence = min_ocr_confidence
        self.skipped_low_confidence_segments: int = 0
        self.audit_log: List[Dict[str, Any]] = []
        self._register_default_rules()

    def _register_default_rules(self) -> None:
        subj = r"(?P<subject>[A-Za-z0-9][A-Za-z0-9\s\-&'()./]{1,85}?)"
        obj = r"(?P<object>[A-Za-z0-9$][A-Za-z0-9\s\-&'()/,.:$%]{1,140}?)"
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
    def _prepare_candidate_clauses(sentence: str) -> List[str]:
        """Normalize sentence and deterministically split coordinated main-verb clauses."""
        cleaned = normalize_text_for_extraction(sentence)
        cleaned = re.sub(
            r"^(?:additionally|moreover|furthermore|in\s+addition|specifically|notably),\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if not cleaned or _SUBORD_OPENER_RE.match(cleaned):
            return []

        m_coord = _COORD_VERB_CLAUSE_RE.match(cleaned)
        if m_coord:
            subj = m_coord.group("subj").strip()
            c1 = m_coord.group("clause1").strip()
            c2 = re.sub(r"^now\s+", "", m_coord.group("clause2").strip(), flags=re.IGNORECASE)
            return [f"{subj} {c1}", f"{subj} {c2}"]

        # Split independent coordinated financial growth clauses ('A increased by X to Y and B increased by Z to W')
        m_fin_coord = re.match(
            r"^(?P<c1>.+?\b(?:grew|increased|rose|declined|decreased)\s+by\s+[^,;]+?\s+to\s+\$?[\d,.]+(?:\s*(?:million|billion|cents(?:\s+per\s+security)?|%))?)"
            r"\s+and\s+(?P<c2>.+?\b(?:grew|increased|rose|declined|decreased)\s+by\s+.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_fin_coord:
            c1 = m_fin_coord.group("c1").strip()
            c2 = m_fin_coord.group("c2").strip()
            return [c1, c2[0].upper() + c2[1:] if c2 else c2]

        return [cleaned]

    @staticmethod
    def _is_boundary_safe(subject: str, obj_val: str) -> bool:
        """Reject runaway clauses, unbalanced relative pronouns, or overly vague pronouns."""
        if not subject or not obj_val:
            return False
        s_words = subject.split()
        o_words = obj_val.split()
        if len(s_words) > 10 or len(o_words) > 15:
            return False
        if subject.lower() == obj_val.lower():
            return False
        if re.search(r"^(?:not|never)\b", obj_val.lower()):
            return False
        if re.search(r"^(?:which|whose)\b", obj_val.lower()):
            return False
        # Reject OCR-merged banner prefixes or embedded finite verbs inside captured subjects
        if re.match(r"^[A-Z]{2,}(?:\s+[A-Z0-9\-&]+){2,}\s+[A-Z][a-z]+", subject):
            return False
        if re.search(
            r"\b(?:is|are|was|were|uses|supports|provides|has|have|maintains|requires)\b",
            subject.lower(),
        ):
            return False
        if subject.lower() in {"all suppliers", "each substation", "this ledger", "this model"}:
            return False
        return True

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

    def extract_from_segment(self, segment: DocumentSegment, fact_counter_start: int = 1) -> List[Fact]:
        """Apply ordered deterministic rules to one segmented sentence."""
        sentence = segment.text.strip()
        if not sentence or segment.is_table_row:
            return []

        clauses = self._prepare_candidate_clauses(sentence)
        if not clauses:
            self.audit_log.append(
                {"segment_id": segment.segment_id, "status": "skipped", "reason": "subordinate_or_empty"}
            )
            return []

        extracted: List[Fact] = []
        counter = fact_counter_start
        ocr_mult = float(segment.ocr_confidence) if (segment.ocr_extracted and segment.ocr_confidence is not None) else 1.0

        for clause in clauses:
            # Special multi-date governance pattern
            spec_facts, matched_special = self._extract_special_temporal_facts(segment, clause, counter)
            if matched_special:
                extracted.extend(spec_facts)
                counter += len(spec_facts)
                self.audit_log.append(
                    {"segment_id": segment.segment_id, "status": "extracted", "rule_id": "EXT_TEMPORAL_BOARD", "count": len(spec_facts)}
                )
                continue

            for rule in self._rules:
                match = rule.pattern.match(clause)
                if not match:
                    continue

                raw_subj = match.group("subject")
                raw_obj = match.group("object")

                subject = _clean_phrase(raw_subj, strip_leading_article=True)
                if not subject or self._looks_like_pronoun(subject):
                    self.audit_log.append(
                        {"segment_id": segment.segment_id, "status": "skipped", "reason": "pronoun_subject"}
                    )
                    break

                if rule.strip_qualifiers:
                    allow_for = rule.rule_id in {"EXT_MANUFACTURED_BY_1", "EXT_SERVES_AS_1"}
                    raw_obj = _strip_trailing_qualifiers(raw_obj, allow_for_strip=allow_for)

                if rule.split_conjunctions:
                    objects = _split_object_list(raw_obj)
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

                for obj_val in objects:
                    if not self._is_boundary_safe(subject, obj_val):
                        self.audit_log.append(
                            {
                                "segment_id": segment.segment_id,
                                "status": "rejected_boundary",
                                "rule_id": rule.rule_id,
                                "subject": subject,
                                "object": obj_val,
                            }
                        )
                        continue
                    fact_id = f"F{counter:04d}"
                    counter += 1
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
                self.audit_log.append(
                    {"segment_id": segment.segment_id, "status": "extracted", "rule_id": rule.rule_id, "count": len(extracted)}
                )
                break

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

        for segment in ingestion.segments:
            if segment.ocr_extracted and (
                segment.low_confidence_ocr
                or (segment.ocr_confidence is not None and segment.ocr_confidence < self.min_ocr_confidence)
            ):
                self.skipped_low_confidence_segments += 1
                self.audit_log.append(
                    {
                        "segment_id": segment.segment_id,
                        "status": "quarantined_low_ocr",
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
