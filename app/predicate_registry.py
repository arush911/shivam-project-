"""Central, inspectable deterministic predicate normalization registry (Phase 5).

Defines canonical predicates, strictly partitioned synonym families, and
controlled attribute/question cue mappings with zero NLP/embeddings.

Explicit boundary guarantees:
  - `supplied_by` / `vendor` / `supplier` is NEVER equated with `created_by`.
  - `owned_by` is NEVER equated with `managed_by`.
  - `inpatient_beds` <-> `has_quantity` expansion is allowed ONLY when the query
    or quantity expression explicitly matches inpatient-bed scope.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class PredicateSpec:
    """Definition of one canonical symbolic predicate and its safe synonym family."""

    canonical_id: str
    label: str
    value_type: str  # entity | text | location | year | date | quantity | role | boolean
    synonyms: Tuple[str, ...] = ()
    cues: Tuple[str, ...] = ()
    inverse_predicates: Tuple[str, ...] = ()
    scoped_aliases: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    description: str = ""


_SPECS: Tuple[PredicateSpec, ...] = (
    PredicateSpec(
        "stands_for",
        "Acronym Expansion / Full Form",
        "text",
        synonyms=("full_form_of", "expands_to", "acronym_expansion"),
        cues=("stand for", "stands for", "full form", "acronym", "abbreviation", "meant by"),
        description="Explicitly extracted expansion or full form of an acronym or abbreviation.",
    ),
    PredicateSpec(
        "benefits",
        "Documented Benefits",
        "text",
        synonyms=("advantage", "advantages"),
        cues=("benefit", "benefits", "advantage", "advantages"),
        description="Explicitly documented benefits or advantages of a program or system.",
    ),
    PredicateSpec(
        "is_a",
        "Taxonomic Class / Definition",
        "entity",
        synonyms=("type_of", "instance_of", "classification"),
        cues=("type", "kind", "category", "classification", "class"),
        description="Class membership or definition (X is a Y).",
    ),
    PredicateSpec(
        "located_in",
        "Spatial Location",
        "location",
        synonyms=("city", "situated_in", "based_in", "headquartered_in"),
        cues=("location", "city", "located", "situated", "based", "headquartered", "place"),
        description="Geographical location without confusing containment hierarchy.",
    ),
    PredicateSpec(
        "is_part_of",
        "Component / Organizational Membership",
        "entity",
        synonyms=("part_of", "belongs_to", "member_of"),
        cues=("part of", "belongs to", "division", "center", "parent organization"),
        inverse_predicates=("has",),
        description="Part-whole containment (X is part of Y).",
    ),
    PredicateSpec(
        "has",
        "Has / Contains Component",
        "entity",
        synonyms=("contains", "includes"),
        cues=("have", "contain", "include", "comprise", "subdivision", "subunits"),
        inverse_predicates=("is_part_of",),
        description="Whole-part ownership or containment.",
    ),
    PredicateSpec(
        "uses",
        "Uses System / Instrument",
        "entity",
        synonyms=("utilizes", "operates_instrument"),
        cues=("use", "utilize", "operate", "rely on", "equipment", "instrument", "tool", "used by", "indirectly used", "indirectly use"),
        description="Operational usage of hardware, software, or protocols.",
    ),
    PredicateSpec(
        "used_for",
        "Functional Purpose / Application",
        "text",
        synonyms=("application",),
        cues=("used for", "used in", "purpose", "application", "function"),
        description="Functional task an equipment item performs.",
    ),
    PredicateSpec(
        "supports",
        "Supports Capability / Process",
        "entity",
        synonyms=("enables",),
        cues=("support", "enable", "assist", "capability"),
        description="Workflow or domain capability supported.",
    ),
    PredicateSpec(
        "provides",
        "Provides Service / Output",
        "entity",
        synonyms=("offers", "delivers"),
        cues=("provide", "offer", "deliver", "service", "opportunity", "opportunities"),
        description="Output or service delivered by an entity.",
    ),
    PredicateSpec(
        "covers",
        "Scope Coverage",
        "text",
        synonyms=("covers_courses", "covers_products"),
        cues=("cover", "courses", "products", "scope"),
        description="Training or procurement scope covered by a lot or package.",
    ),
    PredicateSpec(
        "created_by",
        "Creator / Author",
        "entity",
        synonyms=("developed_by", "authored_by", "designed_by"),
        cues=("created", "creator", "author", "authored", "developed", "designed", "built", "architect"),
        description="Original inventor, author, or architect (strictly distinct from supplier/vendor).",
    ),
    PredicateSpec(
        "supplied_by",
        "Vendor / Supplier",
        "entity",
        synonyms=("vendor", "supplier"),
        cues=("vendor provides", "vendor supplies", "vendor", "supplier", "supplied", "supplies", "manufactured", "manufactures", "manufacturer"),
        description="Commercial supplier or vendor (strictly distinct from created_by).",
    ),
    PredicateSpec(
        "owned_by",
        "Legal Owner",
        "entity",
        synonyms=(),
        cues=("owner", "owned by", "owns"),
        description="Ownership attribution (strictly distinct from managed_by).",
    ),
    PredicateSpec(
        "managed_by",
        "Operational Manager",
        "entity",
        synonyms=(),
        cues=("manager", "managed by", "manages", "administered by"),
        description="Administrative/operational management (strictly distinct from owned_by).",
    ),
    PredicateSpec(
        "serves_as",
        "Leadership Role / Position",
        "role",
        synonyms=("role",),
        cues=("role", "position", "title", "serves as", "served as", "hold", "holds", "executive role"),
        description="Board, medical, or executive role held by an individual.",
    ),
    PredicateSpec(
        "affiliated_with",
        "Institutional Affiliation",
        "entity",
        synonyms=("affiliation", "department"),
        cues=("affiliated with", "affiliation", "department of", "faculty of"),
        description="Committee, department, or institution with which an individual is affiliated.",
    ),
    PredicateSpec(
        "chairman_of",
        "Chairpersonship",
        "entity",
        synonyms=(),
        cues=("chairman", "chairperson", "chair of"),
        description="Organization(s) chaired by a director.",
    ),
    PredicateSpec(
        "ceo_of",
        "Chief Executive Leadership",
        "entity",
        synonyms=(),
        cues=("ceo", "chief executive", "managing partner"),
        description="Organization led as CEO or Managing Partner.",
    ),
    PredicateSpec(
        "founded_in",
        "Founding Year",
        "year",
        synonyms=("established_in",),
        cues=("founded", "established", "chartered", "founding year"),
        description="Year the organization was established.",
    ),
    PredicateSpec(
        "certified_in",
        "Certification / Accreditation Year",
        "year",
        synonyms=("recognized_in", "accredited_in"),
        cues=("certified", "certification", "accredited", "accreditation", "recognized", "iso"),
        description="Year formal certification or accreditation was granted.",
    ),
    PredicateSpec(
        "adopted_protocol",
        "Adopted Technical Standard",
        "text",
        synonyms=("adopted_protocol_in",),
        cues=("adopted", "protocol", "standard", "iec"),
        description="Protocol or standard adopted and year metadata.",
    ),
    PredicateSpec(
        "appointed_on",
        "Board Appointment Date",
        "date",
        synonyms=(),
        cues=("appointed", "appointment date", "when was appointed"),
        description="Date an official or director was appointed.",
    ),
    PredicateSpec(
        "retired_on",
        "Retirement Date",
        "date",
        synonyms=("retired_in",),
        cues=("retired", "retirement", "retirement date"),
        description="Date an official retired.",
    ),
    PredicateSpec(
        "resigned_on",
        "Resignation Date",
        "date",
        synonyms=(),
        cues=("resigned", "resignation"),
        description="Date an official resigned.",
    ),
    PredicateSpec(
        "joined_in",
        "Organization Join Year",
        "year",
        synonyms=(),
        cues=("joined", "join year"),
        description="Year a person joined a firm.",
    ),
    PredicateSpec(
        "deceased_date",
        "Date of Passing",
        "date",
        synonyms=(),
        cues=("passed away", "died", "deceased"),
        description="Recorded date of passing.",
    ),
    PredicateSpec(
        "inpatient_beds",
        "Inpatient Bed Count",
        "quantity",
        synonyms=(),
        cues=("inpatient beds", "bed capacity", "beds"),
        scoped_aliases={"bed": ("has_quantity",), "beds": ("has_quantity",), "inpatient": ("has_quantity",)},
        description="Hospital inpatient bed capacity.",
    ),
    PredicateSpec(
        "calibration_interval_days",
        "Calibration / Inspection Interval (Days)",
        "quantity",
        synonyms=("inspection_interval_days", "inspection_interval"),
        cues=("calibration interval", "calibrated", "inspection interval", "days"),
        description="Preventive calibration or inspection interval in days.",
    ),
    PredicateSpec(
        "uptime_sla",
        "Uptime SLA",
        "quantity",
        synonyms=(),
        cues=("uptime sla", "uptime", "sla", "availability"),
        description="Service-level availability percentage.",
    ),
    PredicateSpec(
        "peak_capacity",
        "Peak Capacity",
        "quantity",
        synonyms=(),
        cues=("peak capacity", "dispatch capacity", "mw"),
        description="Peak operational capacity.",
    ),
    PredicateSpec(
        "reserve_ratio",
        "Statutory Reserve Ratio",
        "quantity",
        synonyms=(),
        cues=("reserve ratio", "statutory reserve"),
        description="Required reserve ratio percentage.",
    ),
    PredicateSpec(
        "settlement_latency",
        "Settlement Latency",
        "quantity",
        synonyms=(),
        cues=("settlement latency", "latency"),
        description="Transaction settlement latency metric.",
    ),
    PredicateSpec(
        "daily_transactions",
        "Daily Transaction Volume",
        "quantity",
        synonyms=(),
        cues=("transactions per day", "daily transactions", "transaction volume"),
        description="Transactions processed per day.",
    ),
    PredicateSpec(
        "engineer_count",
        "Engineer Headcount",
        "quantity",
        synonyms=(),
        cues=("engineers", "engineer count", "robotics engineers"),
        description="Engineering staff count.",
    ),
    PredicateSpec(
        "deep_water_berths",
        "Deep-Water Berths Count",
        "quantity",
        synonyms=(),
        cues=("berths", "deep-water berths"),
        description="Number of deep-water berths operated.",
    ),
    PredicateSpec(
        "audit_score",
        "Audit Score",
        "quantity",
        synonyms=(),
        cues=("audit score", "score"),
        description="Recorded compliance or clinical audit score.",
    ),
    PredicateSpec(
        "audit_year",
        "Audit Year",
        "year",
        synonyms=(),
        cues=("audit year", "year does the annual audit score"),
        description="Year associated with an audit record.",
    ),
    PredicateSpec(
        "growth_amount",
        "Monetary Growth Amount",
        "quantity",
        synonyms=(),
        cues=("by what amount", "growth amount"),
        description="Absolute financial increase or change.",
    ),
    PredicateSpec(
        "growth_pct",
        "Percentage Growth",
        "quantity",
        synonyms=(),
        cues=("by what percentage", "percentage increase", "percent increase"),
        description="Relative percentage change.",
    ),
    PredicateSpec(
        "value",
        "Reported Financial / Quantitative Value",
        "quantity",
        synonyms=(),
        cues=("reach", "what was", "to what amount", "value"),
        description="Reported numeric value or price.",
    ),
    PredicateSpec(
        "assigned_lab",
        "Assigned Laboratory / Center",
        "entity",
        synonyms=(),
        cues=("assigned to", "assigned lab", "which lab"),
        description="Laboratory assigned an instrument.",
    ),
    PredicateSpec(
        "test_facility",
        "Test Facility / Testbed",
        "entity",
        synonyms=("target_testbed",),
        cues=("test facility", "testbed", "tested at", "targeted for"),
        description="Target propulsion or hardware test facility.",
    ),
    PredicateSpec(
        "power_kw",
        "Power Consumption (kW)",
        "quantity",
        synonyms=(),
        cues=("power consumption", "power", "kw"),
        description="Power rating in kilowatts.",
    ),
    PredicateSpec(
        "installed_year",
        "Installation Year",
        "year",
        synonyms=("commissioned_year",),
        cues=("installed", "installation year", "commissioned"),
        description="Year equipment or substation was installed/commissioned.",
    ),
    PredicateSpec(
        "test_year",
        "Test Year",
        "year",
        synonyms=("qualification_year",),
        cues=("tested", "test year", "qualified", "qualification year"),
        description="Year of testing or qualification.",
    ),
    PredicateSpec(
        "propellant",
        "Propellant Type",
        "text",
        synonyms=(),
        cues=("propellant",),
        description="Engine propellant chemistry.",
    ),
    PredicateSpec(
        "thrust_kn",
        "Thrust (kN)",
        "quantity",
        synonyms=(),
        cues=("thrust", "kn"),
        description="Engine thrust output in kilonewtons.",
    ),
    PredicateSpec(
        "isp_sec",
        "Specific Impulse (sec)",
        "quantity",
        synonyms=(),
        cues=("specific impulse", "isp"),
        description="Propulsion specific impulse in seconds.",
    ),
    PredicateSpec(
        "alloy_grade",
        "Alloy / Material Grade",
        "text",
        synonyms=(),
        cues=("alloy", "alloy grade", "material grade"),
        description="Component metallurgical or ceramic grade.",
    ),
    PredicateSpec(
        "lead_time_weeks",
        "Procurement Lead Time (Weeks)",
        "quantity",
        synonyms=(),
        cues=("lead time", "weeks"),
        description="Supply lead time in weeks.",
    ),
    PredicateSpec(
        "experience_years",
        "Years of Experience",
        "quantity",
        synonyms=(),
        cues=("years of experience", "experience"),
        description="Recorded professional experience duration.",
    ),
    PredicateSpec(
        "visiting_lecturer_at",
        "Visiting Lecturer Affiliation",
        "entity",
        synonyms=(),
        cues=("visiting lecturer", "lecturer at"),
        description="Academic visiting-lecturer institution.",
    ),
    PredicateSpec(
        "permits",
        "Permitted / Prohibited Activity",
        "text",
        synonyms=(),
        cues=("permitted", "allowed", "allow", "permit"),
        description="Explicitly permitted or negated-permitted action.",
    ),
    PredicateSpec(
        "prohibits",
        "Prohibited Activity",
        "text",
        synonyms=(),
        cues=("prohibit", "prohibits", "forbidden", "banned"),
        description="Explicit prohibition rule.",
    ),
    PredicateSpec(
        "interfaces_with",
        "C / API Interface Target",
        "entity",
        synonyms=(),
        cues=("interface with", "interfaces with", "interface to"),
        description="Underlying library or system function wrapped by API routine.",
    ),
    PredicateSpec(
        "fills_with",
        "Memory Fill Pattern",
        "text",
        synonyms=(),
        cues=("fill memory with", "byte pattern", "fills with"),
        description="Fill pattern used during memory initialization.",
    ),
    PredicateSpec(
        "purpose",
        "Design Purpose",
        "text",
        synonyms=(),
        cues=("why does", "purpose"),
        description="Intended operational purpose of a routine or device.",
    ),
    PredicateSpec(
        "allocates",
        "Memory / Resource Allocation",
        "text",
        synonyms=(),
        cues=("allocate", "allocates", "allocation behavior"),
        description="Allocation semantics.",
    ),
    PredicateSpec(
        "zeroes_with",
        "Zero-Initialization Helper",
        "entity",
        synonyms=(),
        cues=("initialize allocated memory", "zeroes", "zeroed memory"),
        description="Zero-initialization routine.",
    ),
    PredicateSpec(
        "returns",
        "Function Return Value",
        "text",
        synonyms=(),
        cues=("return", "returns"),
        description="Return specification of an API routine.",
    ),
    PredicateSpec(
        "uses_length_func",
        "String Length Function",
        "entity",
        synonyms=(),
        cues=("determine string length", "length function"),
        description="Helper function used to compute length.",
    ),
    PredicateSpec(
        "audits",
        "Audited Organization / Scope",
        "entity",
        synonyms=(),
        cues=("audit", "audits", "discrepancies"),
        description="Target audited by an audit record.",
    ),
    PredicateSpec(
        "has_quantity",
        "Scoped Quantity Attribute",
        "quantity",
        synonyms=(),
        cues=(),
        scoped_aliases={"bed": ("inpatient_beds",), "beds": ("inpatient_beds",), "inpatient": ("inpatient_beds",)},
        description="Generic quantity attribute; maps to inpatient_beds strictly under bed scope.",
    ),
    PredicateSpec(
        "acquired",
        "Corporate Acquisition",
        "entity",
        synonyms=("acquired_entity",),
        cues=("acquired", "acquire", "acquisition"),
        description="Acquiring organization acquires target organization (Agent -> Patient).",
    ),
    PredicateSpec(
        "appointed",
        "Appointment Action",
        "entity",
        synonyms=(),
        cues=("appointed", "appoint", "appointed by"),
        description="Appointing authority appointed person to role (Agent -> Appointee).",
    ),
    PredicateSpec(
        "owns",
        "Active Legal Ownership",
        "entity",
        synonyms=(),
        cues=("own", "owns", "owns part of"),
        inverse_predicates=("owned_by",),
        description="Active legal ownership (Owner -> Asset, strictly distinct from manages/managed_by).",
    ),
    PredicateSpec(
        "equipped_with",
        "Required / Installed Equipment",
        "entity",
        synonyms=(),
        cues=("equipped with", "equipment"),
        description="Facility or unit equipped with safety or technical equipment.",
    ),
    PredicateSpec(
        "procures",
        "Procurement Scope",
        "entity",
        synonyms=(),
        cues=("procures", "procure", "procurement"),
        description="Organization procures materials or assemblies from qualified vendors.",
    ),
    PredicateSpec(
        "sold",
        "Asset Divestiture / Sale",
        "entity",
        synonyms=(),
        cues=("sold", "sell", "divested"),
        description="Seller sold target asset or business unit.",
    ),
    PredicateSpec(
        "dual_arm_rigs",
        "Dual-Arm Robotic Rigs Count",
        "quantity",
        synonyms=(),
        cues=("dual-arm rigs", "dual arm rigs", "rigs"),
        description="Quantitative count of dual-arm robotic rigs operated.",
    ),
    PredicateSpec(
        "minimum_aircraft_distance",
        "Minimum Aircraft Clearance Distance",
        "quantity",
        synonyms=("minimum_clearance_distance",),
        cues=("minimum distance", "clearance distance", "aircraft"),
        description="Minimum required safety clearance distance in operational safety rules.",
    ),
    PredicateSpec(
        "uses_component",
        "Mechanical / Structural Component",
        "entity",
        synonyms=(),
        cues=("uses component", "chuck", "rotary motion"),
        description="Component or mechanism used by equipment.",
    ),
    PredicateSpec(
        "installed_in",
        "Installed / Mounted Inside",
        "entity",
        synonyms=("mounted_in", "deployed_in"),
        cues=("installed in", "installed on", "mounted in", "deployed in"),
        inverse_predicates=("contains",),
        description="Hardware/subsystem physically or logically installed inside a parent system.",
    ),
    PredicateSpec(
        "connected_to",
        "Physical or Network Connection",
        "entity",
        synonyms=("linked_to", "coupled_to"),
        cues=("connected to", "connects to", "linked to", "links to"),
        description="Direct physical, electrical, or communication connection between entities.",
    ),
    PredicateSpec(
        "communicates_with",
        "Communication / Data Interface",
        "entity",
        synonyms=("interfaces_with",),
        cues=("communicates with", "interfaces with", "exchanges data with"),
        description="Bidirectional or directed communication protocol between components.",
    ),
    PredicateSpec(
        "controls",
        "Direct Operational Control",
        "entity",
        synonyms=("regulates", "actuates"),
        cues=("controls", "control", "regulates", "actuates", "drives"),
        description="Controller or subsystem actively commanding or regulating a target component.",
    ),
    PredicateSpec(
        "monitors",
        "Telemetry / Supervisory Monitoring",
        "entity",
        synonyms=("supervises", "tracks"),
        cues=("monitors", "monitor", "supervises", "tracks", "observes"),
        description="Monitoring, sensing, or telemetry observation relationship.",
    ),
    PredicateSpec(
        "depends_on",
        "Operational / Structural Dependency",
        "entity",
        synonyms=("relies_on",),
        cues=("depends on", "depend on", "relies on", "rely on", "requires"),
        description="Explicit operational dependency between components or processes.",
    ),
    PredicateSpec(
        "produces",
        "Output / Artifact Generation",
        "entity",
        synonyms=("generates", "outputs"),
        cues=("produces", "produce", "generates", "generate", "outputs"),
        description="System or process generating a signal, dataset, or physical output.",
    ),
)

PREDICATE_SPECS_BY_ID: Dict[str, PredicateSpec] = {s.canonical_id: s for s in _SPECS}

# Strictly separated predicate pairs (never equated even during fuzzy lookup)
NON_EQUIVALENT_PAIRS: Set[Tuple[str, str]] = {
    ("created_by", "supplied_by"),
    ("supplied_by", "created_by"),
    ("created_by", "vendor"),
    ("vendor", "created_by"),
    ("created_by", "supplier"),
    ("supplier", "created_by"),
    ("owned_by", "managed_by"),
    ("managed_by", "owned_by"),
    ("owns", "managed_by"),
    ("managed_by", "owns"),
    ("owns", "manages"),
    ("manages", "owns"),
    ("owned_by", "manages"),
    ("manages", "owned_by"),
}

_SYNONYM_TO_CANONICAL: Dict[str, str] = {}
for _spec in _SPECS:
    _SYNONYM_TO_CANONICAL[_spec.canonical_id] = _spec.canonical_id
    for _syn in _spec.synonyms:
        _SYNONYM_TO_CANONICAL[_syn] = _spec.canonical_id


def normalize_predicate(raw_pred: str) -> str:
    """Normalize a predicate name or safe synonym into its canonical registry ID."""
    key = re.sub(r"[^a-z0-9]+", "_", raw_pred.strip().lower()).strip("_")
    return _SYNONYM_TO_CANONICAL.get(key, key)


def expand_predicate_family(predicate: str, query_text: str = "") -> List[str]:
    """Return canonical predicate + legitimate synonym family (preserving strict exclusions).

    Includes canonical ID AND exact synonymous stored predicate labels so lookup matches
    regardless of whether a document/table emitted `city` or `located_in`, `role` or
    `serves_as`, `vendor` or `supplied_by`. `has_quantity` <-> `inpatient_beds` is expanded
    ONLY when query_text/context matches the scoped unit cue (e.g. 'bed'/'beds').
    """
    raw_key = re.sub(r"[^a-z0-9]+", "_", predicate.strip().lower()).strip("_")
    canon = normalize_predicate(raw_key)
    out: List[str] = []

    def _add(p: str) -> None:
        if p and p not in out and (canon, p) not in NON_EQUIVALENT_PAIRS and (raw_key, p) not in NON_EQUIVALENT_PAIRS:
            out.append(p)

    _add(canon)
    _add(raw_key)

    spec = PREDICATE_SPECS_BY_ID.get(canon)
    if spec:
        for syn in spec.synonyms:
            _add(syn)
        q_low = query_text.lower()
        for scope_tok, extra_preds in spec.scoped_aliases.items():
            if re.search(rf"\b{re.escape(scope_tok)}\b", q_low):
                for ep in extra_preds:
                    _add(ep)
    return out


def are_predicates_compatible(pred_a: str, pred_b: str, query_text: str = "") -> bool:
    """True iff two predicate identifiers belong to the same controlled predicate family."""
    a_low = pred_a.strip().lower()
    b_low = pred_b.strip().lower()
    if (a_low, b_low) in NON_EQUIVALENT_PAIRS:
        return False
    family = set(expand_predicate_family(a_low, query_text=query_text))
    return b_low in family or normalize_predicate(b_low) in family


_UNIT_SUFFIX_TOKENS: Set[str] = {
    "m", "km", "cm", "mm", "kw", "mw", "gw", "lps", "rpm",
    "tonnes", "tonne", "count", "pct", "nm", "pa", "sec",
    "days", "weeks", "years", "year", "on", "in", "by", "of", "at",
}

_STATIC_EXTRA_CUES: Tuple[Tuple[str, str, int], ...] = (
    ("provided", "provides", 8),
    ("services", "provides", 8),
    ("manages", "managed_by", 7),
    ("manage", "managed_by", 6),
    ("owns", "owned_by", 4),
    ("location", "located_in", 8),
    ("inspection period", "calibration_interval_days", 17),
    ("percentage change", "growth_pct", 17),
    ("percent change", "growth_pct", 14),
    ("power rating", "power_kw", 12),
    ("power output", "power_kw", 12),
)


def _stem_token(tok: str) -> str:
    t = tok.lower().strip()
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("es") and not t.endswith(("ss", "ses")):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def match_live_kb_predicates(
    cue_text: str,
    live_predicates: Optional[Any] = None,
) -> List[Tuple[int, int, str]]:
    """Deterministically match unseen live KB predicates via strict core-token inclusion.

    Returns list of (token_count, char_score, predicate_id) excluding generic built-ins
    so exact unseen multi-word attributes (e.g. `cleanroom_class`, `rotor_speed_rpm`,
    `elevation_m`, `flow_rate_lps`) resolve cleanly without violating partitioned
    relations or inventing unsupported synonyms.
    """
    if not live_predicates or not cue_text:
        return []
    q_norm = re.sub(r"[^a-z0-9\s\-]+", " ", cue_text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+", q_norm)
    q_stems = {_stem_token(t) for t in raw_tokens} | set(raw_tokens)

    skip_builtin = {"has", "is_a", "uses", "supports", "provides", "is_part_of", "located_in", "city"}
    hits: List[Tuple[int, int, str]] = []
    for pred in sorted({str(p).strip() for p in live_predicates if str(p).strip()}):
        p_low = pred.lower()
        if p_low in skip_builtin:
            continue
        parts = [pt for pt in p_low.split("_") if pt]
        while len(parts) > 1 and parts[-1] in _UNIT_SUFFIX_TOKENS:
            parts.pop()
        if not parts:
            continue
        core_stems = [_stem_token(pt) for pt in parts]
        if all(cs in q_stems for cs in core_stems):
            hits.append((len(core_stems), len("_".join(parts)), pred))
    return hits


def map_question_cue_to_predicates(
    cue_text: str,
    live_predicates: Optional[Any] = None,
) -> List[str]:
    """Map a controlled attribute/question phrase to canonical predicate IDs."""
    q_low = " " + re.sub(r"[^a-z0-9\s\-]+", " ", cue_text.lower()) + " "
    matches: List[Tuple[int, int, str]] = []
    live_hits = match_live_kb_predicates(cue_text, live_predicates=live_predicates)
    live_multi_tokens: Set[str] = set()
    for n_toks, char_len, pred_id in live_hits:
        matches.append((n_toks, char_len, pred_id))
        if n_toks >= 2:
            for pt in pred_id.lower().split("_"):
                if pt not in _UNIT_SUFFIX_TOKENS:
                    live_multi_tokens.add(_stem_token(pt))

    for spec in _SPECS:
        for cue in spec.cues:
            if f" {cue} " in q_low or re.search(rf"\b{re.escape(cue)}\b", q_low):
                c_toks = [t for t in cue.lower().split() if t]
                # Prevent single generic nouns like "class" or "year" from shadowing a matched 2+ token live attribute
                if (
                    len(c_toks) == 1
                    and spec.canonical_id == "is_a"
                    and _stem_token(c_toks[0]) in live_multi_tokens
                ):
                    continue
                matches.append((len(c_toks), len(cue), spec.canonical_id))

    for cue, cid, char_len in _STATIC_EXTRA_CUES:
        if f" {cue} " in q_low or re.search(rf"\b{re.escape(cue)}\b", q_low):
            matches.append((len(cue.split()), char_len, cid))

    matches.sort(key=lambda item: (-item[0], -item[1], item[2]))
    seen: Set[str] = set()
    ordered: List[str] = []
    for _, _, cid in matches:
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def get_registry_summary() -> List[Dict[str, Any]]:
    """Return serializable metadata for all registered predicates for UI/API inspection."""
    return [asdict(s) for s in _SPECS]
