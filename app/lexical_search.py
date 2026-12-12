"""Deterministic Question Understanding & Lexical Evidence Search Engine (Phase R2).

Zero NLP libraries, zero transformers, zero LLMs, zero embeddings, zero vector DBs.
All tokenization, morphological normalization, controlled synonym expansion, grammatical
question analysis, inverted indexing, and BM25-style ranking are strictly deterministic
and inspectable.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.models import EvidenceUnit


STOPWORDS: Set[str] = {
    "a", "about", "above", "across", "after", "all", "also", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "being", "between", "both", "but", "by", "can",
    "could", "describe", "did", "do", "does", "done", "during", "each", "either",
    "explain", "for", "from", "had", "has", "have", "having", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "list", "many", "may", "me", "might", "more", "most", "much", "must", "my", "no",
    "nor", "not", "now", "of", "on", "only", "or", "other", "our", "out", "over",
    "own", "please", "same", "she", "should", "so", "some", "such", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "us", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "whose", "why", "will",
    "with", "would", "you", "your",
}

_SPELLING_FOLDS: Tuple[Tuple[str, str], ...] = (
    ("organis", "organiz"),
    ("colour", "color"),
    ("programme", "program"),
    ("centre", "center"),
    ("analyse", "analyz"),
    ("modelling", "modeling"),
    ("catalogue", "catalog"),
    ("plaform", "platform"),  # common OCR typo fold strictly for search matching (never mutates display text)
)

# Controlled, manually curated synonym cues for lexical recall at discounted weight (0.55).
CONTROLLED_SYNONYM_GROUPS: Tuple[Set[str], ...] = (
    {"stand", "full", "form", "expans", "acronym", "mean", "meaning", "abbreviat", "defin"},
    {"univers", "colleg", "institut", "academi", "school", "campus", "facult", "msruas"},
    {"mentor", "advisor", "supervisor", "guid", "faculty", "lead", "chair", "head"},
    {"disciplin", "branch", "stream", "department", "field", "domain", "program", "cours"},
    {"opportun", "engag", "activ", "program", "initiativ", "area", "offer", "provid"},
    {"eligib", "qualif", "criteri", "requir", "prerequisit", "must", "cgpa", "minimum"},
    {"deadlin", "due", "last", "date", "clos", "submiss"},
    {"stipend", "salari", "pay", "compens", "remuner", "honorarium", "fee", "cost", "budget"},
    {"durat", "period", "length", "month", "week", "year", "term", "span"},
    {"equip", "tool", "instrument", "apparat", "machin", "hardwar", "sensor", "robot"},
    {"locat", "situat", "base", "city", "address", "campus", "headquart", "place"},
    {"associ", "affili", "connect", "link", "partner", "part"},
)

_SYNONYM_LOOKUP: Dict[str, Set[str]] = {}
for _grp in CONTROLLED_SYNONYM_GROUPS:
    for _tok in _grp:
        _SYNONYM_LOOKUP.setdefault(_tok, set()).update(_grp)


def fold_spelling(text: str) -> str:
    """Fold UK/US orthographic variants cleanly for indexing and search."""
    out = (text or "").lower()
    for src, dst in _SPELLING_FOLDS:
        out = out.replace(src, dst)
    return out


def stem_token(token: str) -> str:
    """Apply conservative deterministic suffix stripping without any NLP library."""
    t = fold_spelling(token).strip()
    if len(t) <= 3 or t.isdigit():
        return t
    if len(t) > 5 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 5 and t.endswith("sses"):
        t = t[:-2]
    elif len(t) > 5 and t.endswith(("ches", "shes", "xes", "zes")):
        t = t[:-2]
    elif len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is", "as")):
        t = t[:-1]

    for suf, repl in (
        ("ations", "at"),
        ("ation", "at"),
        ("izing", "iz"),
        ("ising", "iz"),
        ("ating", "at"),
        ("ments", "ment"),
        ("ment", "ment"),
        ("ities", "it"),
        ("ity", "it"),
        ("ated", "at"),
        ("ing", ""),
        ("ed", ""),
        ("ly", ""),
    ):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            t = t[: -len(suf)] + repl
            break

    # Gentle consonant-pair/e-tail alignment (`associated` -> `associ`, `associate` -> `associ`)
    if len(t) > 5 and t.endswith(("ate", "ive", "ize")):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("e") and not t.endswith(("ee", "ie", "ue")):
        t = t[:-1]

    # Truncate over-long derivational tails to align `university` / `univ` cleanly? Keep conservative!
    if t == "universit":
        return "univers"
    if t.startswith("disciplin"):
        return "disciplin"
    if t.startswith("opportunit"):
        return "opportun"
    if t.startswith("organiz"):
        return "organiz"
    if t.startswith("associ"):
        return "associ"
    if t.startswith("affili"):
        return "affili"
    if t.startswith("eligib"):
        return "eligib"
    if t.startswith("requir"):
        return "requir"
    if t.startswith("equip"):
        return "equip"
    return t


def tokenize_for_search(text: str, drop_stopwords: bool = True) -> List[str]:
    """Deterministic alphanumeric tokenization returning stemmed content tokens."""
    folded = fold_spelling(text)
    raw = re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", folded)
    tokens: List[str] = []
    for tok in raw:
        clean = tok.strip(".-/")
        if not clean:
            continue
        # Preserve hyphen/dot parts for compound tokens (e.g. "m.c." or "capstone-projects")
        sub_parts = re.split(r"[-/]+", clean) if ("-" in clean or "/" in clean) else [clean]
        for part in sub_parts:
            p = part.strip(".")
            if not p or len(p) == 1 and not p.isdigit():
                continue
            if drop_stopwords and p in STOPWORDS:
                continue
            tokens.append(stem_token(p))
    return tokens


def raw_content_words(text: str, drop_stopwords: bool = True) -> List[str]:
    """Return raw lowercased word sequence (for phrase & bigram proximity checks)."""
    folded = fold_spelling(text)
    words = re.findall(r"[a-z0-9]+", folded)
    if not drop_stopwords:
        return words
    return [w for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


@dataclass
class QuestionAnalysis:
    """Structured deterministic parse produced independently of fixed KB templates."""

    raw_question: str
    interrogative_form: str
    question_intent: str
    expected_answer_type: str
    main_subject: Optional[str] = None
    named_entities: List[str] = field(default_factory=list)
    requested_attribute: Optional[str] = None
    relationship_cues: List[str] = field(default_factory=list)
    quantitative_cues: List[str] = field(default_factory=list)
    temporal_cues: List[str] = field(default_factory=list)
    negation: bool = False
    comparison: bool = False
    comparison_targets: List[str] = field(default_factory=list)
    document_scope_hint: Optional[str] = None
    ambiguity_notes: List[str] = field(default_factory=list)
    content_terms: List[str] = field(default_factory=list)
    focus_stems: List[str] = field(default_factory=list)
    expanded_cues: Dict[str, float] = field(default_factory=dict)
    key_bigrams: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DeterministicQuestionAnalyzer:
    """Grammatical & heuristic analyzer covering diverse question phrasings without NLP models."""

    _NEGATION_RE = re.compile(r"\b(?:not|never|no|without|except|exclude|prohibit\w*|forbid\w*|banned|cannot|can't|isn't|aren't|doesn't|don't)\b", re.I)
    _COMP_RE = re.compile(r"\b(?:compare|comparison|difference|differ|higher|highest|lower|lowest|greater|more\s+than|less\s+than|larger|smaller|earliest|latest|best|versus|vs)\b", re.I)
    _QUANT_RE = re.compile(r"\b(?:how\s+many|how\s+much|count|number\s+of|total|percentage|percent|fee|stipend|budget|cost|price|salary|amount|capacity|limit|duration|hours?|days?|weeks?|months?|years?|inr|usd|rs\.?|kw|mw|km|rpm)\b", re.I)
    _TEMP_RE = re.compile(r"\b(?:when|date|year|month|deadline|due\s+date|schedule|timeline|period|until|before|after|since|(?:19|20)\d{2})\b", re.I)
    _ACRONYM_RE = re.compile(r"\b[A-Z]{2,}[A-Z0-9.\-]*\b")
    _CAP_PHRASE_RE = re.compile(r"\b(?:Dr\.|Prof\.|Mr\.|Ms\.|M\.S\.)?\s*[A-Z][A-Za-z0-9.&'\-]+(?:\s+(?:of|and|for|the|in|&|[A-Z][A-Za-z0-9.&'\-]+)){0,6}\b")

    @classmethod
    def analyze(cls, raw_question: str, kb_entities: Optional[Iterable[str]] = None) -> QuestionAnalysis:
        q = re.sub(r"\s+", " ", (raw_question or "").strip())
        q_body = q.rstrip("?.! ").strip()
        q_low = q_body.lower()

        # 1. Detect interrogative / imperative surface form
        if re.match(r"^how\s+many\b", q_low):
            interr = "how_many"
        elif re.match(r"^how\s+much\b", q_low):
            interr = "how_much"
        elif re.match(r"^(?:what|who|which|where|when|why|how|describe|explain|list|compare)\b", q_low):
            interr = re.match(r"^([a-z]+)\b", q_low).group(1)
        elif re.match(r"^(?:does|do|did|is|are|was|were|can|could|may|will|would|has|have)\b", q_low):
            interr = "boolean_aux"
        elif re.match(r"^(?:name|give|show|state|identify|find|provide)\b", q_low):
            interr = "imperative"
        else:
            interr = "unknown"

        # 2. Extract cues & constraints
        neg = bool(cls._NEGATION_RE.search(q_body))
        comp_matches = cls._COMP_RE.findall(q_body)
        is_comp = bool(comp_matches) or interr == "compare"
        quant_cues = list(dict.fromkeys(m.lower() for m in cls._QUANT_RE.findall(q_body)))
        temp_cues = list(dict.fromkeys(m.lower() for m in cls._TEMP_RE.findall(q_body)))

        # 3. Relationship cues
        rel_patterns = (
            "stand for", "stands for", "full form", "mean", "associated with", "affiliated with",
            "part of", "belongs to", "located in", "covered by", "covers", "used by", "uses",
            "provide", "provides", "offer", "offers", "created by", "supplied by", "mentor",
            "lead", "head", "responsible for", "eligible", "connects", "supports",
        )
        rel_cues = [rp for rp in rel_patterns if re.search(rf"\b{re.escape(rp)}\b", q_low)]

        # 4. Intent & expected answer type classification
        if re.search(r"\b(?:stand(?:s)?\s+for|full\s+form|acronym|abbreviat|what\s+is\s+meant\s+by|define)\b", q_low) or re.match(r"^what\s+does\s+[A-Z]{2,}.*\bmean\b", q_body):
            intent = "definition"
            ans_type = "definition"
        elif interr == "boolean_aux" and not re.match(r"^can\s+[a-z\s]+\s+provide\b", q_low):
            intent = "boolean_verification"
            ans_type = "boolean"
        elif interr == "who" or re.search(r"\b(?:chief|mentor|lead|chair|director|head|dean|president|coordinator|faculty|initiator|author|creator)\b", q_low):
            intent = "person_role"
            ans_type = "person" if interr == "who" or "who " in q_low else "entity"
        elif interr in {"how_many", "how_much"} or (quant_cues and not is_comp):
            intent = "quantity"
            ans_type = "quantity"
        elif interr == "when" or (temp_cues and re.search(r"\b(?:when|date|deadline|year|until|due)\b", q_low)):
            intent = "temporal"
            ans_type = "date"
        elif interr == "where" or re.search(r"\b(?:located|situated|based|address|campus|city|headquartered)\b", q_low):
            intent = "location"
            ans_type = "location"
        elif interr == "why" or re.search(r"\b(?:reason|purpose|why)\b", q_low):
            intent = "reason_explanation"
            ans_type = "explanation"
        elif interr == "how" and not quant_cues:
            intent = "method_process"
            ans_type = "method"
        elif interr in {"describe", "explain"}:
            intent = "reason_explanation"
            ans_type = "explanation"
        elif is_comp:
            intent = "comparison"
            ans_type = "comparison"
        elif interr == "list" or re.search(r"\b(?:which|what)\s+[a-z\s\-]*(?:disciplines|areas|opportunities|programs|items|steps|requirements|criteria|benefits|tools|equipment|courses|departments|types|categories|features)\b", q_low):
            intent = "list"
            ans_type = "list"
        elif re.search(r"\b(?:table|column|row|schedule)\b", q_low):
            intent = "table_lookup"
            ans_type = "table_value"
        elif rel_cues:
            intent = "relationship"
            ans_type = "entity"
        else:
            intent = "attribute" if re.match(r"^(?:what|which)\b", q_low) else "general_search"
            ans_type = "text"

        # 5. Extract requested attribute phrase (`What/Which <attr> ...` or `Who is [the] <Role> [of <Org>]`)
        req_attr: Optional[str] = None
        role_being_sought: Optional[str] = None
        m_attr = re.match(
            r"^(?:what|which|how\s+many|how\s+much)\s+([a-z][a-z0-9\s\-/]{1,42}?)\s+(?:is|are|was|were|does|do|did|can|could|may|will|would|has|have)\b",
            q_body,
            flags=re.IGNORECASE,
        )
        m_who_role = re.match(
            r"^who\s+(?:is|was|are|were|serves\s+as)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9\s\-&/]{2,55}?)(?:\s+(?:of|for|at|in)\s+(.+))?$",
            q_body,
            flags=re.IGNORECASE,
        )
        if m_attr:
            req_attr = re.sub(r"\s+", " ", m_attr.group(1)).strip()
        elif m_who_role:
            cand_role = re.sub(r"\s+", " ", m_who_role.group(1)).strip()
            # Treat multi-word titles or lowercase role descriptions as requested_attribute (not given person entity)
            if cand_role and not re.match(r"^(?:Dr\.|Prof\.|Mr\.|Ms\.)\s", cand_role):
                req_attr = cand_role
                role_being_sought = cand_role.lower()
        elif re.match(r"^(?:list|describe|explain)\s+(?:the\s+)?(.+)$", q_body, flags=re.IGNORECASE):
            m_imp = re.match(r"^(?:list|describe|explain)\s+(?:the\s+)?(.+)$", q_body, flags=re.IGNORECASE)
            if m_imp:
                req_attr = re.sub(r"\s+", " ", m_imp.group(1)).strip("?. ")

        # 6. Named entity & main subject detection (KB-aware + purely grammatical)
        named_entities: List[str] = []
        seen_ent_low: Set[str] = set()

        def _add_entity(ent: str) -> None:
            e = re.sub(r"\s+", " ", ent.strip(" ,.;:?!\"'"))
            if not e or e.lower() in STOPWORDS:
                return
            if re.match(r"^(?:What|Who|Which|Where|When|Why|How|Does|Did|Is|Are|Can|Could|Describe|Explain|List|Compare)\b$", e, re.I):
                return
            el = e.lower()
            if el not in seen_ent_low:
                seen_ent_low.add(el)
                named_entities.append(e)

        # Prefer matching known KB entities first (longest first)
        if kb_entities:
            sorted_kb = sorted({str(e).strip() for e in kb_entities if str(e).strip()}, key=len, reverse=True)
            for ke in sorted_kb:
                if len(ke) >= 2 and re.search(rf"(?<!\w){re.escape(ke)}(?!\w)", q_body, flags=re.IGNORECASE):
                    _add_entity(ke)

        for acr in cls._ACRONYM_RE.findall(q_body):
            _add_entity(acr)

        # Strip leading question word before scanning capitalized phrases so sentence-start 'What/Who/Which' isn't included
        q_no_lead = re.sub(r"^(?:What|Who|Which|Where|When|Why|How(?:\s+many|\s+much)?|Does|Do|Did|Is|Are|Was|Were|Can|Could|Describe|Explain|List|Compare|Name|Identify)\s+", "", q_body, flags=re.IGNORECASE).strip()
        for m_cap in cls._CAP_PHRASE_RE.finditer(q_no_lead):
            cand = m_cap.group(0).strip()
            if role_being_sought and cand.lower() == role_being_sought:
                continue
            # If a longer multi-word capitalized phrase supersedes a bare KB sub-token (e.g. 'Robotics Department' > 'Robotics'), upgrade it
            cand_low = cand.lower()
            named_entities = [
                e for e in named_entities
                if not (e.lower() != cand_low and re.search(rf"(?<!\w){re.escape(e.lower())}(?!\w)", cand_low))
            ]
            seen_ent_low = {e.lower() for e in named_entities}
            if cand and not any(cand_low in existing.lower() for existing in named_entities):
                _add_entity(cand)

        main_subject: Optional[str] = named_entities[0] if named_entities else None
        if not main_subject:
            # Syntactic fallback: capture noun chunk after `of/for/by/in/to/with` or before verb
            m_prep = re.search(r"\b(?:of|for|by|with|in|at|to)\s+(?:the\s+)?([A-Za-z0-9][A-Za-z0-9\s\-&]{2,45})$", q_body, re.I)
            if m_prep:
                main_subject = m_prep.group(1).strip()

        # 7. Tokenize focus terms & controlled synonyms
        focus_stems = tokenize_for_search(q_body, drop_stopwords=True)
        # Deduplicate while preserving order
        focus_stems = list(dict.fromkeys(focus_stems))
        content_terms = list(dict.fromkeys(raw_content_words(q_body, drop_stopwords=True)))

        expanded_cues: Dict[str, float] = {}
        for st in focus_stems:
            for syn in _SYNONYM_LOOKUP.get(st, set()):
                if syn not in focus_stems:
                    expanded_cues[syn] = 0.55

        key_bigrams = [f"{content_terms[i]} {content_terms[i+1]}" for i in range(len(content_terms) - 1)]

        # 8. Document scope hints (e.g. explicitly asking about a table or list)
        doc_scope_hint: Optional[str] = None
        if re.search(r"\b(?:table|row|column|schedule)\b", q_low):
            doc_scope_hint = "table"
        elif re.search(r"\b(?:list|bullet|areas|items)\b", q_low):
            doc_scope_hint = "list"

        return QuestionAnalysis(
            raw_question=q,
            interrogative_form=interr,
            question_intent=intent,
            expected_answer_type=ans_type,
            main_subject=main_subject,
            named_entities=named_entities,
            requested_attribute=req_attr,
            relationship_cues=rel_cues,
            quantitative_cues=quant_cues,
            temporal_cues=temp_cues,
            negation=neg,
            comparison=is_comp,
            comparison_targets=named_entities[:2] if is_comp and len(named_entities) >= 2 else [],
            document_scope_hint=doc_scope_hint,
            content_terms=content_terms,
            focus_stems=focus_stems,
            expanded_cues=expanded_cues,
            key_bigrams=key_bigrams,
        )


@dataclass
class SearchCandidate:
    """One ranked evidence match with inspectable component scores."""

    unit: EvidenceUnit
    total_score: float
    bm25_score: float
    coverage_ratio: float
    exact_phrase_bonus: float
    bigram_bonus: float
    entity_bonus: float
    heading_bonus: float
    table_kv_bonus: float
    ocr_factor: float
    matched_terms: List[str] = field(default_factory=list)
    matched_entities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "unit_id": self.unit.unit_id,
            "doc_id": self.unit.doc_id,
            "unit_type": self.unit.unit_type,
            "text": self.unit.text,
            "location_label": self.unit.location_label,
            "section_title": self.unit.section_title,
            "parent_heading": self.unit.parent_heading,
            "page_number": self.unit.page_number,
            "col_headers": list(self.unit.col_headers),
            "cell_values": list(self.unit.cell_values),
            "key_label": self.unit.key_label,
            "value_text": self.unit.value_text,
            "lead_in_context": self.unit.lead_in_context,
            "ocr_confidence": self.unit.ocr_confidence,
            "linked_fact_ids": list(self.unit.linked_fact_ids),
            "total_score": round(self.total_score, 4),
            "score_breakdown": {
                "bm25": round(self.bm25_score, 4),
                "coverage_ratio": round(self.coverage_ratio, 4),
                "exact_phrase_bonus": round(self.exact_phrase_bonus, 4),
                "bigram_bonus": round(self.bigram_bonus, 4),
                "entity_bonus": round(self.entity_bonus, 4),
                "heading_bonus": round(self.heading_bonus, 4),
                "table_kv_bonus": round(self.table_kv_bonus, 4),
                "ocr_factor": round(self.ocr_factor, 4),
            },
            "matched_terms": list(self.matched_terms),
            "matched_entities": list(self.matched_entities),
        }


class LexicalEvidenceIndex:
    """Inspectable inverted index and BM25 + structural ranker over EvidenceUnits."""

    def __init__(self, k1: float = 1.4, b: float = 0.65) -> None:
        self.k1 = k1
        self.b = b
        self.units: Dict[str, EvidenceUnit] = {}
        self.postings: Dict[str, Dict[str, int]] = {}
        self.df: Dict[str, int] = {}
        self.unit_len: Dict[str, int] = {}
        self.unit_stems: Dict[str, Set[str]] = {}
        self.unit_heading_stems: Dict[str, Set[str]] = {}
        self.unit_table_stems: Dict[str, Set[str]] = {}
        self.unit_folded_raw: Dict[str, str] = {}
        self.avgdl: float = 1.0

    def rebuild(self, units: Iterable[EvidenceUnit]) -> None:
        self.units.clear()
        self.postings.clear()
        self.df.clear()
        self.unit_len.clear()
        self.unit_stems.clear()
        self.unit_heading_stems.clear()
        self.unit_table_stems.clear()
        self.unit_folded_raw.clear()

        total_len = 0
        for u in units:
            self.units[u.unit_id] = u
            # Combine primary text with structural metadata for tokenization
            struct_parts = [u.text]
            if u.lead_in_context and u.lead_in_context not in u.text:
                struct_parts.append(u.lead_in_context)
            if u.col_headers:
                struct_parts.extend(u.col_headers)
            full_toks = tokenize_for_search(" ".join(struct_parts), drop_stopwords=True)
            self.unit_len[u.unit_id] = max(1, len(full_toks))
            total_len += self.unit_len[u.unit_id]

            seen_u: Set[str] = set()
            for tok in full_toks:
                self.postings.setdefault(tok, {})[u.unit_id] = self.postings.get(tok, {}).get(u.unit_id, 0) + 1
                seen_u.add(tok)
            for tok in seen_u:
                self.df[tok] = self.df.get(tok, 0) + 1

            self.unit_stems[u.unit_id] = seen_u
            h_txt = " ".join(x for x in (u.section_title, u.parent_heading, u.lead_in_context) if x)
            self.unit_heading_stems[u.unit_id] = set(tokenize_for_search(h_txt, drop_stopwords=True))
            t_txt = " ".join(list(u.col_headers) + ([u.key_label] if u.key_label else []))
            self.unit_table_stems[u.unit_id] = set(tokenize_for_search(t_txt, drop_stopwords=True))
            self.unit_folded_raw[u.unit_id] = fold_spelling(" ".join(struct_parts))

        n = len(self.units)
        self.avgdl = (total_len / n) if n > 0 else 1.0

    def search(
        self,
        query: str | QuestionAnalysis,
        doc_id: Optional[str] = None,
        top_k: int = 8,
        include_paragraphs: bool = True,
    ) -> List[SearchCandidate]:
        analysis = query if isinstance(query, QuestionAnalysis) else DeterministicQuestionAnalyzer.analyze(query)
        q_stems = analysis.focus_stems
        if not q_stems and not analysis.named_entities:
            return []

        # Scope candidate unit IDs
        scoped_units = [
            u for u in self.units.values()
            if (not doc_id or doc_id == "all" or u.doc_id == doc_id)
            and (include_paragraphs or u.unit_type != "paragraph")
        ]
        if not scoped_units:
            return []

        scoped_ids = {u.unit_id for u in scoped_units}
        n_docs = len(scoped_units)
        scoped_avgdl = sum(self.unit_len[uid] for uid in scoped_ids) / max(1, n_docs)

        # Compute scoped DF so BM25 reflects the active collection / document cleanly
        scoped_df: Dict[str, int] = {}
        for st in set(q_stems) | set(analysis.expanded_cues.keys()):
            post = self.postings.get(st)
            if post:
                scoped_df[st] = sum(1 for uid in post if uid in scoped_ids)

        candidates: List[SearchCandidate] = []
        for u in scoped_units:
            uid = u.unit_id
            u_stems = self.unit_stems.get(uid, set())
            dl = self.unit_len.get(uid, 1)
            norm_len = 1.0 - self.b + self.b * (dl / max(1.0, scoped_avgdl))

            bm25 = 0.0
            matched_terms: List[str] = []
            exact_stem_hits = 0
            for st in q_stems:
                tf = self.postings.get(st, {}).get(uid, 0)
                if tf > 0:
                    exact_stem_hits += 1
                    matched_terms.append(st)
                    df_val = max(1, scoped_df.get(st, 1))
                    idf = math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))
                    tf_norm = (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm_len)
                    bm25 += idf * tf_norm

            # Controlled synonym cue contribution (strictly subordinate to exact question term hits)
            for syn, w in analysis.expanded_cues.items():
                tf = self.postings.get(syn, {}).get(uid, 0)
                if tf > 0:
                    df_val = max(1, scoped_df.get(syn, 1))
                    idf = math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))
                    tf_norm = (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm_len)
                    bm25 += w * idf * tf_norm
                    if syn not in matched_terms:
                        matched_terms.append(f"~{syn}")

            if exact_stem_hits == 0 and bm25 <= 0.0:
                continue

            coverage_ratio = exact_stem_hits / max(1, len(q_stems))
            folded_txt = self.unit_folded_raw.get(uid, "")

            # Entity bonus (strict word boundaries to prevent substring accidents)
            matched_entities: List[str] = []
            entity_bonus = 0.0
            for ent in analysis.named_entities:
                ent_fold = fold_spelling(ent)
                if re.search(rf"(?<!\w){re.escape(ent_fold)}(?!\w)", folded_txt):
                    matched_entities.append(ent)
                    entity_bonus += 0.55 if " " in ent_fold or len(ent_fold) >= 5 else 0.35

            # Exact multi-word phrase & bigram proximity bonus
            phrase_bonus = 0.0
            if len(analysis.content_terms) >= 2:
                full_focus_phrase = " ".join(analysis.content_terms)
                if full_focus_phrase in folded_txt:
                    phrase_bonus += 0.80
            bigram_hits = sum(1 for bg in analysis.key_bigrams if bg in folded_txt)
            bigram_bonus = min(0.90, bigram_hits * 0.30)

            # Heading & Table/Key-Value structural match bonuses:
            # Bare headings introduce sections rather than containing answers, so only non-heading
            # content units receive section-heading bonuses and headings are softly down-weighted.
            h_stems = self.unit_heading_stems.get(uid, set())
            h_overlap = sum(1 for st in q_stems if st in h_stems)
            if u.unit_type == "heading":
                heading_bonus = 0.0
            else:
                heading_bonus = min(0.50, h_overlap * 0.25) if (exact_stem_hits > 0 or bm25 > 0.20) else 0.0

            t_stems = self.unit_table_stems.get(uid, set())
            t_overlap = sum(1 for st in q_stems if st in t_stems)
            table_kv_bonus = min(0.70, t_overlap * 0.35)
            if u.unit_type in {"table_row", "list_item", "key_value"}:
                if analysis.question_intent in {"list", "table_lookup", "quantity", "temporal"}:
                    table_kv_bonus += 0.22
            if u.unit_type in {"sentence", "key_value", "list_item", "table_row"}:
                specificity_bonus = 0.15
                role_factor = 1.0
            elif u.unit_type in {"heading", "table_header"}:
                specificity_bonus = 0.0
                role_factor = 0.30
            else:
                specificity_bonus = 0.0
                role_factor = 0.92

            ocr_factor = (0.85 + 0.15 * float(u.ocr_confidence)) if (u.ocr_extracted and u.ocr_confidence is not None) else 1.0

            raw_score = (bm25 * (0.45 + 0.55 * coverage_ratio)) + entity_bonus + phrase_bonus + bigram_bonus + heading_bonus + table_kv_bonus + specificity_bonus
            total_score = max(0.0, raw_score) * ocr_factor * role_factor

            candidates.append(
                SearchCandidate(
                    unit=u,
                    total_score=total_score,
                    bm25_score=bm25,
                    coverage_ratio=coverage_ratio,
                    exact_phrase_bonus=phrase_bonus,
                    bigram_bonus=bigram_bonus,
                    entity_bonus=entity_bonus,
                    heading_bonus=heading_bonus,
                    table_kv_bonus=table_kv_bonus,
                    ocr_factor=ocr_factor,
                    matched_terms=matched_terms,
                    matched_entities=matched_entities,
                )
            )

        candidates.sort(key=lambda c: (-c.total_score, -c.coverage_ratio, c.unit.unit_id))
        return candidates[: max(1, top_k)]
