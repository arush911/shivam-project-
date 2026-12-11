"""Deterministic template-based question processor (zero NLP / zero LLM).

Parses structured English question templates, resolves entities against the
Knowledge Base (with ambiguity detection), and maps questions to symbolic
reasoning goals or multi-hop graph traversal specifications.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.knowledge_base import KnowledgeBase, normalize_key
from app.models import ParsedQuestion


_VERB_TO_PREDICATE: Dict[str, str] = {
    "use": "uses",
    "uses": "uses",
    "used": "uses",
    "utilize": "uses",
    "utilizes": "uses",
    "utilized": "uses",
    "support": "supports",
    "supports": "supports",
    "supported": "supports",
    "enable": "supports",
    "enables": "supports",
    "enabled": "supports",
    "provide": "provides",
    "provides": "provides",
    "provided": "provides",
    "offer": "provides",
    "offers": "provides",
    "offered": "provides",
    "have": "has",
    "has": "has",
    "contain": "has",
    "contains": "has",
    "include": "has",
    "includes": "has",
    "locate": "located_in",
    "located": "located_in",
    "based": "located_in",
    "create": "created_by",
    "created": "created_by",
    "develop": "created_by",
    "developed": "created_by",
    "found": "founded_in",
    "founded": "founded_in",
    "established": "founded_in",
}


class QuestionProcessor:
    """Deterministic pattern matcher for symbolic Document QA."""

    SUPPORTED_TEMPLATES: List[Dict[str, str]] = [
        {"type": "definition", "pattern": "What is <X>? / Who is <X>?", "goal": "(X, is_a, ?Y)"},
        {"type": "location", "pattern": "Where is <X> located / based / situated?", "goal": "(X, located_in, ?Y)"},
        {"type": "possession", "pattern": "What does <X> have / contain / include?", "goal": "(X, has, ?Y)"},
        {"type": "usage", "pattern": "What does <X> use / utilize?", "goal": "(X, uses, ?Y)"},
        {"type": "support", "pattern": "What does <X> support / enable?", "goal": "(X, supports, ?Y)"},
        {"type": "provision", "pattern": "What does <X> provide / offer?", "goal": "(X, provides, ?Y)"},
        {"type": "founded", "pattern": "When / Where was <X> founded / established?", "goal": "(X, founded_in, ?Y)"},
        {"type": "creator", "pattern": "Who created / developed / designed <X>?", "goal": "(X, created_by, ?Y)"},
        {"type": "membership", "pattern": "What is <X> part of? / What does <X> belong to?", "goal": "(X, is_part_of, ?Y)"},
        {"type": "related_entities", "pattern": "Which entities are related to <X>?", "goal": "Neighbors(X)"},
        {"type": "connection", "pattern": "How are <X> and <Y> connected?", "goal": "BFS_Path(X, Y)"},
        {"type": "type_check", "pattern": "Is <X> a type of <Y>? / Is <X> a <Y>?", "goal": "Prove(X, is_a, Y)"},
        {"type": "reverse_lookup", "pattern": "Which <category> uses/supports/provides/is located in <X>?", "goal": "(?S, pred, X)"},
        {
            "type": "multihop_chain",
            "pattern": "Which <target> is <rel> by the <mid> belonging to <anchor>? / What does the <mid> of <anchor> <rel>?",
            "goal": "Multi-hop Graph Traversal",
        },
        {"type": "evidence_query", "pattern": "What evidence supports this answer?", "goal": "Provenance of previous answer"},
    ]

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb

    @classmethod
    def get_supported_patterns(cls) -> List[Dict[str, str]]:
        return list(cls.SUPPORTED_TEMPLATES)

    def parse(self, raw_question: str) -> ParsedQuestion:
        q_clean = re.sub(r"\s+", " ", raw_question).strip()
        if not q_clean:
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="invalid",
                is_valid=False,
                error_reason="Question is empty.",
            )

        q_body = q_clean.rstrip("?!. ").strip()

        # 1. Evidence follow-up question
        if re.match(
            r"^(?:what|which)\s+evidence\s+supports\s+(?:this|that|the)\s+answer$",
            q_body,
            flags=re.IGNORECASE,
        ) or re.match(r"^show\s+(?:me\s+)?(?:the\s+)?evidence$", q_body, flags=re.IGNORECASE):
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="evidence_query",
                matched_template="What evidence supports this answer?",
            )

        # 2. Connection question: "How are X and Y connected?"
        m = re.match(
            r"^how\s+(?:are|is)\s+(.+?)\s+and\s+(.+?)\s+(?:connected|related|linked)$",
            q_body,
            flags=re.IGNORECASE,
        )
        if m:
            e1_raw, e2_raw = m.group(1).strip(), m.group(2).strip()
            e1, amb1 = self._resolve_or_detect_ambiguity(e1_raw)
            e2, amb2 = self._resolve_or_detect_ambiguity(e2_raw)
            ambiguous = {}
            if amb1:
                ambiguous[e1_raw] = amb1
            if amb2:
                ambiguous[e2_raw] = amb2
            if ambiguous:
                return ParsedQuestion(
                    raw_question=raw_question,
                    question_type="ambiguous",
                    ambiguous_matches=ambiguous,
                    matched_template="How are X and Y connected?",
                )
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="connection",
                target_entities=[e1 or e1_raw],
                secondary_entity=e2 or e2_raw,
                matched_template="How are X and Y connected?",
            )

        # 3. Multi-hop passive pattern:
        # "Which <target> is/are <verb> by [the] <mid> belonging to / part of / of / in <anchor>"
        m = re.match(
            r"^(?:which|what)\s+(.+?)\s+(?:is|are)\s+(used|utilized|supported|enabled|provided|offered)\s+by\s+(?:the\s+)?(.+?)\s+(?:belonging\s+to|that\s+belongs\s+to|part\s+of|that\s+is\s+part\s+of|of|in|at)\s+(?:the\s+)?(.+)$",
            q_body,
            flags=re.IGNORECASE,
        )
        if m:
            mid_filter = m.group(3).strip()
            verb = m.group(2).lower()
            anchor_raw = m.group(4).strip()
            pred = _VERB_TO_PREDICATE.get(verb, "uses")
            anchor, amb = self._resolve_or_detect_ambiguity(anchor_raw)
            if amb:
                return ParsedQuestion(
                    raw_question=raw_question,
                    question_type="ambiguous",
                    ambiguous_matches={anchor_raw: amb},
                    matched_template="Multi-hop passive chain",
                )
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="multihop_chain",
                target_entities=[anchor or anchor_raw],
                goal_predicates=[pred],
                relation_chain=[
                    {"predicates": ["is_part_of", "has"], "direction": "both", "filter_term": mid_filter},
                    {"predicates": [pred], "direction": "out", "filter_term": None},
                ],
                matched_template="Which <target> is <rel> by the <mid> belonging to <anchor>?",
            )

        # 4. Multi-hop active pattern:
        # "What does [the] <mid> belonging to/of <anchor> <verb>?"
        m = re.match(
            r"^what\s+(?:does|do)\s+(?:the\s+)?(.+?)\s+(?:belonging\s+to|part\s+of|of|in)\s+(?:the\s+)?(.+?)\s+(use|utilize|support|enable|provide|offer|have|contain|include)$",
            q_body,
            flags=re.IGNORECASE,
        )
        if m:
            mid_filter = m.group(1).strip()
            anchor_raw = m.group(2).strip()
            verb = m.group(3).lower()
            pred = _VERB_TO_PREDICATE.get(verb, "uses")
            anchor, amb = self._resolve_or_detect_ambiguity(anchor_raw)
            if amb:
                return ParsedQuestion(
                    raw_question=raw_question,
                    question_type="ambiguous",
                    ambiguous_matches={anchor_raw: amb},
                    matched_template="Multi-hop active chain",
                )
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="multihop_chain",
                target_entities=[anchor or anchor_raw],
                goal_predicates=[pred],
                relation_chain=[
                    {"predicates": ["is_part_of", "has"], "direction": "both", "filter_term": mid_filter},
                    {"predicates": [pred], "direction": "out", "filter_term": None},
                ],
                matched_template="What does the <mid> of <anchor> <verb>?",
            )

        # 5. Multi-hop location pattern:
        # "Where is [the] <mid> that uses/supports/provides <anchor> located?"
        m = re.match(
            r"^where\s+(?:is|are)\s+(?:the\s+)?(.+?)\s+(?:that|which)\s+(uses|supports|provides|has)\s+(?:the\s+)?(.+?)\s+(?:located|situated|based)$",
            q_body,
            flags=re.IGNORECASE,
        )
        if m:
            mid_filter = m.group(1).strip()
            rel_verb = m.group(2).lower()
            anchor_raw = m.group(3).strip()
            anchor, amb = self._resolve_or_detect_ambiguity(anchor_raw)
            if amb:
                return ParsedQuestion(
                    raw_question=raw_question,
                    question_type="ambiguous",
                    ambiguous_matches={anchor_raw: amb},
                    matched_template="Multi-hop location chain",
                )
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="multihop_chain",
                target_entities=[anchor or anchor_raw],
                goal_predicates=["located_in"],
                relation_chain=[
                    {"predicates": [_VERB_TO_PREDICATE.get(rel_verb, rel_verb)], "direction": "in", "filter_term": mid_filter},
                    {"predicates": ["located_in"], "direction": "out", "filter_term": None},
                ],
                matched_template="Where is the <mid> that <rel> <anchor> located?",
            )

        # 6. Type check: "Is X a type of Y?" / "Is X a Y?"
        m = re.match(
            r"^is\s+(?:the\s+)?(.+?)\s+(?:a\s+type\s+of|a\s+kind\s+of|a\s+subclass\s+of|an|a)\s+(.+)$",
            q_body,
            flags=re.IGNORECASE,
        )
        if m:
            subj_raw, obj_raw = m.group(1).strip(), m.group(2).strip()
            subj, amb = self._resolve_or_detect_ambiguity(subj_raw)
            if amb:
                return ParsedQuestion(
                    raw_question=raw_question,
                    question_type="ambiguous",
                    ambiguous_matches={subj_raw: amb},
                    matched_template="Is X a type of Y?",
                )
            obj_resolved = self.kb.resolve_entity(obj_raw) or obj_raw
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="type_check",
                target_entities=[subj or subj_raw],
                secondary_entity=obj_resolved,
                goal_predicates=["is_a"],
                matched_template="Is X a type of Y?",
            )

        # 7. Related entities: "Which entities are related to X?"
        m = re.match(
            r"^(?:which|what)\s+entities\s+(?:are|is)\s+(?:related|connected|linked)\s+to\s+(?:the\s+)?(.+)$",
            q_body,
            flags=re.IGNORECASE,
        )
        if m:
            ent_raw = m.group(1).strip()
            ent, amb = self._resolve_or_detect_ambiguity(ent_raw)
            if amb:
                return ParsedQuestion(
                    raw_question=raw_question,
                    question_type="ambiguous",
                    ambiguous_matches={ent_raw: amb},
                    matched_template="Which entities are related to X?",
                )
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="related_entities",
                target_entities=[ent or ent_raw],
                matched_template="Which entities are related to X?",
            )

        # 8. Reverse lookup: "Which <filter> uses/supports/provides/is located in <X>?"
        m = re.match(
            r"^(?:which|what)\s+(.+?)\s+(uses|utilizes|supports|enables|provides|offers|has|belongs\s+to|is\s+part\s+of|is\s+located\s+in)\s+(?:the\s+)?(.+)$",
            q_body,
            flags=re.IGNORECASE,
        )
        if m:
            subj_filter = m.group(1).strip()
            rel_phrase = re.sub(r"\s+", " ", m.group(2).lower().strip())
            anchor_raw = m.group(3).strip()
            pred_map = {
                "uses": "uses",
                "utilizes": "uses",
                "supports": "supports",
                "enables": "supports",
                "provides": "provides",
                "offers": "provides",
                "has": "has",
                "belongs to": "is_part_of",
                "is part of": "is_part_of",
                "is located in": "located_in",
            }
            pred = pred_map.get(rel_phrase, "uses")
            anchor, amb = self._resolve_or_detect_ambiguity(anchor_raw)
            if amb:
                return ParsedQuestion(
                    raw_question=raw_question,
                    question_type="ambiguous",
                    ambiguous_matches={anchor_raw: amb},
                    matched_template="Reverse relation lookup",
                )
            generic_words = {"entity", "entities", "unit", "units", "item", "items", "thing", "things", "system", "systems"}
            filter_val = None if subj_filter.lower() in generic_words else subj_filter
            return ParsedQuestion(
                raw_question=raw_question,
                question_type="multihop_chain",
                target_entities=[anchor or anchor_raw],
                goal_predicates=[pred],
                relation_chain=[{"predicates": [pred], "direction": "in", "filter_term": filter_val}],
                matched_template="Which <type> <rel> <X>?",
            )

        # 9. Standard WH single-entity templates
        single_patterns: List[Tuple[str, str, List[str], str]] = [
            (
                r"^(?:what|who)\s+(?:is|are)\s+(?:the\s+)?(.+)$",
                "definition",
                ["is_a"],
                "What/Who is X?",
            ),
            (
                r"^where\s+(?:is|are)\s+(?:the\s+)?(.+?)(?:\s+(?:located|situated|based|headquartered))?$",
                "location",
                ["located_in"],
                "Where is X located?",
            ),
            (
                r"^(?:when|where)\s+(?:was|were)\s+(?:the\s+)?(.+?)\s+(?:founded|established|chartered)$",
                "founded",
                ["founded_in"],
                "When/Where was X founded?",
            ),
            (
                r"^who\s+(?:created|developed|designed|built|authored|founded)\s+(?:the\s+)?(.+)$",
                "creator",
                ["created_by"],
                "Who created X?",
            ),
            (
                r"^(?:what|who)\s+(?:was|were)\s+(?:the\s+)?(.+?)\s+(?:created|developed|designed|built|authored)\s+by$",
                "creator",
                ["created_by"],
                "What was X created by?",
            ),
            (
                r"^what\s+(?:is|are)\s+(?:the\s+)?(.+?)\s+(?:a\s+)?part\s+of$",
                "membership",
                ["is_part_of"],
                "What is X part of?",
            ),
            (
                r"^what\s+(?:does|do)\s+(?:the\s+)?(.+?)\s+(?:belong\s+to)$",
                "membership",
                ["is_part_of"],
                "What does X belong to?",
            ),
            (
                r"^what\s+(?:does|do)\s+(?:the\s+)?(.+?)\s+(?:have|contain|include|comprise|possess)$",
                "possession",
                ["has"],
                "What does X have?",
            ),
            (
                r"^what\s+(?:does|do)\s+(?:the\s+)?(.+?)\s+(?:use|utilize|employ|operate|rely\s+on)$",
                "usage",
                ["uses"],
                "What does X use?",
            ),
            (
                r"^what\s+(?:does|do)\s+(?:the\s+)?(.+?)\s+(?:support|enable|assist)$",
                "support",
                ["supports"],
                "What does X support?",
            ),
            (
                r"^what\s+(?:does|do)\s+(?:the\s+)?(.+?)\s+(?:provide|offer|deliver|supply)$",
                "provision",
                ["provides"],
                "What does X provide?",
            ),
        ]

        for regex_str, q_type, preds, tmpl_name in single_patterns:
            m = re.match(regex_str, q_body, flags=re.IGNORECASE)
            if m:
                ent_raw = m.group(1).strip()
                ent, amb = self._resolve_or_detect_ambiguity(ent_raw)
                if amb:
                    return ParsedQuestion(
                        raw_question=raw_question,
                        question_type="ambiguous",
                        ambiguous_matches={ent_raw: amb},
                        matched_template=tmpl_name,
                    )
                return ParsedQuestion(
                    raw_question=raw_question,
                    question_type=q_type,
                    target_entities=[ent or ent_raw],
                    goal_predicates=preds,
                    matched_template=tmpl_name,
                )

        # Fallback: check if the question simply names an entity without matching a known template
        # Do not guess answers from unstructured keywords; return unsupported template cleanly.
        return ParsedQuestion(
            raw_question=raw_question,
            question_type="unsupported_pattern",
            is_valid=False,
            error_reason=(
                "Question structure did not match any deterministic symbolic question template. "
                "See supported patterns in Technical Transparency."
            ),
        )

    def _resolve_or_detect_ambiguity(self, raw_phrase: str) -> Tuple[Optional[str], List[str]]:
        """Resolve an exact entity or detect ambiguous partial matches in the KB."""
        cleaned = re.sub(r"^(?:the|a|an)\s+", "", raw_phrase.strip(), flags=re.IGNORECASE).strip()
        exact = self.kb.resolve_entity(cleaned)
        if exact is not None:
            return exact, []

        # Also check exact against raw_phrase without stripping article
        exact_raw = self.kb.resolve_entity(raw_phrase)
        if exact_raw is not None:
            return exact_raw, []

        # Deterministic partial token/phrase match to detect ambiguity (e.g., 'Laboratory' -> multiple labs)
        norm = normalize_key(cleaned)
        if len(norm) >= 3:
            candidates = []
            for key, disp in sorted(self.kb.entity_display.items()):
                # Word-boundary substring match
                if re.search(rf"\b{re.escape(norm)}\b", key):
                    candidates.append(disp)
            if len(candidates) > 1:
                return None, candidates
            if len(candidates) == 1:
                return candidates[0], []

        return None, []
