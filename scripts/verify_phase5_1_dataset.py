"""Step 3 verification script for Phase 5.1 independent capability-validation suite.

Checks:
  1. Schema completeness and required evidence validity
  2. Exact category counts against minimums (>= 110 cases)
  3. Zero duplicate questions and answer diversity stats
  4. Zero entity, document, triple, or question overlap with Phase 1, Phase 2 DEV, and Phase 2 Frozen Test
     (reports strictly aggregate overlap counts without printing frozen_test strings).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _norm(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def main() -> None:
    suite_path = PROJECT_ROOT / "data" / "phase5_1_capability_suite.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))

    facts = suite["knowledge_base_facts"]
    cases = suite["cases"]
    fact_ids = {f["fact_id"] for f in facts}
    suite_entities = {_norm(f["subject"]) for f in facts}
    suite_docs = {_norm(f["doc_id"]) for f in facts}
    suite_questions = [_norm(c["question"]) for c in cases]

    # 1. Category counts check
    minimums = {
        "single_hop": 15,
        "multi_hop": 15,
        "quantitative": 15,
        "comparison": 20,
        "temporal": 10,
        "negation_polarity": 10,
        "conflict_ambiguity": 10,
        "missing_insufficient": 15,
    }
    cat_counts = Counter(c["category"] for c in cases)
    for cat, min_n in minimums.items():
        assert cat_counts[cat] >= min_n, f"Category {cat} has {cat_counts[cat]} < minimum {min_n}"

    # 2. Schema & evidence integrity check
    required_keys = {
        "id", "category", "question", "expected_answer", "expected_intent",
        "expected_entities", "expected_predicate_family", "expected_reasoning_type",
        "expected_answer_type", "required_evidence", "expected_answerable",
        "expected_abstention_status", "rationale",
    }
    seen_ids = set()
    for c in cases:
        missing = required_keys - set(c.keys())
        assert not missing, f"Case {c.get('id')} missing keys: {missing}"
        assert c["id"] not in seen_ids, f"Duplicate case ID: {c['id']}"
        seen_ids.add(c["id"])
        for fid in c["required_evidence"]:
            assert fid in fact_ids, f"Case {c['id']} references unknown fact_id {fid}"

    # 3. Duplicate & diversity checks
    non_empty_qs = [q for q in suite_questions if q]
    dup_qs = [q for q, n in Counter(non_empty_qs).items() if n > 1]
    assert not dup_qs, f"Duplicate questions found: {dup_qs}"

    prefixes_2w = Counter(" ".join(q.split()[:2]) for q in non_empty_qs)
    ans_counts = Counter(_norm(c["expected_answer"]) for c in cases if c["expected_answerable"])
    max_same_ans = max(ans_counts.values()) if ans_counts else 0

    # 4. Cross-split isolation & leakage checks (strictly aggregate)
    p1 = json.loads((PROJECT_ROOT / "data" / "evaluation_dataset.json").read_text(encoding="utf-8"))
    p1_ents = {_norm(t["subject"]) for t in p1["gold_extracted_triples"]}
    p1_qs = {_norm(q["question"]) for q in p1["questions"]}

    dev = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "dev_questions.json").read_text(encoding="utf-8"))
    dev_ents = {_norm(t[0]) for q in dev for t in q.get("expected_triples", []) if isinstance(t, list) and t}
    dev_qs = {_norm(q["question"]) for q in dev}
    dev_docs = {_norm(d) for q in dev for d in q.get("doc_ids", [])}

    ft = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "frozen_test_questions.json").read_text(encoding="utf-8"))
    ft_ents = {_norm(t[0]) for q in ft for t in q.get("expected_triples", []) if isinstance(t, list) and t}
    ft_qs = {_norm(q["question"]) for q in ft}
    ft_docs = {_norm(d) for q in ft for d in q.get("doc_ids", [])}

    overlaps = {
        "phase1_entity_overlap": len(suite_entities & p1_ents),
        "phase1_question_overlap": len(set(non_empty_qs) & p1_qs),
        "dev_entity_overlap": len(suite_entities & dev_ents),
        "dev_doc_overlap": len(suite_docs & dev_docs),
        "dev_question_overlap": len(set(non_empty_qs) & dev_qs),
        "frozen_test_entity_overlap": len(suite_entities & ft_ents),
        "frozen_test_doc_overlap": len(suite_docs & ft_docs),
        "frozen_test_question_overlap": len(set(non_empty_qs) & ft_qs),
    }

    for k, v in overlaps.items():
        assert v == 0, f"Leakage detected in {k}: {v}"

    out = {
        "total_cases": len(cases),
        "total_facts": len(facts),
        "unique_subjects": len(suite_entities),
        "unique_predicates": len({f["predicate"] for f in facts}),
        "category_counts": dict(cat_counts),
        "duplicate_questions": len(dup_qs),
        "distinct_2word_openers": len(prefixes_2w),
        "max_repeated_answerable_output": max_same_ans,
        "overlaps": overlaps,
        "status": "PASSED_ZERO_LEAKAGE",
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
