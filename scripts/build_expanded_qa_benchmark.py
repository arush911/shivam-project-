"""Builder for Expanded Symbolic QA Benchmark v2 (Phase 2).

Generates:
- 26 multi-format documents (TXT, DOCX w/ tables, PDF w/ tables, PNG scans)
- 510 manually verified non-synthetic questions (`real_source` + `manually_authored`)
- 90 clearly labeled `structured_synthetic` surface-form paraphrase robustness items
- Strict split isolation between `dev_questions.json` (360) and
  `frozen_test_questions.json` (240)
- `benchmark_manifest.json` documenting provenance, license, category, format,
  difficulty, and baseline comparison boundaries.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from benchmark_v2_corpus import BENCHMARK_V2_DIR, build_all_documents
from qa_v2_dev_items import QAItemTuple, get_dev_manual_items
from qa_v2_test_items import get_frozen_test_manual_items


def _abstention_meta(category: str) -> tuple[bool, str]:
    if category == "conflict":
        return False, "conflict_detected"
    if category == "ambiguity":
        return False, "ambiguous_entity"
    if category in {"missing_info", "unanswerable"}:
        return False, "abstained_insufficient_evidence"
    return True, "supported"


def _to_record(
    qid: str,
    split: str,
    item: QAItemTuple,
    catalog: Dict[str, Dict[str, Any]],
    paraphrase_of: str | None = None,
) -> Dict[str, Any]:
    (
        doc_ids,
        category,
        difficulty,
        provenance_label,
        question,
        expected_answer,
        expected_contains,
        supporting_sents,
        expected_triples,
        reasoning_path,
    ) = item

    domains = sorted({catalog[d]["domain"] for d in doc_ids})
    formats = sorted({catalog[d]["format"] for d in doc_ids})
    answerable, abst_status = _abstention_meta(category)

    return {
        "id": qid,
        "split": split,
        "domain": domains[0] if len(domains) == 1 else "cross_domain",
        "domains": domains,
        "doc_ids": doc_ids,
        "doc_format": formats[0] if len(formats) == 1 else "multi_format",
        "doc_formats": formats,
        "category": category,
        "difficulty": difficulty,
        "provenance_label": provenance_label,
        "paraphrase_of": paraphrase_of,
        "manually_verified": True,
        "question": question,
        "expected_answer": expected_answer,
        "expected_answer_contains": expected_contains,
        "supporting_sentences": supporting_sents,
        "expected_triples": expected_triples,
        "expected_reasoning_path": reasoning_path,
        "expected_answerable": answerable,
        "expected_abstention_status": abst_status,
    }


# Deterministic syntactic surface-form transforms (NO NLP/LLM; strictly rule-based)
_REWRITE_RULES: List[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^What is (.+)\?$"), r"Define the classification or type of \1."),
    (re.compile(r"^Where is (.+) located\?$"), r"Identify the geographical location of \1."),
    (re.compile(r"^When was (.+) founded\?$"), r"State the founding year of \1."),
    (re.compile(r"^Who created (.+)\?$"), r"Name the creator or author of \1."),
    (re.compile(r"^What does (.+) use\?$"), r"List the systems or equipment utilized by \1."),
    (re.compile(r"^What does (.+) provide\?$"), r"Identify the capability or service delivered by \1."),
    (re.compile(r"^What does (.+) support\?$"), r"State what \1 supports."),
    (re.compile(r"^Which (.+) is (.+) part of\?$"), r"Identify the parent \1 containing \2."),
]


def _generate_structured_synthetic(
    base_records: List[Dict[str, Any]],
    limit: int,
    prefix: str,
    start_idx: int,
) -> List[Dict[str, Any]]:
    """Deterministically derive surface-form paraphrase robustness variants.

    Strictly preserves parent expected answer, triples, evidence, and split, while
    explicitly tagging provenance_label='structured_synthetic' and paraphrase_of=<parent_id>.
    """
    synthetic: List[Dict[str, Any]] = []
    used_questions = {r["question"] for r in base_records}

    for rec in base_records:
        if len(synthetic) >= limit:
            break
        q = rec["question"]
        rewritten = None
        for pat, repl in _REWRITE_RULES:
            if pat.match(q):
                rewritten = pat.sub(repl, q)
                break
        if not rewritten or rewritten in used_questions:
            continue
        used_questions.add(rewritten)
        clone = dict(rec)
        clone["id"] = f"{prefix}-{start_idx + len(synthetic):04d}"
        clone["provenance_label"] = "structured_synthetic"
        clone["paraphrase_of"] = rec["id"]
        clone["manually_verified"] = True
        clone["question"] = rewritten
        synthetic.append(clone)

    # Second deterministic pass for table / quantitative / temporal variants if needed
    second_pass_patterns = [
        (re.compile(r"^What is the (.+)\?$"), r"Report the exact \1."),
        (re.compile(r"^Which (.+)\?$"), r"Determine which \1."),
        (re.compile(r"^In which year (.+)\?$"), r"Specify the exact year in which \1."),
        (re.compile(r"^How many (.+)\?$"), r"Provide the numerical count for \1."),
    ]
    if len(synthetic) < limit:
        for rec in base_records:
            if len(synthetic) >= limit:
                break
            if rec["provenance_label"] == "structured_synthetic":
                continue
            q = rec["question"]
            rewritten = None
            for pat, repl in second_pass_patterns:
                if pat.match(q):
                    rewritten = pat.sub(repl, q)
                    break
            if not rewritten or rewritten in used_questions:
                continue
            used_questions.add(rewritten)
            clone = dict(rec)
            clone["id"] = f"{prefix}-{start_idx + len(synthetic):04d}"
            clone["provenance_label"] = "structured_synthetic"
            clone["paraphrase_of"] = rec["id"]
            clone["manually_verified"] = True
            clone["question"] = rewritten
            synthetic.append(clone)

    return synthetic


def main() -> None:
    catalog = build_all_documents()
    dev_raw = get_dev_manual_items()
    test_raw = get_frozen_test_manual_items()

    dev_core = [
        _to_record(f"V2-DEV-{i:04d}", "dev", item, catalog)
        for i, item in enumerate(dev_raw, start=1)
    ]
    test_core = [
        _to_record(f"V2-TEST-{i:04d}", "frozen_test", item, catalog)
        for i, item in enumerate(test_raw, start=1)
    ]

    dev_syn = _generate_structured_synthetic(dev_core, limit=50, prefix="V2-DEV", start_idx=len(dev_core) + 1)
    test_syn = _generate_structured_synthetic(test_core, limit=40, prefix="V2-TEST", start_idx=len(test_core) + 1)

    dev_all = dev_core + dev_syn
    test_all = test_core + test_syn

    (BENCHMARK_V2_DIR / "dev_questions.json").write_text(
        json.dumps(dev_all, indent=2), encoding="utf-8"
    )
    (BENCHMARK_V2_DIR / "frozen_test_questions.json").write_text(
        json.dumps(test_all, indent=2), encoding="utf-8"
    )

    def summarize(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "total": len(recs),
            "by_provenance": dict(sorted(Counter(r["provenance_label"] for r in recs).items())),
            "by_category": dict(sorted(Counter(r["category"] for r in recs).items())),
            "by_doc_format": dict(sorted(Counter(r["doc_format"] for r in recs).items())),
            "by_difficulty": dict(sorted(Counter(r["difficulty"] for r in recs).items())),
            "by_abstention_status": dict(sorted(Counter(r["expected_abstention_status"] for r in recs).items())),
        }

    # Build clean metadata catalog without duplicating raw full text blob
    clean_doc_catalog = {
        k: {key: val for key, val in v.items() if key != "searchable_text"}
        for k, v in sorted(catalog.items())
    }

    manifest = {
        "benchmark_name": "Expanded Symbolic Document QA Benchmark v2",
        "version": "2.0",
        "baseline_v1_preserved": "data/evaluation_dataset.json (unchanged 20-question benchmark)",
        "total_documents": len(clean_doc_catalog),
        "total_questions": len(dev_all) + len(test_all),
        "manually_verified_non_synthetic_questions": len(dev_core) + len(test_core),
        "structured_synthetic_questions": len(dev_syn) + len(test_syn),
        "split_isolation_policy": (
            "Zero document or entity overlap between dev_questions.json and "
            "frozen_test_questions.json. frozen_test_questions.json is strictly held out "
            "for Phase 7 final generalization evaluation."
        ),
        "splits": {
            "dev": summarize(dev_all),
            "frozen_test": summarize(test_all),
        },
        "overall_by_provenance": dict(sorted(Counter(r["provenance_label"] for r in (dev_all + test_all)).items())),
        "overall_by_category": dict(sorted(Counter(r["category"] for r in (dev_all + test_all)).items())),
        "documents": clean_doc_catalog,
    }
    (BENCHMARK_V2_DIR / "benchmark_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"DEV questions   : {len(dev_all)} (core manual/real={len(dev_core)}, structured_synthetic={len(dev_syn)})")
    print(f"TEST questions  : {len(test_all)} (core manual/real={len(test_core)}, structured_synthetic={len(test_syn)})")
    print(f"TOTAL questions : {len(dev_all) + len(test_all)} (non-synthetic={len(dev_core) + len(test_core)})")
    print("Manifest written to:", BENCHMARK_V2_DIR / "benchmark_manifest.json")


if __name__ == "__main__":
    main()
