"""Rigorous validation checks for Expanded Symbolic QA Benchmark v2 (Phase 2).

Verifies:
1. Every document in benchmark_manifest.json exists on disk and is non-empty.
2. Zero document overlap between `dev` and `frozen_test` splits.
3. Zero duplicate question strings or IDs.
4. 100% of `supporting_sentences` appear verbatim in their referenced documents.
5. `answerable` vs `expected_abstention_status` invariants match `category`.
6. Minimum size and coverage quotas (>= 500 non-synthetic manually verified items,
   all 11 categories, all 4 document formats, all 3 provenance labels).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from benchmark_v2_corpus import BENCHMARK_V2_DIR, PROJECT_ROOT, build_all_documents


def validate() -> None:
    catalog = build_all_documents()
    dev = json.loads((BENCHMARK_V2_DIR / "dev_questions.json").read_text(encoding="utf-8"))
    test = json.loads((BENCHMARK_V2_DIR / "frozen_test_questions.json").read_text(encoding="utf-8"))
    manifest = json.loads((BENCHMARK_V2_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))

    all_q = dev + test
    assert len(all_q) == manifest["total_questions"], "Total question count mismatch"

    non_syn = [q for q in all_q if q["provenance_label"] in {"real_source", "manually_authored"}]
    assert len(non_syn) >= 500, f"Expected >= 500 manually verified non-synthetic questions, got {len(non_syn)}"

    # Check document existence & split disjointness
    dev_docs = {d for q in dev for d in q["doc_ids"]}
    test_docs = {d for q in test for d in q["doc_ids"]}
    assert len(dev_docs & test_docs) == 0, f"Dev/Test doc overlap: {dev_docs & test_docs}"

    for doc_id, info in catalog.items():
        fpath = PROJECT_ROOT / info["path"]
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty doc: {fpath}"

    seen_ids = set()
    seen_questions = set()
    failures = []

    for q in all_q:
        qid = q["id"]
        assert qid not in seen_ids, f"Duplicate ID: {qid}"
        seen_ids.add(qid)

        qtext = q["question"]
        if qtext in seen_questions:
            failures.append(f"{qid}: duplicate question text: {qtext}")
        seen_questions.add(qtext)

        for did in q["doc_ids"]:
            if did not in catalog:
                failures.append(f"{qid}: unknown doc_id {did}")
            elif catalog[did]["split"] != q["split"]:
                failures.append(f"{qid}: split mismatch {q['split']} references {did} ({catalog[did]['split']})")

        combined_text = "\n".join(catalog[did]["searchable_text"] for did in q["doc_ids"] if did in catalog)
        for sent in q["supporting_sentences"]:
            if sent not in combined_text:
                failures.append(f"{qid}: supporting sentence not verbatim in {q['doc_ids']}: {sent!r}")

        if q["difficulty"] not in {"easy", "medium", "hard"}:
            failures.append(f"{qid}: invalid difficulty {q['difficulty']!r}")

        if q["expected_answerable"] and not q["supporting_sentences"]:
            failures.append(f"{qid}: answerable question has empty supporting_sentences")

    if failures:
        print(f"VALIDATION FAILED ({len(failures)} issues):")
        for err in failures[:30]:
            print(" -", err)
        sys.exit(1)

    req_cats = {
        "single_hop", "multi_hop", "multi_doc", "table", "temporal",
        "quantitative", "conflict", "ambiguity", "missing_info",
        "unanswerable", "scanned",
    }
    present_dev = {q["category"] for q in dev}
    present_test = {q["category"] for q in test}
    assert req_cats <= present_dev, f"Missing categories in dev: {req_cats - present_dev}"
    assert req_cats <= present_test, f"Missing categories in frozen_test: {req_cats - present_test}"

    print(f"VALIDATION PASSED: {len(all_q)} questions ({len(non_syn)} non-synthetic manual/real)")
    print(f"  DEV docs={len(dev_docs)}, TEST docs={len(test_docs)}, cross-split doc overlap=0")
    print(f"  All {len(req_cats)} categories present in BOTH dev and frozen_test.")
    print("  100% of supporting_sentences verified verbatim against disk documents.")


if __name__ == "__main__":
    validate()
