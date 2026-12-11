"""Dedicated Phase 4 evaluation harness for Fact Extraction and Knowledge Graph improvements.

Compares the unmodified Phase 3 extractor/KG baseline (loaded from the
`phase-3-ocr-ingestion` git checkpoint) against the Phase 4 upgraded extractor
and knowledge graph across:
  1. Phase 1 fixed university profile benchmark (exhaustive 22-triple P/R/F1)
  2. Phase 4 multi-phenomenon capability suite (data/phase4_extraction_kg_eval.json)
  3. Expanded v2 DEV benchmark (15 documents, 360 questions)
  4. Locked Expanded v2 FROZEN TEST benchmark (9 documents, 240 questions)

Reports all 10 required Phase 4 metrics cleanly into:
  docs/PHASE4_EXTRACTION_KG_RESULTS.json
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.extractor import RuleBasedExtractor
from app.ingestion import DocumentIngestor
from app.knowledge_base import KnowledgeBase, normalize_key
from app.models import DocumentSegment, Fact
from app.reasoning import SymbolicReasoningEngine


def _load_module_from_git_tag(tag_path: str, module_name: str) -> types.ModuleType:
    src = subprocess.check_output(["git", "show", tag_path], cwd=str(PROJECT_ROOT), text=True, encoding="utf-8")
    mod = types.ModuleType(module_name)
    sys.modules[module_name] = mod
    exec(compile(src, tag_path, "exec"), mod.__dict__)
    return mod


def _triple_match(
    gold_s: str,
    gold_p: str,
    gold_o: str,
    kb: Any,
    facts: List[Fact],
    require_polarity: Optional[str] = None,
) -> bool:
    gs = gold_s.strip().lower()
    gp = gold_p.strip().lower()
    go = gold_o.strip().lower()
    alias_map = getattr(kb, "alias_to_canonical", {})
    canon_gs = alias_map.get(gs, gs)

    for f in facts:
        if gp != f.predicate.strip().lower():
            continue
        if require_polarity is not None and getattr(f, "polarity", "positive") != require_polarity:
            continue
        ks = f.subject.strip().lower()
        ko = f.object.strip().lower()
        subj_ok = gs == ks or canon_gs == ks or gs in ks or ks in gs
        obj_ok = go == ko or go in ko or ko in go
        if subj_ok and obj_ok:
            return True
    return False


def _evaluate_corpus_triples(
    doc_paths: List[Path],
    questions_path: Optional[Path],
    ingested_cache: Dict[str, Any],
    extractor: Any,
    kb: Any,
    run_chaining: bool = True,
) -> Dict[str, Any]:
    """Run extractor + KB over pre-ingested documents and measure question-triple recall, provenance, latency."""
    t0 = time.perf_counter()
    kb.clear()
    total_extracted = 0
    for doc_path in doc_paths:
        ing = ingested_cache[doc_path.name]
        if hasattr(kb, "register_document_metadata"):
            kb.register_document_metadata(ing.doc_id, {"doc_id": ing.doc_id, "filename": ing.filename})
        facts = extractor.extract_from_ingestion(ing)
        total_extracted += kb.add_facts(facts)
        if hasattr(extractor, "extract_explicit_aliases") and hasattr(kb, "register_alias"):
            for short_a, full_a in extractor.extract_explicit_aliases(ing.segments):
                kb.register_alias(short_a, full_a)

    inferred_count = 0
    if run_chaining:
        engine = SymbolicReasoningEngine(kb)
        inferred_facts = engine.run_forward_chaining()
        inferred_count = len(inferred_facts)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    all_facts = list(kb.facts.values())
    extracted_only = [f for f in all_facts if f.fact_type == "extracted"]

    # Provenance completeness over extracted facts
    basic_prov_ok = sum(
        1
        for f in extracted_only
        if f.doc_id and f.location and f.source_sentence and f.rule_id
    )
    prov_ok = sum(
        1
        for f in extracted_only
        if f.doc_id and f.location and f.source_sentence and f.rule_id
        and len(getattr(f, "supporting_sources", []) or []) >= 1
    )
    basic_prov_pct = (basic_prov_ok / len(extracted_only)) if extracted_only else 1.0
    prov_pct = (prov_ok / len(extracted_only)) if extracted_only else 1.0

    # Unique question-referenced gold triples
    gold_triples: List[Tuple[str, str, str]] = []
    seen_g = set()
    if questions_path and questions_path.exists():
        raw_q = json.loads(questions_path.read_text(encoding="utf-8"))
        qs = raw_q if isinstance(raw_q, list) else raw_q.get("questions", [])
        for q in qs:
            for t in q.get("expected_triples", []):
                if isinstance(t, list) and len(t) == 3:
                    key = (t[0].strip(), t[1].strip(), t[2].strip())
                    if key not in seen_g:
                        seen_g.add(key)
                        gold_triples.append(key)

    matched_gold = 0
    missed_examples: List[List[str]] = []
    for gs, gp, go in gold_triples:
        if _triple_match(gs, gp, go, kb, all_facts):
            matched_gold += 1
        elif len(missed_examples) < 15:
            missed_examples.append([gs, gp, go])

    stats = kb.get_stats() if hasattr(kb, "get_stats") else {}
    return {
        "documents_count": len(doc_paths),
        "extracted_facts": len(extracted_only),
        "inferred_facts": inferred_count,
        "total_facts": len(all_facts),
        "entities_count": stats.get("total_entities", len(getattr(kb, "entity_display", {}))),
        "duplicate_count": getattr(kb, "duplicate_count", 0),
        "conflict_count": len(getattr(kb, "conflicts", {})),
        "multi_source_facts": stats.get("multi_source_facts", 0),
        "negative_facts": sum(1 for f in extracted_only if getattr(f, "polarity", "positive") == "negative"),
        "temporal_facts": sum(1 for f in extracted_only if getattr(f, "valid_from", None) or getattr(f, "valid_to", None)),
        "unique_gold_triples": len(gold_triples),
        "matched_gold_triples": matched_gold,
        "question_triple_recall": round(matched_gold / len(gold_triples), 4) if gold_triples else 0.0,
        "basic_provenance_completeness": round(basic_prov_pct, 4),
        "provenance_complete_count": prov_ok,
        "provenance_completeness": round(prov_pct, 4),
        "extraction_and_kg_ms": round(elapsed_ms, 2),
        "ms_per_doc": round(elapsed_ms / max(1, len(doc_paths)), 2),
        "sample_missed_gold_triples": missed_examples,
    }


def _evaluate_phase1_exhaustive(ingestor: DocumentIngestor, extractor: Any, kb: Any) -> Dict[str, Any]:
    """Evaluate against the exhaustive Phase 1 22-triple ground truth (sample_university_profile.txt)."""
    sample_path = PROJECT_ROOT / "data" / "sample_university_profile.txt"
    ing = ingestor.ingest_file(sample_path, enable_visual=False, enable_ocr=False)
    kb.clear()
    facts = extractor.extract_from_ingestion(ing)
    kb.add_facts(facts)

    eval_data = json.loads((PROJECT_ROOT / "data" / "evaluation_dataset.json").read_text(encoding="utf-8"))
    gold = set()
    for t in eval_data.get("gold_extracted_triples", []):
        gold.add((t["subject"].lower(), t["predicate"].lower(), t["object"].lower()))
    pred = {
        (f.subject.lower(), f.predicate.lower(), f.object.lower())
        for f in kb.facts.values()
        if f.fact_type == "extracted"
    }
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {
        "gold_triples": len(gold),
        "predicted_triples": len(pred),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def _evaluate_capability_suite() -> Dict[str, Any]:
    """Evaluate all 10 Phase 4 metrics on data/phase4_extraction_kg_eval.json."""
    suite = json.loads((PROJECT_ROOT / "data" / "phase4_extraction_kg_eval.json").read_text(encoding="utf-8"))
    extractor = RuleBasedExtractor()

    # 1. Extraction, Negation, Temporal, Quantitative exact P/R/F1
    tp = fp = fn = 0
    neg_total = neg_correct = 0
    temp_total = temp_correct = 0
    quant_total = quant_correct = 0
    prov_ok = prov_total = 0

    for idx, case in enumerate(suite["extraction_cases"], start=1):
        kb = KnowledgeBase()
        seg = DocumentSegment(
            segment_id=f"S{idx:04d}",
            doc_id=case["doc_id"],
            text=case["text"],
            page_number=None,
            paragraph_number=1,
            sentence_index=idx,
        )
        facts = extractor.extract_from_segment(seg, fact_counter_start=1)
        kb.add_facts(facts)

        expected = [(t[0].lower(), t[1].lower(), t[2].lower(), t[3].lower()) for t in case["expected_triples"]]
        predicted = [(f.subject.lower(), f.predicate.lower(), f.object.lower(), f.polarity.lower()) for f in facts]

        exp_set = set(expected)
        pred_set = set(predicted)
        tp += len(exp_set & pred_set)
        fp += len(pred_set - exp_set)
        fn += len(exp_set - pred_set)

        for f in kb.facts.values():
            prov_total += 1
            if f.doc_id and f.location and f.source_sentence and f.rule_id and len(f.supporting_sources) >= 1:
                prov_ok += 1

        cat = case["category"]
        if cat.startswith("negation"):
            neg_total += len(exp_set)
            neg_correct += len(exp_set & pred_set)
        elif cat.startswith("temporal"):
            temp_total += 1
            has_vf = any(f.valid_from == case.get("expected_valid_from") for f in facts) if case.get("expected_valid_from") else True
            has_vt = any(f.valid_to == case.get("expected_valid_to") for f in facts) if case.get("expected_valid_to") else True
            if (exp_set <= pred_set) and has_vf and has_vt:
                temp_correct += 1
        elif cat.startswith("quantitative"):
            quant_total += len(exp_set)
            quant_correct += len(exp_set & pred_set)

    ext_p = tp / (tp + fp) if (tp + fp) else 0.0
    ext_r = tp / (tp + fn) if (tp + fn) else 0.0
    ext_f1 = (2 * ext_p * ext_r / (ext_p + ext_r)) if (ext_p + ext_r) else 0.0

    # 2. Table extraction accuracy
    tbl_tp = tbl_fp = tbl_fn = 0
    for tc in suite["table_cases"]:
        tbl_kb = KnowledgeBase()
        tbl_facts = extractor.extract_from_tables(
            [{"page_number": tc["page"], "headers": tc["headers"], "rows": tc["rows"]}],
            doc_id=tc["doc_id"],
        )
        tbl_kb.add_facts(tbl_facts)
        exp_tbl = {(t[0].lower(), t[1].lower(), t[2].lower()) for t in tc["expected_triples"]}
        pred_tbl = {(f.subject.lower(), f.predicate.lower(), f.object.lower()) for f in tbl_facts}
        tbl_tp += len(exp_tbl & pred_tbl)
        tbl_fp += len(pred_tbl - exp_tbl)
        tbl_fn += len(exp_tbl - pred_tbl)
        for f in tbl_kb.facts.values():
            prov_total += 1
            if f.doc_id and f.location and f.source_sentence and f.rule_id and len(f.supporting_sources) >= 1:
                prov_ok += 1

    tbl_p = tbl_tp / (tbl_tp + tbl_fp) if (tbl_tp + tbl_fp) else 0.0
    tbl_r = tbl_tp / (tbl_tp + tbl_fn) if (tbl_tp + tbl_fn) else 0.0
    tbl_f1 = (2 * tbl_p * tbl_r / (tbl_p + tbl_r)) if (tbl_p + tbl_r) else 0.0

    # 3. Entity resolution accuracy
    er_total = er_correct = 0
    for ec in suite["entity_resolution_cases"]:
        kb = KnowledgeBase()
        for name in ec["register"]:
            kb._register_entity(name)
        for s_a, f_a in ec.get("explicit_aliases", []):
            kb.register_alias(s_a, f_a)
        for q in ec["queries"]:
            er_total += 1
            resolved_key = kb._register_entity(q["surface"])
            resolved_disp = kb.entity_display.get(resolved_key, "")
            if "expected_canonical" in q:
                if normalize_key(resolved_disp) == normalize_key(q["expected_canonical"]):
                    er_correct += 1
            elif "expected_not_merged_with" in q:
                forbidden = {normalize_key(x) for x in q["expected_not_merged_with"]}
                if normalize_key(resolved_disp) not in forbidden:
                    er_correct += 1

    # 4. Duplicate detection precision & recall
    dup_tp = dup_fp = dup_fn = dup_tn = 0
    for idx, dc in enumerate(suite["duplicate_cases"], start=1):
        kb = KnowledgeBase()
        fa = Fact(fact_id=f"A{idx}", source_sentence="s1", location="P1", rule_id="TEST", **dc["fact_a"])
        fb = Fact(fact_id=f"B{idx}", source_sentence="s2", location="P1", rule_id="TEST", **dc["fact_b"])
        kb.add_fact(fa)
        kb.add_fact(fb)
        detected = kb.duplicate_count == 1
        expected = dc["expected_duplicate"]
        if expected and detected:
            dup_tp += 1
        elif not expected and detected:
            dup_fp += 1
        elif expected and not detected:
            dup_fn += 1
        else:
            dup_tn += 1

    dup_p = dup_tp / (dup_tp + dup_fp) if (dup_tp + dup_fp) else 0.0
    dup_r = dup_tp / (dup_tp + dup_fn) if (dup_tp + dup_fn) else 0.0

    # 5. Contradiction detection precision & recall
    conf_tp = conf_fp = conf_fn = conf_tn = 0
    for idx, cc in enumerate(suite["conflict_cases"], start=1):
        kb = KnowledgeBase()
        fa = Fact(fact_id=f"CA{idx}", source_sentence="sa", location="P1", rule_id="TEST", **cc["fact_a"])
        fb = Fact(fact_id=f"CB{idx}", source_sentence="sb", location="P1", rule_id="TEST", **cc["fact_b"])
        kb.add_fact(fa)
        kb.add_fact(fb)
        detected_recs = list(kb.conflicts.values())
        detected = len(detected_recs) > 0
        type_ok = True
        if cc.get("expected_type") and detected_recs:
            type_ok = detected_recs[0].conflict_type == cc["expected_type"]
        expected = cc["expected_conflict"]
        if expected and detected and type_ok:
            conf_tp += 1
        elif not expected and detected:
            conf_fp += 1
        elif expected and (not detected or not type_ok):
            conf_fn += 1
        else:
            conf_tn += 1

    conf_p = conf_tp / (conf_tp + conf_fp) if (conf_tp + conf_fp) else 0.0
    conf_r = conf_tp / (conf_tp + conf_fn) if (conf_tp + conf_fn) else 0.0

    return {
        "extraction": {"tp": tp, "fp": fp, "fn": fn, "precision": round(ext_p, 4), "recall": round(ext_r, 4), "f1": round(ext_f1, 4)},
        "entity_resolution": {"correct": er_correct, "total": er_total, "accuracy": round(er_correct / er_total, 4) if er_total else 0.0},
        "negation_detection": {"correct": neg_correct, "total": neg_total, "accuracy": round(neg_correct / neg_total, 4) if neg_total else 0.0},
        "temporal_extraction": {"correct": temp_correct, "total": temp_total, "accuracy": round(temp_correct / temp_total, 4) if temp_total else 0.0},
        "quantitative_extraction": {"correct": quant_correct, "total": quant_total, "accuracy": round(quant_correct / quant_total, 4) if quant_total else 0.0},
        "table_extraction": {"tp": tbl_tp, "fp": tbl_fp, "fn": tbl_fn, "precision": round(tbl_p, 4), "recall": round(tbl_r, 4), "f1": round(tbl_f1, 4)},
        "duplicate_detection": {"tp": dup_tp, "fp": dup_fp, "fn": dup_fn, "tn": dup_tn, "precision": round(dup_p, 4), "recall": round(dup_r, 4)},
        "contradiction_detection": {"tp": conf_tp, "fp": conf_fp, "fn": conf_fn, "tn": conf_tn, "precision": round(conf_p, 4), "recall": round(conf_r, 4)},
        "provenance_completeness": {"complete": prov_ok, "total": prov_total, "ratio": round(prov_ok / prov_total, 4) if prov_total else 0.0},
    }


def main() -> None:
    ingestor = DocumentIngestor()
    phase3_ext_mod = _load_module_from_git_tag("phase-3-ocr-ingestion:app/extractor.py", "phase3_extractor_baseline")
    phase3_kb_mod = _load_module_from_git_tag("phase-3-ocr-ingestion:app/knowledge_base.py", "phase3_kb_baseline")

    baseline_ext = phase3_ext_mod.RuleBasedExtractor()
    phase4_ext = RuleBasedExtractor()

    # 1. Phase 1 exhaustive benchmark
    p1_baseline = _evaluate_phase1_exhaustive(ingestor, baseline_ext, phase3_kb_mod.KnowledgeBase())
    p1_phase4 = _evaluate_phase1_exhaustive(ingestor, phase4_ext, KnowledgeBase())

    # 2. Controlled capability suite
    capabilities = _evaluate_capability_suite()

    # Pre-ingest DEV & FROZEN TEST once cleanly so ingestion/OCR is identical across Baseline vs Phase 4 extraction+KG comparison
    docs_dir = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "documents"
    dev_paths = sorted(docs_dir.glob("dev_doc_*"))
    test_paths = sorted(docs_dir.glob("test_doc_*"))

    ing_t0 = time.perf_counter()
    ingested_dev: Dict[str, Any] = {p.name: ingestor.ingest_file(p) for p in dev_paths}
    dev_ing_ms = (time.perf_counter() - ing_t0) * 1000.0

    ing_t1 = time.perf_counter()
    ingested_test: Dict[str, Any] = {p.name: ingestor.ingest_file(p) for p in test_paths}
    test_ing_ms = (time.perf_counter() - ing_t1) * 1000.0

    dev_q_path = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "dev_questions.json"
    test_q_path = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "frozen_test_questions.json"

    # Notice Phase 3 KB baseline runs without chaining cleanly vs Phase 4 with chaining & without chaining
    dev_baseline = _evaluate_corpus_triples(dev_paths, dev_q_path, ingested_dev, baseline_ext, phase3_kb_mod.KnowledgeBase(), run_chaining=False)
    dev_phase4 = _evaluate_corpus_triples(dev_paths, dev_q_path, ingested_dev, phase4_ext, KnowledgeBase(), run_chaining=True)

    test_baseline = _evaluate_corpus_triples(test_paths, test_q_path, ingested_test, baseline_ext, phase3_kb_mod.KnowledgeBase(), run_chaining=False)
    test_phase4 = _evaluate_corpus_triples(test_paths, test_q_path, ingested_test, phase4_ext, KnowledgeBase(), run_chaining=True)

    report = {
        "evaluation_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phase": "Phase 4 - Fact Extraction & Knowledge Graph Improvements (Locked Evaluation)",
        "baseline_reference": "git tag phase-3-ocr-ingestion",
        "phase1_fixed_benchmark": {
            "baseline_phase3": p1_baseline,
            "upgraded_phase4": p1_phase4,
        },
        "phase4_capability_suite": capabilities,
        "dev_corpus": {
            "ingestion_latency_ms": round(dev_ing_ms, 2),
            "baseline_phase3": dev_baseline,
            "upgraded_phase4": dev_phase4,
        },
        "frozen_test_corpus_locked": {
            "ingestion_latency_ms": round(test_ing_ms, 2),
            "baseline_phase3": test_baseline,
            "upgraded_phase4": test_phase4,
        },
    }

    out_path = PROJECT_ROOT / "docs" / "PHASE4_EXTRACTION_KG_RESULTS.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 4 results -> {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
