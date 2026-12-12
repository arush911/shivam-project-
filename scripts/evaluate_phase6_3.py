"""Phase 6.3 Integrated System Evaluation, Determinism & Longitudinal Benchmark Script.

Reuses Phase 6.1 and Phase 6.2 evaluation helpers while verifying:
  - End-to-end multi-format ingestion/extraction/KB/QA integration traces & latencies (CPU)
  - Confidence monotonicity invariant (inferred <= 0.90 * min(premise confidences))
  - Side-effect-free read-only QA over KB (kb.facts unchanged by ask()/backward_chain())
  - Two-run full DEV (360) and Capability (122) determinism across facts, KB, conflicts,
    answers, evidence references, confidence, and answer states
  - Comparison against accepted Phase 6.2 baseline (docs/PHASE6_2_RESULTS.json)
  - Single post-lock longitudinal aggregate pass on Historical Frozen Holdout (240)

Outputs:
  - docs/PHASE6_3_RESULTS.json
"""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import EvaluationRunner
from app.ingestion import DocumentIngestor
from app.knowledge_base import KnowledgeBase, normalize_key
from app.ocr_extractor import get_ocr_extractor
from app.pipeline import SymbolicQAPipeline
from app.visual_document_classifier import detect_compute_device
from scripts.evaluate_phase5_1 import _evaluate_phase51_suite
from scripts.evaluate_phase5_1_corrective import (
    CANONICAL_DEV_COMP_10,
    CANONICAL_TEST_COMP_10,
    LEGACY_P5_DEV_COMP_12,
    UNION_TEST_COMP_12,
    _percentile,
)
from scripts.evaluate_phase6_1 import _compute_qa_correct_qids, _evaluate_gold_strict
from scripts.evaluate_phase6_2 import _eval_split_stage
from tests.test_phase6_3_integration import (
    _build_docx_bytes_with_repeated_header,
    _build_scanned_image_bytes,
    _build_text_pdf_bytes,
)


def _git_cmd(args: List[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=str(PROJECT_ROOT), text=True, encoding="utf-8").strip()


def _run_integration_scenarios() -> Dict[str, Any]:
    """Run representative TXT, DOCX, PDF, Scanned OCR+Table, and Multi-Doc Conflict workflows."""
    scenarios: List[Dict[str, Any]] = []

    # 1. TXT Multi-section & yearless temporal check
    txt_bytes = (
        "1. North Wing Operations\n\nNorth Wing Lab is located in Hyderabad.\n"
        "- baseline calibration log\n\nNorth Wing Lab uses Cryo Pumps.\n\n"
        "2. South Wing Operations\n\nOn 14 March, Dr Alan Mercer passed away suddenly.\n"
    ).encode("utf-8")
    p_txt = SymbolicQAPipeline()
    t0 = time.perf_counter()
    r_txt = p_txt.process_bytes(txt_bytes, "multi_section.txt", append=False)
    t_ing_txt = (time.perf_counter() - t0) * 1000.0
    t_q0 = time.perf_counter()
    a_txt = p_txt.ask("What does North Wing Lab use?")
    t_qa_txt = (time.perf_counter() - t_q0) * 1000.0
    scenarios.append(
        {
            "scenario": "TXT_MultiSection_Temporal",
            "format": ".txt",
            "ingestion_and_kb_ms": round(t_ing_txt, 2),
            "qa_ms": round(t_qa_txt, 4),
            "extracted_count": r_txt["extracted_count"],
            "question": "What does North Wing Lab use?",
            "direct_answer": a_txt.direct_answer,
            "answer_state": a_txt.answer_state,
            "confidence": a_txt.confidence,
            "section_context": a_txt.supporting_facts[0]["section_context"] if a_txt.supporting_facts else None,
            "evidence_count": len(a_txt.supporting_facts),
            "passed": a_txt.answerable and "Cryo Pumps" in a_txt.direct_answer,
        }
    )

    # 2. DOCX Repeated Table Header Dedup & Table QA
    p_docx = SymbolicQAPipeline()
    t0 = time.perf_counter()
    r_docx = p_docx.process_bytes(_build_docx_bytes_with_repeated_header(), "specs_repeat.docx", append=False)
    t_ing_docx = (time.perf_counter() - t0) * 1000.0
    t_q0 = time.perf_counter()
    a_docx = p_docx.ask("What is the power of VX-40 Pump?")
    t_qa_docx = (time.perf_counter() - t_q0) * 1000.0
    scenarios.append(
        {
            "scenario": "DOCX_RepeatedHeader_TableQA",
            "format": ".docx",
            "ingestion_and_kb_ms": round(t_ing_docx, 2),
            "qa_ms": round(t_qa_docx, 4),
            "tables_detected": len(p_docx.last_ingestion.tables) if p_docx.last_ingestion else 0,
            "table_rows_retained": len(p_docx.last_ingestion.tables[0]["rows"]) if (p_docx.last_ingestion and p_docx.last_ingestion.tables) else 0,
            "question": "What is the power of VX-40 Pump?",
            "direct_answer": a_docx.direct_answer,
            "answer_state": a_docx.answer_state,
            "confidence": a_docx.confidence,
            "evidence_count": len(a_docx.supporting_facts),
            "passed": a_docx.answerable and "28.5" in a_docx.direct_answer and len(p_docx.last_ingestion.tables[0]["rows"]) == 2,
        }
    )

    # 3. Text PDF Multi-Page + Passive + Negation + Missing Info + Multi-Doc Conflict
    p_pdf = SymbolicQAPipeline()
    t0 = time.perf_counter()
    r_pdf = p_pdf.process_bytes(_build_text_pdf_bytes(), "helios_propulsion.pdf", append=False, enable_visual=True, enable_ocr=True)
    t_ing_pdf = (time.perf_counter() - t0) * 1000.0
    a_mh = p_pdf.ask("Where is Nexus Sensor Wing located?")
    a_neg = p_pdf.ask("Does Nexus Sensor Wing use halogen lamps?")
    p_pdf.process_bytes(b"Helios Robotics Institute is located in Chennai.\n", "helios_conflict.txt", append=True, enable_visual=False, enable_ocr=False)
    a_conf = p_pdf.ask("Where is Nexus Sensor Wing located?")
    p_pdf.delete_document("helios_conflict.txt")
    a_rest = p_pdf.ask("Where is Nexus Sensor Wing located?")
    scenarios.append(
        {
            "scenario": "PDF_MultiPage_MultiHop_Negation_Conflict_Deletion",
            "format": ".pdf+.txt",
            "ingestion_and_kb_ms": round(t_ing_pdf, 2),
            "extracted_count": r_pdf["extracted_count"],
            "multihop_before_conflict": {"answer": a_mh.direct_answer, "confidence": a_mh.confidence, "state": a_mh.answer_state},
            "negation_refutation": {"answer": a_neg.direct_answer, "answerable": a_neg.answerable, "evidence_count": len(a_neg.supporting_facts)},
            "multihop_under_conflict": {"answer": a_conf.direct_answer, "answerable": a_conf.answerable, "state": a_conf.answer_state, "confidence": a_conf.confidence},
            "multihop_after_deletion": {"answer": a_rest.direct_answer, "answerable": a_rest.answerable, "confidence": a_rest.confidence},
            "passed": bool(
                a_mh.answerable and "Pune" in a_mh.direct_answer
                and a_neg.answerable and a_neg.direct_answer.startswith("No")
                and not a_conf.answerable
                and a_rest.answerable and "Pune" in a_rest.direct_answer
            ),
        }
    )

    # 4. Scanned Image (ResNet-18 + OCR Prose + OCR Table)
    p_scan = SymbolicQAPipeline()
    t0 = time.perf_counter()
    r_scan = p_scan.process_bytes(_build_scanned_image_bytes(include_table=True), "quantum_scan.png", append=False, enable_visual=True, enable_ocr=True)
    t_ing_scan = (time.perf_counter() - t0) * 1000.0
    a_scan_mh = p_scan.ask("Where is Adaptive Mirror Unit located?")
    a_scan_tbl = p_scan.ask("What is the power of Laser Bench L1?")
    scenarios.append(
        {
            "scenario": "ScannedImage_ResNet18_OCR_Table_And_MultiHop",
            "format": ".png",
            "ingestion_and_kb_ms": round(t_ing_scan, 2),
            "ocr_avg_confidence": r_scan["ingestion"].get("ocr_avg_confidence"),
            "tables_detected": len(p_scan.last_ingestion.tables) if p_scan.last_ingestion else 0,
            "visual_regions": p_scan.last_ingestion.visual_summary.get("total_regions", 0) if p_scan.last_ingestion else 0,
            "multihop_answer": {"answer": a_scan_mh.direct_answer, "confidence": a_scan_mh.confidence, "ocr_prop": a_scan_mh.supporting_facts[0].get("ocr_confidence") if a_scan_mh.supporting_facts else None},
            "ocr_table_answer": {"answer": a_scan_tbl.direct_answer, "confidence": a_scan_tbl.confidence, "answerable": a_scan_tbl.answerable},
            "passed": bool(a_scan_mh.answerable and "Chennai" in a_scan_mh.direct_answer and a_scan_tbl.answerable and "19.5" in a_scan_tbl.direct_answer),
        }
    )

    return {
        "total_scenarios": len(scenarios),
        "passed_scenarios": sum(1 for s in scenarios if s["passed"]),
        "scenarios": scenarios,
    }


def _run_dev_pass(
    doc_ing_cache: Dict[str, Any],
    dev_qs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    pipe = SymbolicQAPipeline()
    stems: Dict[str, str] = {}
    t0 = time.perf_counter()
    for stem, ing in sorted(doc_ing_cache.items()):
        pipe._apply_ingestion(ing, append=True, elapsed_ms=0.0)
        stems[stem] = ing.doc_id
    extract_kb_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Check post-ingestion KB invariance (no backward_chain mutation during ask)
    pre_qa_fact_ids = sorted(pipe.kb.facts.keys())
    pre_qa_inferred_sig = sorted(
        (f.fact_id, f.subject, f.predicate, f.object, f.confidence, f.ocr_confidence, f.section_context)
        for f in pipe.kb.facts.values()
        if f.fact_type == "inferred"
    )

    # Verify confidence bound on EVERY inferred fact
    inferred_facts = [f for f in pipe.kb.facts.values() if f.fact_type == "inferred"]
    conf_bound_violations = []
    for inf in inferred_facts:
        prems = [pipe.kb.get_fact(pid) for pid in inf.premise_ids if pipe.kb.get_fact(pid)]
        if prems:
            max_allowed = round(min(float(p.confidence) for p in prems) * 0.90 + 1e-6, 4)
            if inf.confidence > max_allowed:
                conf_bound_violations.append((inf.fact_id, inf.confidence, max_allowed))

    qa_scoped, traces_scoped = _eval_split_stage(
        dev_qs, stems, pipe, CANONICAL_DEV_COMP_10, LEGACY_P5_DEV_COMP_12,
        entity_res_v2=True, conflict_safe=True, scoped=True, collect_failures=True,
    )
    qa_global, traces_global = _eval_split_stage(
        dev_qs, stems, pipe, CANONICAL_DEV_COMP_10, LEGACY_P5_DEV_COMP_12,
        entity_res_v2=True, conflict_safe=True, scoped=False, collect_failures=True,
    )

    post_qa_fact_ids = sorted(pipe.kb.facts.keys())
    qa_correct_qids = _compute_qa_correct_qids(dev_qs, traces_scoped)
    gold_metrics = _evaluate_gold_strict(pipe, dev_qs, qa_correct_qids)

    # Build rich full determinism signature covering answers, evidence refs, answer_states & conflicts
    scoped_full_sig: List[Tuple[Any, ...]] = []
    for q in dev_qs:
        ans = pipe.ask(q["question"], doc_id=stems[Path(q["doc_ids"][0]).stem] if len(q.get("doc_ids") or []) == 1 and q.get("category") not in {"conflict", "ambiguity", "multi_doc"} else None)
        scoped_full_sig.append(
            (
                q["id"],
                ans.direct_answer,
                ans.status,
                ans.answerable,
                ans.answer_state,
                ans.abstention_reason,
                ans.confidence,
                [f["fact_id"] for f in ans.supporting_facts],
                ans.source_sentences,
                [c["description"] for c in ans.conflicts],
            )
        )

    post_full_ask_fact_ids = sorted(pipe.kb.facts.keys())

    raw_facts_sig = sorted(
        (f.doc_id, f.rule_id, f.subject, f.predicate, f.object, f.polarity, f.confidence, f.ocr_confidence, f.section_context)
        for fs in pipe._doc_extracted_facts.values()
        for f in fs
    )

    return {
        "extract_and_kb_ms": extract_kb_ms,
        "kb_summary": {
            "raw_extracted_facts": sum(len(fs) for fs in pipe._doc_extracted_facts.values()),
            "kb_extracted_facts": sum(1 for f in pipe.kb.facts.values() if f.fact_type == "extracted"),
            "kb_inferred_facts": len(inferred_facts),
            "kb_total_facts": len(pipe.kb.facts),
            "entities": len(pipe.kb.entity_display),
            "aliases": len(pipe.kb.alias_to_canonical),
            "direct_conflicts": len(pipe.kb.conflicts),
            "suppressed_conflict_inferences": len(pipe.engine.suppressed_conflict_inferences),
        },
        "confidence_bound_check": {
            "inferred_checked": len(inferred_facts),
            "violations": conf_bound_violations,
            "all_inferred_bounded_below_premises": len(conf_bound_violations) == 0,
        },
        "kb_immutable_during_qa": (pre_qa_fact_ids == post_qa_fact_ids == post_full_ask_fact_ids),
        "gold_recovery": gold_metrics,
        "dev_qa_scoped": qa_scoped,
        "dev_qa_global": qa_global,
        "_sig": {
            "raw_facts": raw_facts_sig,
            "entities": sorted(pipe.kb.entity_display.items()),
            "entity_ids": sorted(pipe.kb.entity_ids.items()),
            "aliases": sorted(pipe.kb.alias_to_canonical.items()),
            "inferred": pre_qa_inferred_sig,
            "conflicts": sorted((k, c.description, tuple(c.fact_ids)) for k, c in pipe.kb.conflicts.items()),
            "scoped_traces_eval": traces_scoped,
            "global_traces_eval": traces_global,
            "full_qa_payload_sig": scoped_full_sig,
        },
    }


def main() -> None:
    t_suite_start = time.perf_counter()

    # 1. Integration Scenarios (TXT, DOCX, PDF, Scanned+Table, Multi-Doc Conflict)
    integration_report = _run_integration_scenarios()

    # 2. Ingest DEV corpus once, measure OCR & ingestion latencies
    docs_dir = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "documents"
    dev_doc_paths = sorted(docs_dir.glob("dev_doc_*"))
    dev_qs_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "dev_questions.json").read_text(encoding="utf-8"))
    dev_qs = dev_qs_raw if isinstance(dev_qs_raw, list) else dev_qs_raw["questions"]

    ingestor = DocumentIngestor()
    doc_ing_cache: Dict[str, Any] = {}
    t_ing0 = time.perf_counter()
    ocr_scan_latencies: List[float] = []
    for p in dev_doc_paths:
        t_d = time.perf_counter()
        ing = ingestor.ingest_file(p, enable_visual=True, enable_ocr=True)
        dt_ms = (time.perf_counter() - t_d) * 1000.0
        assert ing.success, f"DEV ingestion failed: {p}"
        if ing.ocr_used:
            ocr_scan_latencies.append(round(dt_ms, 2))
        doc_ing_cache[p.stem] = ing
    dev_ingestion_ms = round((time.perf_counter() - t_ing0) * 1000.0, 2)

    # 3. Two Identical DEV Runs for Strict Determinism Check
    dev_r1 = _run_dev_pass(doc_ing_cache, dev_qs)
    dev_r2 = _run_dev_pass(doc_ing_cache, dev_qs)
    sig1, sig2 = dev_r1.pop("_sig"), dev_r2.pop("_sig")

    # 4. Capability 122 Two-Run & Phase 1 Fixed 20
    p1_eval = EvaluationRunner(project_root=PROJECT_ROOT).run(include_integrated_scan=False)
    cap1 = _evaluate_phase51_suite()
    cap2 = _evaluate_phase51_suite()
    cap_sig1 = [(c["id"], c["actual_answer"], c["actual_status"], c["actual_answerable"]) for c in cap1["cases"]]
    cap_sig2 = [(c["id"], c["actual_answer"], c["actual_status"], c["actual_answerable"]) for c in cap2["cases"]]

    determinism = {
        "extracted_facts_exact": sig1["raw_facts"] == sig2["raw_facts"],
        "kb_entities_exact": sig1["entities"] == sig2["entities"],
        "entity_ids_exact": sig1["entity_ids"] == sig2["entity_ids"],
        "aliases_exact": sig1["aliases"] == sig2["aliases"],
        "inferred_facts_exact": sig1["inferred"] == sig2["inferred"],
        "conflicts_exact": sig1["conflicts"] == sig2["conflicts"],
        "dev_360_scoped_answers_exact": sig1["scoped_traces_eval"] == sig2["scoped_traces_eval"],
        "dev_360_global_answers_exact": sig1["global_traces_eval"] == sig2["global_traces_eval"],
        "dev_360_evidence_state_confidence_exact": sig1["full_qa_payload_sig"] == sig2["full_qa_payload_sig"],
        "capability_122_exact": cap_sig1 == cap_sig2,
        "all_exact": (
            sig1 == sig2 and cap_sig1 == cap_sig2
        ),
    }

    # 5. Locked Historical Frozen Holdout (240) - Single Pass Post-Lock, Aggregate Only
    test_doc_paths = sorted(docs_dir.glob("test_doc_*"))
    test_pipe = SymbolicQAPipeline()
    test_stems: Dict[str, str] = {}
    t_f0 = time.perf_counter()
    for tp in test_doc_paths:
        res_t = test_pipe.process_file(tp, append=True, enable_visual=True, enable_ocr=True)
        assert res_t["success"], f"Frozen doc failed: {tp}"
        test_stems[tp.stem] = test_pipe.last_ingestion.doc_id
    frozen_ingestion_ms = round((time.perf_counter() - t_f0) * 1000.0, 2)

    test_qs_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "frozen_test_questions.json").read_text(encoding="utf-8"))
    test_qs = test_qs_raw if isinstance(test_qs_raw, list) else test_qs_raw["questions"]
    frozen_scoped, _ = _eval_split_stage(
        test_qs, test_stems, test_pipe, CANONICAL_TEST_COMP_10, UNION_TEST_COMP_12,
        entity_res_v2=True, conflict_safe=True, scoped=True, collect_failures=False,
    )
    frozen_global, _ = _eval_split_stage(
        test_qs, test_stems, test_pipe, CANONICAL_TEST_COMP_10, UNION_TEST_COMP_12,
        entity_res_v2=True, conflict_safe=True, scoped=False, collect_failures=False,
    )

    p62_path = PROJECT_ROOT / "docs" / "PHASE6_2_RESULTS.json"
    p62_data = json.loads(p62_path.read_text(encoding="utf-8")) if p62_path.exists() else {}
    p62_s3 = p62_data.get("ablations_dev", {}).get("Stage_3_Full_Phase62_Conflict_Safe", {})
    p62_comp = {
        "phase62_dev_scoped_qa": p62_s3.get("dev_qa_scoped", {}).get("correct_answers"),
        "phase63_dev_scoped_qa": dev_r1["dev_qa_scoped"]["correct_answers"],
        "phase62_dev_global_qa": (p62_s3.get("dev_qa_global") or {}).get("correct_answers"),
        "phase63_dev_global_qa": dev_r1["dev_qa_global"]["correct_answers"],
        "phase62_dev_gold_strict": p62_s3.get("gold_recovery", {}).get("direct_extracted_strict", {}).get("count"),
        "phase63_dev_gold_strict": dev_r1["gold_recovery"]["direct_extracted_strict"]["count"],
        "phase62_frozen_scoped_qa": p62_data.get("frozen_test_240_longitudinal_aggregate_only", {}).get("scoped", {}).get("correct_answers"),
        "phase63_frozen_scoped_qa": frozen_scoped["correct_answers"],
    }

    app_hashes = {
        f"app/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((PROJECT_ROOT / "app").glob("*.py"))
    }

    results = {
        "evaluation_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phase": "Phase 6.3 - Integrated System Completion Evaluation",
        "code_head_during_eval": _git_cmd(["rev-parse", "HEAD"]),
        "verified_historical_tags": {
            "phase-1-baseline": _git_cmd(["rev-parse", "phase-1-baseline^{}"]),
            "phase-2-datasets": _git_cmd(["rev-parse", "phase-2-datasets^{}"]),
            "phase-3-ocr-ingestion": _git_cmd(["rev-parse", "phase-3-ocr-ingestion^{}"]),
            "phase-4-extraction-kg": _git_cmd(["rev-parse", "phase-4-extraction-kg^{}"]),
            "phase-5-question-reasoning": _git_cmd(["rev-parse", "phase-5-question-reasoning^{}"]),
            "phase-5.1-corrective-accepted": _git_cmd(["rev-parse", "phase-5.1-corrective-accepted^{}"]),
            "phase-6.0-audit": _git_cmd(["rev-parse", "phase-6.0-audit^{}"]),
            "phase-6.1-clause-understanding": _git_cmd(["rev-parse", "phase-6.1-clause-understanding^{}"]),
            "phase-6.2-accepted": _git_cmd(["rev-parse", "phase-6.2-accepted^{}"]),
        },
        "app_sha256": app_hashes,
        "compute_environment": {
            **detect_compute_device(),
            "ocr_available": get_ocr_extractor().is_available(),
            "cuda_status": "UNTESTED (CPU-only execution)",
        },
        "performance_ms": {
            "dev_15docs_ingestion_and_ocr_ms": dev_ingestion_ms,
            "dev_scanned_docs_individual_ms": ocr_scan_latencies,
            "dev_extract_and_kb_ms": dev_r1["extract_and_kb_ms"],
            "dev_qa_scoped_latency_ms": dev_r1["dev_qa_scoped"]["latency_ms"],
            "dev_qa_global_latency_ms": dev_r1["dev_qa_global"]["latency_ms"],
            "frozen_ingestion_and_kb_ms": frozen_ingestion_ms,
            "frozen_qa_scoped_latency_ms": frozen_scoped["latency_ms"],
            "total_eval_runtime_ms": round((time.perf_counter() - t_suite_start) * 1000.0, 2),
        },
        "integration_scenarios": integration_report,
        "determinism": determinism,
        "phase62_vs_phase63_comparison": p62_comp,
        "phase1_fixed_20": p1_eval["metrics"],
        "capability_122_suite": {k: v for k, v in cap1.items() if k != "cases"},
        "dev_evaluation": dev_r1,
        "frozen_test_240_longitudinal_aggregate_only": {
            "disclosure": "Historical holdout run ONCE post-implementation lock for longitudinal aggregate regression verification; zero tuning conducted on frozen examples.",
            "scoped": frozen_scoped,
            "global": frozen_global,
        },
    }

    out_path = PROJECT_ROOT / "docs" / "PHASE6_3_RESULTS.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== PHASE 6.3 EVALUATION SUMMARY ===")
    print("Integration Scenarios Passed:", integration_report["passed_scenarios"], "/", integration_report["total_scenarios"])
    print("Inferred Confidence Bounded:", dev_r1["confidence_bound_check"]["all_inferred_bounded_below_premises"], "| KB Immutable During QA:", dev_r1["kb_immutable_during_qa"])
    print("Determinism All Exact:", determinism["all_exact"], determinism)
    print("Phase 1 Fixed 20:", p1_eval["metrics"]["correct_answers"], "/", p1_eval["metrics"]["total_questions"])
    print("Cap 122:", cap1["correct"], "/", cap1["total_cases"])
    print("DEV Scoped QA:", dev_r1["dev_qa_scoped"]["correct_answers"], "/", dev_r1["dev_qa_scoped"]["total_questions"], "Unsupp:", dev_r1["dev_qa_scoped"]["unsupported_answer_rate"]["unsupported"])
    print("DEV Global QA:", dev_r1["dev_qa_global"]["correct_answers"], "/", dev_r1["dev_qa_global"]["total_questions"], "Unsupp:", dev_r1["dev_qa_global"]["unsupported_answer_rate"]["unsupported"])
    print("Frozen Scoped 240:", frozen_scoped["correct_answers"], "/", frozen_scoped["total_questions"], "Unsupp:", frozen_scoped["unsupported_answer_rate"]["unsupported"])
    print("Frozen Global 240:", frozen_global["correct_answers"], "/", frozen_global["total_questions"], "Unsupp:", frozen_global["unsupported_answer_rate"]["unsupported"])


if __name__ == "__main__":
    main()
