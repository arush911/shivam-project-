"""Comprehensive Phase 5 Evaluation Script (Capability Suite, DEV, Phase 1 Fixed, and Locked Frozen Test).

Compares Phase 4 QA baseline (`phase-4-extraction-kg`) against the locked
Phase 5 Question Parser & Symbolic Reasoning system over identical Phase 4-upgraded
Knowledge Bases, keeping DEV, Capability, and Frozen Test metrics strictly separated.

Outputs machine-readable JSON to `docs/PHASE5_QA_RESULTS.json`.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer_generator import AnswerGenerator
from app.evaluation import EvaluationRunner
from app.knowledge_base import KnowledgeBase
from app.models import Fact
from app.pipeline import SymbolicQAPipeline
from app.question_processor import QuestionProcessor
from app.reasoning import SymbolicReasoningEngine


def _load_mod_from_tag(tag_path: str, module_name: str) -> types.ModuleType:
    src = subprocess.check_output(["git", "show", tag_path], cwd=str(PROJECT_ROOT), text=True, encoding="utf-8")
    mod = types.ModuleType(module_name)
    sys.modules[module_name] = mod
    exec(compile(src, tag_path, "exec"), mod.__dict__)
    return mod


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 4)
    return round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f), 4)


def _evaluate_qa_set(
    questions: List[Dict[str, Any]],
    stem_to_id: Dict[str, str],
    global_pipeline: SymbolicQAPipeline,
    use_phase4_legacy: bool = False,
    legacy_qp_cls: Any = None,
    legacy_reasoner_cls: Any = None,
    legacy_ag_cls: Any = None,
    scoped: bool = True,
) -> Dict[str, Any]:
    """Run deterministic QA over a benchmark set and compute full Phase 5 metrics."""
    latencies: List[float] = []
    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})

    total = len(questions)
    correct = 0
    exact_match = 0

    single_hop_tot = single_hop_ok = 0
    multihop_tot = multihop_ok = 0
    comp_tot = comp_ok = 0
    temp_tot = temp_ok = 0
    neg_conf_tot = neg_conf_ok = 0

    grounded_answers = 0
    answerable_preds = 0
    unsupported_preds = 0

    abs_tp = abs_fp = abs_fn = abs_tn = 0

    # Cache single-doc scoped KBs so evaluation is fast & consistent
    scoped_engines: Dict[str, Tuple[Any, Any, Any]] = {}
    if scoped:
        for stem, doc_id in stem_to_id.items():
            skb = KnowledgeBase()
            skb.add_facts(global_pipeline._doc_extracted_facts.get(doc_id, []))
            SymbolicReasoningEngine(skb).run_forward_chaining()
            if use_phase4_legacy:
                s_eng = legacy_reasoner_cls(skb)
                s_qp = legacy_qp_cls(skb)
                s_ag = legacy_ag_cls(s_eng)
            else:
                s_eng = SymbolicReasoningEngine(skb)
                s_qp = QuestionProcessor(skb)
                s_ag = AnswerGenerator(s_eng)
            scoped_engines[doc_id] = (skb, s_qp, s_ag)

    if use_phase4_legacy:
        g_eng = legacy_reasoner_cls(global_pipeline.kb)
        g_qp = legacy_qp_cls(global_pipeline.kb)
        g_ag = legacy_ag_cls(g_eng)
    else:
        g_eng = global_pipeline.engine
        g_qp = global_pipeline.question_processor
        g_ag = global_pipeline.answer_generator

    for q in questions:
        doc_scope = None
        if scoped and len(q.get("doc_ids", [])) == 1 and q["category"] not in {"conflict", "ambiguity", "multi_doc"}:
            doc_scope = stem_to_id.get(q["doc_ids"][0])

        _, qp_use, ag_use = scoped_engines[doc_scope] if (doc_scope and doc_scope in scoped_engines) else (global_pipeline.kb, g_qp, g_ag)

        t0 = time.perf_counter()
        parsed = qp_use.parse(q["question"])
        ans = ag_use.answer(parsed)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        cat = q["category"]
        by_cat[cat]["total"] += 1
        exp_answerable = bool(q["expected_answerable"])

        if ans.answerable:
            answerable_preds += 1
            if ans.supporting_facts and ans.source_sentences and ans.document_locations:
                grounded_answers += 1
            else:
                unsupported_preds += 1

        # Exact-match normalized comparison (stripping trailing period)
        norm_actual = ans.direct_answer.strip().rstrip(".").lower()
        norm_exp = str(q.get("expected_answer", "")).strip().rstrip(".").lower()
        if exp_answerable and ans.answerable and norm_actual == norm_exp:
            exact_match += 1

        if exp_answerable:
            terms = [t.lower() for t in q.get("expected_answer_contains", [])]
            is_ok = ans.answerable and all(t in ans.direct_answer.lower() for t in terms)
            if ans.answerable:
                abs_tn += 1
            else:
                abs_fn += 1
        else:
            if ans.answerable:
                unsupported_preds += 1
                abs_fp += 1
            else:
                abs_tp += 1

            is_ok = not ans.answerable
            exp_abs = q.get("expected_abstention_status")
            if exp_abs == "conflict_detected":
                is_ok = is_ok and (ans.status == "Conflicting evidence")
            elif exp_abs == "ambiguous_entity":
                is_ok = is_ok and (ans.status == "Ambiguous query")

        if is_ok:
            correct += 1
            by_cat[cat]["correct"] += 1

        if cat in {"single_hop", "table", "scanned", "quantitative"}:
            single_hop_tot += 1
            if is_ok:
                single_hop_ok += 1
        elif cat in {"multi_hop", "multi_doc"}:
            multihop_tot += 1
            if is_ok:
                multihop_ok += 1
        elif cat == "temporal":
            temp_tot += 1
            if is_ok:
                temp_ok += 1
        elif cat in {"conflict", "ambiguity"}:
            neg_conf_tot += 1
            if is_ok:
                neg_conf_ok += 1

        if q.get("category") == "comparison" or getattr(parsed, "intent", None) == "comparison":
            comp_tot += 1
            if is_ok:
                comp_ok += 1

    sorted_lat = sorted(latencies)
    abs_p = abs_tp / (abs_tp + abs_fp) if (abs_tp + abs_fp) else 0.0
    abs_r = abs_tp / (abs_tp + abs_fn) if (abs_tp + abs_fn) else 0.0

    return {
        "total_questions": total,
        "correct_answers": correct,
        "qa_accuracy": round(correct / total, 4) if total else 0.0,
        "exact_match_count": exact_match,
        "exact_match_accuracy": round(exact_match / total, 4) if total else 0.0,
        "single_hop_accuracy": {"correct": single_hop_ok, "total": single_hop_tot, "rate": round(single_hop_ok / single_hop_tot, 4) if single_hop_tot else 0.0},
        "multi_hop_accuracy": {"correct": multihop_ok, "total": multihop_tot, "rate": round(multihop_ok / multihop_tot, 4) if multihop_tot else 0.0},
        "temporal_reasoning_accuracy": {"correct": temp_ok, "total": temp_tot, "rate": round(temp_ok / temp_tot, 4) if temp_tot else 0.0},
        "comparison_accuracy": {"correct": comp_ok, "total": comp_tot, "rate": round(comp_ok / comp_tot, 4) if comp_tot else 0.0},
        "conflict_and_ambiguity_handling": {"correct": neg_conf_ok, "total": neg_conf_tot, "rate": round(neg_conf_ok / neg_conf_tot, 4) if neg_conf_tot else 0.0},
        "evidence_grounded_answer_rate": {"grounded": grounded_answers, "answerable_responses": answerable_preds, "rate": round(grounded_answers / answerable_preds, 4) if answerable_preds else 1.0},
        "unsupported_answer_rate": {"unsupported": unsupported_preds, "total": total, "rate": round(unsupported_preds / total, 4) if total else 0.0},
        "abstention_metrics": {"tp": abs_tp, "fp": abs_fp, "fn": abs_fn, "tn": abs_tn, "precision": round(abs_p, 4), "recall": round(abs_r, 4)},
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 4) if latencies else 0.0,
            "median": round(statistics.median(latencies), 4) if latencies else 0.0,
            "p95": _percentile(sorted_lat, 95.0),
        },
        "category_breakdown": {
            cat: {
                "correct": vals["correct"],
                "total": vals["total"],
                "accuracy": round(vals["correct"] / vals["total"], 4) if vals["total"] else 0.0,
            }
            for cat, vals in sorted(by_cat.items())
        },
    }


def _evaluate_capability_suite() -> Dict[str, Any]:
    """Evaluate all parser and reasoning component accuracies on data/phase5_qa_capability_eval.json."""
    suite = json.loads((PROJECT_ROOT / "data" / "phase5_qa_capability_eval.json").read_text(encoding="utf-8"))
    kb = KnowledgeBase()
    for item in suite["synthetic_facts"]:
        kb.add_fact(
            Fact(
                fact_id=item["fact_id"],
                subject=item["subject"],
                predicate=item["predicate"],
                object=item["object"],
                source_sentence=item["source_sentence"],
                doc_id=item["doc_id"],
                location=item["location"],
                rule_id=item["rule_id"],
                polarity=item.get("polarity", "positive"),
                valid_from=item.get("valid_from"),
                valid_to=item.get("valid_to"),
            )
        )
    engine = SymbolicReasoningEngine(kb)
    engine.run_forward_chaining()
    qp = QuestionProcessor(kb)
    ag = AnswerGenerator(engine)

    intent_ok = intent_tot = 0
    ent_ok = ent_tot = 0
    pred_ok = pred_tot = 0
    temp_c_ok = temp_c_tot = 0
    quant_c_ok = quant_c_tot = 0
    neg_det_ok = neg_det_tot = 0
    qa_ok = qa_tot = 0
    comp_ok = comp_tot = 0
    neg_reason_ok = neg_reason_tot = 0
    conf_ok = conf_tot = 0
    unsupported = 0
    latencies: List[float] = []
    case_details: List[Dict[str, Any]] = []

    for case in suite["cases"]:
        t0 = time.perf_counter()
        parsed = qp.parse(case["question"])
        ans = ag.answer(parsed)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        intent_tot += 1
        i_hit = parsed.intent == case["expected_intent"]
        if i_hit:
            intent_ok += 1

        ent_tot += 1
        resolved_kb_ents = {
            (kb.resolve_entity(e) or "").lower()
            for e in parsed.target_entities
            if kb.resolve_entity(e) is not None
        }
        exp_ents = {e.lower() for e in case["expected_entities"]}
        e_hit = exp_ents.issubset(resolved_kb_ents) if exp_ents else (len(resolved_kb_ents) == 0 or case["category"] == "comparison")
        if e_hit:
            ent_ok += 1

        pred_tot += 1
        exp_preds = set(case["expected_predicates"])
        got_preds = set(parsed.goal_predicates)
        p_hit = (not exp_preds and not parsed.unresolved_constraints) or bool(exp_preds & got_preds)
        if not exp_preds and not got_preds:
            p_hit = True
        if p_hit:
            pred_ok += 1

        if case.get("expected_temporal"):
            temp_c_tot += 1
            if parsed.temporal_constraint is not None or parsed.intent == "temporal":
                temp_c_ok += 1

        if case.get("expected_quant"):
            quant_c_tot += 1
            if parsed.quantitative_constraint is not None or parsed.intent == "quantitative":
                quant_c_ok += 1

        if "expected_negation" in case:
            neg_det_tot += 1
            if parsed.negation == bool(case["expected_negation"]):
                neg_det_ok += 1

        qa_tot += 1
        exp_ans = bool(case["expected_answerable"])
        if exp_ans:
            c_hit = ans.answerable and all(t.lower() in ans.direct_answer.lower() for t in case.get("expected_answer_contains", []))
            if ans.answerable and not ans.supporting_facts:
                unsupported += 1
        else:
            if ans.answerable:
                unsupported += 1
            c_hit = not ans.answerable
            if case.get("expected_status"):
                c_hit = c_hit and (ans.status == case["expected_status"])
            if case.get("expected_answer_contains"):
                c_hit = c_hit and all(t.lower() in ans.direct_answer.lower() for t in case["expected_answer_contains"])
        if c_hit:
            qa_ok += 1

        if case["category"] == "comparison":
            comp_tot += 1
            if c_hit:
                comp_ok += 1
        elif case["category"] == "negation":
            neg_reason_tot += 1
            if c_hit:
                neg_reason_ok += 1
        elif case["category"] == "conflict":
            conf_tot += 1
            if c_hit:
                conf_ok += 1

        case_details.append(
            {
                "id": case["id"],
                "category": case["category"],
                "intent_predicted": parsed.intent,
                "intent_expected": case["expected_intent"],
                "status": ans.status,
                "qa_passed": c_hit,
            }
        )

    return {
        "total_cases": qa_tot,
        "intent_classification_accuracy": {"correct": intent_ok, "total": intent_tot, "rate": round(intent_ok / intent_tot, 4)},
        "entity_identification_accuracy": {"correct": ent_ok, "total": ent_tot, "rate": round(ent_ok / ent_tot, 4)},
        "predicate_identification_accuracy": {"correct": pred_ok, "total": pred_tot, "rate": round(pred_ok / pred_tot, 4)},
        "temporal_constraint_accuracy": {"correct": temp_c_ok, "total": temp_c_tot, "rate": round(temp_c_ok / temp_c_tot, 4) if temp_c_tot else 0.0},
        "quantitative_constraint_accuracy": {"correct": quant_c_ok, "total": quant_c_tot, "rate": round(quant_c_ok / quant_c_tot, 4) if quant_c_tot else 0.0},
        "negation_detection_accuracy": {"correct": neg_det_ok, "total": neg_det_tot, "rate": round(neg_det_ok / neg_det_tot, 4) if neg_det_tot else 0.0},
        "comparison_reasoning_accuracy": {"correct": comp_ok, "total": comp_tot, "rate": round(comp_ok / comp_tot, 4) if comp_tot else 0.0},
        "negation_handling_accuracy": {"correct": neg_reason_ok, "total": neg_reason_tot, "rate": round(neg_reason_ok / neg_reason_tot, 4) if neg_reason_tot else 0.0},
        "conflict_handling_accuracy": {"correct": conf_ok, "total": conf_tot, "rate": round(conf_ok / conf_tot, 4) if conf_tot else 0.0},
        "capability_qa_accuracy": {"correct": qa_ok, "total": qa_tot, "rate": round(qa_ok / qa_tot, 4)},
        "unsupported_answers": unsupported,
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 4),
            "median": round(statistics.median(latencies), 4),
            "p95": _percentile(sorted(latencies), 95.0),
        },
        "cases": case_details,
    }


def _ingest_corpus(glob_pattern: str) -> Tuple[SymbolicQAPipeline, Dict[str, str]]:
    pipe = SymbolicQAPipeline()
    docs_dir = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "documents"
    doc_paths = sorted(docs_dir.glob(glob_pattern))
    stem_to_id: Dict[str, str] = {}
    for idx, p in enumerate(doc_paths):
        pipe.process_file(str(p), append=(idx > 0))
        stem_to_id[p.stem] = p.name
    return pipe, stem_to_id


def main() -> None:
    # 1. Phase 1 Fixed 20-question Regression Check
    p1_eval = EvaluationRunner(project_root=PROJECT_ROOT).run(include_integrated_scan=False)

    # 2. Independent Manually Verified Capability Suite
    cap_res = _evaluate_capability_suite()

    # Load Phase 4 legacy QA classes cleanly from git tag phase-4-extraction-kg
    p4_qp_mod = _load_mod_from_tag("phase-4-extraction-kg:app/question_processor.py", "p4_qp")
    p4_ag_mod = _load_mod_from_tag("phase-4-extraction-kg:app/answer_generator.py", "p4_ag")
    p4_rs_mod = _load_mod_from_tag("phase-4-extraction-kg:app/reasoning.py", "p4_rs")

    # 3. DEV Corpus Evaluation (360 questions)
    dev_pipe, dev_stems = _ingest_corpus("dev_doc_*")
    dev_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "dev_questions.json").read_text(encoding="utf-8"))
    dev_qs = dev_raw if isinstance(dev_raw, list) else dev_raw.get("questions", [])

    dev_p4_scoped = _evaluate_qa_set(dev_qs, dev_stems, dev_pipe, True, p4_qp_mod.QuestionProcessor, p4_rs_mod.SymbolicReasoningEngine, p4_ag_mod.AnswerGenerator, scoped=True)
    dev_p5_scoped = _evaluate_qa_set(dev_qs, dev_stems, dev_pipe, False, scoped=True)
    dev_p5_global = _evaluate_qa_set(dev_qs, dev_stems, dev_pipe, False, scoped=False)

    # 4. Locked Frozen-Test Evaluation (240 questions - executed strictly after code lock)
    test_pipe, test_stems = _ingest_corpus("test_doc_*")
    test_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "frozen_test_questions.json").read_text(encoding="utf-8"))
    test_qs = test_raw if isinstance(test_raw, list) else test_raw.get("questions", [])

    test_p4_scoped = _evaluate_qa_set(test_qs, test_stems, test_pipe, True, p4_qp_mod.QuestionProcessor, p4_rs_mod.SymbolicReasoningEngine, p4_ag_mod.AnswerGenerator, scoped=True)
    test_p5_scoped = _evaluate_qa_set(test_qs, test_stems, test_pipe, False, scoped=True)
    test_p5_global = _evaluate_qa_set(test_qs, test_stems, test_pipe, False, scoped=False)

    report = {
        "evaluation_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phase": "Phase 5 - Question Parser and Symbolic Reasoning Improvements",
        "baseline_reference": "git tag phase-4-extraction-kg",
        "phase1_fixed_benchmark": p1_eval["metrics"],
        "capability_suite": cap_res,
        "dev_corpus_360": {
            "phase4_baseline_scoped": dev_p4_scoped,
            "phase5_upgraded_scoped": dev_p5_scoped,
            "phase5_upgraded_global": dev_p5_global,
        },
        "frozen_test_corpus_locked_240": {
            "phase4_baseline_scoped": test_p4_scoped,
            "phase5_upgraded_scoped": test_p5_scoped,
            "phase5_upgraded_global": test_p5_global,
        },
    }

    out_path = PROJECT_ROOT / "docs" / "PHASE5_QA_RESULTS.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 5 evaluation report -> {out_path}")
    print("\n--- SUMMARY ---")
    print("Phase 1 Fixed QA:", p1_eval["metrics"]["correct_answers"], "/", p1_eval["metrics"]["total_questions"])
    print("Capability Suite QA:", cap_res["capability_qa_accuracy"])
    print("Capability Intent / Entity / Pred:", cap_res["intent_classification_accuracy"], cap_res["entity_identification_accuracy"], cap_res["predicate_identification_accuracy"])
    print("DEV Phase 4 Baseline (Scoped):", dev_p4_scoped["correct_answers"], "/", dev_p4_scoped["total_questions"], f"({dev_p4_scoped['qa_accuracy']*100:.1f}%)")
    print("DEV Phase 5 Upgraded (Scoped):", dev_p5_scoped["correct_answers"], "/", dev_p5_scoped["total_questions"], f"({dev_p5_scoped['qa_accuracy']*100:.1f}%)")
    print("DEV Phase 5 Upgraded (Global):", dev_p5_global["correct_answers"], "/", dev_p5_global["total_questions"], f"({dev_p5_global['qa_accuracy']*100:.1f}%)")
    print("FROZEN TEST Phase 4 Baseline (Scoped):", test_p4_scoped["correct_answers"], "/", test_p4_scoped["total_questions"], f"({test_p4_scoped['qa_accuracy']*100:.1f}%)")
    print("FROZEN TEST Phase 5 Upgraded (Scoped):", test_p5_scoped["correct_answers"], "/", test_p5_scoped["total_questions"], f"({test_p5_scoped['qa_accuracy']*100:.1f}%)")
    print("FROZEN TEST Phase 5 Upgraded (Global):", test_p5_global["correct_answers"], "/", test_p5_global["total_questions"], f"({test_p5_global['qa_accuracy']*100:.1f}%)")


if __name__ == "__main__":
    main()
