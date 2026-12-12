"""Phase 5.1 Corrective Reproducibility, Metric Reconciliation, and Abstention Audit Evaluator.

Does NOT overwrite historical `docs/PHASE5_QA_RESULTS.json` or `docs/PHASE5_1_RESULTS.json`.
Outputs clean machine-readable JSON to `docs/PHASE5_1_CORRECTIVE_RESULTS.json`.

Implements:
  - Fixed model-independent comparison denominators (C_DEV-10, C_DEV-P5, C_TEST-10, C_TEST-12)
  - Proper `doc_ids[0]` single-document scoping when len(doc_ids) == 1
  - Standard binary abstention metrics (Precision, Recall, Specificity, F1, Coverage, Covered Accuracy)
  - Abstention-reason & answer-state distribution auditing
  - Two-run determinism / reproducibility verification across DEV (360) and 122-case regression suite
  - Strict aggregate-only reconciliation on historical frozen_test_questions (no per-item failure inspection)
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer_generator import AnswerGenerator
from app.evaluation import EvaluationRunner
from app.knowledge_base import KnowledgeBase, normalize_key
from app.models import Fact
from app.question_processor import QuestionProcessor
from app.reasoning import SymbolicReasoningEngine
from scripts.evaluate_phase5_1 import _evaluate_phase51_suite
from scripts.evaluate_phase5_qa import _evaluate_capability_suite, _ingest_corpus

# Canonical fixed model-independent comparison IDs (from Step 2 reconciliation)
CANONICAL_DEV_COMP_10 = {
    "V2-DEV-0036", "V2-DEV-0263", "V2-DEV-0281", "V2-DEV-0282", "V2-DEV-0283",
    "V2-DEV-0284", "V2-DEV-0285", "V2-DEV-0289", "V2-DEV-0305", "V2-DEV-0306",
}
LEGACY_P5_DEV_COMP_12 = CANONICAL_DEV_COMP_10 | {"V2-DEV-0143", "V2-DEV-0144"}

CANONICAL_TEST_COMP_10 = {
    "V2-TEST-0025", "V2-TEST-0080", "V2-TEST-0098", "V2-TEST-0099", "V2-TEST-0108",
    "V2-TEST-0117", "V2-TEST-0147", "V2-TEST-0173", "V2-TEST-0177", "V2-TEST-0238",
}
UNION_TEST_COMP_12 = CANONICAL_TEST_COMP_10 | {"V2-TEST-0136", "V2-TEST-0137"}


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 4)
    return round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f), 4)


def _eval_split(
    questions: List[Dict[str, Any]],
    stem_to_id: Dict[str, str],
    global_pipeline: Any,
    canonical_comp_ids: set,
    legacy_comp_ids: set,
    scoped: bool = True,
    collect_failures: bool = True,
) -> Tuple[Dict[str, Any], List[Tuple[str, str, str, str, bool]]]:
    latencies: List[float] = []
    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    abs_reasons: Counter = Counter()
    answer_states: Counter = Counter()
    traces_sig: List[Tuple[str, str, str, str, bool]] = []

    scoped_engines: Dict[str, Tuple[Any, Any]] = {}
    if scoped:
        for stem, doc_id in stem_to_id.items():
            skb = KnowledgeBase()
            skb.add_facts(global_pipeline._doc_extracted_facts.get(doc_id, []))
            for alias, canonical in global_pipeline.kb.alias_to_canonical.items():
                if normalize_key(canonical) in skb.entity_display:
                    skb.register_alias(alias, skb.entity_display[normalize_key(canonical)])
            SymbolicReasoningEngine(skb).run_forward_chaining()
            s_eng = SymbolicReasoningEngine(skb)
            scoped_engines[stem] = (QuestionProcessor(skb), AnswerGenerator(s_eng))

    g_eng = SymbolicReasoningEngine(global_pipeline.kb)
    g_qp = QuestionProcessor(global_pipeline.kb)
    g_ag = AnswerGenerator(g_eng)

    total = len(questions)
    correct = exact_match = grounded = answerable_preds = unsupported = 0
    abs_tp = abs_fp = abs_fn = abs_tn = covered_correct = 0
    canon_ok = legacy_ok = pred_comp_tot = pred_comp_ok = 0
    failures: List[Dict[str, Any]] = []

    for q in questions:
        qid = q["id"]
        cat = q.get("category", "general")
        by_cat[cat]["total"] += 1
        dids = q.get("doc_ids") or []
        stem = Path(dids[0]).stem if len(dids) == 1 else (q.get("doc_stem") or "")

        if scoped and stem in scoped_engines and cat not in {"conflict", "ambiguity", "multi_doc"}:
            qp, ag = scoped_engines[stem]
        else:
            qp, ag = g_qp, g_ag

        t0 = time.perf_counter()
        parsed = qp.parse(q["question"])
        ans = ag.answer(parsed)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        exp_answ = bool(q.get("expected_answerable", True))
        exp = str(q.get("expected_answer", "")).strip()
        exp_low = exp.lower()
        pred_low = ans.direct_answer.strip().lower()

        answer_states[ans.answer_state] += 1
        if ans.abstention_reason:
            abs_reasons[ans.abstention_reason] += 1

        is_ok = False
        if not exp_answ:
            if not ans.answerable:
                is_ok = True
                abs_tp += 1
            else:
                abs_fn += 1
                unsupported += 1
        else:
            if ans.answerable:
                abs_tn += 1
                if not ans.supporting_facts and parsed.question_type != "connection":
                    unsupported += 1
            else:
                abs_fp += 1

            if ans.answerable and (ans.supporting_facts or parsed.question_type == "connection"):
                if exp_low == pred_low.rstrip(".") or exp_low == pred_low:
                    exact_match += 1
                    is_ok = True
                elif exp_low in pred_low or pred_low.rstrip(".") in exp_low:
                    is_ok = True
                else:
                    toks = [t for t in exp_low.replace(";", " ").replace(",", " ").split() if len(t) > 2]
                    if toks and sum(1 for t in toks if t in pred_low) / len(toks) >= 0.7:
                        is_ok = True
                if is_ok:
                    covered_correct += 1

        if ans.answerable:
            answerable_preds += 1
            if ans.supporting_facts or parsed.question_type == "connection":
                grounded += 1

        if is_ok:
            correct += 1
            by_cat[cat]["correct"] += 1
        elif collect_failures:
            failures.append(
                {
                    "id": qid,
                    "category": cat,
                    "abstention_reason": ans.abstention_reason,
                    "answer_state": ans.answer_state,
                    "actual_status": ans.status,
                    "parsed_intent": parsed.intent,
                }
            )

        if qid in canonical_comp_ids and is_ok:
            canon_ok += 1
        if qid in legacy_comp_ids and is_ok:
            legacy_ok += 1
        if cat == "comparison" or parsed.intent == "comparison":
            pred_comp_tot += 1
            if is_ok:
                pred_comp_ok += 1

        traces_sig.append((qid, parsed.intent, ans.direct_answer, ans.status, ans.answerable))

    prec = abs_tp / (abs_tp + abs_fp) if (abs_tp + abs_fp) else 0.0
    rec = abs_tp / (abs_tp + abs_fn) if (abs_tp + abs_fn) else 0.0
    spec = abs_tn / (abs_tn + abs_fp) if (abs_tn + abs_fp) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    cov = answerable_preds / total if total else 0.0
    cov_acc = covered_correct / answerable_preds if answerable_preds else 0.0
    sorted_lat = sorted(latencies)

    summary = {
        "total_questions": total,
        "correct_answers": correct,
        "qa_accuracy": round(correct / total, 4) if total else 0.0,
        "exact_match_count": exact_match,
        "exact_match_accuracy": round(exact_match / total, 4) if total else 0.0,
        "canonical_comparison_accuracy": {
            "correct": canon_ok,
            "total": len(canonical_comp_ids),
            "rate": round(canon_ok / len(canonical_comp_ids), 4) if canonical_comp_ids else 0.0,
        },
        "legacy_or_union_comparison_accuracy": {
            "correct": legacy_ok,
            "total": len(legacy_comp_ids),
            "rate": round(legacy_ok / len(legacy_comp_ids), 4) if legacy_comp_ids else 0.0,
        },
        "predicted_intent_comparison_count": {
            "correct": pred_comp_ok,
            "total": pred_comp_tot,
            "rate": round(pred_comp_ok / pred_comp_tot, 4) if pred_comp_tot else 0.0,
        },
        "evidence_grounded_answer_rate": {
            "grounded": grounded,
            "answerable_responses": answerable_preds,
            "rate": round(grounded / answerable_preds, 4) if answerable_preds else 1.0,
        },
        "unsupported_answer_rate": {
            "unsupported": unsupported,
            "total": total,
            "rate": round(unsupported / total, 4) if total else 0.0,
        },
        "abstention_metrics": {
            "tp": abs_tp,
            "fp": abs_fp,
            "fn": abs_fn,
            "tn": abs_tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1, 4),
            "coverage": round(cov, 4),
            "covered_questions": answerable_preds,
            "covered_correct": covered_correct,
            "covered_accuracy": round(cov_acc, 4),
        },
        "abstention_reason_distribution": dict(sorted(abs_reasons.items())),
        "answer_state_distribution": dict(sorted(answer_states.items())),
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
    if collect_failures:
        summary["failures_count"] = len(failures)
        summary["failures_reason_summary"] = dict(Counter(f["abstention_reason"] for f in failures))
    return summary, traces_sig


def main() -> None:
    p1_eval = EvaluationRunner(project_root=PROJECT_ROOT).run(include_integrated_scan=False)
    p5_cap = _evaluate_capability_suite()

    # Run 122-case Regression Suite twice (Reproducibility check)
    cap_r1 = _evaluate_phase51_suite()
    cap_r2 = _evaluate_phase51_suite()
    cap_sig1 = [(c["id"], c["parsed_intent"], c["actual_answer"], c["actual_status"], c["actual_answerable"]) for c in cap_r1["cases"]]
    cap_sig2 = [(c["id"], c["parsed_intent"], c["actual_answer"], c["actual_status"], c["actual_answerable"]) for c in cap_r2["cases"]]
    cap_deterministic = cap_sig1 == cap_sig2

    # Run DEV 360 twice (Reproducibility check + true doc_ids[0] scoping + Global)
    dev_pipe, dev_stems = _ingest_corpus("dev_doc_*")
    dev_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "dev_questions.json").read_text(encoding="utf-8"))
    dev_qs = dev_raw if isinstance(dev_raw, list) else dev_raw.get("questions", [])

    dev_scoped_r1, dev_sig1 = _eval_split(dev_qs, dev_stems, dev_pipe, CANONICAL_DEV_COMP_10, LEGACY_P5_DEV_COMP_12, scoped=True, collect_failures=True)
    dev_scoped_r2, dev_sig2 = _eval_split(dev_qs, dev_stems, dev_pipe, CANONICAL_DEV_COMP_10, LEGACY_P5_DEV_COMP_12, scoped=True, collect_failures=True)
    dev_global, _ = _eval_split(dev_qs, dev_stems, dev_pipe, CANONICAL_DEV_COMP_10, LEGACY_P5_DEV_COMP_12, scoped=False, collect_failures=True)
    dev_deterministic = dev_sig1 == dev_sig2

    # Historical Frozen Test aggregate-only reconciliation (NEVER outputs individual items or failures)
    test_pipe, test_stems = _ingest_corpus("test_doc_*")
    test_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "frozen_test_questions.json").read_text(encoding="utf-8"))
    test_qs = test_raw if isinstance(test_raw, list) else test_raw.get("questions", [])
    test_scoped, _ = _eval_split(test_qs, test_stems, test_pipe, CANONICAL_TEST_COMP_10, UNION_TEST_COMP_12, scoped=True, collect_failures=False)
    test_global, _ = _eval_split(test_qs, test_stems, test_pipe, CANONICAL_TEST_COMP_10, UNION_TEST_COMP_12, scoped=False, collect_failures=False)

    app_hashes = {
        str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((PROJECT_ROOT / "app").glob("*.py"))
    }

    report = {
        "evaluation_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phase": "Phase 5.1 Corrective Audit & Reliability Verification",
        "baseline_tag": "phase-5.1-validation",
        "locked_app_sha256": app_hashes,
        "reproducibility": {
            "capability_122_two_run_exact_match": cap_deterministic,
            "capability_122_latency_run1_ms": cap_r1["latency_ms"],
            "capability_122_latency_run2_ms": cap_r2["latency_ms"],
            "dev_360_scoped_two_run_exact_match": dev_deterministic,
            "dev_360_latency_run1_ms": dev_scoped_r1["latency_ms"],
            "dev_360_latency_run2_ms": dev_scoped_r2["latency_ms"],
        },
        "phase1_fixed_20": p1_eval["metrics"],
        "phase5_capability_23": {
            "total_cases": p5_cap["total_cases"],
            "capability_qa_accuracy": p5_cap["capability_qa_accuracy"],
            "unsupported_answers": p5_cap["unsupported_answers"],
            "non_passing_cases": [c for c in p5_cap["cases"] if not c["qa_passed"]],
        },
        "phase5_1_regression_suite_122": {k: v for k, v in cap_r1.items() if k != "cases"},
        "dev_corpus_360": {
            "scoped": dev_scoped_r1,
            "global": dev_global,
        },
        "frozen_test_240_historical_reconciled_aggregate_only": {
            "disclosure": (
                "Reprocessed strictly post-lock for aggregate denominator and scoping reconciliation; "
                "not a fresh blind benchmark and not used for rule tuning."
            ),
            "scoped": test_scoped,
            "global": test_global,
        },
    }

    out_path = PROJECT_ROOT / "docs" / "PHASE5_1_CORRECTIVE_RESULTS.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    print("Reproducibility exact match (122-suite / DEV-360):", cap_deterministic, dev_deterministic)
    print("Phase 1 Fixed 20:", p1_eval["metrics"]["correct_answers"], "/", p1_eval["metrics"]["total_questions"])
    print("Phase 5 Cap 23:", p5_cap["capability_qa_accuracy"], "unsupported:", p5_cap["unsupported_answers"])
    print("122-Suite Reg :", cap_r1["correct"], "/", cap_r1["total_cases"], f"({cap_r1['qa_accuracy']*100:.2f}%)")
    print("DEV Scoped    :", dev_scoped_r1["correct_answers"], "/ 360", f"({dev_scoped_r1['qa_accuracy']*100:.2f}%)", "CanonComp:", dev_scoped_r1["canonical_comparison_accuracy"])
    print("  DEV Abs Std :", dev_scoped_r1["abstention_metrics"])
    print("DEV Global    :", dev_global["correct_answers"], "/ 360", f"({dev_global['qa_accuracy']*100:.2f}%)", "CanonComp:", dev_global["canonical_comparison_accuracy"])
    print("FROZEN Scoped :", test_scoped["correct_answers"], "/ 240", f"({test_scoped['qa_accuracy']*100:.2f}%)", "CanonComp10:", test_scoped["canonical_comparison_accuracy"])
    print("  FROZEN Abs  :", test_scoped["abstention_metrics"])
    print("FROZEN Global :", test_global["correct_answers"], "/ 240", f"({test_global['qa_accuracy']*100:.2f}%)", "CanonComp10:", test_global["canonical_comparison_accuracy"])


if __name__ == "__main__":
    main()
