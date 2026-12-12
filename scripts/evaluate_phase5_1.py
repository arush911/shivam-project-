"""Phase 5.1 Independent Validation, Error Analysis, and Locked Evaluation Script.

Reproduces and compares:
  - `phase-5-question-reasoning` (immutable Git baseline tag)
  - Locked `app/` Phase 5.1 implementation

Across strictly separated benchmarks:
  1. Phase 1 Fixed Regression Benchmark (20 questions)
  2. Phase 5 Capability Suite (23 controlled cases)
  3. Phase 5.1 Independent Validation Suite (122 cases, 8 categories)
  4. Expanded QA v2 DEV Corpus (360 questions)
  5. Expanded QA v2 Frozen Test Corpus (240 questions - executed ONCE post-lock,
     explicitly disclosed as a subsequent evaluation of the previously reported holdout)

Fixes the Phase 5 abstention precision/recall formula inversion while preserving both
standard and legacy-comparable figures transparently in `docs/PHASE5_1_RESULTS.json`.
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
from typing import Any, Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer_generator import AnswerGenerator
from app.evaluation import EvaluationRunner
from app.knowledge_base import KnowledgeBase, normalize_key
from app.models import Fact
from app.predicate_registry import are_predicates_compatible, expand_predicate_family
from app.question_processor import QuestionProcessor
from app.reasoning import SymbolicReasoningEngine
from scripts.evaluate_phase5_qa import _evaluate_capability_suite, _ingest_corpus


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 4)
    return round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f), 4)


def _compute_standard_abstention_metrics(abs_tp: int, abs_fp: int, abs_fn: int, abs_tn: int) -> Dict[str, Any]:
    """Standard definition where positive class = 'should abstain' (not expected_answerable).

    - TP: expected unanswerable/conflict/ambiguous AND system abstained (`not ans.answerable`)
    - FP: expected answerable AND system falsely abstained (`not ans.answerable`)
    - FN: expected unanswerable/conflict/ambiguous AND system answered (`ans.answerable`)
    - TN: expected answerable AND system answered (`ans.answerable`)
    """
    precision = abs_tp / (abs_tp + abs_fp) if (abs_tp + abs_fp) else 0.0
    recall = abs_tp / (abs_tp + abs_fn) if (abs_tp + abs_fn) else 0.0
    specificity = abs_tn / (abs_tn + abs_fp) if (abs_tn + abs_fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": abs_tp,
        "fp": abs_fp,
        "fn": abs_fn,
        "tn": abs_tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "legacy_p5_swapped_precision": round(abs_tp / (abs_tp + abs_fn), 4) if (abs_tp + abs_fn) else 0.0,
        "legacy_p5_swapped_recall": round(abs_tp / (abs_tp + abs_fp), 4) if (abs_tp + abs_fp) else 0.0,
    }


def _evaluate_phase51_suite(
    qp_override: Any = None,
    ag_override_cls: Any = None,
    eng_override_cls: Any = None,
) -> Dict[str, Any]:
    suite = json.loads((PROJECT_ROOT / "data" / "phase5_1_capability_suite.json").read_text(encoding="utf-8"))
    kb = KnowledgeBase()
    for f in suite["knowledge_base_facts"]:
        kb.add_fact(
            Fact(
                fact_id=f["fact_id"],
                subject=f["subject"],
                predicate=f["predicate"],
                object=f["object"],
                source_sentence=f["source_sentence"],
                doc_id=f["doc_id"],
                location=f["location"],
                rule_id=f["rule_id"],
                polarity=f.get("polarity", "positive"),
                valid_from=f.get("valid_from"),
                valid_to=f.get("valid_to"),
            )
        )
    eng = (eng_override_cls or SymbolicReasoningEngine)(kb)
    eng.run_forward_chaining()
    qp = (qp_override or QuestionProcessor)(kb)
    ag = (ag_override_cls or AnswerGenerator)(eng)

    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    intent_ok = entity_ok = pred_ok = 0
    entity_tot = pred_tot = 0
    grounded = answerable_preds = unsupported = 0
    abs_tp = abs_fp = abs_fn = abs_tn = 0
    latencies: List[float] = []
    case_rows: List[Dict[str, Any]] = []

    for c in suite["cases"]:
        t0 = time.perf_counter()
        parsed = qp.parse(c["question"])
        ans = ag.answer(parsed)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        exp_intent = c["expected_intent"]
        i_hit = parsed.intent == exp_intent or (
            exp_intent == "attribute_lookup" and parsed.intent in {"table", "quantitative"}
        ) or (
            exp_intent == "conflict" and parsed.intent == "conflict"
        )
        if i_hit:
            intent_ok += 1

        if c["expected_entities"]:
            entity_tot += 1
            parsed_e_keys = {normalize_key(e) for e in getattr(parsed, "target_entities", []) if e}
            if getattr(parsed, "secondary_entity", None):
                parsed_e_keys.add(normalize_key(parsed.secondary_entity))
            amb_keys = {normalize_key(k) for k in getattr(parsed, "ambiguous_matches", {}).keys()}
            all_parsed_keys = parsed_e_keys | amb_keys
            if all(normalize_key(ee) in all_parsed_keys for ee in c["expected_entities"]):
                entity_ok += 1

        if c["expected_predicate_family"]:
            pred_tot += 1
            parsed_preds = set(getattr(parsed, "goal_predicates", []) or [])
            if any(
                (ep in parsed_preds) or any(are_predicates_compatible(ep, pp, c["question"]) for pp in parsed_preds)
                for ep in c["expected_predicate_family"]
            ):
                pred_ok += 1

        exp_answ = bool(c["expected_answerable"])
        if not exp_answ:
            if not ans.answerable:
                abs_tp += 1
            else:
                abs_fn += 1
                unsupported += 1
        else:
            if ans.answerable:
                abs_tn += 1
            else:
                abs_fp += 1

        if ans.answerable:
            answerable_preds += 1
            if ans.supporting_facts:
                grounded += 1

        if not exp_answ:
            qa_ok = not ans.answerable
            es = c.get("expected_abstention_status", "").lower()
            st = ans.status.lower()
            if qa_ok and "conflict" in es:
                qa_ok = "conflict" in st
            elif qa_ok and "ambiguous" in es:
                qa_ok = "ambiguous" in st
        else:
            qa_ok = bool(ans.answerable)
            if qa_ok and c.get("expected_answer_contains"):
                da_low = ans.direct_answer.lower()
                qa_ok = all(t.lower() in da_low for t in c["expected_answer_contains"])

        cat = c["category"]
        by_cat[cat]["total"] += 1
        if qa_ok:
            by_cat[cat]["correct"] += 1

        case_rows.append(
            {
                "id": c["id"],
                "category": cat,
                "question": c["question"],
                "expected_answer": c["expected_answer"],
                "expected_answerable": exp_answ,
                "actual_answer": ans.direct_answer,
                "actual_status": ans.status,
                "actual_answerable": ans.answerable,
                "parsed_intent": parsed.intent,
                "parsed_entities": parsed.target_entities,
                "parsed_predicates": parsed.goal_predicates,
                "parsed_comparison": parsed.comparison_operator,
                "qa_passed": qa_ok,
            }
        )

    tot_ok = sum(v["correct"] for v in by_cat.values())
    tot_n = len(suite["cases"])
    sorted_lat = sorted(latencies)
    return {
        "total_cases": tot_n,
        "correct": tot_ok,
        "qa_accuracy": round(tot_ok / tot_n, 4) if tot_n else 0.0,
        "intent_accuracy": {"correct": intent_ok, "total": tot_n, "rate": round(intent_ok / tot_n, 4)},
        "entity_identification_accuracy": {"correct": entity_ok, "total": entity_tot, "rate": round(entity_ok / entity_tot, 4) if entity_tot else 0.0},
        "predicate_identification_accuracy": {"correct": pred_ok, "total": pred_tot, "rate": round(pred_ok / pred_tot, 4) if pred_tot else 0.0},
        "evidence_grounded_answer_rate": {"grounded": grounded, "answerable_responses": answerable_preds, "rate": round(grounded / answerable_preds, 4) if answerable_preds else 1.0},
        "unsupported_answers": {"count": unsupported, "total": tot_n, "rate": round(unsupported / tot_n, 4)},
        "abstention_metrics": _compute_standard_abstention_metrics(abs_tp, abs_fp, abs_fn, abs_tn),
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
        "cases": case_rows,
    }


def _evaluate_corpus_split(
    questions: List[Dict[str, Any]],
    stem_to_id: Dict[str, str],
    global_pipeline: Any,
    scoped: bool = True,
) -> Dict[str, Any]:
    """Run deterministic QA with both corrected standard abstention metrics & full category breakdown."""
    latencies: List[float] = []
    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    total = len(questions)
    correct = exact_match = 0
    single_hop_tot = single_hop_ok = 0
    multihop_tot = multihop_ok = 0
    comp_tot = comp_ok = 0
    temp_tot = temp_ok = 0
    neg_conf_tot = neg_conf_ok = 0
    grounded = answerable_preds = unsupported = 0
    abs_tp = abs_fp = abs_fn = abs_tn = 0
    failures: List[Dict[str, Any]] = []

    scoped_engines: Dict[str, Tuple[Any, Any, Any]] = {}
    if scoped:
        for stem, doc_id in stem_to_id.items():
            skb = KnowledgeBase()
            skb.add_facts(global_pipeline._doc_extracted_facts.get(doc_id, []))
            for alias, canonical in global_pipeline.kb.alias_to_canonical.items():
                if normalize_key(canonical) in skb.entity_display:
                    skb.register_alias(alias, skb.entity_display[normalize_key(canonical)])
            SymbolicReasoningEngine(skb).run_forward_chaining()
            s_eng = SymbolicReasoningEngine(skb)
            scoped_engines[stem] = (s_eng, QuestionProcessor(skb), AnswerGenerator(s_eng))

    global_eng = SymbolicReasoningEngine(global_pipeline.kb)
    global_qp = QuestionProcessor(global_pipeline.kb)
    global_ag = AnswerGenerator(global_eng)

    for q in questions:
        cat = q.get("category", "general")
        by_cat[cat]["total"] += 1
        stem = q.get("doc_stem") or Path(q.get("doc_id", "")).stem

        if scoped and stem in scoped_engines and cat not in {"conflict", "ambiguity", "multi_doc"}:
            _, qp, ag = scoped_engines[stem]
        else:
            qp, ag = global_qp, global_ag

        t0 = time.perf_counter()
        parsed = qp.parse(q["question"])
        ans = ag.answer(parsed)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        exp_answ = bool(q.get("expected_answerable", True))
        exp = str(q.get("expected_answer", "")).strip()
        exp_low = exp.lower()
        pred_low = ans.direct_answer.strip().lower()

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
                    tokens = [t for t in exp_low.replace(";", " ").replace(",", " ").split() if len(t) > 2]
                    if tokens and sum(1 for t in tokens if t in pred_low) / len(tokens) >= 0.7:
                        is_ok = True

        if ans.answerable:
            answerable_preds += 1
            if ans.supporting_facts or parsed.question_type == "connection":
                grounded += 1

        if is_ok:
            correct += 1
            by_cat[cat]["correct"] += 1
        else:
            failures.append(
                {
                    "id": q.get("id"),
                    "category": cat,
                    "question": q["question"],
                    "expected_answer": exp,
                    "expected_answerable": exp_answ,
                    "actual_answer": ans.direct_answer,
                    "actual_status": ans.status,
                    "actual_answerable": ans.answerable,
                    "parsed_intent": parsed.intent,
                    "parsed_entities": parsed.target_entities,
                    "parsed_predicates": parsed.goal_predicates,
                    "parsed_comparison": parsed.comparison_operator,
                }
            )

        if cat in {"single_hop", "table", "quantitative", "scanned"}:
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
        "evidence_grounded_answer_rate": {"grounded": grounded, "answerable_responses": answerable_preds, "rate": round(grounded / answerable_preds, 4) if answerable_preds else 1.0},
        "unsupported_answer_rate": {"unsupported": unsupported, "total": total, "rate": round(unsupported / total, 4) if total else 0.0},
        "abstention_metrics": _compute_standard_abstention_metrics(abs_tp, abs_fp, abs_fn, abs_tn),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 4) if latencies else 0.0,
            "median": round(statistics.median(latencies), 4) if latencies else 0.0,
            "p95": _percentile(sorted_lat, 95.0),
        },
        "category_breakdown": {
            cat: {"correct": vals["correct"], "total": vals["total"], "accuracy": round(vals["correct"] / vals["total"], 4) if vals["total"] else 0.0}
            for cat, vals in sorted(by_cat.items())
        },
        "failures": failures,
    }


def _run_phase5_tag_on_p51_suite() -> Dict[str, Any]:
    """Load exact Phase 5 modules from immutable tag `phase-5-question-reasoning` via git worktree-free inspect."""
    orig_mods = {
        k: sys.modules.get(k)
        for k in (
            "app.knowledge_base",
            "app.predicate_registry",
            "app.question_processor",
            "app.reasoning",
            "app.answer_generator",
        )
    }
    try:
        for mod_path, mod_name in [
            ("phase-5-question-reasoning:app/knowledge_base.py", "app.knowledge_base"),
            ("phase-5-question-reasoning:app/predicate_registry.py", "app.predicate_registry"),
            ("phase-5-question-reasoning:app/question_processor.py", "app.question_processor"),
            ("phase-5-question-reasoning:app/reasoning.py", "app.reasoning"),
            ("phase-5-question-reasoning:app/answer_generator.py", "app.answer_generator"),
        ]:
            src = subprocess.check_output(["git", "show", mod_path], cwd=str(PROJECT_ROOT), text=True, encoding="utf-8")
            mod = types.ModuleType(mod_name)
            sys.modules[mod_name] = mod
            exec(compile(src, mod_path, "exec"), mod.__dict__)

        res = _evaluate_phase51_suite(
            qp_override=sys.modules["app.question_processor"].QuestionProcessor,
            ag_override_cls=sys.modules["app.answer_generator"].AnswerGenerator,
            eng_override_cls=sys.modules["app.reasoning"].SymbolicReasoningEngine,
        )
        # Do not bloat output JSON with full per-case rows twice; keep summary + failed IDs
        res["failed_case_ids"] = [c["id"] for c in res.pop("cases", []) if not c["qa_passed"]]
        return res
    finally:
        for k, v in orig_mods.items():
            if v is not None:
                sys.modules[k] = v


def main() -> None:
    # 0. Phase 5 baseline on Phase 5.1 independent suite (before swapping modules back)
    p5_on_p51 = _run_phase5_tag_on_p51_suite()

    # 1. Phase 1 Fixed Regression Benchmark (20 questions)
    p1_eval = EvaluationRunner(project_root=PROJECT_ROOT).run(include_integrated_scan=False)

    # 2. Phase 5 Controlled Capability Suite (23 cases)
    p5_cap = _evaluate_capability_suite()

    # 3. Phase 5.1 Independent Validation Suite (122 cases)
    p51_res = _evaluate_phase51_suite()
    p51_failed_ids = [c["id"] for c in p51_res["cases"] if not c["qa_passed"]]

    # 4. Expanded QA v2 DEV Corpus (360 questions)
    dev_pipe, dev_stems = _ingest_corpus("dev_doc_*")
    dev_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "dev_questions.json").read_text(encoding="utf-8"))
    dev_qs = dev_raw if isinstance(dev_raw, list) else dev_raw.get("questions", [])
    dev_scoped = _evaluate_corpus_split(dev_qs, dev_stems, dev_pipe, scoped=True)
    dev_global = _evaluate_corpus_split(dev_qs, dev_stems, dev_pipe, scoped=False)

    # 5. Locked Frozen Test Corpus (240 questions - executed ONCE post-lock;
    # explicitly disclosed as subsequent evaluation of previously reported holdout)
    test_pipe, test_stems = _ingest_corpus("test_doc_*")
    test_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "frozen_test_questions.json").read_text(encoding="utf-8"))
    test_qs = test_raw if isinstance(test_raw, list) else test_raw.get("questions", [])
    test_scoped = _evaluate_corpus_split(test_qs, test_stems, test_pipe, scoped=True)
    test_global = _evaluate_corpus_split(test_qs, test_stems, test_pipe, scoped=False)

    report = {
        "evaluation_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phase": "Phase 5.1 - Validation and Targeted Improvement of Question Parsing & Symbolic Reasoning",
        "baseline_reference": "git tag phase-5-question-reasoning",
        "holdout_disclosure": (
            "The 240-question frozen_test_questions split was locked prior to Phase 5 and had already "
            "been evaluated once at Phase 5 completion. Phase 5.1 never inspected or tuned against "
            "frozen_test_questions; this execution after code lock is reported strictly as a subsequent "
            "evaluation of that previously reported holdout, alongside the newly authored 122-case Phase 5.1 suite."
        ),
        "phase1_fixed_benchmark": p1_eval["metrics"],
        "phase5_capability_suite_23": {
            "total_cases": p5_cap["total_cases"],
            "capability_qa_accuracy": p5_cap["capability_qa_accuracy"],
            "unsupported_answers": p5_cap["unsupported_answers"],
            "non_passing_cases": [c for c in p5_cap["cases"] if not c["qa_passed"]],
            "phase5_baseline_note": "Phase 5 passed 23/23 only via hardcoded '30 June 2011' tenure cutoff; Phase 5.1 removes that artifact so CAP-14 safely abstains (22/23, 0 unsupported).",
        },
        "phase5_1_independent_validation_suite_122": {
            "phase5_baseline": p5_on_p51,
            "phase5_1_upgraded": {k: v for k, v in p51_res.items() if k != "cases"},
            "failed_case_ids": p51_failed_ids,
        },
        "dev_corpus_360": {
            "phase5_1_scoped": {k: v for k, v in dev_scoped.items() if k != "failures"},
            "phase5_1_global": {k: v for k, v in dev_global.items() if k != "failures"},
            "dev_scoped_failures_count": len(dev_scoped["failures"]),
            "dev_scoped_failures_sample": dev_scoped["failures"][:40],
        },
        "frozen_test_corpus_240_subsequent_eval": {
            "phase5_1_scoped": {k: v for k, v in test_scoped.items() if k != "failures"},
            "phase5_1_global": {k: v for k, v in test_global.items() if k != "failures"},
            "frozen_scoped_failures_count": len(test_scoped["failures"]),
        },
    }

    out_path = PROJECT_ROOT / "docs" / "PHASE5_1_RESULTS.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    print("\n=== PHASE 5.1 EVALUATION SUMMARY ===")
    print("Phase 1 Fixed 20       :", p1_eval["metrics"]["correct_answers"], "/", p1_eval["metrics"]["total_questions"])
    print("Phase 5 Cap 23         :", p5_cap["capability_qa_accuracy"], "unsupported:", p5_cap["unsupported_answers"])
    print("Phase 5.1 Suite (P5)   :", p5_on_p51["correct"], "/", p5_on_p51["total_cases"], f"({p5_on_p51['qa_accuracy']*100:.2f}%)")
    print("Phase 5.1 Suite (P5.1) :", p51_res["correct"], "/", p51_res["total_cases"], f"({p51_res['qa_accuracy']*100:.2f}%)")
    print("  P5.1 Comparison      :", p51_res["category_breakdown"].get("comparison"))
    print("  P5.1 Abstention Std  :", p51_res["abstention_metrics"])
    print("DEV Scoped (360)       :", dev_scoped["correct_answers"], "/", dev_scoped["total_questions"], f"({dev_scoped['qa_accuracy']*100:.2f}%)")
    print("  DEV Comparison       :", dev_scoped["comparison_accuracy"])
    print("  DEV Abstention Std   :", dev_scoped["abstention_metrics"])
    print("DEV Global (360)       :", dev_global["correct_answers"], "/", dev_global["total_questions"], f"({dev_global['qa_accuracy']*100:.2f}%)")
    print("FROZEN Scoped (240)    :", test_scoped["correct_answers"], "/", test_scoped["total_questions"], f"({test_scoped['qa_accuracy']*100:.2f}%)")
    print("  FROZEN Comparison    :", test_scoped["comparison_accuracy"])
    print("  FROZEN Multi-hop     :", test_scoped["multi_hop_accuracy"])
    print("  FROZEN Abstention Std:", test_scoped["abstention_metrics"])
    print("  FROZEN Unsupported   :", test_scoped["unsupported_answer_rate"])
    print("FROZEN Global (240)    :", test_global["correct_answers"], "/", test_global["total_questions"], f"({test_global['qa_accuracy']*100:.2f}%)")


if __name__ == "__main__":
    main()
