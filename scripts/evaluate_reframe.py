"""Reproducible evaluation runner for Project Reframe (Path A vs Dual-Path Hybrid).

Measures retrieval recall/precision, KG coverage, answer accuracy, exact match,
evidence validity, abstention precision/recall, unsupported answer rate, and latency
independently across DEV and Frozen Holdout benchmarks. Zero NLP/RAG/LLM dependencies.
"""

from __future__ import annotations

import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import fitz
from docx import Document as DocxDocument
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer_generator import AnswerGenerator
from app.knowledge_base import KnowledgeBase, normalize_key
from app.pipeline import SymbolicQAPipeline
from app.question_processor import QuestionProcessor
from app.reasoning import SymbolicReasoningEngine


def _build_doc_bytes(doc_spec: Dict[str, Any]) -> bytes:
    fmt = doc_spec["format"]
    if fmt == "txt":
        return doc_spec["text"].encode("utf-8")
    if fmt == "docx":
        doc = DocxDocument()
        for p in doc_spec.get("paragraphs", []):
            doc.add_paragraph(p)
        for tbl_rows in doc_spec.get("tables", []):
            tbl = doc.add_table(rows=len(tbl_rows), cols=len(tbl_rows[0]))
            for r_i, row in enumerate(tbl_rows):
                for c_i, val in enumerate(row):
                    tbl.cell(r_i, c_i).text = val
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()
    if fmt == "pdf":
        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 540, 780), doc_spec["text"], fontsize=11)
        data = doc.tobytes()
        doc.close()
        return data
    if fmt == "png":
        lines = doc_spec.get("lines", [])
        img = Image.new("RGB", (1400, 160 + 85 * max(1, len(lines))), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 34)
        except Exception:
            font = ImageFont.load_default()
        y = 70
        for line in lines:
            draw.text((80, y), line, fill=(15, 15, 15), font=font)
            y += 80
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    raise ValueError(f"Unsupported format: {fmt}")


def _norm_exact(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().rstrip(".")).lower()


def _ask_path_a_only(pipe: SymbolicQAPipeline, question: str, doc_id: str) -> Dict[str, Any]:
    """Run Path A alone strictly for clean Path-A-only vs Dual-Path ablation."""
    if doc_id in pipe._doc_extracted_facts and len(pipe._doc_extracted_facts) > 1:
        scoped_kb = KnowledgeBase()
        scoped_kb.add_facts(pipe._doc_extracted_facts[doc_id])
        for alias, canonical in pipe.kb.alias_to_canonical.items():
            sources = pipe.kb._alias_sources.get(alias)
            if sources and doc_id not in sources:
                continue
            if normalize_key(canonical) in scoped_kb.entity_display:
                scoped_kb.register_alias(alias, scoped_kb.entity_display[normalize_key(canonical)], doc_id=doc_id)
        eng = SymbolicReasoningEngine(scoped_kb)
        eng.run_forward_chaining()
        res = AnswerGenerator(eng).answer(QuestionProcessor(scoped_kb).parse(question))
    else:
        res = pipe.answer_generator.answer(pipe.question_processor.parse(question))
    return res.to_dict()


def evaluate_benchmark(bench_path: Path) -> Dict[str, Any]:
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    pipe = SymbolicQAPipeline()

    ing_latencies: List[float] = []
    for idx, doc_spec in enumerate(bench["documents"]):
        raw = _build_doc_bytes(doc_spec)
        t0 = time.perf_counter()
        res = pipe.process_bytes(
            raw,
            filename=doc_spec["doc_id"],
            append=(idx > 0),
            enable_visual=(doc_spec["format"] in {"png", "pdf"}),
            enable_ocr=(doc_spec["format"] == "png"),
        )
        ing_latencies.append((time.perf_counter() - t0) * 1000.0)
        assert res["success"], f"Failed ingestion on {doc_spec['doc_id']}: {res}"

    kb_stats = pipe.kb.get_stats()
    ev_stats = pipe.evidence_repo.get_stats()

    ret_hits_at_5 = 0
    ret_prec_sum = 0.0
    ans_correct = 0
    path_a_ans_correct = 0
    em_total = 0
    em_hits = 0
    ev_valid_total = 0
    ev_valid_hits = 0
    tp_abst = 0
    fp_abst = 0
    fn_abst = 0
    unsupported_false_answers = 0
    unanswerable_total = 0
    answerable_total = 0
    kg_covered_answerable = 0
    latencies_ms: List[float] = []
    per_question: List[Dict[str, Any]] = []

    for q_item in bench["questions"]:
        q_text = q_item["question"]
        doc_id = q_item["doc_id"]
        exp_ans = bool(q_item["expected_answerable"])
        exp_ev = (q_item.get("expected_evidence_contains") or "").strip().lower()

        # 1. Retrieval evaluation (top_k=5)
        search_res = pipe.search_evidence(q_text, doc_id=doc_id, top_k=5)
        cands = search_res["candidates"]

        # 2. Path A alone ablation
        pa = _ask_path_a_only(pipe, q_text, doc_id)
        pa_ok = False
        if exp_ans:
            if pa["answerable"] and all(sub.lower() in pa["direct_answer"].lower() for sub in q_item["expected_contains"]):
                pa_ok = True
                kg_covered_answerable += 1
        else:
            pa_ok = not pa["answerable"]
        if pa_ok:
            path_a_ans_correct += 1

        # 3. Full Dual-Path Hybrid + Arbitrator evaluation
        t0 = time.perf_counter()
        ans = pipe.ask(q_text, doc_id=doc_id).to_dict()
        q_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(q_ms)

        if exp_ans:
            answerable_total += 1
            if exp_ev:
                hit_ranks = [1 if exp_ev in c["text"].lower() else 0 for c in cands]
                if any(hit_ranks):
                    ret_hits_at_5 += 1
                ret_prec_sum += sum(hit_ranks) / max(1, len(hit_ranks))

            is_ok = bool(ans["answerable"]) and all(
                sub.lower() in ans["direct_answer"].lower() for sub in q_item["expected_contains"]
            )
            if is_ok:
                ans_correct += 1
            if not ans["answerable"]:
                fn_abst += 1

            if q_item.get("expected_exact"):
                em_total += 1
                if _norm_exact(ans["direct_answer"]) == _norm_exact(q_item["expected_exact"]):
                    em_hits += 1

            if ans["answerable"] and exp_ev:
                ev_valid_total += 1
                all_ev_txt = " ".join(ans.get("source_sentences", [])).lower()
                if exp_ev in all_ev_txt and any(ans.get("document_locations", [])):
                    ev_valid_hits += 1
        else:
            unanswerable_total += 1
            if not ans["answerable"]:
                ans_correct += 1
                tp_abst += 1
            else:
                fp_abst += 1
                unsupported_false_answers += 1
            is_ok = not ans["answerable"]

        per_question.append(
            {
                "id": q_item["id"],
                "category": q_item["category"],
                "doc_id": doc_id,
                "question": q_text,
                "expected_answerable": exp_ans,
                "path_a_answerable": pa["answerable"],
                "path_a_correct": pa_ok,
                "hybrid_answerable": ans["answerable"],
                "hybrid_status": ans["status"],
                "answer_source": ans.get("answer_source"),
                "answer_type": ans.get("answer_type"),
                "uncertainty_status": ans.get("uncertainty_status"),
                "direct_answer": ans["direct_answer"],
                "correct": is_ok,
                "latency_ms": round(q_ms, 2),
            }
        )

    total_q = len(bench["questions"])
    abst_prec = tp_abst / (tp_abst + fp_abst) if (tp_abst + fp_abst) > 0 else 1.0
    abst_rec = tp_abst / unanswerable_total if unanswerable_total > 0 else 1.0

    return {
        "benchmark_name": bench["benchmark_name"],
        "split": bench["split"],
        "authoring_source": bench["authoring_source"],
        "documents": [d["doc_id"] for d in bench["documents"]],
        "kb_stats": kb_stats,
        "evidence_stats": ev_stats,
        "metrics": {
            "total_questions": total_q,
            "answerable_questions": answerable_total,
            "unanswerable_or_ambiguous_questions": unanswerable_total,
            "path_a_only_accuracy": round(path_a_ans_correct / max(1, total_q), 4),
            "kg_fact_coverage_on_answerable": round(kg_covered_answerable / max(1, answerable_total), 4),
            "hybrid_answer_accuracy": round(ans_correct / max(1, total_q), 4),
            "exact_match": round(em_hits / max(1, em_total), 4) if em_total else None,
            "exact_match_counts": f"{em_hits}/{em_total}",
            "evidence_retrieval_recall_at_5": round(ret_hits_at_5 / max(1, answerable_total), 4),
            "evidence_retrieval_precision_at_5": round(ret_prec_sum / max(1, answerable_total), 4),
            "evidence_validity": round(ev_valid_hits / max(1, ev_valid_total), 4) if ev_valid_total else None,
            "abstention_precision": round(abst_prec, 4),
            "abstention_recall": round(abst_rec, 4),
            "unsupported_answer_rate": round(unsupported_false_answers / max(1, unanswerable_total), 4),
            "avg_ingestion_ms": round(sum(ing_latencies) / max(1, len(ing_latencies)), 2),
            "avg_qa_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        },
        "per_question": per_question,
    }


def main() -> None:
    dev_res = evaluate_benchmark(PROJECT_ROOT / "data" / "reframe_dev_benchmark.json")
    frz_res = evaluate_benchmark(PROJECT_ROOT / "data" / "reframe_frozen_benchmark.json")
    out = {
        "evaluation_suite": "Project Reframe R4 Independent DEV vs Frozen Holdout",
        "dev": dev_res,
        "frozen_holdout": frz_res,
    }
    out_path = PROJECT_ROOT / "docs" / "REFRAME_EVALUATION_RESULTS.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DEV METRICS:", json.dumps(dev_res["metrics"], indent=2))
    print("FROZEN METRICS:", json.dumps(frz_res["metrics"], indent=2))


if __name__ == "__main__":
    main()
