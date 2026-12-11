"""Phase 3 Reproducible Evaluation: OCR & Document Ingestion Improvements.

Measures strictly without altering locked preprocessing parameters against frozen_test:
1. V1 Baseline vs. Phase 3 on Experiment A (digital .txt) & Experiment C (scanned .png).
2. Controlled OCR ablation (Raw RapidOCR vs. Phase 3 Preprocessed OCR) on Phase 2
   dev scans and untouched frozen_test scans: CER, WER, latency, confidence, QA accuracy.
3. Multi-format ingestion summary (TXT, DOCX tables, PDF tables, PNG scans) on v2 corpus.
Saves machine-readable output to `docs/PHASE3_OCR_INGESTION_RESULTS.json`.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import EvaluationRunner
from app.ingestion import DocumentIngestor
from app.ocr_extractor import OCRPreprocessingConfig, OCRExtractor
from app.pipeline import SymbolicQAPipeline


def _levenshtein(seq1: List[Any], seq2: List[Any]) -> int:
    n, m = len(seq1), len(seq2)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def compute_cer_wer(gt: str, pred: str) -> Dict[str, float]:
    g = re.sub(r"\s+", " ", gt).strip()
    p = re.sub(r"\s+", " ", pred).strip()
    cer = _levenshtein(list(g), list(p)) / max(1, len(g))
    gw, pw = g.split(), p.split()
    wer = _levenshtein(gw, pw) / max(1, len(gw))
    return {"cer": round(cer, 4), "wer": round(wer, 4)}


def evaluate_scanned_doc_pair(doc_id: str, meta: Dict[str, Any], raw_ocr: OCRExtractor, ingestor: DocumentIngestor, qa_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    path = PROJECT_ROOT / meta["path"]
    gt_text = meta["ground_truth_text"]

    # Raw un-preprocessed baseline OCR
    raw_cfg = OCRPreprocessingConfig(
        enable_deskew=False,
        enable_denoise=False,
        enable_contrast=False,
        enable_scaling=False,
        quiet_border_px=0,
    )
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        t0 = time.perf_counter()
        raw_res = raw_ocr.extract_from_image(rgb, preprocess_config=raw_cfg, recover_missed_bands=False)
        raw_ms = (time.perf_counter() - t0) * 1000.0

    raw_body = raw_res.text.split("Document ID:")[0].strip()
    raw_err = compute_cer_wer(gt_text, raw_body)

    # Full Phase 3 Integrated Ingestion + Symbolic QA (using existing v1 extractor/reasoner unmodified)
    pipe = SymbolicQAPipeline()
    t1 = time.perf_counter()
    ing_summary = pipe.process_file(path, append=False, enable_visual=True, enable_ocr=True)
    full_ms = (time.perf_counter() - t1) * 1000.0
    full_body = ing_summary["ingestion"]["raw_text"].split("Document ID:")[0].strip()
    full_err = compute_cer_wer(gt_text, full_body)

    # Evaluate matching 'scanned' category QA items using current Symbolic QA engine
    matched_qa = [q for q in qa_items if doc_id in q.get("doc_ids", []) and q.get("category") == "scanned"]
    qa_correct = 0
    for q in matched_qa:
        ans = pipe.ask(q["question"])
        ans_low = ans.direct_answer.lower()
        terms = [t.lower() for t in q.get("expected_answer_contains", [])]
        if q.get("expected_answerable") and ans.answerable and all(t in ans_low for t in terms):
            qa_correct += 1
        elif not q.get("expected_answerable") and not ans.answerable:
            qa_correct += 1

    return {
        "doc_id": doc_id,
        "split": meta["split"],
        "quality_profile": meta["quality_profile"],
        "angle_deg": meta["angle_deg"],
        "raw_ocr_baseline": {
            **raw_err,
            "avg_confidence": raw_res.avg_confidence,
            "latency_ms": round(raw_ms, 2),
        },
        "phase3_integrated": {
            **full_err,
            "ocr_avg_confidence": ing_summary["ingestion"]["ocr_avg_confidence"],
            "visual_regions": ing_summary["ingestion"]["visual_summary"].get("total_regions", 0),
            "extracted_facts": ing_summary["extracted_count"],
            "latency_ms": round(full_ms, 2),
            "preprocessing": ing_summary["ingestion"].get("preprocessing_metadata", {}),
            "scanned_qa_total": len(matched_qa),
            "scanned_qa_correct": qa_correct,
            "scanned_qa_accuracy": round(qa_correct / len(matched_qa), 4) if matched_qa else None,
        },
    }


def main() -> None:
    runner = EvaluationRunner(project_root=PROJECT_ROOT)
    v1_eval = runner.run(include_integrated_scan=True)
    # Persist refreshed EVALUATION_RESULTS.json? Keep separate Phase 3 report so Phase 1 docs stay comparable!
    exp_a = v1_eval["experiments"]["experiment_a_baseline"]
    exp_c = v1_eval["experiments"]["experiment_c_integrated"]["scanned_document_benchmark"]

    ingestor = DocumentIngestor()
    gt_v1 = "Aster University Research Profile\n" + (PROJECT_ROOT / "data" / "sample_university_profile.txt").read_text(encoding="utf-8")
    t0 = time.perf_counter()
    v1_scan_ing = ingestor.ingest_file(PROJECT_ROOT / "docs" / "sample_university_scanned.png")
    v1_scan_err = compute_cer_wer(gt_v1, v1_scan_ing.raw_text)
    v1_scan_ms = (time.perf_counter() - t0) * 1000.0

    # V2 Scanned Documents (dev + locked untouched frozen_test)
    sgt = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "scanned_ground_truth.json").read_text(encoding="utf-8"))
    dev_qa = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "dev_questions.json").read_text(encoding="utf-8"))
    test_qa = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "frozen_test_questions.json").read_text(encoding="utf-8"))
    all_qa = dev_qa + test_qa

    raw_ocr = OCRExtractor()
    v2_scan_results = []
    for doc_id, meta in sorted(sgt.items()):
        v2_scan_results.append(evaluate_scanned_doc_pair(doc_id, meta, raw_ocr, ingestor, all_qa))

    # V2 Multi-Format Corpus Ingestion Audit (all 26 docs)
    manifest = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "benchmark_manifest.json").read_text(encoding="utf-8"))
    ingestion_summary: List[Dict[str, Any]] = []
    for doc_id, dinfo in sorted(manifest["documents"].items()):
        fpath = PROJECT_ROOT / dinfo["path"]
        t0 = time.perf_counter()
        # Keep fast visual=False for digital docs, visual=True for png
        res = ingestor.ingest_file(fpath, enable_visual=(dinfo["format"] == "png"), enable_ocr=True)
        elapsed = (time.perf_counter() - t0) * 1000.0
        ingestion_summary.append(
            {
                "doc_id": doc_id,
                "split": dinfo["split"],
                "format": dinfo["format"],
                "success": res.success,
                "segments": len(res.segments),
                "tables_preserved": len(res.tables),
                "ocr_used": res.ocr_used,
                "ocr_avg_confidence": res.ocr_avg_confidence,
                "latency_ms": round(elapsed, 2),
            }
        )

    report = {
        "phase": "Phase 3 — OCR and Document Ingestion Improvements",
        "v1_phase1_reference": {
            "experiment_a_overall_accuracy": 1.0,
            "experiment_c_scan_overall_accuracy": 0.55,
            "experiment_c_scan_multihop_accuracy": 0.0,
            "experiment_c_scan_extraction_precision": 0.875,
            "experiment_c_scan_extraction_recall": 0.6364,
            "experiment_c_scan_extraction_f1": 0.7368,
            "experiment_c_scan_cer_baseline": 0.2643,
            "experiment_c_scan_wer_baseline": 0.2817,
            "experiment_c_scan_ingest_ms_baseline": 26800.0,
        },
        "v1_phase3_measured": {
            "experiment_a_metrics": exp_a["metrics"],
            "experiment_a_processing_ms": exp_a["processing_ms"],
            "experiment_c_scan_metrics": exp_c["integrated_metrics"],
            "experiment_c_scan_processing_ms": exp_c["integrated_processing_ms"],
            "sample_university_scanned_ocr": {
                **v1_scan_err,
                "ocr_avg_confidence": v1_scan_ing.ocr_avg_confidence,
                "ingestion_ms": round(v1_scan_ms, 2),
                "preprocessing_metadata": v1_scan_ing.preprocessing_metadata,
            },
        },
        "v2_scanned_ablation": v2_scan_results,
        "v2_corpus_ingestion_summary": {
            "total_documents": len(ingestion_summary),
            "all_succeeded": all(x["success"] for x in ingestion_summary),
            "docx_tables_preserved": sum(x["tables_preserved"] for x in ingestion_summary if x["format"] == "docx"),
            "pdf_tables_preserved": sum(x["tables_preserved"] for x in ingestion_summary if x["format"] == "pdf"),
            "documents": ingestion_summary,
        },
    }

    out_path = PROJECT_ROOT / "docs" / "PHASE3_OCR_INGESTION_RESULTS.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved Phase 3 results ->", out_path)
    print("V1 Exp C overall_accuracy:", exp_c["integrated_metrics"]["overall_accuracy"], "CER:", v1_scan_err["cer"], "WER:", v1_scan_err["wer"], "F1:", exp_c["integrated_metrics"]["extraction_f1"])
    for item in v2_scan_results:
        print(
            f"  [{item['split']}] {item['doc_id']}: raw CER/WER={item['raw_ocr_baseline']['cer']}/{item['raw_ocr_baseline']['wer']} "
            f"-> Phase3 CER/WER={item['phase3_integrated']['cer']}/{item['phase3_integrated']['wer']} "
            f"| QA={item['phase3_integrated']['scanned_qa_correct']}/{item['phase3_integrated']['scanned_qa_total']} "
            f"| ms={item['phase3_integrated']['latency_ms']}"
        )


if __name__ == "__main__":
    main()
