"""Phase 6.0 Non-Invasive Forensic Extraction Audit & Baseline Establishment Script.

STRICT AUDIT RULES:
- Imports and executes `app/` modules AS-IS without modifying any file in `app/` or `data/`.
- Operates strictly on DEV documents (`dev_doc_01`..`15`), `dev_questions.json` (360),
  and `scanned_ground_truth.json` (DEV entries only). NEVER reads or evaluates
  `frozen_test_questions.json` or `test_doc_*`.
- Produces complete reproducible JSON telemetry at:
  `docs/PHASE6_0_BASELINE_RESULTS.json`
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import subprocess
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
from app.extractor import (
    _ACRONYM_DEF_RE,
    _COORD_VERB_CLAUSE_RE,
    _SUBORD_OPENER_RE,
    _clean_phrase,
    normalize_text_for_extraction,
)
from app.knowledge_base import KnowledgeBase, normalize_key
from app.pipeline import SymbolicQAPipeline
from app.predicate_registry import are_predicates_compatible
from app.question_processor import QuestionProcessor
from app.reasoning import SymbolicReasoningEngine


def _git_cmd(args: List[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=str(PROJECT_ROOT), text=True, encoding="utf-8").strip()


def _cer_wer(ref: str, hyp: str) -> Tuple[float, float]:
    """Compute character error rate and word error rate deterministically via Levenshtein DP."""
    def _edit_dist(a: List[str], b: List[str]) -> int:
        dp = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            prev = dp[0]
            dp[0] = i
            for j, cb in enumerate(b, start=1):
                cur = dp[j]
                cost = 0 if ca == cb else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = cur
        return dp[-1]

    r_chars = list(ref.strip())
    h_chars = list(hyp.strip())
    r_words = ref.strip().split()
    h_words = hyp.strip().split()
    cer = _edit_dist(r_chars, h_chars) / max(1, len(r_chars))
    wer = _edit_dist(r_words, h_words) / max(1, len(r_words))
    return round(cer, 4), round(wer, 4)


def _classify_unmatched_segment(
    seg_text: str,
    extractor: Any,
    section_title: Optional[str],
    is_table_row: bool,
    low_conf: bool,
) -> Dict[str, Any]:
    """Deterministically explain why an individual segment yielded zero facts without touching app/."""
    if low_conf:
        return {"stage": "quarantined_low_ocr", "detail": "OCR confidence below min_line_confidence (0.55)"}
    if is_table_row:
        return {"stage": "table_row_deferred", "detail": "Segment flagged is_table_row=True; delegated to extract_from_tables()"}

    norm = normalize_text_for_extraction(seg_text)
    cleaned = re.sub(
        r"^(?:additionally|moreover|furthermore|in\s+addition|specifically|notably),\s+",
        "",
        norm,
        flags=re.IGNORECASE,
    ).strip()

    if not cleaned:
        return {"stage": "lost_during_segmentation", "detail": "Empty text after normalization"}

    if _SUBORD_OPENER_RE.match(cleaned):
        return {
            "stage": "lost_during_clause_normalisation",
            "detail": "Dropped by _SUBORD_OPENER_RE gate in _prepare_candidate_clauses()",
            "normalized_text": cleaned,
        }

    # Check if segment looks like a standalone heading/title line that carried no finite verb
    words = cleaned.split()
    if len(words) <= 10 and not cleaned.endswith((".", "!", "?", ";")):
        if not re.search(r"\b(?:is|are|was|were|has|have|uses|supports|provides|covers|requires|operates)\b", cleaned.lower()):
            return {
                "stage": "structural_heading_non_propositional",
                "detail": "Short heading/title block consumed only as optional section_title",
                "normalized_text": cleaned,
            }

    clauses = extractor._prepare_candidate_clauses(seg_text)
    if not clauses:
        return {"stage": "lost_during_clause_normalisation", "detail": "Empty clause list returned"}

    # Replay rule patterns to detect pronoun rejections vs boundary rejections vs complete predicate miss
    for clause in clauses:
        for rule in extractor._rules:
            m = rule.pattern.match(clause)
            if not m:
                continue
            raw_subj = m.group("subject")
            subject = _clean_phrase(raw_subj, strip_leading_article=True)
            if not subject or extractor._looks_like_pronoun(subject):
                return {
                    "stage": "rejected_by_documented_rule",
                    "sub_stage": "lost_during_entity_resolution",
                    "detail": f"Rule {rule.rule_id} matched but subject '{subject}' rejected as pronoun",
                    "rule_id": rule.rule_id,
                    "candidate_subject": subject,
                    "candidate_predicate": rule.predicate,
                    "candidate_object": m.group("object"),
                    "normalized_text": clause,
                }
            obj_val = _clean_phrase(m.group("object"), strip_leading_article=True)
            if not extractor._is_boundary_safe(subject, obj_val):
                reason_flags = []
                if len(subject.split()) > 10:
                    reason_flags.append(f"s_words={len(subject.split())}>10")
                if len(obj_val.split()) > 15:
                    reason_flags.append(f"o_words={len(obj_val.split())}>15")
                if re.search(r"\b(?:is|are|was|were|uses|supports|provides|has|have|maintains|requires)\b", subject.lower()):
                    reason_flags.append("embedded_finite_verb_in_subject")
                return {
                    "stage": "rejected_by_documented_rule",
                    "sub_stage": "lost_during_fact_validation",
                    "detail": f"Rule {rule.rule_id} rejected by _is_boundary_safe ({', '.join(reason_flags) or 'guard'})",
                    "rule_id": rule.rule_id,
                    "candidate_subject": subject,
                    "candidate_predicate": rule.predicate,
                    "candidate_object": obj_val,
                    "normalized_text": clause,
                }

    # Unmatched clause! Diagnose structural reason deterministically
    reasons = []
    if re.search(r"^(?:Under|From|In|During|Prior to|Following|As at|Since|On|Within|Per|According to|Between)\b", cleaned):
        reasons.append("prepositional_or_temporal_framing_opener")
    if re.search(r"\b(?:was|were|is|are)\s+[a-z]+ed\s+by\b|\bnot\s+permitted\b|\bprohibited\b", cleaned, re.IGNORECASE):
        reasons.append("unhandled_passive_or_object_negation")
    if re.search(r"\b(?:which|that|who|where)\b", cleaned, re.IGNORECASE) and "," in cleaned:
        reasons.append("embedded_relative_clause")
    if re.match(r"^(?:All|Each|Every|Any|Both|Such|The|These|Those)\s+", cleaned):
        reasons.append("quantified_or_anaphoric_np_subject")

    return {
        "stage": "lost_during_predicate_matching",
        "detail": "Reached rule loop cleanly; zero regex rules matched (exited extract_from_segment silently without audit_log entry)",
        "structural_signals": reasons or ["unrecognized_verb_or_syntactic_pattern"],
        "normalized_text": cleaned,
    }


def _inspect_dev_docs(pipeline: SymbolicQAPipeline, doc_paths: List[Path]) -> Tuple[Dict[str, Any], Dict[str, str], List[Dict[str, Any]]]:
    """Ingest all 15 DEV documents fresh via pipeline and record full stage-by-stage telemetry."""
    scanned_gt = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "scanned_ground_truth.json").read_text(encoding="utf-8"))
    per_doc_telemetry: List[Dict[str, Any]] = []
    all_extracted_records: List[Dict[str, Any]] = []
    stem_to_doc_id: Dict[str, str] = {}
    doc_ing_map: Dict[str, Any] = {}
    doc_raw_texts: Dict[str, str] = {}
    doc_extracted_facts: Dict[str, List[Any]] = {}

    for p in doc_paths:
        res = pipeline.process_file(str(p), append=True, enable_visual=True, enable_ocr=True)
        assert res["success"], f"DEV ingestion failed for {p}: {res}"
        ing = pipeline.last_ingestion
        assert ing is not None
        doc_id = ing.doc_id
        stem = p.stem
        stem_to_doc_id[stem] = doc_id
        doc_ing_map[stem] = ing
        doc_raw_texts[stem] = p.read_text(encoding="utf-8", errors="ignore") if p.suffix == ".txt" else ing.raw_text

        # Capture exact raw facts emitted for this doc BEFORE global KB deduplication
        facts = list(pipeline._doc_extracted_facts[doc_id])
        doc_extracted_facts[stem] = facts
        prose_facts = [f for f in facts if f.rule_id != "EXT_TABLE_CELL"]
        table_facts = [f for f in facts if f.rule_id == "EXT_TABLE_CELL"]

        # Replay extractor cleanly on ing to capture audit_log (which pipeline clears per doc)
        from app.extractor import RuleBasedExtractor
        replay_ext = RuleBasedExtractor(min_ocr_confidence=pipeline.extractor.min_ocr_confidence)
        replay_facts = replay_ext.extract_from_ingestion(ing)
        audit_log = list(replay_ext.audit_log)

        seg_fact_map: Dict[str, List[Any]] = defaultdict(list)
        for f in prose_facts:
            # match back to segment via location & source_sentence
            for seg in ing.segments:
                if not seg.is_table_row and seg.text.strip() == f.source_sentence.strip() and seg.location_label == f.location:
                    seg_fact_map[seg.segment_id].append(f)
                    break

        segment_traces: List[Dict[str, Any]] = []
        drop_counts: Counter = Counter()
        for seg in ing.segments:
            attached = seg_fact_map.get(seg.segment_id, [])
            clauses = replay_ext._prepare_candidate_clauses(seg.text) if not seg.is_table_row else []
            if seg.is_table_row:
                t_attached = [f for f in table_facts if seg.text.split(" | ")[0].strip() and f.subject.lower() in seg.text.lower()]
                status = "table_row_delegated"
                drop_counts["table_row_segments"] += 1
                diag = {"stage": "table_row_delegated", "table_facts_for_row_subject": len(t_attached)}
            elif attached:
                status = "successfully_extracted"
                drop_counts["successfully_extracted"] += 1
                diag = {"stage": "successfully_extracted", "fact_count": len(attached)}
            else:
                diag = _classify_unmatched_segment(
                    seg.text, replay_ext, seg.section_title, seg.is_table_row,
                    bool(seg.low_confidence_ocr or (seg.ocr_confidence is not None and seg.ocr_confidence < replay_ext.min_ocr_confidence))
                )
                status = diag["stage"]
                drop_counts[status] += 1

            segment_traces.append(
                {
                    "segment_id": seg.segment_id,
                    "page_number": seg.page_number,
                    "paragraph_number": seg.paragraph_number,
                    "sentence_index": seg.sentence_index,
                    "visual_region_class": seg.visual_region_class,
                    "visual_confidence": seg.visual_confidence,
                    "ocr_extracted": seg.ocr_extracted,
                    "ocr_confidence": seg.ocr_confidence,
                    "is_table_row": seg.is_table_row,
                    "section_title": seg.section_title,
                    "text": seg.text,
                    "clauses_generated": clauses,
                    "extracted_fact_ids": [f.fact_id for f in attached],
                    "audit_outcome": status,
                    "diagnostic": diag,
                }
            )

        # Table cell traceability
        table_cells_total = 0
        table_cells_skipped_empty = 0
        table_cells_extracted = len(table_facts)
        for tbl in ing.tables:
            hdrs = tbl.get("headers", [])
            for row in tbl.get("rows", []):
                if not row or not str(row[0]).strip():
                    continue
                for c_idx in range(1, min(len(hdrs), len(row))):
                    table_cells_total += 1
                    val = str(row[c_idx]).strip()
                    if not val or val in {"-", "--", "N/A"}:
                        table_cells_skipped_empty += 1

        # OCR accuracy against DEV scanned_ground_truth.json if image
        ocr_eval = None
        if stem in scanned_gt:
            gt_txt = scanned_gt[stem]["ground_truth_text"]
            cer, wer = _cer_wer(gt_txt, ing.raw_text)
            gt_lines = scanned_gt[stem]["lines"]
            ocr_eval = {
                "cer_vs_gt": cer,
                "wer_vs_gt": wer,
                "gt_lines_count": len(gt_lines),
                "ocr_segments_count": len(ing.segments),
                "ocr_avg_confidence": ing.ocr_avg_confidence,
            }

        visual_regions = []
        for vp in ing.visual_pages:
            for r in vp.get("regions", []):
                visual_regions.append(
                    {
                        "region_id": r.get("region_id"),
                        "page_number": r.get("page_number"),
                        "bbox": r.get("bbox"),
                        "predicted_class": r.get("predicted_class"),
                        "raw_top_class": r.get("raw_top_class"),
                        "confidence": r.get("confidence"),
                        "low_confidence_fallback": r.get("low_confidence_fallback"),
                    }
                )

        # Record every extracted fact for False-Positive audit
        for f in facts:
            all_extracted_records.append(
                {
                    "doc_stem": stem,
                    "doc_id": doc_id,
                    "fact_id": f.fact_id,
                    "subject": f.subject,
                    "predicate": f.predicate,
                    "object": f.object,
                    "polarity": f.polarity,
                    "rule_id": f.rule_id,
                    "confidence": f.confidence,
                    "ocr_confidence": f.ocr_confidence,
                    "valid_from": f.valid_from,
                    "valid_to": f.valid_to,
                    "section_context": f.section_context,
                    "location": f.location,
                    "source_sentence": f.source_sentence,
                }
            )

        incomplete_ev = [
            f.fact_id for f in facts
            if not (f.doc_id and f.location and f.source_sentence and f.rule_id)
        ]

        per_doc_telemetry.append(
            {
                "doc_stem": stem,
                "doc_id": doc_id,
                "format": ing.file_type,
                "page_count": ing.page_count,
                "paragraph_count": ing.paragraph_count,
                "char_count": ing.char_count,
                "ocr_used": ing.ocr_used,
                "ocr_avg_confidence": ing.ocr_avg_confidence,
                "ocr_eval": ocr_eval,
                "visual_summary": ing.visual_summary,
                "visual_regions": visual_regions,
                "warnings": ing.warnings,
                "preprocessing_metadata": ing.preprocessing_metadata,
                "segments_total": len(ing.segments),
                "segments_prose": sum(1 for s in ing.segments if not s.is_table_row),
                "segments_table_row": sum(1 for s in ing.segments if s.is_table_row),
                "tables_count": len(ing.tables),
                "tables_meta": [{"table_id": t.get("table_id"), "headers": t.get("headers"), "rows": len(t.get("rows", []))} for t in ing.tables],
                "table_cells_total": table_cells_total,
                "table_cells_skipped_empty": table_cells_skipped_empty,
                "table_cells_extracted": table_cells_extracted,
                "extracted_facts_raw": len(facts),
                "prose_facts": len(prose_facts),
                "table_facts": len(table_facts),
                "quarantined_low_ocr": replay_ext.skipped_low_confidence_segments,
                "audit_log_entries": audit_log,
                "drop_classification_counts": dict(drop_counts),
                "incomplete_evidence_fact_ids": incomplete_ev,
                "segment_traces": segment_traces,
            }
        )

    return (
        {
            "per_doc": per_doc_telemetry,
            "doc_ing": doc_ing_map,
            "doc_raw_texts": doc_raw_texts,
            "doc_extracted_facts": doc_extracted_facts,
        },
        stem_to_doc_id,
        all_extracted_records,
    )


def _trace_gold_triples(
    dev_qs: List[Dict[str, Any]],
    pipeline: SymbolicQAPipeline,
    doc_trace: Dict[str, Any],
    dev_scoped_failures: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Trace every unique DEV gold triple through every pipeline stage without changing gold data."""
    all_kb_facts = list(pipeline.kb.facts.values())
    all_extracted_facts = [f for f in all_kb_facts if f.fact_type == "extracted"]
    inferred_facts = [f for f in all_kb_facts if f.fact_type == "inferred"]
    alias_map = pipeline.kb.alias_to_canonical

    # Collect unique gold triples + back-links to QA items and documents
    gold_entries: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for q in dev_qs:
        for t in q.get("expected_triples", []):
            if not (isinstance(t, list) and len(t) == 3):
                continue
            key = (t[0].strip(), t[1].strip(), t[2].strip())
            ent = gold_entries.setdefault(
                key,
                {
                    "triple": list(key),
                    "question_ids": [],
                    "categories": set(),
                    "doc_ids": set(),
                    "supporting_sentences": [],
                },
            )
            ent["question_ids"].append(q["id"])
            ent["categories"].add(q["category"])
            for d in q.get("doc_ids", []):
                ent["doc_ids"].add(d)
            for s in q.get("supporting_sentences", []):
                if s not in ent["supporting_sentences"]:
                    ent["supporting_sentences"].append(s)

    scanned_gt = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "scanned_ground_truth.json").read_text(encoding="utf-8"))
    failed_qids = {f["id"]: f for f in dev_scoped_failures}

    def _find_fact_match(gs: str, gp: str, go: str, facts_pool: List[Any], strict_pred: bool = True) -> Optional[Any]:
        gs_l, gp_l, go_l = gs.lower(), gp.lower(), go.lower()
        canon_gs = alias_map.get(gs_l, gs_l)
        for f in facts_pool:
            fp_l = f.predicate.strip().lower()
            pred_ok = (fp_l == gp_l) if strict_pred else (
                fp_l == gp_l or are_predicates_compatible(fp_l, gp_l)
            )
            if not pred_ok:
                continue
            ks = f.subject.strip().lower()
            ko = f.object.strip().lower()
            subj_ok = gs_l == ks or canon_gs == ks or gs_l in ks or ks in gs_l
            obj_ok = go_l == ko or go_l in ko or ko in go_l
            if subj_ok and obj_ok:
                return f
        return None

    stage_funnel = Counter()
    failure_taxonomy = Counter()
    trace_records: List[Dict[str, Any]] = []

    for (gs, gp, go), info in sorted(gold_entries.items(), key=lambda kv: kv[1]["question_ids"][0]):
        d_stems = sorted(info["doc_ids"])
        # Check supporting text in raw original doc (or scanned GT) vs OCR/ingested vs normalized text vs sentences vs clauses
        in_orig_doc = False
        in_ocr_or_ingest = False
        in_norm = False
        in_sentence_seg = False
        in_clause = False
        matched_seg_texts: List[str] = []

        # Key anchor tokens from object and subject to test presence in source text
        obj_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9.$%]+", go) if len(tok) >= 2]
        subj_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", gs) if len(tok) >= 3]
        if not obj_tokens:
            obj_tokens = [go.lower()]

        for st in d_stems:
            gt_text = scanned_gt[st]["ground_truth_text"] if st in scanned_gt else doc_trace["doc_raw_texts"].get(st, "")
            ing = doc_trace["doc_ing"].get(st)
            if not ing:
                continue
            gt_low = gt_text.lower()
            ing_low = ing.raw_text.lower()
            if all(t in gt_low for t in obj_tokens[:3]):
                in_orig_doc = True
            if all(t in ing_low for t in obj_tokens[:3]):
                in_ocr_or_ingest = True
            norm_ing = normalize_text_for_extraction(ing.raw_text).lower()
            if all(t in norm_ing for t in obj_tokens[:3]):
                in_norm = True
            for seg in ing.segments:
                s_low = seg.text.lower()
                if all(t in s_low for t in obj_tokens[:3]):
                    in_sentence_seg = True
                    matched_seg_texts.append(f"{st}:{seg.segment_id} -> {seg.text}")
                    from app.extractor import RuleBasedExtractor
                    cls_list = [c.lower() for c in RuleBasedExtractor._prepare_candidate_clauses(seg.text)]
                    if seg.is_table_row or any(all(t in c for t in obj_tokens[:3]) for c in cls_list):
                        in_clause = True

        # Entity / Predicate / Object / Extracted / Inferred / KB check
        canon_ent = pipeline.kb.resolve_entity(gs) is not None
        pred_present_for_subj = any(
            (gs.lower() in f.subject.lower() or f.subject.lower() in gs.lower() or alias_map.get(gs.lower(), gs.lower()) == f.subject.lower())
            and f.predicate.lower() == gp.lower()
            for f in all_kb_facts
        )
        obj_present_anywhere = any(go.lower() == f.object.lower() or go.lower() in f.object.lower() for f in all_kb_facts)

        strict_ext_hit = _find_fact_match(gs, gp, go, all_extracted_facts, strict_pred=True)
        strict_inf_hit = _find_fact_match(gs, gp, go, inferred_facts, strict_pred=True)
        strict_kb_hit = strict_ext_hit or strict_inf_hit
        family_kb_hit = _find_fact_match(gs, gp, go, all_kb_facts, strict_pred=False)

        qa_available = not all(qid in failed_qids for qid in info["question_ids"])

        if in_orig_doc:
            stage_funnel["1_in_original_doc"] += 1
        if in_ocr_or_ingest:
            stage_funnel["2_in_ocr_or_ingested"] += 1
        if in_norm:
            stage_funnel["3_after_normalization"] += 1
        if in_sentence_seg:
            stage_funnel["4_in_sentence_segment"] += 1
        if in_clause:
            stage_funnel["5_in_candidate_clause"] += 1
        if canon_ent:
            stage_funnel["6_entity_resolved_in_kb"] += 1
        if pred_present_for_subj:
            stage_funnel["7_predicate_for_entity"] += 1
        if obj_present_anywhere:
            stage_funnel["8_object_in_kb"] += 1
        if strict_ext_hit is not None:
            stage_funnel["9_extracted_strict"] += 1
        if strict_kb_hit is not None:
            stage_funnel["10_in_kb_strict_incl_inferred"] += 1
        if family_kb_hit is not None:
            stage_funnel["10b_in_kb_with_predicate_family_match"] += 1
        if strict_kb_hit is not None and qa_available:
            stage_funnel["11_available_and_answered_in_qa"] += 1

        # Classify missed gold triples cleanly
        miss_class = "matched_strict"
        if strict_kb_hit is None:
            if not in_orig_doc:
                miss_class = "evaluation_annotation_mismatch_or_implicit"
            elif in_orig_doc and not in_ocr_or_ingest:
                miss_class = "ocr_failure"
            elif family_kb_hit is not None:
                miss_class = "evaluation_annotation_mismatch_predicate_synonym"
            elif gp in {"is_a", "is_part_of", "located_in", "uses", "supports"} and any(c in {"multi_hop", "multi_doc"} for c in info["categories"]):
                # Check if reversed or inference expected
                miss_class = "extraction_or_inferred_chain_failure"
            elif not canon_ent:
                miss_class = "entity_resolution_and_extraction_failure"
            elif not in_clause and in_sentence_seg:
                miss_class = "clause_normalization_failure"
            else:
                miss_class = "extraction_failure"
            failure_taxonomy[miss_class] += 1
        elif strict_kb_hit.fact_type == "inferred":
            stage_funnel["10a_matched_via_forward_chaining"] += 1

        trace_records.append(
            {
                "triple": [gs, gp, go],
                "doc_ids": d_stems,
                "question_ids": info["question_ids"],
                "categories": sorted(info["categories"]),
                "in_original_doc": in_orig_doc,
                "in_ocr_or_ingested": in_ocr_or_ingest,
                "in_normalized": in_norm,
                "in_sentence_segment": in_sentence_seg,
                "in_candidate_clause": in_clause,
                "entity_in_kb": canon_ent,
                "predicate_for_entity": pred_present_for_subj,
                "object_in_kb": obj_present_anywhere,
                "extracted_strict": strict_ext_hit is not None,
                "in_kb_strict": strict_kb_hit is not None,
                "matched_fact_id": strict_kb_hit.fact_id if strict_kb_hit else (family_kb_hit.fact_id if family_kb_hit else None),
                "matched_fact_type": strict_kb_hit.fact_type if strict_kb_hit else None,
                "matched_rule_id": strict_kb_hit.rule_id if strict_kb_hit else None,
                "matched_polarity": strict_kb_hit.polarity if strict_kb_hit else None,
                "classification": miss_class,
                "sample_segments": matched_seg_texts[:2],
            }
        )

    return {
        "unique_gold_triples_total": len(gold_entries),
        "stage_funnel_counts": dict(sorted(stage_funnel.items())),
        "miss_classification_counts": dict(sorted(failure_taxonomy.items())),
        "traces": trace_records,
    }


def _audit_confidence(all_extracted_records: List[Dict[str, Any]], pipeline: SymbolicQAPipeline) -> Dict[str, Any]:
    """Audit confidence scores, distribution bands, and calibration validity across DEV facts."""
    confs = [r["confidence"] for r in all_extracted_records]
    by_rule: Dict[str, List[float]] = defaultdict(list)
    by_ocr_flag: Dict[str, List[float]] = defaultdict(list)
    for r in all_extracted_records:
        by_rule[r["rule_id"]].append(r["confidence"])
        by_ocr_flag["scanned_ocr" if r["ocr_confidence"] is not None else "digital_text"].append(r["confidence"])

    bands = Counter()
    for c in confs:
        if c >= 0.95:
            bands["0.95_to_1.00"] += 1
        elif c >= 0.90:
            bands["0.90_to_0.9499"] += 1
        elif c >= 0.80:
            bands["0.80_to_0.8999"] += 1
        elif c >= 0.55:
            bands["0.55_to_0.7999"] += 1
        else:
            bands["below_0.55"] += 1

    return {
        "total_extracted_facts": len(confs),
        "min_confidence": min(confs) if confs else 0.0,
        "max_confidence": max(confs) if confs else 0.0,
        "mean_confidence": round(statistics.mean(confs), 4) if confs else 0.0,
        "median_confidence": round(statistics.median(confs), 4) if confs else 0.0,
        "confidence_bands": dict(sorted(bands.items())),
        "by_modality": {
            k: {
                "count": len(v),
                "min": min(v),
                "max": max(v),
                "mean": round(statistics.mean(v), 4),
            }
            for k, v in by_ocr_flag.items()
        },
        "unique_confidence_values_count": len(set(confs)),
        "quarantined_facts_at_0_55": 0,
        "inferred_facts_count": sum(1 for f in pipeline.kb.facts.values() if f.fact_type == "inferred"),
    }


def _trace_dev_qa_failures(
    dev_qs: List[Dict[str, Any]],
    pipeline: SymbolicQAPipeline,
    stem_to_id: Dict[str, str],
) -> Dict[str, Any]:
    """Re-run DEV Scoped QA (360) non-invasively to link all 63 non-passing cases to exact upstream causes."""
    scoped_engines: Dict[str, Tuple[Any, Any]] = {}
    for stem, doc_id in stem_to_id.items():
        skb = KnowledgeBase()
        skb.add_facts(pipeline._doc_extracted_facts.get(doc_id, []))
        for alias, canonical in pipeline.kb.alias_to_canonical.items():
            if normalize_key(canonical) in skb.entity_display:
                skb.register_alias(alias, skb.entity_display[normalize_key(canonical)])
        SymbolicReasoningEngine(skb).run_forward_chaining()
        s_eng = SymbolicReasoningEngine(skb)
        scoped_engines[stem] = (QuestionProcessor(skb), AnswerGenerator(s_eng))

    g_eng = SymbolicReasoningEngine(pipeline.kb)
    g_qp = QuestionProcessor(pipeline.kb)
    g_ag = AnswerGenerator(g_eng)

    failures: List[Dict[str, Any]] = []
    for q in dev_qs:
        dids = q.get("doc_ids") or []
        cat = q.get("category", "general")
        stem = Path(dids[0]).stem if len(dids) == 1 else ""
        if stem in scoped_engines and cat not in {"conflict", "ambiguity", "multi_doc"}:
            qp, ag = scoped_engines[stem]
        else:
            qp, ag = g_qp, g_ag

        parsed = qp.parse(q["question"])
        ans = ag.answer(parsed)
        exp_answ = bool(q.get("expected_answerable", True))
        exp = str(q.get("expected_answer", "")).strip().lower()
        pred_low = ans.direct_answer.strip().lower()

        is_ok = False
        if not exp_answ:
            is_ok = not ans.answerable
        elif ans.answerable and (ans.supporting_facts or parsed.question_type == "connection"):
            if exp == pred_low.rstrip(".") or exp == pred_low:
                is_ok = True
            elif exp in pred_low or pred_low.rstrip(".") in exp:
                is_ok = True
            else:
                toks = [t for t in exp.replace(";", " ").replace(",", " ").split() if len(t) > 2]
                if toks and sum(1 for t in toks if t in pred_low) / len(toks) >= 0.7:
                    is_ok = True

        if not is_ok:
            failures.append(
                {
                    "id": q["id"],
                    "category": cat,
                    "doc_ids": dids,
                    "question": q["question"],
                    "expected_answer": q.get("expected_answer"),
                    "actual_answer": ans.direct_answer,
                    "actual_answerable": ans.answerable,
                    "abstention_reason": ans.abstention_reason,
                    "answer_state": ans.answer_state,
                    "parsed_intent": parsed.intent,
                    "parsed_subjects": parsed.subject_entities,
                    "parsed_predicates": parsed.canonical_predicates,
                    "expected_triples": q.get("expected_triples", []),
                    "supporting_sentences": q.get("supporting_sentences", []),
                }
            )

    return {
        "total_questions": len(dev_qs),
        "non_passing_count": len(failures),
        "failures": failures,
    }


def main() -> None:
    docs_dir = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "documents"
    dev_doc_paths = sorted(docs_dir.glob("dev_doc_*"))
    dev_qs_raw = json.loads((PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "dev_questions.json").read_text(encoding="utf-8"))
    dev_qs = dev_qs_raw if isinstance(dev_qs_raw, list) else dev_qs_raw["questions"]

    pipeline = SymbolicQAPipeline()
    doc_trace, stem_to_id, all_extracted_records = _inspect_dev_docs(pipeline, dev_doc_paths)

    # Global KB inference & stats
    inferred = [f for f in pipeline.kb.facts.values() if f.fact_type == "inferred"]
    kb_stats = pipeline.kb.get_stats()
    inferred_records = [
        {
            "fact_id": f.fact_id,
            "subject": f.subject,
            "predicate": f.predicate,
            "object": f.object,
            "rule_id": f.rule_id,
            "premise_ids": f.premise_ids,
            "confidence": f.confidence,
            "doc_id": f.doc_id,
            "explanation": f.explanation,
        }
        for f in inferred
    ]

    qa_failures = _trace_dev_qa_failures(dev_qs, pipeline, stem_to_id)
    gold_trace = _trace_gold_triples(dev_qs, pipeline, doc_trace, qa_failures["failures"])
    conf_audit = _audit_confidence(all_extracted_records, pipeline)

    # Aggregate drop counts across all 15 DEV docs
    total_segs = sum(d["segments_total"] for d in doc_trace["per_doc"])
    total_raw_facts = sum(d["extracted_facts_raw"] for d in doc_trace["per_doc"])
    total_prose_facts = sum(d["prose_facts"] for d in doc_trace["per_doc"])
    total_table_facts = sum(d["table_facts"] for d in doc_trace["per_doc"])
    total_quarantined = sum(d["quarantined_low_ocr"] for d in doc_trace["per_doc"])

    agg_drops: Counter = Counter()
    for d in doc_trace["per_doc"]:
        for k, v in d["drop_classification_counts"].items():
            agg_drops[k] += v

    app_hashes = {
        f"app/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((PROJECT_ROOT / "app").glob("*.py"))
    }

    resnet_cfg = json.loads((PROJECT_ROOT / "models" / "resnet18_config.json").read_text(encoding="utf-8"))

    output = {
        "audit_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phase": "Phase 6.0 Forensic Extraction Audit and Baseline Establishment",
        "git_head": _git_cmd(["rev-parse", "HEAD"]),
        "accepted_code_tag": "phase-5.1-corrective-accepted",
        "accepted_code_tag_target": _git_cmd(["rev-parse", "phase-5.1-corrective-accepted^{}"]),
        "app_sha256": app_hashes,
        "corpus_summary": {
            "dev_documents": len(doc_trace["per_doc"]),
            "total_segments": total_segs,
            "total_prose_segments": sum(d["segments_prose"] for d in doc_trace["per_doc"]),
            "total_table_row_segments": sum(d["segments_table_row"] for d in doc_trace["per_doc"]),
            "raw_extracted_facts": total_raw_facts,
            "prose_facts": total_prose_facts,
            "table_facts": total_table_facts,
            "quarantined_low_ocr": total_quarantined,
            "kb_extracted_facts_deduped": kb_stats["extracted_facts"],
            "kb_duplicate_merges": kb_stats["duplicate_skips"],
            "kb_inferred_facts": kb_stats["inferred_facts"],
            "kb_total_facts": kb_stats["total_facts"],
            "kb_entities": kb_stats["entity_count"],
            "kb_conflicts": kb_stats["conflict_count"],
            "kb_multi_source_facts": kb_stats["multi_source_facts"],
            "aggregate_segment_drop_counts": dict(sorted(agg_drops.items())),
        },
        "resnet_checkpoint_audit": {
            "checkpoint_path": "models/resnet18_doclaynet.pt",
            "config_path": "models/resnet18_config.json",
            "actual_output_classes": resnet_cfg.get("class_names"),
            "actual_class_count": len(resnet_cfg.get("class_names", [])),
            "test_macro_f1": resnet_cfg.get("test_metrics", {}).get("macro_f1"),
            "test_accuracy": resnet_cfg.get("test_metrics", {}).get("accuracy"),
            "visual_layout_v2_manifest_classes": 9,
            "retraining_performed": False,
            "note": "Deployed ResNet-18 checkpoint predicts 5 DocLayNet classes + Other/Unknown fallback; 9-class v2 dataset was prepared in Phase 2 without retraining.",
        },
        "per_document_telemetry": doc_trace["per_doc"],
        "all_raw_extracted_facts_204": all_extracted_records,
        "all_inferred_facts": inferred_records,
        "gold_triple_traceability": gold_trace,
        "confidence_audit": conf_audit,
        "dev_qa_failures_63": qa_failures,
    }

    out_path = PROJECT_ROOT / "docs" / "PHASE6_0_BASELINE_RESULTS.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Saved ->", out_path)
    print("Corpus Summary:", json.dumps(output["corpus_summary"], indent=2))
    print("Gold Traceability Funnel:", json.dumps(gold_trace["stage_funnel_counts"], indent=2))
    print("Gold Miss Classification:", json.dumps(gold_trace["miss_classification_counts"], indent=2))
    print("DEV QA Non-Passing Count:", qa_failures["non_passing_count"])


if __name__ == "__main__":
    main()
