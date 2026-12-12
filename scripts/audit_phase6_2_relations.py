"""Phase 6.2 Relation Direction, Negation Scope, Coordination & Conflict-Safe Inference Audit."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.extractor import RuleBasedExtractor
from app.ingestion import DocumentIngestor
from app.pipeline import SymbolicQAPipeline


def run_relation_audit() -> Dict[str, Any]:
    docs_dir = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "documents"
    ingestor = DocumentIngestor()
    ings = [ingestor.ingest_file(p, enable_visual=True, enable_ocr=True) for p in sorted(docs_dir.glob("dev_doc_*"))]

    p_base = SymbolicQAPipeline()
    p_base.extractor = RuleBasedExtractor(0.55, enable_entity_boundary_v2=False, enable_voice_direction_validation=False, enable_negation_scope_v2=False, enable_coordination_v2=False)
    p_base.kb.enable_entity_resolution_v2 = False
    p_base.kb.enable_conflict_safe_inference = False
    p_base.engine.enable_conflict_safe_inference = False

    p_new = SymbolicQAPipeline()
    for ing in ings:
        p_base._apply_ingestion(ing, append=True)
        p_new._apply_ingestion(ing, append=True)

    raw_base = [f for fs in p_base._doc_extracted_facts.values() for f in fs]
    raw_new = [f for fs in p_new._doc_extracted_facts.values() for f in fs]

    sig_base = {(f.doc_id, f.subject, f.predicate, f.object, f.polarity, f.valid_from, f.valid_to) for f in raw_base}
    sig_new = {(f.doc_id, f.subject, f.predicate, f.object, f.polarity, f.valid_from, f.valid_to) for f in raw_new}

    conf_fids_base = p_base.kb.get_direct_conflicted_fact_ids()
    inf_base = [f for f in p_base.kb.facts.values() if f.fact_type == "inferred"]
    inf_conf_base = [f for f in inf_base if any(pid in conf_fids_base for pid in f.premise_ids)]

    conf_fids_new = p_new.kb.get_direct_conflicted_fact_ids()
    inf_new = [f for f in p_new.kb.facts.values() if f.fact_type == "inferred"]
    inf_conf_new = [f for f in inf_new if any(pid in conf_fids_new for pid in f.premise_ids)]

    onc_ans_base = p_base.ask("Where is Oncology Imaging Lab located?")
    onc_ans_new = p_new.ask("Where is Oncology Imaging Lab located?")

    prov_ok_new = sum(
        1 for f in p_new.kb.facts.values()
        if f.doc_id and f.location and f.source_sentence and f.rule_id and f.canonical_subject_id and f.canonical_object_id and f.provenance_valid
    )

    return {
        "voice_distribution_dev": dict(Counter(f.voice for f in raw_new)),
        "raw_delta_added": [list(x) for x in sorted(sig_new - sig_base)],
        "raw_delta_removed": [list(x) for x in sorted(sig_base - sig_new)],
        "provenance_complete_kb": f"{prov_ok_new}/{len(p_new.kb.facts)}",
        "conflicted_inferred_baseline": {
            "count": len(inf_conf_base),
            "total_inferred": len(inf_base),
            "triples": [[f.fact_id, f.subject, f.predicate, f.object, f.premise_ids] for f in inf_conf_base],
            "oncology_qa_answer": onc_ans_base.direct_answer,
        },
        "conflicted_inferred_phase62": {
            "count": len(inf_conf_new),
            "total_inferred": len(inf_new),
            "suppressed_count": len(p_new.engine.suppressed_conflict_inferences),
            "suppressed_log": p_new.engine.suppressed_conflict_inferences,
            "oncology_qa_answer": onc_ans_new.direct_answer,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_relation_audit(), indent=2))
