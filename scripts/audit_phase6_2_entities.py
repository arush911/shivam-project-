"""Phase 6.2 Entity Boundaries, Canonicalisation & Ambiguity Audit Script."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.extractor import RuleBasedExtractor
from app.ingestion import DocumentIngestor
from app.knowledge_base import KnowledgeBase
from app.models import Fact
from app.pipeline import SymbolicQAPipeline


def run_entity_audit() -> Dict[str, Any]:
    docs_dir = PROJECT_ROOT / "data" / "expanded_qa_benchmark_v2" / "documents"
    ingestor = DocumentIngestor()
    ings = [ingestor.ingest_file(p, enable_visual=True, enable_ocr=True) for p in sorted(docs_dir.glob("dev_doc_*"))]

    # Compare Phase 6.1 baseline entity metrics vs Phase 6.2
    p_base = SymbolicQAPipeline()
    p_base.extractor = RuleBasedExtractor(0.55, enable_entity_boundary_v2=False, enable_voice_direction_validation=False, enable_negation_scope_v2=False, enable_coordination_v2=False)
    p_base.kb.enable_entity_resolution_v2 = False
    p_base.kb.enable_conflict_safe_inference = False
    p_base.engine.enable_conflict_safe_inference = False

    p_new = SymbolicQAPipeline()
    for ing in ings:
        p_base._apply_ingestion(ing, append=True)
        p_new._apply_ingestion(ing, append=True)

    # Check casing distortion ('Medcore Clinical Network' vs 'MedCore Clinical Network') in isolated doc_08 extraction
    doc08 = next((ing for ing in ings if "doc_08" in ing.doc_id.lower()), None)
    base_doc08_facts = p_base.extractor.extract_from_ingestion(doc08) if doc08 else []
    new_doc08_facts = p_new.extractor.extract_from_ingestion(doc08) if doc08 else []
    base_casing_err = [f.subject for f in base_doc08_facts if f.predicate == "audit_score" and f.subject == "Medcore Clinical Network"]
    new_casing_ok = [f.subject for f in new_doc08_facts if f.predicate == "audit_score" and f.subject == "MedCore Clinical Network"]

    # Check Lot 1 leading qualifier removal & Kevin McCann / Mr Ervin Graf canonicalization
    new_lot1 = [f.object for f in p_new.kb.facts.values() if f.subject == "Lot 1" and f.predicate == "covers" and f.fact_type == "extracted"]
    base_lot1 = [f.object for f in p_base.kb.facts.values() if f.subject == "Lot 1" and f.predicate == "covers" and f.fact_type == "extracted"]
    ervin_new = [(f.subject, f.surface_subject, f.valid_from, f.valid_to) for f in p_new.kb.facts.values() if f.rule_id == "EXT_DECEASED_DATE"]
    ervin_base = [(f.subject, f.valid_from, f.valid_to) for f in p_base.kb.facts.values() if f.rule_id == "EXT_DECEASED_DATE"]

    # Order-independent collision stress check across all permutations
    orders = [
        [("John Smith", "located_in", "Delhi"), ("Mary Smith", "located_in", "Pune"), ("Mr Smith", "works_at", "OpticCore")],
        [("John Smith", "located_in", "Delhi"), ("Mr Smith", "works_at", "OpticCore"), ("Mary Smith", "located_in", "Pune")],
        [("Mr Smith", "works_at", "OpticCore"), ("John Smith", "located_in", "Delhi"), ("Mary Smith", "located_in", "Pune")],
    ]
    collision_order_independent = True
    for ord_list in orders:
        kb_t = KnowledgeBase()
        for idx, (s, p, o) in enumerate(ord_list, 1):
            kb_t.add_fact(Fact(f"T{idx}", s, p, o, f"{s} {p} {o}.", "d1", f"P{idx}", "EXT"))
        if kb_t.resolve_entity("Mr Smith") in {"John Smith", "Mary Smith"}:
            collision_order_independent = False

    # Reverse unambiguous check ('Mr Scully' before 'Paul Scully')
    kb_rev = KnowledgeBase()
    kb_rev.add_fact(Fact("R1", "Mr Scully", "visiting_lecturer_at", "Macquarie University", "Mr Scully ...", "d1", "P1", "EXT"))
    kb_rev.add_fact(Fact("R2", "Paul Scully", "appointed_on", "30 May 2002", "Paul Scully ...", "d1", "P2", "EXT"))
    reverse_unambiguous_ok = (kb_rev.resolve_entity("Mr Scully") == "Paul Scully")

    return {
        "dev_entities_baseline": len(p_base.kb.entity_display),
        "dev_entities_phase62": len(p_new.kb.entity_display),
        "dev_aliases_baseline": len(p_base.kb.alias_to_canonical),
        "dev_aliases_phase62": len(p_new.kb.alias_to_canonical),
        "dev_ambiguous_mentions_phase62": {k: sorted(v) for k, v in p_new.kb.ambiguous_mentions.items()},
        "medcore_casing_distortion_fixed": len(base_casing_err) > 0 and len(new_casing_ok) > 0,
        "base_lot1_topics": base_lot1,
        "new_lot1_topics": new_lot1,
        "ervin_graf_base": ervin_base,
        "ervin_graf_phase62": ervin_new,
        "order_independent_surname_collision_safe": collision_order_independent,
        "reverse_order_unambiguous_consolidation": reverse_unambiguous_ok,
    }


if __name__ == "__main__":
    print(json.dumps(run_entity_audit(), indent=2))
