"""Phase 6.2 Unit, Adversarial, and Conflict-Safe Inference Test Suite.

Covers Modules 6.2.1 through 6.2.7 and the critical Section 6 conflict-safe
inference safeguards without modifying or weakening existing baseline tests.
"""

from __future__ import annotations

import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.extractor import RuleBasedExtractor
from app.knowledge_base import KnowledgeBase, normalize_key
from app.models import DocumentIngestionResult, DocumentSegment, Fact
from app.pipeline import SymbolicQAPipeline
from app.reasoning import SymbolicReasoningEngine


def _seg(text: str, doc_id: str = "test_doc.txt", sid: str = "S1", section: str | None = None) -> DocumentSegment:
    return DocumentSegment(
        segment_id=sid,
        doc_id=doc_id,
        text=text,
        page_number=1,
        paragraph_number=1,
        sentence_index=1,
        section_title=section,
    )


class TestPhase62UnitEntityAndRelation(unittest.TestCase):
    """Section 7.1 unit tests across entity boundaries, resolution, voice, negation, coordination, and provenance."""

    def test_entity_boundaries_casing_alphanumeric_and_list_qualifiers(self) -> None:
        ext = RuleBasedExtractor()
        ing = DocumentIngestionResult(
            success=True,
            doc_id="d_case.txt",
            filename="d_case.txt",
            file_type=".txt",
            segments=[
                _seg("MedCore Clinical Network is located in Bengaluru.", "d_case.txt", "S1", "MEDCORE CLINICAL NETWORK"),
                _seg("Annual audit score recorded as 98.6 percent for year 2024.", "d_case.txt", "S2", "MEDCORE CLINICAL NETWORK"),
                _seg("Audit Record Reference AUD-2025-MC09 identifies discrepancies in legacy documentation.", "d_case.txt", "S3"),
                _seg("Lot 1 covers awareness courses on Accounting, Statistics, Macro-economics, and Banking fundamentals.", "d_case.txt", "S4"),
                _seg("Tactile Perception Wing operates 6 dual-arm rigs.", "d_case.txt", "S5"),
            ],
        )
        facts = ext.extract_from_ingestion(ing)
        audit_f = next(f for f in facts if f.rule_id == "EXT_QUANT_AUDIT")
        self.assertEqual(audit_f.subject, "MedCore Clinical Network")
        self.assertNotEqual(audit_f.subject, "Medcore Clinical Network")

        aud_rec = next(f for f in facts if f.rule_id == "EXT_AUDITS_1")
        self.assertEqual(aud_rec.subject, "Audit Record Reference AUD-2025-MC09")
        self.assertEqual(aud_rec.predicate, "audits")

        lot1_objs = [f.object for f in facts if f.subject == "Lot 1" and f.predicate == "covers"]
        self.assertEqual(lot1_objs, ["Accounting", "Statistics", "Macro-economics", "Banking fundamentals"])

        rig_f = next(f for f in facts if f.predicate == "dual_arm_rigs")
        self.assertEqual((rig_f.subject, rig_f.object), ("Tactile Perception Wing", "6"))

    def test_order_independent_surname_resolution_and_alias_scoping(self) -> None:
        # 1. Reverse arrival order ('Mr Scully' before 'Paul Scully') merges deterministically
        kb_rev = KnowledgeBase()
        kb_rev.add_fact(Fact("F1", "Mr Scully", "visiting_lecturer_at", "Macquarie University", "Mr Scully ...", "d1", "P1", "R1"))
        kb_rev.add_fact(Fact("F2", "Paul Scully", "appointed_on", "30 May 2002", "Paul Scully ...", "d1", "P2", "R2"))
        self.assertEqual(kb_rev.resolve_entity("Mr Scully"), "Paul Scully")
        self.assertEqual(len(kb_rev.query_facts(subject="Paul Scully")), 2)

        # 2. Collision arrival ('John Smith' -> 'Mr Smith' -> 'Mary Smith') revokes tentative merge
        kb_col = KnowledgeBase()
        kb_col.add_fact(Fact("F1", "John Smith", "located_in", "Delhi", "John Smith is in Delhi.", "d1", "P1", "R1"))
        kb_col.add_fact(Fact("F2", "Mr Smith", "visiting_lecturer_at", "IIT", "Mr Smith lectures at IIT.", "d1", "P2", "R2"))
        # Before collision, Mr Smith merged tentatively onto John Smith
        self.assertEqual(kb_col.resolve_entity("Mr Smith"), "John Smith")
        # Now Mary Smith arrives -> collision triggers automatic demotion
        kb_col.add_fact(Fact("F3", "Mary Smith", "located_in", "Pune", "Mary Smith is in Pune.", "d2", "P1", "R1"))
        self.assertNotEqual(kb_col.resolve_entity("Mr Smith"), "John Smith")
        self.assertIn("mr smith", kb_col.ambiguous_mentions)
        self.assertEqual(len(kb_col.query_facts(subject="John Smith", predicate="visiting_lecturer_at")), 0)
        self.assertEqual(len(kb_col.query_facts(subject="Mr Smith", predicate="visiting_lecturer_at")), 1)

        # 3. Document-exclusive alias removed cleanly on remove_document()
        kb_del = KnowledgeBase()
        kb_del.add_fact(Fact("F1", "Alpha Lab", "located_in", "Chennai", "Alpha Lab (AL) is in Chennai.", "docA", "P1", "R1"))
        kb_del.add_fact(Fact("F2", "Beta Lab", "located_in", "Kochi", "Beta Lab is in Kochi.", "docB", "P1", "R1"))
        self.assertTrue(kb_del.register_alias("AL", "Alpha Lab", doc_id="docA"))
        self.assertEqual(kb_del.resolve_entity("AL"), "Alpha Lab")
        kb_del.remove_document("docA")
        self.assertIsNone(kb_del.resolve_entity("AL"))

    def test_active_passive_direction_and_provenance_validation(self) -> None:
        ext = RuleBasedExtractor()
        pairs = [
            ("Acme acquired Beta.", ("Acme", "acquired", "Beta", "active")),
            ("Beta was acquired by Acme.", ("Acme", "acquired", "Beta", "passive_normalized")),
            ("Dr Rao appointed Mehta as director.", ("Dr Rao", "appointed", "Mehta", "active")),
            ("Mehta was appointed director by Dr Rao.", ("Dr Rao", "appointed", "Mehta", "passive_normalized")),
        ]
        for text, expected in pairs:
            fs = ext.extract_from_segment(_seg(text))
            primary = fs[0]
            self.assertEqual((primary.subject, primary.predicate, primary.object, primary.voice), expected)
            self.assertTrue(primary.provenance_valid)
            self.assertTrue(bool(primary.doc_id and primary.location and primary.source_sentence and primary.rule_id))
            self.assertTrue(bool(primary.surface_subject and primary.surface_object))

        # Owned vs Managed passive separation & active->passive normalization
        f_own = ext.extract_from_segment(_seg("Beta is owned by Acme."))[0]
        f_mgr = ext.extract_from_segment(_seg("Acme manages Beta."))[0]
        self.assertEqual((f_own.subject, f_own.predicate, f_own.object), ("Beta", "owned_by", "Acme"))
        self.assertEqual((f_mgr.subject, f_mgr.predicate, f_mgr.object), ("Beta", "managed_by", "Acme"))

    def test_negation_scope_modality_and_uncertainty_discrimination(self) -> None:
        ext = RuleBasedExtractor()
        cases = [
            ("A does not own B.", [("A", "owns", "B", "negative")], 0),
            ("A owns no part of B.", [("A", "owns", "B", "negative")], 0),
            ("A did not acquire B but acquired C.", [("A", "acquired", "B", "negative"), ("A", "acquired", "C", "positive")], 0),
            ("A is not managed by B.", [("A", "managed_by", "B", "negative")], 0),
            ("A is managed by B, not C.", [("A", "managed_by", "B", "positive"), ("A", "managed_by", "C", "negative")], 0),
            ("A may not supply B.", [], 1),
            ("A did not confirm that B owns C.", [], 1),
            ("A is not only a supplier but also a manufacturer.", [("A", "is_a", "supplier", "positive"), ("A", "is_a", "manufacturer", "positive")], 0),
            ("No evidence indicates that A owns B.", [], 1),
            ("During welding operations, open fuel tanks and work on fuel systems are not permitted.", [("Welding operations", "prohibits", "open fuel tanks", "positive"), ("Welding operations", "prohibits", "work on fuel systems", "positive")], 0),
            ("No aircraft are to be within 35 feet of the welding operation.", [("Welding operation", "minimum_aircraft_distance", "35 feet", "positive")], 0),
        ]
        for idx, (text, exp_triples, exp_unc) in enumerate(cases, 1):
            ext.uncertain_or_ambiguous_records.clear()
            fs = ext.extract_from_segment(_seg(text, sid=f"NEG{idx}"))
            got = [(f.subject, f.predicate, f.object, f.polarity) for f in fs]
            self.assertEqual(got, exp_triples, f"Failed on negation test {idx}: {text}")
            self.assertEqual(len(ext.uncertain_or_ambiguous_records), exp_unc, f"Uncertainty mismatch on {text}")

    def test_coordination_patterns(self) -> None:
        ext = RuleBasedExtractor()
        f1 = ext.extract_from_segment(_seg("A acquired B and C."))
        self.assertEqual([(f.subject, f.predicate, f.object) for f in f1], [("A", "acquired", "B"), ("A", "acquired", "C")])

        f2 = ext.extract_from_segment(_seg("A supplies B and manages C."))
        self.assertEqual([(f.subject, f.predicate, f.object) for f in f2], [("A", "provides", "B"), ("C", "managed_by", "A")])

        f3 = ext.extract_from_segment(_seg("A and B acquired C."))
        self.assertEqual([(f.subject, f.predicate, f.object) for f in f3], [("A", "acquired", "C"), ("B", "acquired", "C")])

        f4 = ext.extract_from_segment(_seg("A acquired B and later sold C to D."))
        self.assertEqual([(f.subject, f.predicate, f.object) for f in f4], [("A", "acquired", "B"), ("A", "sold", "C")])

        f5 = ext.extract_from_segment(_seg("Mr Easson is co-founder and Executive Chairman of EG Property Group."))
        self.assertEqual([(f.subject, f.predicate, f.object) for f in f5], [("Mr Easson", "serves_as", "co-founder of EG Property Group"), ("Mr Easson", "serves_as", "Executive Chairman of EG Property Group")])


class TestPhase62AdversarialCases(unittest.TestCase):
    """Section 7.2 adversarial checks guarding against subtle entity, voice, polarity, and boundary errors."""

    def test_adversarial_surname_permutations_and_non_conflation(self) -> None:
        # Check all permutations of (John Mercer, Elena Mercer, Mr Mercer)
        orders = [
            [("John Mercer", "located_in", "Pune"), ("Elena Mercer", "located_in", "Goa"), ("Mr Mercer", "works_at", "OpticCore")],
            [("John Mercer", "located_in", "Pune"), ("Mr Mercer", "works_at", "OpticCore"), ("Elena Mercer", "located_in", "Goa")],
            [("Mr Mercer", "works_at", "OpticCore"), ("John Mercer", "located_in", "Pune"), ("Elena Mercer", "located_in", "Goa")],
        ]
        for order in orders:
            kb = KnowledgeBase()
            for idx, (s, p, o) in enumerate(order, 1):
                kb.add_fact(Fact(f"F{idx}", s, p, o, f"{s} {p} {o}.", "d1", f"P{idx}", "R1"))
            self.assertNotIn(kb.resolve_entity("Mr Mercer"), {"John Mercer", "Elena Mercer"})
            self.assertEqual(len(kb.query_facts(subject="John Mercer", predicate="works_at")), 0)

        # Department vs Parent Organization must remain distinct entities
        kb_dept = KnowledgeBase()
        kb_dept.add_fact(Fact("D1", "MedCore Clinical Network", "located_in", "Bengaluru", "MedCore Clinical Network is located in Bengaluru.", "d1", "P1", "EXT"))
        kb_dept.add_fact(Fact("D2", "MedCore Clinical Network Diagnostics Division", "is_part_of", "MedCore Clinical Network", "Diagnostics Division is part of Network.", "d1", "P2", "EXT"))
        self.assertNotEqual(kb_dept.get_entity_id("MedCore Clinical Network"), kb_dept.get_entity_id("MedCore Clinical Network Diagnostics Division"))

        # Colliding acronyms across documents must quarantine instead of silently overwriting
        kb_acr = KnowledgeBase()
        self.assertTrue(kb_acr.register_alias("PCL", "Photonics Core Lab", doc_id="d1"))
        self.assertFalse(kb_acr.register_alias("PCL", "Propulsion Control Lab", doc_id="d2"))
        self.assertIsNone(kb_acr.resolve_entity("PCL"))
        self.assertIn("pcl", kb_acr.ambiguous_acronyms)

    def test_adversarial_voice_dual_by_generic_np_and_nested_relatives(self) -> None:
        ext = RuleBasedExtractor()
        # Dual 'by' phrase (agentive 'by Acme' vs temporal 'by March 2024')
        fs_dual = ext.extract_from_segment(_seg("Beta was acquired by Acme by March 2024."))
        self.assertEqual([(f.subject, f.predicate, f.object, f.valid_from) for f in fs_dual], [("Acme", "acquired", "Beta", "2024")])

        # Direction flip sensitivity: 1-word swap reverses direction cleanly
        f_fwd = ext.extract_from_segment(_seg("Acme acquired Beta."))[0]
        f_rev = ext.extract_from_segment(_seg("Beta acquired Acme."))[0]
        self.assertEqual((f_fwd.subject, f_fwd.object), ("Acme", "Beta"))
        self.assertEqual((f_rev.subject, f_rev.object), ("Beta", "Acme"))

        # Moving 'not' alters polarity accurately without confusion
        f_p1 = ext.extract_from_segment(_seg("Alpha is not managed by Beta."))[0]
        f_p2 = ext.extract_from_segment(_seg("Alpha is managed by Beta, not Gamma."))
        self.assertEqual((f_p1.subject, f_p1.predicate, f_p1.object, f_p1.polarity), ("Alpha", "managed_by", "Beta", "negative"))
        self.assertEqual([(f.object, f.polarity) for f in f_p2], [("Beta", "positive"), ("Gamma", "negative")])

        # Generic passive / infinitive capture must NOT leak false triple
        fs_gen = ext.extract_from_segment(_seg("The work is secured in the chuck to provide rotary motion, and the forming is done by contact with a securely mounted tool."))
        self.assertEqual(fs_gen, [])

        # Nested relative inside subordinate opener preserves passive acquisition extraction cleanly
        fs_sub = ext.extract_from_segment(_seg("Although OpticCore, which operates cleanrooms, faced delays, BioLab was acquired by Acme."))
        self.assertTrue(any((f.subject, f.predicate, f.object) == ("Acme", "acquired", "BioLab") for f in fs_sub))

        # Org name containing common verb word ('Managed Services Inc' vs 'Asset and Liabilities Management')
        fs_org = ext.extract_from_segment(_seg("Lot 3 covers Asset and Liabilities Management, and Repos."))
        objs = [f.object for f in fs_org]
        self.assertIn("Asset and Liabilities Management", objs)


class TestPhase62ConflictSafeInference(unittest.TestCase):
    """Section 6 mandatory 8-case test matrix blocking propagation through conflicted edges."""

    @staticmethod
    def _build_base_medcore_graph() -> tuple[KnowledgeBase, SymbolicReasoningEngine]:
        kb = KnowledgeBase()
        engine = SymbolicReasoningEngine(kb, enable_conflict_safe_inference=True)
        kb.add_facts([
            Fact("F1", "MedCore Clinical Network", "located_in", "Bengaluru", "MedCore Clinical Network is located in Bengaluru.", "doc1", "P1", "EXT_LOCATED_IN_1"),
            Fact("F2", "St. Jude Diagnostics Center", "is_part_of", "MedCore Clinical Network", "St. Jude Diagnostics Center is part of MedCore Clinical Network.", "doc1", "P2", "EXT_PART_OF_1"),
            Fact("F3", "St. Jude Diagnostics Center", "located_in", "Whitefield, Bengaluru", "St. Jude Diagnostics Center is located in Whitefield, Bengaluru.", "doc1", "P3", "EXT_LOCATED_IN_1"),
            Fact("F4", "Oncology Imaging Lab", "is_part_of", "St. Jude Diagnostics Center", "Oncology Imaging Lab is part of St. Jude Diagnostics Center.", "doc1", "P4", "EXT_PART_OF_1"),
        ])
        return kb, engine

    def test_1_to_4_conflicted_vs_uncontested_direct_and_indirect_inference(self) -> None:
        kb, engine = self._build_base_medcore_graph()
        # Add conflicting St. Jude location from doc2
        kb.add_fact(Fact("F5", "St. Jude Diagnostics Center", "located_in", "Mysuru", "St. Jude Diagnostics Center is located in Mysuru.", "doc2", "P1", "EXT_LOCATED_IN_1"))
        engine.run_forward_chaining()

        # 1. Conflicted direct fact preserved safely with ConflictRecord
        self.assertEqual(len(kb.conflicts), 1)
        out_stjude = engine.backward_chain("St. Jude Diagnostics Center", ["located_in"])
        self.assertFalse(out_stjude.success)
        self.assertEqual(out_stjude.answer_kind, "conflict")

        # 2. Unconflicted direct fact remains valid
        out_med = engine.backward_chain("MedCore Clinical Network", ["located_in"])
        self.assertTrue(out_med.success)
        self.assertEqual(out_med.answers, ["Bengaluru"])

        # 3 & 4. Oncology Imaging Lab MUST NOT infer 'Mysuru' or conflicted 'Whitefield, Bengaluru',
        # yet STILL infers uncontested 'Bengaluru' via St. Jude -> MedCore -> Bengaluru!
        out_onc = engine.backward_chain("Oncology Imaging Lab", ["located_in"])
        self.assertTrue(out_onc.success)
        self.assertEqual(out_onc.answers, ["Bengaluru"])
        self.assertNotIn("Mysuru", out_onc.answers)
        self.assertGreaterEqual(len(engine.suppressed_conflict_inferences), 2)

        # Also test lazy backward decomposition without pre-materialized forward chaining
        kb_lazy = KnowledgeBase()
        eng_lazy = SymbolicReasoningEngine(kb_lazy, enable_conflict_safe_inference=True)
        for f in kb.get_all_facts(fact_type="extracted"):
            kb_lazy.add_fact(Fact(f.fact_id, f.subject, f.predicate, f.object, f.source_sentence, f.doc_id, f.location, f.rule_id))
        out_lazy = eng_lazy.backward_chain("Oncology Imaging Lab", ["located_in"])
        self.assertTrue(out_lazy.success)
        self.assertEqual(out_lazy.answers, ["Bengaluru"])
        self.assertNotIn("Mysuru", out_lazy.answers)

    def test_5_and_6_conflict_introduced_after_and_resolved_after_inference(self) -> None:
        kb, engine = self._build_base_medcore_graph()
        engine.run_forward_chaining()
        # Before doc2 conflict arrives: Whitefield, Bengaluru IS legitimately inferred
        pre_locs = {f.object for f in kb.query_facts(subject="Oncology Imaging Lab", predicate="located_in")}
        self.assertIn("Whitefield, Bengaluru", pre_locs)
        self.assertIn("Bengaluru", pre_locs)

        # 5. Conflict introduced AFTER inference -> stale INF(Whitefield, Bengaluru) is purged automatically!
        kb.add_fact(Fact("F5", "St. Jude Diagnostics Center", "located_in", "Mysuru", "St. Jude Diagnostics Center is located in Mysuru.", "doc2", "P1", "EXT_LOCATED_IN_1"))
        post_conf_locs = {f.object for f in kb.query_facts(subject="Oncology Imaging Lab", predicate="located_in")}
        self.assertNotIn("Whitefield, Bengaluru", post_conf_locs)
        self.assertNotIn("Mysuru", post_conf_locs)
        self.assertIn("Bengaluru", post_conf_locs)

        # 6. Conflict resolved AFTER removing doc2 + recomputing inferences -> clean inference returns!
        kb.remove_document("doc2")
        engine.recompute_inferences()
        self.assertEqual(len(kb.conflicts), 0)
        resolved_locs = {f.object for f in kb.query_facts(subject="Oncology Imaging Lab", predicate="located_in")}
        self.assertIn("Whitefield, Bengaluru", resolved_locs)
        self.assertIn("Bengaluru", resolved_locs)

    def test_7_and_8_source_deletion_and_multisource_preservation(self) -> None:
        kb = KnowledgeBase()
        engine = SymbolicReasoningEngine(kb, enable_conflict_safe_inference=True)
        # Dual independent sources for St. Jude location + conflict in doc3
        kb.add_facts([
            Fact("S1", "St. Jude Diagnostics Center", "is_part_of", "MedCore Clinical Network", "S1.", "docA", "P1", "R1"),
            Fact("S2", "MedCore Clinical Network", "located_in", "Bengaluru", "S2 (docA).", "docA", "P2", "R1"),
            Fact("S3", "MedCore Clinical Network", "located_in", "Bengaluru", "S2 (docB).", "docB", "P1", "R1"),
        ])
        engine.run_forward_chaining()
        self.assertEqual(len(kb.query_facts(subject="St. Jude Diagnostics Center", predicate="located_in")), 1)

        # Delete docA -> MedCore located_in Bengaluru survives via docB, while docA-only S1 is removed & INF pruned!
        kb.remove_document("docA")
        engine.recompute_inferences()
        self.assertEqual(len(kb.query_facts(subject="MedCore Clinical Network", predicate="located_in")), 1)
        self.assertEqual(len(kb.query_facts(subject="St. Jude Diagnostics Center", predicate="located_in")), 0)


if __name__ == "__main__":
    unittest.main()
