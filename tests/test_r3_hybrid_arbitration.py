"""Phase R3 tests for Path B Extractive QA, 5-tier Answer Arbitration, and Discrepancy Detection."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

from docx import Document as DocxDocument

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer_arbitrator import AnswerArbitrator
from app.extractive_qa import ExtractiveOutcome
from app.models import AnswerResult
from app.pipeline import SymbolicQAPipeline


class TestR3HybridAnsweringAndArbitration(unittest.TestCase):
    """Covers Path B extractive answering, Priorities 1-5 arbitration, discrepancy detection, and safety."""

    @staticmethod
    def _build_unseen_fellowship_docx() -> bytes:
        doc = DocxDocument()
        doc.add_paragraph("Horizon Fellowship Guidelines")
        doc.add_paragraph(
            "Greetings from the Faculty of Computing, Meridian University of Science (MUS) regarding the "
            "NOVA (Network for Open Validation and Automation) initiative."
        )
        doc.add_paragraph("Fellowship Eligibility & Stipend Policy")
        doc.add_paragraph(
            "Applicants must maintain at least 8.0 CGPA and submit two faculty endorsements before 15 August 2026."
        )
        doc.add_paragraph("Remote attendance during laboratory hardware calibration is strictly prohibited.")
        doc.add_paragraph("Final Proposal Deadline: 30 June 2026")
        doc.add_paragraph("- Hardware prototype report")
        doc.add_paragraph("- Safety verification checklist")
        doc.add_paragraph("- Benchmark dataset release")
        tbl = doc.add_table(rows=3, cols=3)
        rows = [
            ["Track", "Monthly Stipend", "Duration"],
            ["Hardware Systems", "INR 30000", "6 months"],
            ["Control Algorithms", "INR 28000", "4 months"],
        ]
        for r_i, row in enumerate(rows):
            for c_i, val in enumerate(row):
                tbl.cell(r_i, c_i).text = val
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    def test_unseen_university_association_kv_table_quant_temp_bool_and_list(self) -> None:
        pipe = SymbolicQAPipeline()
        doc_bytes = self._build_unseen_fellowship_docx()
        res = pipe.process_bytes(doc_bytes, "horizon.docx", append=False, enable_visual=False, enable_ocr=False)
        self.assertTrue(res["success"])

        # 1. Unseen university association phrasing answered by Path B without brittle predicates
        u_ans = pipe.ask("Which university is associated with NOVA?", doc_id="horizon.docx")
        self.assertTrue(u_ans.answerable)
        self.assertEqual(u_ans.answer_source, "evidence_repository")
        self.assertIn("Meridian University of Science", u_ans.direct_answer)
        self.assertTrue(u_ans.supporting_passages)

        # 2. Key-Value extraction
        kv_ans = pipe.ask("When is the final proposal deadline?", doc_id="horizon.docx")
        self.assertTrue(kv_ans.answerable)
        self.assertIn("30 June 2026", kv_ans.direct_answer)
        self.assertEqual(kv_ans.answer_type, "extractive_span")

        # 3. Table lookup preserving header-value relation
        tbl_ans = pipe.ask("What is the monthly stipend for Hardware Systems?", doc_id="horizon.docx")
        self.assertTrue(tbl_ans.answerable)
        self.assertIn("INR 30000", tbl_ans.direct_answer)

        # 4. Quantitative & unit preservation
        cgpa_ans = pipe.ask("How much CGPA must applicants maintain?", doc_id="horizon.docx")
        self.assertTrue(cgpa_ans.answerable)
        self.assertIn("8.0 CGPA", cgpa_ans.direct_answer)

        # 5. Polarity / Boolean check against prohibited statement
        bool_ans = pipe.ask("Is remote attendance during laboratory hardware calibration allowed?", doc_id="horizon.docx")
        self.assertTrue(bool_ans.answerable)
        self.assertTrue(bool_ans.direct_answer.startswith("No"))

        # 6. List preservation across sibling bullet lines
        list_ans = pipe.ask("List the hardware prototype report deliverables and verification items.", doc_id="horizon.docx")
        self.assertTrue(list_ans.answerable)
        self.assertIn("Safety verification checklist", list_ans.direct_answer)
        self.assertIn("Benchmark dataset release", list_ans.direct_answer)

        # 7. Inspect Evidence works cleanly even for Path B answers!
        ev_ans = pipe.ask("What evidence supports this answer?", doc_id="horizon.docx")
        self.assertTrue(ev_ans.answerable)
        self.assertEqual(ev_ans.answer_source, "evidence_repository")
        self.assertTrue(ev_ans.supporting_passages)
        self.assertTrue(ev_ans.document_locations)

    def test_cross_path_discrepancy_detection(self) -> None:
        path_a = AnswerResult(
            question="When was Orion Lab founded?",
            direct_answer="2012.",
            status="Directly supported",
            answerable=True,
            fact_origin="extracted",
            supporting_facts=[{"fact_id": "F1", "subject": "Orion Lab", "predicate": "founded_in", "object": "2012", "location": "P1"}],
            confidence=0.95,
        )
        path_b = ExtractiveOutcome(
            answerable=True,
            match_quality="direct_extractive",
            direct_answer="2018 (Orion Lab charter archive dates founding to 2018).",
            answer_type="extractive_span",
            uncertainty_status="certain",
            confidence=0.88,
            supporting_passages=[{"unit_id": "doc#p2_s1", "doc_id": "doc.txt", "unit_type": "sentence", "text": "Orion Lab charter archive dates founding to 2018.", "location": "P2"}],
            source_sentences=["Orion Lab charter archive dates founding to 2018."],
            document_locations=["P2"],
        )
        arb = AnswerArbitrator.arbitrate(path_a, path_b)
        self.assertTrue(arb.answerable)
        self.assertIsNotNone(arb.discrepancy_report)
        self.assertTrue(arb.discrepancy_report["detected"])
        self.assertEqual(arb.uncertainty_status, "conflicted")
        self.assertTrue(any(c.get("conflict_type") == "cross_path_discrepancy" for c in arb.conflicts))

    def test_safe_abstention_preserved_for_ungrounded_attributes_and_entities(self) -> None:
        pipe = SymbolicQAPipeline()
        doc_bytes = self._build_unseen_fellowship_docx()
        pipe.process_bytes(doc_bytes, "horizon.docx", append=False, enable_visual=False, enable_ocr=False)

        missing_budget = pipe.ask("What is the operating budget of Meridian University of Science?", doc_id="horizon.docx")
        self.assertFalse(missing_budget.answerable)
        self.assertEqual(missing_budget.uncertainty_status, "insufficient_evidence")
        self.assertEqual(missing_budget.answer_source, "none")

        missing_entity = pipe.ask("Which laboratory equipment is used by the Robotics Department?", doc_id="horizon.docx")
        self.assertFalse(missing_entity.answerable)
        self.assertEqual(missing_entity.answer_source, "none")

    def test_priority_one_and_two_preserve_kg_precedence_and_tentative_passage_labeling(self) -> None:
        pipe = SymbolicQAPipeline()
        txt = (
            "Aster University is located in Bengaluru.\n"
            "School of Engineering is part of Aster University.\n"
            "Robotics Laboratory is part of School of Engineering.\n"
            "During annual safety walkthroughs, technicians calibrate force sensors using reference weights before testing."
        )
        pipe.process_bytes(txt.encode("utf-8"), "aster.txt", append=False, enable_visual=False, enable_ocr=False)

        # Priority 1: Direct KG extracted fact
        p1 = pipe.ask("Where is Aster University located?", doc_id="aster.txt")
        self.assertTrue(p1.answerable)
        self.assertEqual(p1.status, "Directly supported")
        self.assertEqual(p1.answer_type, "direct_fact")
        self.assertIsNone(p1.discrepancy_report)

        # Priority 2: Forward-chained inference
        p2 = pipe.ask("Where is Robotics Laboratory located?", doc_id="aster.txt")
        self.assertTrue(p2.answerable)
        self.assertIn(p2.fact_origin, {"inferred", "mixed"})
        self.assertEqual(p2.answer_type, "inferred_fact")

        # Priority 3/4: Process explanation from unmatched evidence sentence
        p3 = pipe.ask("How do technicians prepare sensors during safety walkthroughs?", doc_id="aster.txt")
        self.assertTrue(p3.answerable)
        self.assertEqual(p3.answer_source, "evidence_repository")
        self.assertIn("reference weights", p3.direct_answer)


if __name__ == "__main__":
    unittest.main()
