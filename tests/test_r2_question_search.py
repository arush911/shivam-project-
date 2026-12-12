"""Phase R2 tests for deterministic question analysis, predicate misfire removal, and lexical search."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

from docx import Document as DocxDocument
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.knowledge_base import KnowledgeBase
from app.lexical_search import DeterministicQuestionAnalyzer, LexicalEvidenceIndex, tokenize_for_search
from app.main import app
from app.models import Fact
from app.pipeline import SymbolicQAPipeline
from app.question_processor import QuestionProcessor


class TestR2QuestionSearch(unittest.TestCase):
    """Covers grammatical question analysis, predicate guardrails, and inspectable lexical retrieval."""

    def test_all_interrogative_and_imperative_question_forms(self) -> None:
        cases = [
            ("What does IMPULSE stand for?", "what", "definition", "definition"),
            ("Who is the Chief Faculty Mentor?", "who", "person_role", "person"),
            ("Which disciplines are covered by IMPULSE?", "which", "list", "list"),
            ("Where is M.S. Ramaiah University located?", "where", "location", "location"),
            ("When is the final proposal deadline?", "when", "temporal", "date"),
            ("Why does the fellowship require weekly reports?", "why", "reason_explanation", "explanation"),
            ("How can candidates apply for the grant?", "how", "method_process", "method"),
            ("How many fellows are selected each year?", "how_many", "quantity", "quantity"),
            ("How much stipend is offered per month?", "how_much", "quantity", "quantity"),
            ("Does the program permit remote submissions?", "boolean_aux", "boolean_verification", "boolean"),
            ("Is attendance mandatory during orientation?", "boolean_aux", "boolean_verification", "boolean"),
            ("Are second-year students eligible?", "boolean_aux", "boolean_verification", "boolean"),
            ("Can industry partners propose problem statements?", "boolean_aux", "boolean_verification", "boolean"),
            ("Describe the capstone review procedure.", "describe", "reason_explanation", "explanation"),
            ("Explain the evaluation rubric.", "explain", "reason_explanation", "explanation"),
            ("List the core deliverables for Phase 2.", "list", "list", "list"),
            ("Compare Track A and Track B stipends.", "compare", "comparison", "comparison"),
        ]
        for q, exp_form, exp_intent, exp_ans_type in cases:
            qa = DeterministicQuestionAnalyzer.analyze(q)
            self.assertEqual(qa.interrogative_form, exp_form, f"Failed form on {q!r}: got {qa.interrogative_form}")
            self.assertEqual(qa.question_intent, exp_intent, f"Failed intent on {q!r}: got {qa.question_intent}")
            self.assertEqual(qa.expected_answer_type, exp_ans_type, f"Failed ans_type on {q!r}: got {qa.expected_answer_type}")

    def test_no_false_visiting_lecturer_mapping_on_university_questions(self) -> None:
        kb = KnowledgeBase()
        kb.add_facts([Fact("F1", "IMPULSE", "stands_for", "Industry-Mapped Platform", "s", "d1", "p1", "R1")])
        qp = QuestionProcessor(kb)
        parsed = qp.parse("Which university is associated with IMPULSE?")
        self.assertNotIn("visiting_lecturer_at", parsed.goal_predicates)

    def test_lexical_search_retrieves_unmatched_prose_tables_and_lists(self) -> None:
        doc = DocxDocument()
        doc.add_paragraph("Fellowship Eligibility & Application Schedule")
        doc.add_paragraph("Greetings from Meridian Institute of Technology regarding the Horizon Fellowship.")
        doc.add_paragraph("Applicants must maintain at least 8.0 CGPA and submit two faculty endorsements before applying.")
        doc.add_paragraph("Final Proposal Deadline: 15 August 2026.")
        tbl = doc.add_table(rows=3, cols=3)
        rows = [
            ["Track", "Monthly Stipend", "Duration"],
            ["Hardware Systems", "INR 30000", "6 months"],
            ["Control Algorithms", "INR 28000", "4 months"],
        ]
        for r_i, r in enumerate(rows):
            for c_i, val in enumerate(r):
                tbl.cell(r_i, c_i).text = val
        buf = io.BytesIO()
        doc.save(buf)

        pipe = SymbolicQAPipeline()
        pipe.process_bytes(buf.getvalue(), "fellowship.docx", append=False, enable_visual=False, enable_ocr=False)

        s1 = pipe.search_evidence("Which university or institute is associated with Horizon Fellowship?", doc_id="fellowship.docx")
        self.assertGreater(s1["count"], 0)
        self.assertIn("Meridian Institute of Technology", s1["candidates"][0]["text"])

        s2 = pipe.search_evidence("What are the eligibility requirements?", doc_id="fellowship.docx")
        self.assertGreater(s2["count"], 0)
        self.assertIn("8.0 CGPA", s2["candidates"][0]["text"])

        s3 = pipe.search_evidence("When is the final proposal deadline?", doc_id="fellowship.docx")
        self.assertGreater(s3["count"], 0)
        self.assertIn("15 August 2026", s3["candidates"][0]["text"])

        s4 = pipe.search_evidence("What is the monthly stipend for Hardware Systems?", doc_id="fellowship.docx")
        self.assertGreater(s4["count"], 0)
        self.assertIn("INR 30000", s4["candidates"][0]["text"])
        self.assertIn("Monthly Stipend", s4["candidates"][0]["col_headers"])

    def test_uk_us_folding_scoping_and_delete_updates_index(self) -> None:
        self.assertEqual(tokenize_for_search("industry organisations"), tokenize_for_search("industry organizations"))
        pipe = SymbolicQAPipeline()
        pipe.process_bytes(b"Alpha Lab builds subsea sensors.", "doc1.txt", append=False, enable_visual=False, enable_ocr=False)
        pipe.process_bytes(b"Beta Observatory records solar spectra.", "doc2.txt", append=True, enable_visual=False, enable_ocr=False)

        r1 = pipe.search_evidence("What does Alpha Lab build?", doc_id="doc1.txt")
        self.assertEqual(r1["candidates"][0]["doc_id"], "doc1.txt")
        r_cross = pipe.search_evidence("What does Beta Observatory record?", doc_id="doc1.txt")
        self.assertEqual(r_cross["count"], 0)

        pipe.delete_document("doc1.txt")
        self.assertEqual(pipe.search_evidence("subsea sensors")["count"], 0)
        self.assertEqual(pipe.search_evidence("solar spectra")["count"], 1)

    def test_api_search_endpoint(self) -> None:
        client = TestClient(app)
        resp = client.get("/api/search", params={"q": "Where is Aster University located?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("question_analysis", data)
        self.assertIn("candidates", data)
        self.assertGreater(data["count"], 0)
        self.assertIn("score_breakdown", data["candidates"][0])
        bad = client.get("/api/search", params={"q": "   "})
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
