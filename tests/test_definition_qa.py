"""Regression tests for deterministic acronym/definition extraction and QA."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import fitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.extractor import RuleBasedExtractor
from app.models import DocumentIngestionResult, DocumentSegment
from app.pipeline import SymbolicQAPipeline


class TestDefinitionAndAcronymQA(unittest.TestCase):
    """Verify source-grounded definition & acronym extraction, parsing, scoping, and abstention."""

    @staticmethod
    def _build_pdf_bytes(text: str) -> bytes:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 540, 780), text, fontsize=11)
        data = doc.tobytes()
        doc.close()
        return data

    def test_parenthetical_reverse_acronym_definition_and_all_phrasings(self) -> None:
        pdf_bytes = self._build_pdf_bytes(
            "IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) "
            "is a joint initiative at M.S. Ramaiah University of Applied Sciences (MSRUAS).\n"
            "MSRUAS was established in 2013 and is located in Bengaluru."
        )
        pipe = SymbolicQAPipeline()
        res = pipe.process_bytes(pdf_bytes, filename="impulse form.pdf", append=False, enable_visual=False, enable_ocr=False)
        self.assertTrue(res["success"])

        expected_exp = "Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment"
        for q in (
            "What does IMPULSE stand for?",
            "What is the full form of IMPULSE?",
            "What does IMPULSE mean?",
            "Define IMPULSE.",
            "What is meant by IMPULSE?",
            "What is IMPULSE?",
        ):
            ans = pipe.ask(q, doc_id="impulse form.pdf")
            self.assertTrue(ans.answerable, f"Expected answerable=True for {q!r}, got {ans.status}: {ans.direct_answer}")
            self.assertIn(expected_exp, ans.direct_answer, f"Expansion mismatch on {q!r}")
            self.assertTrue(ans.supporting_facts)
            self.assertEqual(ans.supporting_facts[0]["doc_id"], "impulse form.pdf")
            self.assertIn("IMPULSE (", ans.source_sentences[0])

        # Also verify forward parenthetical MSRUAS -> exact expansion (no greedy prefix bleed)
        ms_ans = pipe.ask("What does MSRUAS stand for?", doc_id="impulse form.pdf")
        self.assertTrue(ms_ans.answerable)
        self.assertEqual(ms_ans.direct_answer.rstrip("."), "M.S. Ramaiah University of Applied Sciences")

        # Inspect Evidence follow-up preserves grounded state and provenance
        ev = pipe.ask("What evidence supports this answer?", doc_id="impulse form.pdf")
        self.assertTrue(ev.answerable)
        self.assertEqual(ev.answer_state, "fully_answerable")
        self.assertIsNotNone(ev.confidence)
        self.assertEqual(ev.supporting_facts[0]["doc_id"], "impulse form.pdf")
        self.assertIn("Page 1", ev.document_locations[0])
        self.assertIn("IMPULSE (", ev.source_sentences[0])

    def test_unknown_acronym_abstains_safely(self) -> None:
        pdf_bytes = self._build_pdf_bytes(
            "IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) is located in Bengaluru."
        )
        pipe = SymbolicQAPipeline()
        pipe.process_bytes(pdf_bytes, filename="impulse form.pdf", append=False, enable_visual=False, enable_ocr=False)

        ans = pipe.ask("What does UNKNOWNXYZ stand for?", doc_id="impulse form.pdf")
        self.assertFalse(ans.answerable)
        self.assertIn("Abstained", ans.status)
        self.assertFalse(ans.supporting_facts)

    def test_unrelated_acronym_isolated_by_document_scope(self) -> None:
        doc_impulse = self._build_pdf_bytes(
            "IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) is located in Bengaluru."
        )
        doc_other = self._build_pdf_bytes(
            "ALPS stands for Automated Logistics Planning System.\nALPS is located in Pune."
        )
        pipe = SymbolicQAPipeline()
        pipe.process_bytes(doc_impulse, filename="impulse form.pdf", append=False, enable_visual=False, enable_ocr=False)
        pipe.process_bytes(doc_other, filename="other_doc.pdf", append=True, enable_visual=False, enable_ocr=False)

        # Global KB knows ALPS
        global_ans = pipe.ask("What does ALPS stand for?")
        self.assertTrue(global_ans.answerable)
        self.assertIn("Automated Logistics Planning System", global_ans.direct_answer)

        # Scoped to impulse form.pdf MUST abstain on ALPS
        scoped_ans = pipe.ask("What does ALPS stand for?", doc_id="impulse form.pdf")
        self.assertFalse(scoped_ans.answerable)
        self.assertEqual(scoped_ans.answer_state, "insufficient_evidence")

    def test_ocr_banner_header_initialism_extracted_without_ordinary_parenthetical_noise(self) -> None:
        ext = RuleBasedExtractor(min_ocr_confidence=0.55)
        ingestion = DocumentIngestionResult(
            doc_id="impulse form .pdf",
            filename="impulse form .pdf",
            file_type=".pdf",
            success=True,
            raw_text="IMPULSECOMMITTEE Industry-Mapped Platformfor Undergraduate Learning, Skills&Employment",
            ocr_used=True,
            ocr_avg_confidence=0.89,
            segments=[
                DocumentSegment(
                    doc_id="impulse form .pdf",
                    segment_id="S1",
                    page_number=1,
                    paragraph_number=6,
                    sentence_index=1,
                    text="UNIVERSITY | IMPULSECOMMITTEE(INDUSTRY-ACADEMIA | UNIVERSITY",
                    ocr_extracted=True,
                    ocr_confidence=0.89,
                ),
                DocumentSegment(
                    doc_id="impulse form .pdf",
                    segment_id="S2",
                    page_number=1,
                    paragraph_number=8,
                    sentence_index=1,
                    text="Industry-Mapped Platformfor Undergraduate Learning, Skills&Employment peenya Campus,Bengaluru-560058/impulse.msruas.ac.in",
                    ocr_extracted=True,
                    ocr_confidence=0.89,
                ),
                DocumentSegment(
                    doc_id="impulse form .pdf",
                    segment_id="S3",
                    page_number=1,
                    paragraph_number=10,
                    sentence_index=1,
                    text="Subject: Expression of Interest Dear Sir/ Madam, Greetings from the Faculty of Engineering and Technology, M.S. Ramaiah University of Applied Sciences (MSRUAS) Bengaluru.",
                    ocr_extracted=True,
                    ocr_confidence=0.89,
                ),
                DocumentSegment(
                    doc_id="impulse form .pdf",
                    segment_id="S4",
                    page_number=1,
                    paragraph_number=22,
                    sentence_index=1,
                    text="Robotics--2ndYear(Sem3) | IMPULSECommittee(FinalYearMechanical) | Unit (kW)",
                    ocr_extracted=True,
                    ocr_confidence=0.89,
                ),
            ],
        )
        facts = ext.extract_from_ingestion(ingestion)
        stands = {f.subject: f for f in facts if f.predicate == "stands_for"}
        self.assertIn("IMPULSE", stands)
        self.assertEqual(
            stands["IMPULSE"].object,
            "Industry-Mapped Platform for Undergraduate Learning, Skills & Employment",
        )
        self.assertEqual(stands["IMPULSE"].location, "Page 1, Paragraph 8, Sentence 1")
        self.assertIn("MSRUAS", stands)
        self.assertEqual(stands["MSRUAS"].object, "M.S. Ramaiah University of Applied Sciences")
        # Ordinary non-acronym parentheticals must NOT become stands_for facts
        self.assertNotIn("Sem3", stands)
        self.assertNotIn("kW", stands)
        self.assertNotIn("FinalYearMechanical", stands)

    def test_deduplicated_stands_for_and_passive_coverage_queries(self) -> None:
        doc_bytes = self._build_pdf_bytes(
            "IMPULSE stands for Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment.\n"
            "IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) connects students.\n"
            "IMPULSE covers Robotics, Mechanical Engineering, and Embedded Systems.\n"
            "IMPULSE provides Industry-sponsored capstone projects and technical mentoring."
        )
        pipe = SymbolicQAPipeline()
        pipe.process_bytes(doc_bytes, filename="program.pdf", append=False, enable_visual=False, enable_ocr=False)

        stands_facts = pipe.kb.query_facts(subject="IMPULSE", predicate="stands_for")
        self.assertEqual(len(stands_facts), 1)

        cov_ans = pipe.ask("Which disciplines are covered?", doc_id="program.pdf")
        self.assertTrue(cov_ans.answerable)
        self.assertIn("Robotics", cov_ans.direct_answer)

        opp_ans = pipe.ask("What opportunities are offered?", doc_id="program.pdf")
        self.assertTrue(opp_ans.answerable)
        self.assertIn("Industry-sponsored capstone projects", opp_ans.direct_answer)

        ben_ans = pipe.ask("What are the benefits of IMPULSE?", doc_id="program.pdf")
        self.assertFalse(ben_ans.answerable)  # Not explicitly present as `benefits` -> abstains cleanly instead of hallucinating

    def test_section6_prioritized_factual_question_forms(self) -> None:
        doc_bytes = self._build_pdf_bytes(
            "IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) "
            "is a research bridge program.\n"
            "IMPULSE was established in 2024.\n"
            "IMPULSE is located in Peenya Campus, Bengaluru.\n"
            "Dr. M. C. Murugesh serves as Chief Faculty Mentor at MSRUAS."
        )
        pipe = SymbolicQAPipeline()
        pipe.process_bytes(doc_bytes, filename="facts.pdf", append=False, enable_visual=False, enable_ocr=False)

        who_ans = pipe.ask("Who is Dr. M. C. Murugesh?", doc_id="facts.pdf")
        # Only `serves_as` exists unless `is_a` exists; check both location/established/definition cleanly
        loc_ans = pipe.ask("Where is IMPULSE located?", doc_id="facts.pdf")
        self.assertTrue(loc_ans.answerable)
        self.assertIn("Bengaluru", loc_ans.direct_answer)

        est_ans = pipe.ask("When was IMPULSE established?", doc_id="facts.pdf")
        self.assertTrue(est_ans.answerable)
        self.assertIn("2024", est_ans.direct_answer)

        role_ans = pipe.ask("What is the role of Dr. M. C. Murugesh?", doc_id="facts.pdf")
        self.assertTrue(role_ans.answerable)
        self.assertIn("Chief Faculty Mentor", role_ans.direct_answer)
        self.assertIsNotNone(who_ans.parsed_question)


if __name__ == "__main__":
    unittest.main()
