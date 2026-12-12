"""Regression tests for grounded person/role, discipline list, opportunity list, suggestions, and safe abstention."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import fitz
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.extractor import RuleBasedExtractor
from app.ingestion import DocumentIngestor
from app.main import app, pipeline as api_pipeline
from app.models import DocumentIngestionResult, DocumentSegment
from app.ocr_extractor import OCRPreprocessingConfig, preprocess_page_for_ocr
from app.pipeline import SymbolicQAPipeline


class TestDocumentGroundedQARepairs(unittest.TestCase):
    """Covers generalizable extraction, question parsing, multi-fact composition, suggestions, and abstention."""

    @staticmethod
    def _build_pdf_bytes(text: str) -> bytes:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 540, 780), text, fontsize=11)
        data = doc.tobytes()
        doc.close()
        return data

    def _build_impulse_like_pipeline(self) -> SymbolicQAPipeline:
        pipe = SymbolicQAPipeline()
        segments = [
            DocumentSegment(
                segment_id="doc_a.pdf#p1_par1_s1",
                doc_id="doc_a.pdf",
                text=(
                    "As part of our commitment, we invite your esteemed organization to participate in the "
                    "IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) Initiative."
                ),
                page_number=1,
                paragraph_number=1,
                sentence_index=1,
                ocr_extracted=True,
                ocr_confidence=0.92,
            ),
            DocumentSegment(
                segment_id="doc_a.pdf#p1_par2_s1",
                doc_id="doc_a.pdf",
                text=(
                    "IMPULSE serves as a platform that connects industry with undergraduate students across "
                    "Mechanical, Robotics, Electrical, Electronics, Computer Science, Civil, Aerospace and Automotive disciplines."
                ),
                page_number=1,
                paragraph_number=2,
                sentence_index=1,
                ocr_extracted=True,
                ocr_confidence=0.91,
            ),
            DocumentSegment(
                segment_id="doc_a.pdf#p1_par3_s1",
                doc_id="doc_a.pdf",
                text=(
                    "Through this initiative, organizations can contribute meaningfully to academic and experiential "
                    "learning while identifying talent."
                ),
                page_number=1,
                paragraph_number=3,
                sentence_index=1,
                ocr_extracted=True,
                ocr_confidence=0.90,
            ),
        ]
        opp_table = {
            "table_id": "doc_a.pdf#list_1",
            "page_number": 1,
            "headers": ["Area A", "Area B"],
            "rows": [
                ["-Industry-sponsored capstone and mini-projects", "- Expert lectures, workshops, and knowledge-sharing sessions"],
                ["Internship opportunities for undergraduate students", "Industryvisitsandexposureprograms"],
                ["Live industry problem statements and case studies", '" Skilldevelopment initiatives aligned with emerging technologies'],
                ["Technical mentoring and project guidance", "Talentidentification and recruitmentopportunities"],
            ],
            "ocr_confidence": 0.92,
            "table_kind": "contextual_list",
            "lead_in_context": (
                "Through this initiative, organizations can contribute meaningfully. "
                "We seek your valuable engagement in one or more of the following areas:"
            ),
        }
        profile_table = {
            "table_id": "doc_a.pdf#table_2",
            "page_number": 1,
            "headers": [
                "For IMPULSE Committee (Core Member):",
                "For IMPULSE Committee (Lead):",
                "For M.S. Ramaiah Univ. of Applied Sciences:",
            ],
            "rows": [
                ["Arush Sharma", "Sai Gandhi V", "Dr. M.C. Murugesh"],
                ["IMPULSE Core Member", "Student Initiator & Lead", "Chief Faculty Mentor, IMPULSE Committee"],
                [
                    "Robotics - 2nd Year (Sem 3)",
                    "IMPULSE Committee (Final Year Mechanical)",
                    "Assoc. Professor, Dept. of Mech. & Mfg. Engg.",
                ],
                [
                    "Faculty of Engineering & Technology, MSRUAS",
                    "Faculty of Engineering & Technology, MSRUAS",
                    "Faculty of Engineering & Technology, MSRUAS",
                ],
            ],
            "ocr_confidence": 0.90,
            "table_kind": "stacked_profile_columns",
        }
        ingestion = DocumentIngestionResult(
            doc_id="doc_a.pdf",
            filename="doc_a.pdf",
            file_type=".pdf",
            success=True,
            raw_text="\n".join(s.text for s in segments),
            segments=segments,
            tables=[opp_table, profile_table],
            page_count=1,
            ocr_used=True,
            ocr_avg_confidence=0.90,
        )
        pipe._apply_ingestion(ingestion, append=False)
        return pipe

    def test_definition_lookup_from_reverse_parenthetical(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        ans = pipe.ask("What does IMPULSE stand for?", doc_id="doc_a.pdf")
        self.assertTrue(ans.answerable)
        self.assertEqual(
            ans.direct_answer.rstrip("."),
            "Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment",
        )
        self.assertEqual(ans.supporting_facts[0]["doc_id"], "doc_a.pdf")

    def test_inverse_and_forward_person_role_lookup(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        inv = pipe.ask("Who is the Chief Faculty Mentor?", doc_id="doc_a.pdf")
        self.assertTrue(inv.answerable)
        self.assertIn("Dr. M.C. Murugesh", inv.direct_answer)
        self.assertTrue(inv.supporting_facts)
        self.assertIn("Table", inv.document_locations[0])

        fwd = pipe.ask("Who is Dr. M.C. Murugesh?", doc_id="doc_a.pdf")
        self.assertTrue(fwd.answerable)
        self.assertIn("Chief Faculty Mentor", fwd.direct_answer)

    def test_disciplines_list_extraction_and_qa(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        ans = pipe.ask("Which disciplines are covered by IMPULSE?", doc_id="doc_a.pdf")
        self.assertTrue(ans.answerable)
        for disc in (
            "Mechanical",
            "Robotics",
            "Electrical",
            "Electronics",
            "Computer Science",
            "Civil",
            "Aerospace",
            "Automotive",
        ):
            self.assertIn(disc, ans.direct_answer)
        self.assertEqual(len(ans.supporting_facts), 8)

    def test_opportunities_uk_spelling_modal_and_list_cleanup(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        ans = pipe.ask("What opportunities can industry organisations provide?", doc_id="doc_a.pdf")
        self.assertTrue(ans.answerable)
        self.assertEqual(len(ans.supporting_facts), 8)
        self.assertIn("Industry-sponsored capstone and mini-projects", ans.direct_answer)
        self.assertIn("Industryvisitsandexposureprograms", ans.direct_answer)
        self.assertIn("Skilldevelopment initiatives aligned with emerging technologies", ans.direct_answer)
        self.assertIn("Talentidentification and recruitmentopportunities", ans.direct_answer)
        # Leading OCR quote/dash should be stripped cleanly
        self.assertNotIn('"', ans.direct_answer)

    def test_stacked_profile_columns_do_not_cross_bind_people(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        sai_facts = [
            f for f in pipe.kb.get_all_facts() if f.subject == "Sai Gandhi V"
        ]
        self.assertTrue(any(f.predicate == "serves_as" and "Student Initiator & Lead" in f.object for f in sai_facts))
        # Must not bind Arush Sharma to Dr. M.C. Murugesh as an attribute
        arush_facts = [f for f in pipe.kb.get_all_facts() if f.subject == "Arush Sharma"]
        self.assertFalse(any("Murugesh" in f.object for f in arush_facts))

    def test_ungrounded_equipment_question_abstains_safely(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        ans = pipe.ask("Which laboratory equipment is used by the Robotics Department?", doc_id="doc_a.pdf")
        self.assertFalse(ans.answerable)
        self.assertIn("Abstained", ans.status)
        self.assertFalse(ans.supporting_facts)

    def test_unknown_role_and_unknown_attribute_abstain_safely(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        r1 = pipe.ask("Who is the Dean of Admissions?", doc_id="doc_a.pdf")
        self.assertFalse(r1.answerable)
        self.assertIn("Abstained", r1.status)

        r2 = pipe.ask("Where was Dr. M.C. Murugesh born?", doc_id="doc_a.pdf")
        self.assertFalse(r2.answerable)
        self.assertIn("Abstained", r2.status)

    def test_document_scope_isolation_between_unrelated_documents(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        other_pdf = self._build_pdf_bytes(
            "Aster University is located in Greenfield.\n"
            "Robotics Department uses LIDAR sensors and Robotic arms.\n"
        )
        pipe.process_bytes(other_pdf, "aster.pdf", append=True, enable_visual=False, enable_ocr=False)

        aster_ans = pipe.ask("What does Robotics Department use?", doc_id="aster.pdf")
        self.assertTrue(aster_ans.answerable)
        self.assertIn("LIDAR", aster_ans.direct_answer)

        scoped_abstain = pipe.ask("What does Robotics Department use?", doc_id="doc_a.pdf")
        self.assertFalse(scoped_abstain.answerable)
        scoped_abstain_q5 = pipe.ask("Which laboratory equipment is used by the Robotics Department?", doc_id="doc_a.pdf")
        self.assertFalse(scoped_abstain_q5.answerable)

    def test_inspect_evidence_followup_retains_multi_fact_provenance(self) -> None:
        pipe = self._build_impulse_like_pipeline()
        ans = pipe.ask("What opportunities can industry organisations provide?", doc_id="doc_a.pdf")
        self.assertTrue(ans.answerable)

        ev = pipe.ask("What evidence supports this answer?", doc_id="doc_a.pdf")
        self.assertTrue(ev.answerable)
        self.assertEqual(ev.answer_state, "fully_answerable")
        self.assertEqual(len(ev.supporting_facts), 8)
        self.assertTrue(all(f["doc_id"] == "doc_a.pdf" for f in ev.supporting_facts))
        self.assertTrue(ev.document_locations)
        self.assertTrue(ev.source_sentences)

    def test_suggestions_api_grounded_and_cleared_after_delete(self) -> None:
        client = TestClient(app)
        for existing_doc in list(api_pipeline.documents.keys()):
            api_pipeline.delete_document(existing_doc)

        empty_resp = client.get("/api/ask/suggestions")
        self.assertEqual(empty_resp.status_code, 200)
        empty_data = empty_resp.json()
        self.assertEqual(empty_data["mode"], "generic")
        self.assertFalse(any("Robotics Laboratory" in s["question"] for s in empty_data["suggestions"]))

        pdf_bytes = self._build_pdf_bytes(
            "IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) "
            "is an initiative.\n"
            "IMPULSE covers Mechanical, Robotics and Electrical disciplines.\n"
            "Dr. M.C. Murugesh serves as Chief Faculty Mentor.\n"
        )
        up = client.post(
            "/api/upload?append=false&enable_visual=false&enable_ocr=false",
            files={"file": ("impulse_unit.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(up.status_code, 200)

        sugg_resp = client.get("/api/ask/suggestions", params={"doc_id": "impulse_unit.pdf"})
        self.assertEqual(sugg_resp.status_code, 200)
        sugg_data = sugg_resp.json()
        self.assertEqual(sugg_data["mode"], "document_grounded")
        questions = [s["question"] for s in sugg_data["suggestions"]]
        self.assertTrue(any("IMPULSE" in q for q in questions))
        self.assertFalse(any("Aster University" in q or "Robotics Laboratory" in q for q in questions))

        del_resp = client.delete("/api/documents/impulse_unit.pdf")
        self.assertEqual(del_resp.status_code, 200)

        post_del = client.get("/api/ask/suggestions").json()
        self.assertEqual(post_del["mode"], "generic")
        for existing_doc in list(api_pipeline.documents.keys()):
            api_pipeline.delete_document(existing_doc)
        client.post("/api/load-sample", json={"variant": "university", "append": False})

    def test_ocr_preprocess_downscales_oversized_scan_within_max_long_side(self) -> None:
        pil_img = Image.fromarray(np.full((3200, 2400, 3), 255, dtype=np.uint8))
        cfg = OCRPreprocessingConfig(max_long_side=1600, min_short_side=640, quiet_border_px=12, enable_deskew=False, enable_denoise=False)
        proc, meta = preprocess_page_for_ocr(pil_img, cfg)
        h, w = proc.shape[:2]
        # Downscaled content long side <= 1600 + 2*12 border
        self.assertLessEqual(max(h, w), 1600 + 2 * cfg.quiet_border_px + 2)
        self.assertGreater(h, w)
        self.assertLess(meta["scale_factor"], 1.0)

    def test_role_ambiguity_lists_multiple_grounded_holders(self) -> None:
        pipe = SymbolicQAPipeline()
        pdf_bytes = self._build_pdf_bytes(
            "Priya Nair serves as Project Mentor.\n"
            "Rohan Verma serves as Project Mentor.\n"
        )
        pipe.process_bytes(pdf_bytes, "mentors.pdf", append=False, enable_visual=False, enable_ocr=False)
        ans = pipe.ask("Who is the Project Mentor?", doc_id="mentors.pdf")
        self.assertTrue(ans.answerable)
        self.assertIn("Priya Nair", ans.direct_answer)
        self.assertIn("Rohan Verma", ans.direct_answer)


if __name__ == "__main__":
    unittest.main()
