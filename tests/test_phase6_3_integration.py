"""Phase 6.3 End-to-End Integration Tests (Modules A, B, C, D & FastAPI/UI)."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

import fitz
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer_generator import AnswerGenerator
from app.extractor import RuleBasedExtractor
from app.ingestion import DocumentIngestor
from app.knowledge_base import KnowledgeBase
from app.main import app
from app.models import Fact
from app.pipeline import SymbolicQAPipeline
from app.question_processor import QuestionProcessor
from app.reasoning import SymbolicReasoningEngine


def _build_docx_bytes_with_repeated_header() -> bytes:
    doc = DocxDocument()
    doc.add_heading("1. Cryogenic Facility Overview", level=1)
    doc.add_paragraph("Delta Thrust Lab is part of AeroVanguard Propulsion Systems.")
    doc.add_heading("2. Hardware Specifications", level=1)
    tbl = doc.add_table(rows=4, cols=3)
    headers = ["Equipment", "Assigned Lab", "Power (kW)"]
    rows = [
        headers,
        ["VX-40 Pump", "Delta Thrust Lab", "28.5"],
        headers,  # repeated header inside table
        ["VX-90 Valve", "Delta Thrust Lab", "12.0"],
    ]
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            tbl.cell(r_i, c_i).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _build_text_pdf_bytes() -> bytes:
    pdf = fitz.open()
    p1 = pdf.new_page(width=595, height=842)
    p1.insert_text((50, 70), "Section 1: Organizational Summary", fontsize=14)
    p1.insert_text((50, 105), "Helios Robotics Institute is located in Pune.", fontsize=11)
    p1.insert_text((50, 130), "Nexus Sensor Wing is part of Helios Robotics Institute.", fontsize=11)
    p1.insert_text((50, 155), "Helios Robotics Institute was founded in 2016.", fontsize=11)
    p2 = pdf.new_page(width=595, height=842)
    p2.insert_text((50, 70), "Section 2: Operational Safety & Equipment", fontsize=14)
    p2.insert_text((50, 105), "Nexus Sensor Wing must be equipped with Force Torque Sensors and Optical Encoders.", fontsize=11)
    p2.insert_text((50, 130), "The cleanroom controller was created by Helios Robotics Institute.", fontsize=11)
    p2.insert_text((50, 155), "Nexus Sensor Wing does not use halogen lamps.", fontsize=11)
    return pdf.tobytes()


def _build_scanned_image_bytes(include_table: bool = True) -> bytes:
    img = Image.new("RGB", (1100, 620), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
        small = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
        small = font

    draw.text((60, 45), "QUANTUM OPTICS REPORT", fill=(0, 0, 0), font=font)
    draw.text((60, 105), "Photonics Core Lab is located in Chennai.", fill=(0, 0, 0), font=small)
    draw.text((60, 150), "Adaptive Mirror Unit is part of Photonics Core Lab.", fill=(0, 0, 0), font=small)

    if include_table:
        # Wide column gaps trigger OCRExtractor columnar table detection cleanly
        draw.text((60, 260), "Unit", fill=(0, 0, 0), font=small)
        draw.text((420, 260), "Location", fill=(0, 0, 0), font=small)
        draw.text((760, 260), "Power (kW)", fill=(0, 0, 0), font=small)

        draw.text((60, 315), "Laser Bench L1", fill=(0, 0, 0), font=small)
        draw.text((420, 315), "Chennai", fill=(0, 0, 0), font=small)
        draw.text((760, 315), "19.5", fill=(0, 0, 0), font=small)

        draw.text((60, 370), "Cryo Sensor S2", fill=(0, 0, 0), font=small)
        draw.text((420, 370), "Chennai", fill=(0, 0, 0), font=small)
        draw.text((760, 370), "7.5", fill=(0, 0, 0), font=small)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestPhase63Integration(unittest.TestCase):
    """End-to-end integration tests across Modules A-D and FastAPI/UI."""

    def test_module_b_section_isolation_no_bullet_leakage_and_temporal_hygiene(self) -> None:
        text = (
            "1. North Wing Operations\n\n"
            "North Wing Lab is located in Hyderabad.\n"
            "- baseline calibration log entry\n"
            "calibration checks passed\n\n"
            "North Wing Lab uses Cryo Pumps.\n\n"
            "2. South Wing Operations\n\n"
            "South Wing Lab is located in Mysuru.\n"
            "On 14 March, Dr Alan Mercer passed away suddenly.\n"
        )
        pipe = SymbolicQAPipeline()
        res = pipe.process_bytes(text.encode("utf-8"), "multi_section.txt", append=False)
        self.assertTrue(res["success"])

        pumps_facts = pipe.kb.query_facts(subject="North Wing Lab", predicate="uses")
        self.assertTrue(pumps_facts)
        # Section 1 heading preserved despite intervening bullet/lowercase fragment
        self.assertEqual(pumps_facts[0].section_context, "1. North Wing Operations")

        south_facts = pipe.kb.query_facts(subject="South Wing Lab", predicate="located_in")
        self.assertTrue(south_facts)
        self.assertEqual(south_facts[0].section_context, "2. South Wing Operations")

        # Yearless date must NOT receive an invented year
        dec_facts = pipe.kb.query_facts(predicate="deceased_date")
        self.assertTrue(dec_facts)
        self.assertEqual(dec_facts[0].object, "14 March")
        self.assertIsNone(dec_facts[0].valid_to)

    def test_module_a_docx_repeated_header_dedup_and_section_alignment(self) -> None:
        docx_bytes = _build_docx_bytes_with_repeated_header()
        ing = DocumentIngestor().ingest_bytes(docx_bytes, "specs_repeat.docx")
        self.assertTrue(ing.success)
        self.assertEqual(len(ing.tables), 1)
        # Repeated header row must be skipped cleanly, leaving only VX-40 Pump & VX-90 Valve
        self.assertEqual(len(ing.tables[0]["rows"]), 2)
        table_segs = [s for s in ing.segments if s.is_table_row]
        self.assertTrue(all(s.section_title == "Structured Data Table" for s in table_segs))

        pipe = SymbolicQAPipeline()
        pipe.process_bytes(docx_bytes, "specs_repeat.docx", append=False)
        ans = pipe.ask("What is the power of VX-40 Pump?")
        self.assertTrue(ans.answerable)
        self.assertIn("28.5", ans.direct_answer)
        self.assertIsNotNone(ans.confidence)
        self.assertEqual(ans.answer_state, "fully_answerable")

    def test_module_a_scanned_ocr_table_recovery_and_confidence_gating(self) -> None:
        png_bytes = _build_scanned_image_bytes(include_table=True)
        pipe = SymbolicQAPipeline()
        res = pipe.process_bytes(png_bytes, "quantum_scan.png", append=False, enable_visual=True, enable_ocr=True)
        self.assertTrue(res["success"])
        ing = pipe.last_ingestion
        self.assertIsNotNone(ing)
        self.assertTrue(ing.ocr_used)
        # OCR table rows reconstructed cleanly with ocr_confidence metadata and all 3 columns intact
        self.assertGreaterEqual(len(ing.tables), 1)
        self.assertIn("ocr_confidence", ing.tables[0])
        self.assertGreaterEqual(len(ing.tables[0]["headers"]), 3)

        tbl_facts = [f for f in pipe.kb.facts.values() if f.rule_id == "EXT_TABLE_CELL"]
        self.assertTrue(tbl_facts)
        for tf in tbl_facts:
            self.assertIsNotNone(tf.ocr_confidence)
            self.assertLessEqual(tf.confidence, round(0.96 * tf.ocr_confidence + 1e-6, 4))

        ans_tbl = pipe.ask("What is the power of Laser Bench L1?")
        self.assertTrue(ans_tbl.answerable)
        self.assertIn("19.5", ans_tbl.direct_answer)

        # Low-confidence OCR table (< 0.55) must be quarantined safely
        ext = RuleBasedExtractor(min_ocr_confidence=0.55)
        low_tbl = [
            {
                "table_id": "low#table_1",
                "page_number": 1,
                "headers": ["Unit", "Power (kW)"],
                "rows": [["Noisy Unit", "99.9"]],
                "ocr_extracted": True,
                "ocr_confidence": 0.41,
            }
        ]
        low_facts = ext.extract_from_tables(low_tbl, "low_doc")
        self.assertEqual(low_facts, [])
        self.assertEqual(ext.skipped_low_confidence_segments, 1)

    def test_module_c_bounded_inferred_confidence_side_effect_free_backward_and_guards(self) -> None:
        kb = KnowledgeBase()
        f1 = Fact(
            "F1", "Adaptive Mirror Unit", "is_part_of", "Photonics Core Lab",
            "Adaptive Mirror Unit is part of Photonics Core Lab.", "scan1.png", "Page 1", "EXT_1",
            confidence=0.80, ocr_confidence=0.82, section_context="1. Optics",
        )
        f2 = Fact(
            "F2", "Photonics Core Lab", "located_in", "Chennai",
            "Photonics Core Lab is located in Chennai.", "scan1.png", "Page 1", "EXT_2",
            confidence=0.70, ocr_confidence=0.75, section_context="1. Optics",
        )
        kb.add_facts([f1, f2])

        # 1. Backward chaining must NOT mutate kb.facts
        eng_lazy = SymbolicReasoningEngine(kb)
        before_count = len(kb.facts)
        bc_out = eng_lazy.backward_chain("Adaptive Mirror Unit", ["located_in"])
        self.assertTrue(bc_out.success)
        self.assertEqual(len(kb.facts), before_count)
        self.assertLessEqual(bc_out.supporting_facts[0].confidence, round(0.70 * 0.90, 4))
        self.assertEqual(bc_out.supporting_facts[0].ocr_confidence, 0.75)

        # 2. Forward chaining inferred confidence strictly bounded below weaker premise
        added_inf = eng_lazy.run_forward_chaining()
        self.assertEqual(len(added_inf), 1)
        inf_f = added_inf[0]
        self.assertEqual(inf_f.confidence, round(0.70 * 0.90, 4))
        self.assertLess(inf_f.confidence, min(f1.confidence, f2.confidence))
        self.assertEqual(inf_f.ocr_confidence, 0.75)
        self.assertEqual(inf_f.section_context, "1. Optics")
        self.assertEqual(inf_f.voice, "inferred")

        # 3. Defensive D6 AnswerGenerator guard rejects unverified facts
        ag = AnswerGenerator(eng_lazy)
        kb_bad = KnowledgeBase()
        bad_fact = Fact(
            "FBAD", "Alpha Device", "located_in", "Pune", "Possibly Alpha Device is in Pune.",
            "d_bad.txt", "P1", "EXT_TEST", uncertainty_status="uncertain", provenance_valid=False,
        )
        kb_bad.facts["FBAD"] = bad_fact
        kb_bad.triple_index[("alpha device", "located_in", "pune", "positive")] = "FBAD"
        kb_bad._rebuild_indices_and_conflicts()
        ag_bad = AnswerGenerator(SymbolicReasoningEngine(kb_bad))
        parsed = QuestionProcessor(kb_bad).parse("Where is Alpha Device located?")
        ans_bad = ag_bad.answer(parsed)
        self.assertFalse(ans_bad.answerable)
        self.assertEqual(ans_bad.answer_state, "insufficient_evidence")
        self.assertEqual(ans_bad.confidence, 0.0)

    def test_module_d_end_to_end_pdf_multidoc_conflict_deletion_and_ui_api(self) -> None:
        client = TestClient(app)
        try:
            # Reset workspace cleanly with text PDF
            pdf_bytes = _build_text_pdf_bytes()
            r_up1 = client.post(
                "/api/upload",
                files={"file": ("helios_propulsion.pdf", pdf_bytes, "application/pdf")},
                data={"append": "false", "enable_visual": "true", "enable_ocr": "true"},
            )
            self.assertEqual(r_up1.status_code, 200)
            up1 = r_up1.json()
            self.assertTrue(up1["success"])
            doc1_id = up1["ingestion"]["doc_id"]

            # Multi-hop (part_of + located_in)
            q_mh = client.post("/api/ask", json={"question": "Where is Nexus Sensor Wing located?"}).json()
            self.assertTrue(q_mh["answerable"])
            self.assertIn("Pune", q_mh["direct_answer"])
            self.assertTrue(q_mh["supporting_facts"])
            self.assertIsNotNone(q_mh["confidence"])
            self.assertLess(q_mh["confidence"], 1.0)

            # Coordinated equipment & passive relation
            q_eq = client.post("/api/ask", json={"question": "What is Nexus Sensor Wing equipped with?"}).json()
            self.assertTrue(q_eq["answerable"])
            self.assertIn("Force Torque Sensors", q_eq["direct_answer"])

            q_pas = client.post("/api/ask", json={"question": "Who created cleanroom controller?"}).json()
            self.assertTrue(q_pas["answerable"])
            self.assertIn("Helios Robotics Institute", q_pas["direct_answer"])

            # Negation & missing info
            q_neg = client.post("/api/ask", json={"question": "Does Nexus Sensor Wing use halogen lamps?"}).json()
            self.assertTrue(q_neg["answerable"])
            self.assertTrue(q_neg["direct_answer"].startswith("No"))

            q_miss = client.post("/api/ask", json={"question": "Who is the Chief Medical Officer of Helios Robotics Institute?"}).json()
            self.assertFalse(q_miss["answerable"])
            self.assertEqual(q_miss["answer_state"], "insufficient_evidence")
            self.assertEqual(q_miss["confidence"], 0.0)

            # Upload conflicting TXT & verify conflict abstention + scoped query
            conflict_txt = b"Helios Robotics Institute is located in Chennai.\nHelios Robotics Institute was founded in 2016.\n"
            r_up2 = client.post(
                "/api/upload",
                files={"file": ("helios_conflict.txt", conflict_txt, "text/plain")},
                data={"append": "true", "enable_visual": "false", "enable_ocr": "false"},
            )
            self.assertEqual(r_up2.status_code, 200)
            doc2_id = r_up2.json()["ingestion"]["doc_id"]

            q_conf = client.post("/api/ask", json={"question": "Where is Helios Robotics Institute located?"}).json()
            self.assertFalse(q_conf["answerable"])
            self.assertEqual(q_conf["answer_state"], "conflicting")
            self.assertEqual(q_conf["abstention_reason"], "conflicting_evidence")
            self.assertTrue(q_conf["conflicts"])
            self.assertEqual(q_conf["confidence"], 0.0)

            # Conflicted child inference must remain blocked across multi-hop query too
            q_mh_conf = client.post("/api/ask", json={"question": "Where is Nexus Sensor Wing located?"}).json()
            self.assertFalse(q_mh_conf["answerable"])

            # Single-doc scoping isolates Doc 1 cleanly
            q_scoped = client.post("/api/ask", json={"question": "Where is Helios Robotics Institute located?", "doc_id": doc1_id}).json()
            self.assertTrue(q_scoped["answerable"])
            self.assertIn("Pune", q_scoped["direct_answer"])

            # Delete conflicting Doc 2 & confirm restoration
            r_del = client.delete(f"/api/documents/{doc2_id}")
            self.assertEqual(r_del.status_code, 200)
            q_restored = client.post("/api/ask", json={"question": "Where is Nexus Sensor Wing located?"}).json()
            self.assertTrue(q_restored["answerable"])
            self.assertIn("Pune", q_restored["direct_answer"])

            # Verify UI JS exposes Module C fields (no server error & assets aligned)
            r_js = client.get("/static/app.js")
            self.assertEqual(r_js.status_code, 200)
            js_txt = r_js.text
            self.assertIn("ans.answer_state", js_txt)
            self.assertIn("ans.conflicts", js_txt)
            self.assertIn("ans.confidence", js_txt)

            # Verify Reasoning Explorer matches KB state
            r_exp = client.get("/api/reasoning/explorer").json()
            self.assertGreaterEqual(r_exp["inferred_fact_count"], 1)
        finally:
            client.post("/api/load-sample", json={"variant": "university", "append": False})


if __name__ == "__main__":
    unittest.main()
