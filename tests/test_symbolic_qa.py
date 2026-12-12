"""Comprehensive automated test suite for the Symbolic Document QA System."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from docx import Document as DocxDocument
from fastapi.testclient import TestClient

from app.answer_generator import AnswerGenerator
from app.evaluation import EvaluationRunner
from app.extractor import RuleBasedExtractor
from app.ingestion import DocumentIngestor
from app.knowledge_base import KnowledgeBase
from app.main import app
from app.models import Fact
from app.pipeline import SymbolicQAPipeline
from app.question_processor import QuestionProcessor
from app.reasoning import SymbolicReasoningEngine


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_minimal_pdf_bytes(text_line: str) -> bytes:
    """Create a valid minimal single-page PDF containing extractable ASCII text."""
    escaped = text_line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        f"4 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("latin-1")
        + stream_body
        + b"endstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


class TestDocumentIngestion(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = DocumentIngestor()

    def test_txt_ingestion_preserves_paragraphs_and_abbreviations(self) -> None:
        content = (
            b"Dr. Kavita Rao created Atlas Control Kernel. It is fast.\n\n"
            b"Aster University is located in Bengaluru."
        )
        res = self.ingestor.ingest_bytes(content, "sample.txt")
        self.assertTrue(res.success)
        self.assertEqual(res.paragraph_count, 2)
        self.assertEqual(len(res.segments), 3)
        self.assertEqual(res.segments[0].text, "Dr. Kavita Rao created Atlas Control Kernel.")
        self.assertEqual(res.segments[2].location_label, "Paragraph 2, Sentence 1")

    def test_docx_ingestion_and_table_support(self) -> None:
        doc = DocxDocument()
        doc.add_paragraph("Aster University is located in Bengaluru.")
        table = doc.add_table(rows=1, cols=1)
        table.cell(0, 0).text = "Robotics Laboratory uses Force Torque Sensors."
        buf = io.BytesIO()
        doc.save(buf)

        res = self.ingestor.ingest_bytes(buf.getvalue(), "test.docx")
        self.assertTrue(res.success)
        self.assertEqual(len(res.segments), 2)
        self.assertIn("Force Torque Sensors", res.raw_text)

    def test_pdf_ingestion_preserves_page_reference(self) -> None:
        pdf_bytes = make_minimal_pdf_bytes("Aster University is located in Bengaluru.")
        res = self.ingestor.ingest_bytes(pdf_bytes, "test.pdf")
        self.assertTrue(res.success)
        self.assertEqual(res.page_count, 1)
        self.assertEqual(len(res.segments), 1)
        self.assertIn("Page 1", res.segments[0].location_label)

    def test_empty_and_whitespace_documents_rejected(self) -> None:
        empty_res = self.ingestor.ingest_bytes(b"", "empty.txt")
        self.assertFalse(empty_res.success)
        self.assertIn("empty", (empty_res.error or "").lower())

        ws_res = self.ingestor.ingest_bytes(b"   \n\t  ", "blank.txt")
        self.assertFalse(ws_res.success)

    def test_malformed_and_unsupported_documents_rejected(self) -> None:
        bad_docx = self.ingestor.ingest_bytes(b"not-a-zip-docx", "broken.docx")
        self.assertFalse(bad_docx.success)
        self.assertIn("corrupted", (bad_docx.error or "").lower())

        bad_pdf = self.ingestor.ingest_bytes(b"%PDF-broken-content", "broken.pdf")
        self.assertFalse(bad_pdf.success)

        binary_txt = self.ingestor.ingest_bytes(b"abc\x00def", "binary.txt")
        self.assertFalse(binary_txt.success)

        unsupported = self.ingestor.ingest_bytes(b"hello", "notes.csv")
        self.assertFalse(unsupported.success)

    def test_large_document_handling(self) -> None:
        lines = [f"Unit{i} is located in Sector{i}." for i in range(600)]
        big_bytes = "\n\n".join(lines).encode("utf-8")
        res = self.ingestor.ingest_bytes(big_bytes, "large.txt")
        self.assertTrue(res.success)
        self.assertEqual(len(res.segments), 600)


class TestExtractionAndKnowledgeBase(unittest.TestCase):
    def test_all_nine_predicates_and_compound_splitting(self) -> None:
        text = (
            "Alpha Lab is a Research Unit.\n\n"
            "Alpha Lab is located in Chennai.\n\n"
            "Alpha Lab has Vision Rig.\n\n"
            "Alpha Lab uses Lidar, IMU, and Camera.\n\n"
            "Alpha Lab supports Navigation.\n\n"
            "Alpha Lab provides Sensor Calibration.\n\n"
            "Alpha Lab was founded in 2019.\n\n"
            "Alpha Kernel was created by Dr. Mehta.\n\n"
            "Alpha Lab is part of Beta Institute."
        )
        ing = DocumentIngestor().ingest_bytes(text.encode("utf-8"), "relations.txt")
        facts = RuleBasedExtractor().extract_from_ingestion(ing)
        preds = {f.predicate for f in facts}
        expected = {
            "is_a",
            "located_in",
            "has",
            "uses",
            "supports",
            "provides",
            "founded_in",
            "created_by",
            "is_part_of",
        }
        self.assertEqual(preds, expected)
        uses_objs = [f.object for f in facts if f.predicate == "uses"]
        self.assertEqual(uses_objs, ["Lidar", "IMU", "Camera"])

    def test_duplicate_detection_and_json_roundtrip(self) -> None:
        kb = KnowledgeBase()
        f1 = Fact("F0001", "Lab A", "uses", "Sensors", "Lab A uses Sensors.", "d.txt", "P1", "R1")
        f2 = Fact("F0002", "lab a", "uses", "sensors", "Lab A uses Sensors.", "d.txt", "P2", "R1")
        ok1, _ = kb.add_fact(f1)
        ok2, _ = kb.add_fact(f2)
        self.assertTrue(ok1)
        self.assertFalse(ok2)
        self.assertEqual(kb.duplicate_count, 1)
        self.assertEqual(len(kb.facts), 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "kb.json"
            kb.save_json(out_path)
            loaded = KnowledgeBase.load_json(out_path)
            self.assertEqual(len(loaded.facts), 1)
            self.assertEqual(loaded.query_facts(subject="Lab A", predicate="uses")[0].object, "Sensors")

    def test_mixed_prose_limitation_behavior(self) -> None:
        # Unsupported pronouns and complex clauses should NOT produce fabricated triples
        text = "It uses mysterious magic. Although the weather was cold, engineers drank coffee quickly."
        ing = DocumentIngestor().ingest_bytes(text.encode("utf-8"), "prose.txt")
        facts = RuleBasedExtractor().extract_from_ingestion(ing)
        self.assertEqual(len(facts), 0)


class TestSymbolicReasoningEngine(unittest.TestCase):
    def test_forward_chaining_rules_and_provenance(self) -> None:
        pipeline = SymbolicQAPipeline()
        res = pipeline.process_file(PROJECT_ROOT / "data" / "sample_university_profile.txt")
        self.assertTrue(res["success"])
        self.assertEqual(res["extracted_count"], 22)
        self.assertGreaterEqual(res["inferred_count"], 10)

        # Verify transitive is_a with premise IDs
        inferred_is_a = [
            f
            for f in pipeline.kb.query_facts(subject="Industrial Robotic Arm", predicate="is_a")
            if f.object == "Robotic System"
        ]
        self.assertEqual(len(inferred_is_a), 1)
        self.assertEqual(inferred_is_a[0].fact_type, "inferred")
        self.assertEqual(len(inferred_is_a[0].premise_ids), 2)

        # Verify R3 spatial inheritance + R5 taxonomic inheritance
        loc_facts = pipeline.kb.query_facts(subject="Robotics Laboratory", predicate="located_in")
        self.assertIn("Bengaluru", [f.object for f in loc_facts])
        arm_uses = pipeline.kb.query_facts(subject="Industrial Robotic Arm", predicate="uses")
        self.assertIn("Kinematic Control Software", [f.object for f in arm_uses])

    def test_backward_chaining_without_pre_forward_chaining(self) -> None:
        # Populate ONLY extracted facts (do not run forward chaining beforehand)
        kb = KnowledgeBase()
        kb.add_facts(
            [
                Fact("F1", "Quadruped", "is_a", "Legged Robot", "Quadruped is a Legged Robot.", "d", "L1", "EXT"),
                Fact("F2", "Legged Robot", "is_a", "Mobile Robot", "Legged Robot is a Mobile Robot.", "d", "L2", "EXT"),
                Fact("F3", "Mobile Robot", "uses", "IMU", "Mobile Robot uses IMU.", "d", "L3", "EXT"),
            ]
        )
        engine = SymbolicReasoningEngine(kb)
        outcome = engine.backward_chain("Quadruped", ["uses"])
        self.assertTrue(outcome.success)
        self.assertEqual(outcome.answers, ["IMU"])
        self.assertTrue(any(s.mechanism == "Backward Rule Decomposition" for s in outcome.reasoning_steps))

    def test_graph_traversal_and_multihop(self) -> None:
        pipeline = SymbolicQAPipeline()
        pipeline.process_file(PROJECT_ROOT / "data" / "sample_university_profile.txt")

        conn = pipeline.ask("How are Robotics Laboratory and Aster University connected?")
        self.assertTrue(conn.answerable)
        self.assertEqual(conn.status, "Multi-hop derived")

        mh = pipeline.ask("Which equipment is used by the laboratory belonging to Aster University?")
        self.assertTrue(mh.answerable)
        self.assertIn("Industrial Robotic Arms", mh.direct_answer)
        self.assertEqual(mh.status, "Multi-hop derived")

    def test_conflict_detection_and_safe_handling(self) -> None:
        pipeline = SymbolicQAPipeline()
        res = pipeline.process_file(PROJECT_ROOT / "data" / "sample_conflict_doc.txt")
        self.assertTrue(res["success"])
        self.assertEqual(res["kb_stats"]["conflict_count"], 2)

        ans = pipeline.ask("Where is Meridian Robotics Institute located?")
        self.assertFalse(ans.answerable)
        self.assertEqual(ans.status, "Conflicting evidence")
        self.assertIn("Pune", ans.direct_answer)
        self.assertIn("Hyderabad", ans.direct_answer)

    def test_ambiguity_abstention_and_evidence_followup(self) -> None:
        pipeline = SymbolicQAPipeline()
        pipeline.process_file(PROJECT_ROOT / "data" / "sample_university_profile.txt")

        amb = pipeline.ask("Where is Laboratory located?")
        self.assertFalse(amb.answerable)
        self.assertEqual(amb.status, "Ambiguous query")
        self.assertIn("Robotics Laboratory", amb.direct_answer)
        self.assertIn("Vision Laboratory", amb.direct_answer)

        unans = pipeline.ask("What is the budget of Aster University?")
        self.assertFalse(unans.answerable)
        self.assertEqual(unans.status, "Abstained (Insufficient Evidence)")

        ok = pipeline.ask("Where is Aster University located?")
        self.assertTrue(ok.answerable)
        ev = pipeline.ask("What evidence supports this answer?")
        self.assertTrue(ev.answerable)
        self.assertIn("Aster University", ev.direct_answer)


class TestEvaluationAndWebAPI(unittest.TestCase):
    def test_fixed_evaluation_benchmark(self) -> None:
        runner = EvaluationRunner(project_root=PROJECT_ROOT)
        report = runner.run()
        m = report["metrics"]
        self.assertEqual(m["total_questions"], 20)
        self.assertEqual(m["correct_answers"], 20)
        self.assertEqual(m["abstention_accuracy"], 1.0)
        self.assertEqual(m["multihop_accuracy"], 1.0)
        self.assertEqual(m["extraction_f1"], 1.0)

    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        health = client.get("/api/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertFalse(health["nlp_or_rag_used"])

        ask_res = client.post("/api/ask", json={"question": "Where is Aster University located?"})
        self.assertEqual(ask_res.status_code, 200)
        self.assertIn("Bengaluru", ask_res.json()["direct_answer"])

        # Upload empty file -> 400 with clear error
        empty_up = client.post(
            "/api/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
            data={"append": "false"},
        )
        self.assertEqual(empty_up.status_code, 400)
        self.assertFalse(empty_up.json()["success"])

        # Restore sample & run evaluation endpoint
        client.post("/api/load-sample", json={"variant": "university", "append": False})
        eval_res = client.post("/api/evaluate")
        self.assertEqual(eval_res.status_code, 200)
        self.assertEqual(eval_res.json()["metrics"]["total_questions"], 20)
        self.assertEqual(client.get("/api/transparency").status_code, 200)


class TestVisualResNetOCRAndMultiDoc(unittest.TestCase):
    @staticmethod
    def _render_sample_image_bytes(text_lines: list[str]) -> bytes:
        from PIL import Image, ImageDraw, ImageFont

        img = Image.new("RGB", (900, 420), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
        except Exception:
            font = ImageFont.load_default()
        y = 40
        for line in text_lines:
            draw.text((40, y), line, fill=(15, 23, 42), font=font)
            y += 45
        # Add a small geometric diagram region
        draw.rectangle([40, 220, 320, 360], outline=(30, 58, 95), width=3)
        draw.line([80, 290, 280, 290], fill=(30, 58, 95), width=3)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_visual_classifier_device_and_loading(self) -> None:
        from app.visual_document_classifier import detect_compute_device, get_visual_classifier

        dev = detect_compute_device()
        self.assertIn(dev["device"].split(":")[0], {"cpu", "cuda"})
        clf = get_visual_classifier()
        st = clf.get_status()
        self.assertEqual(len(st["classes"]), 5)
        self.assertEqual(st["fallback_class"], "Other / Unknown")

    def test_visual_inference_and_low_confidence_fallback(self) -> None:
        from PIL import Image
        from app.visual_document_classifier import VisualDocumentClassifier

        png_bytes = self._render_sample_image_bytes(["Aster University is located in Bengaluru."])
        with Image.open(io.BytesIO(png_bytes)) as img:
            clf_strict = VisualDocumentClassifier(confidence_threshold=0.9999)
            res = clf_strict.classify_image(img, region_id="test_reg")
            self.assertAlmostEqual(sum(res.class_probabilities.values()), 1.0, places=2)
            self.assertGreater(res.inference_time_ms, 0.0)
            self.assertTrue(res.low_confidence_fallback)
            self.assertEqual(res.predicted_class, "Other / Unknown")

    def test_page_region_segmentation_and_classification(self) -> None:
        from PIL import Image
        from app.visual_document_classifier import get_visual_classifier

        png_bytes = self._render_sample_image_bytes(
            ["Aster University Overview", "Aster University is located in Bengaluru."]
        )
        with Image.open(io.BytesIO(png_bytes)) as img:
            res = get_visual_classifier().classify_page_and_regions(img, doc_id="page_test.png")
            self.assertGreaterEqual(res["region_count"], 1)
            self.assertTrue((res.get("annotated_page_data_url") or "").startswith("data:image/png;base64,"))

    def test_ocr_extractor_on_rendered_document_image(self) -> None:
        from PIL import Image
        from app.ocr_extractor import get_ocr_extractor

        png_bytes = self._render_sample_image_bytes(["Aster University is located in Bengaluru."])
        with Image.open(io.BytesIO(png_bytes)) as img:
            ocr_res = get_ocr_extractor().extract_from_image(img)
            self.assertTrue(ocr_res.success)
            self.assertIn("Aster University", ocr_res.text)
            self.assertIn("Bengaluru", ocr_res.text)

    def test_integrated_image_and_scanned_pdf_ingestion(self) -> None:
        import pymupdf as fitz

        png_bytes = self._render_sample_image_bytes(["Aster University is located in Bengaluru."])
        pipeline = SymbolicQAPipeline()
        img_res = pipeline.process_bytes(png_bytes, "scan.png")
        self.assertTrue(img_res["success"])
        self.assertTrue(img_res["ingestion"]["ocr_used"])
        self.assertGreaterEqual(len(img_res["ingestion"]["visual_pages"]), 1)
        ans = pipeline.ask("Where is Aster University located?")
        self.assertTrue(ans.answerable)
        self.assertIn("Bengaluru", ans.direct_answer)

        # Build an image-only PDF (no embedded text layer) and verify PyMuPDF + OCR + ResNet-18 recovery
        pdf_doc = fitz.open()
        page = pdf_doc.new_page(width=900, height=420)
        page.insert_image(fitz.Rect(0, 0, 900, 420), stream=png_bytes)
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        pdf_pipeline = SymbolicQAPipeline()
        pdf_res = pdf_pipeline.process_bytes(pdf_bytes, "scanned.pdf")
        self.assertTrue(pdf_res["success"])
        self.assertTrue(pdf_res["ingestion"]["ocr_used"])
        ans_pdf = pdf_pipeline.ask("Where is Aster University located?")
        self.assertIn("Bengaluru", ans_pdf.direct_answer)

    def test_multi_document_scoping_and_deletion(self) -> None:
        pipeline = SymbolicQAPipeline()
        pipeline.process_bytes(b"Alpha Institute is located in Kochi.", "doc_a.txt", append=False)
        pipeline.process_bytes(b"Beta Institute is located in Jaipur.", "doc_b.txt", append=True)
        self.assertEqual(len(pipeline.documents), 2)

        # Scoped query to doc_a should not see Beta Institute
        ans_b_in_a = pipeline.ask("Where is Beta Institute located?", doc_id="doc_a.txt")
        self.assertFalse(ans_b_in_a.answerable)

        ans_b_all = pipeline.ask("Where is Beta Institute located?")
        self.assertTrue(ans_b_all.answerable)
        self.assertIn("Jaipur", ans_b_all.direct_answer)

        deleted = pipeline.delete_document("doc_b.txt")
        self.assertTrue(deleted)
        self.assertEqual(len(pipeline.documents), 1)
        ans_after_del = pipeline.ask("Where is Beta Institute located?")
        self.assertFalse(ans_after_del.answerable)

    def test_new_api_endpoints(self) -> None:
        client = TestClient(app)
        client.post("/api/load-sample", json={"variant": "university", "append": False})
        self.assertEqual(client.get("/api/overview").status_code, 200)
        self.assertEqual(client.get("/api/documents").json()["count"], 1)
        self.assertEqual(client.get("/api/reasoning/explorer").status_code, 200)
        self.assertEqual(client.get("/api/visual/status").status_code, 200)
        self.assertEqual(client.get("/api/visual/evaluation").status_code, 200)
        self.assertEqual(client.get("/api/device").status_code, 200)
        self.assertEqual(client.get("/api/system-info").status_code, 200)

        png_bytes = self._render_sample_image_bytes(["Aster University is located in Bengaluru."])
        vis_up = client.post(
            "/api/visual/classify",
            files={"file": ("page.png", png_bytes, "image/png")},
            data={"segment_regions": "true"},
        )
        self.assertEqual(vis_up.status_code, 200)
        self.assertGreaterEqual(vis_up.json()["pages"][0]["region_count"], 1)


class TestPhase3OCRAndIngestionUpgrades(unittest.TestCase):
    """Phase 3 tests covering crop padding, reading order, deskew, table preservation, and OCR confidence."""

    def test_region_padding_and_column_reading_order(self) -> None:
        from PIL import Image, ImageDraw
        from app.visual_document_classifier import segment_page_regions, sort_boxes_reading_order

        # 2-column reading order: left column blocks (x=40) must precede right column blocks (x=540)
        unsorted_cols = [
            (540, 60, 260, 80),
            (40, 240, 260, 80),
            (40, 60, 260, 80),
            (540, 240, 260, 80),
        ]
        ordered = sort_boxes_reading_order(unsorted_cols, page_width=900)
        self.assertEqual(
            ordered,
            [
                (40, 60, 260, 80),
                (40, 240, 260, 80),
                (540, 60, 260, 80),
                (540, 240, 260, 80),
            ],
        )

        # Verify generous >=16px proportional padding around a text block
        img = Image.new("RGB", (1000, 600), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([120, 140, 420, 210], fill=(20, 20, 20))
        regions = segment_page_regions(img)
        self.assertGreaterEqual(len(regions), 1)
        bx, by, bw, bh = regions[0][0]
        self.assertLessEqual(bx, 120 - 14)
        self.assertGreaterEqual(bx + bw, 420 + 14)

    def test_deskew_and_quiet_border_ocr_preprocessing(self) -> None:
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from app.ocr_extractor import estimate_skew_angle_deg, get_ocr_extractor, preprocess_page_for_ocr

        img = Image.new("RGB", (1100, 420), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 24)
        except Exception:
            font = ImageFont.load_default()
        draw.text((100, 120), "Meridian Lab is located in Chennai.", fill=(15, 15, 15), font=font)
        draw.text((100, 210), "Meridian Lab uses Six-Axis Force Sensors.", fill=(15, 15, 15), font=font)

        arr = np.array(img)
        mat = cv2.getRotationMatrix2D((550.0, 210.0), 2.5, 1.0)
        skewed = cv2.warpAffine(arr, mat, (1100, 420), borderValue=(255, 255, 255))
        gray_skewed = cv2.cvtColor(skewed, cv2.COLOR_RGB2GRAY)

        est_deg = estimate_skew_angle_deg(gray_skewed)
        self.assertLess(est_deg, -1.5)
        self.assertGreater(est_deg, -3.5)

        proc_arr, meta = preprocess_page_for_ocr(Image.fromarray(skewed))
        self.assertTrue(meta["deskew_applied"])
        self.assertEqual(meta["quiet_border_px"], 20)
        self.assertGreater(proc_arr.shape[0], 420)

        ocr_res = get_ocr_extractor().extract_from_image(Image.fromarray(skewed))
        self.assertTrue(ocr_res.success)
        self.assertIn("Chennai", ocr_res.text)
        self.assertGreater(ocr_res.avg_confidence, 0.7)

    def test_docx_structured_table_preservation(self) -> None:
        doc = DocxDocument()
        doc.add_paragraph("Overview of Lab Assets.")
        tbl = doc.add_table(rows=3, cols=3)
        headers = ["Device", "Facility", "Year"]
        rows = [["Scanner A", "Oncology Lab", "2022"], ["MRI B", "Radiology Lab", "2023"]]
        for idx, h in enumerate(headers):
            tbl.rows[0].cells[idx].text = h
        for r_idx, row in enumerate(rows, start=1):
            for c_idx, val in enumerate(row):
                tbl.rows[r_idx].cells[c_idx].text = val
        buf = io.BytesIO()
        doc.save(buf)

        res = DocumentIngestor().ingest_bytes(buf.getvalue(), "assets.docx")
        self.assertTrue(res.success)
        self.assertEqual(len(res.tables), 1)
        self.assertEqual(res.tables[0]["headers"], headers)
        self.assertEqual(res.tables[0]["rows"], rows)
        self.assertTrue(any(s.is_table_row and "Scanner A | Oncology Lab | 2022" in s.text for s in res.segments))

    def test_pdf_structured_table_word_preservation(self) -> None:
        import pymupdf as fitz

        pdf = fitz.open()
        page = pdf.new_page(width=595, height=400)
        page.insert_text((50, 45), "Propulsion Table Section", fontsize=12, fontname="helv")
        rows = [
            ["Unit", "Facility", "Fuel", "Year"],
            ["AV-70 Engine", "Cryogenic Valve Testbed", "LOX / Methane", "2022"],
            ["AV-15 Thruster", "Hall Thruster Chamber", "Xenon Plasma", "2023"],
        ]
        col_w = 115.0
        for r_idx, r_vals in enumerate(rows):
            ry = 70.0 + r_idx * 22.0
            for c_idx, cell in enumerate(r_vals):
                cx = 50.0 + c_idx * col_w
                page.draw_rect(fitz.Rect(cx, ry, cx + col_w, ry + 22.0), color=(0.4, 0.4, 0.4), width=0.6)
                page.insert_text((cx + 4, ry + 15), cell, fontsize=8.5, fontname="helv")
        pdf_bytes = pdf.tobytes()
        pdf.close()

        res = DocumentIngestor().ingest_bytes(pdf_bytes, "table_doc.pdf", enable_visual=False, enable_ocr=False)
        self.assertTrue(res.success)
        self.assertEqual(len(res.tables), 1)
        self.assertEqual(res.tables[0]["rows"][0], ["AV-70 Engine", "Cryogenic Valve Testbed", "LOX / Methane", "2022"])
        self.assertIn("Hall Thruster Chamber | Xenon Plasma", res.raw_text)

    def test_ocr_confidence_gating_filters_low_confidence_noise(self) -> None:
        from app.models import DocumentIngestionResult, DocumentSegment

        fake_ing = DocumentIngestionResult(
            doc_id="noisy_scan.png",
            filename="noisy_scan.png",
            file_type=".png",
            success=True,
            segments=[
                DocumentSegment(
                    segment_id="s1",
                    doc_id="noisy_scan.png",
                    text="Orion Lab is located in Pune.",
                    page_number=1,
                    paragraph_number=1,
                    sentence_index=1,
                    ocr_extracted=True,
                    ocr_confidence=0.92,
                    low_confidence_ocr=False,
                ),
                DocumentSegment(
                    segment_id="s2",
                    doc_id="noisy_scan.png",
                    text="GarbledX is located in NowhereZ.",
                    page_number=1,
                    paragraph_number=2,
                    sentence_index=1,
                    ocr_extracted=True,
                    ocr_confidence=0.35,
                    low_confidence_ocr=True,
                ),
            ],
        )
        extractor = RuleBasedExtractor(min_ocr_confidence=0.55)
        facts = extractor.extract_from_ingestion(fake_ing)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].subject, "Orion Lab")
        self.assertEqual(extractor.skipped_low_confidence_segments, 1)

    def test_single_segmentation_pass_on_image_ingestion(self) -> None:
        import app.visual_document_classifier as vdc

        png_bytes = TestVisualResNetOCRAndMultiDoc._render_sample_image_bytes(
            ["Aster University is located in Bengaluru."]
        )
        orig_seg = vdc.segment_page_regions
        call_count = 0

        def counting_seg(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_seg(*args, **kwargs)

        vdc.segment_page_regions = counting_seg
        try:
            res = DocumentIngestor().ingest_bytes(png_bytes, "single_pass.png", enable_visual=True, enable_ocr=True)
            self.assertTrue(res.success)
            self.assertEqual(call_count, 1)
        finally:
            vdc.segment_page_regions = orig_seg


class TestPhase4ExtractionAndKGUpgrades(unittest.TestCase):
    """Phase 4 unit and integration tests for deterministic extraction & upgraded Knowledge Graph."""

    def test_unicode_punctuation_and_ocr_normalization(self) -> None:
        from app.models import DocumentSegment

        extractor = RuleBasedExtractor()
        seg = DocumentSegment(
            segment_id="S1",
            doc_id="u_doc",
            text="Quantum Photonics Lab uses High\u2010Speed Oscilloscopes\u00a0and\u00a0Optical\u2013Bench Calibration,",
            page_number=None,
            paragraph_number=1,
            sentence_index=1,
        )
        facts = extractor.extract_from_segment(seg, fact_counter_start=1)
        self.assertEqual(len(facts), 2)
        self.assertEqual(facts[0].subject, "Quantum Photonics Lab")
        self.assertEqual(facts[0].predicate, "uses")
        self.assertEqual(facts[0].object, "High-Speed Oscilloscopes")
        self.assertEqual(facts[1].object, "Optical-Bench Calibration")

    def test_negation_extraction_and_polarity_conflict_isolation(self) -> None:
        from app.models import DocumentSegment

        extractor = RuleBasedExtractor()
        kb = KnowledgeBase()
        segs = [
            DocumentSegment("S1", "neg_doc", "CryoLab is a Research Facility.", None, 1, 1),
            DocumentSegment("S2", "neg_doc", "Research Facility supports Low-Temp Experiments.", None, 1, 2),
            DocumentSegment("S3", "neg_doc", "BioLab is not a Research Facility.", None, 1, 3),
            DocumentSegment("S4", "neg_doc", "BioLab is a Research Facility.", None, 1, 4),
        ]
        for s in segs[:3]:
            kb.add_facts(extractor.extract_from_segment(s))

        # Negative fact must NOT enter positive forward-chaining inference
        engine = SymbolicReasoningEngine(kb)
        engine.run_forward_chaining()
        pos_biolab_supports = [
            f
            for f in kb.query_facts(subject="BioLab", predicate="supports")
            if f.object == "Low-Temp Experiments"
        ]
        self.assertEqual(pos_biolab_supports, [])

        # Adding conflicting positive assertion triggers polarity_conflict
        kb.add_facts(extractor.extract_from_segment(segs[3]))
        conflict_types = [c.conflict_type for c in kb.conflicts.values()]
        self.assertIn("polarity_conflict", conflict_types)

    def test_quantitative_numeric_conflict_without_substring_collision(self) -> None:
        kb = KnowledgeBase()
        kb.add_fact(
            Fact(
                fact_id="F1",
                subject="Siemens Biograph Scanner",
                predicate="calibration_interval_days",
                object="180 days",
                source_sentence="Scanner requires calibration every 180 days.",
                doc_id="d1",
                location="P1",
                rule_id="EXT_QUANT_CAL_INTERVAL",
            )
        )
        # Same underlying numeric quantity without unit must merge cleanly, not conflict
        kb.add_fact(
            Fact(
                fact_id="F2",
                subject="Siemens Biograph Scanner",
                predicate="calibration_interval_days",
                object="180",
                source_sentence="Calibration: 180.",
                doc_id="d2",
                location="T1",
                rule_id="EXT_TABLE_CELL",
            )
        )
        self.assertEqual(len(kb.conflicts), 0)

        # Incompatible numeric interval ("90 days" vs "180 days") must emit quantitative_conflict
        kb.add_fact(
            Fact(
                fact_id="F3",
                subject="Siemens Biograph Scanner",
                predicate="calibration_interval_days",
                object="90 days",
                source_sentence="Audit specifies 90 days calibration.",
                doc_id="d3",
                location="P2",
                rule_id="EXT_QUANT_CAL_INTERVAL",
            )
        )
        self.assertEqual(len(kb.conflicts), 1)
        conflict = next(iter(kb.conflicts.values()))
        self.assertEqual(conflict.conflict_type, "quantitative_conflict")

    def test_structured_table_extraction_and_provenance(self) -> None:
        extractor = RuleBasedExtractor()
        kb = KnowledgeBase()
        tables = [
            {
                "page_number": 2,
                "headers": ["Instrument", "Vendor", "Power (kW)"],
                "rows": [["Orbitrap Exploris 480", "Thermo Fisher", "3.2"]],
            }
        ]
        facts = extractor.extract_from_tables(tables, doc_id="tbl_doc.docx")
        kb.add_facts(facts)
        stored = list(kb.facts.values())
        self.assertEqual(len(stored), 2)
        preds = {f.predicate: f.object for f in stored}
        self.assertEqual(preds["vendor"], "Thermo Fisher")
        self.assertEqual(preds["power_kw"], "3.2")
        for f in stored:
            self.assertEqual(f.doc_id, "tbl_doc.docx")
            self.assertGreaterEqual(len(f.supporting_sources), 1)

    def test_temporal_board_tenure_and_validity_bounds(self) -> None:
        from app.models import DocumentSegment

        extractor = RuleBasedExtractor()
        seg = DocumentSegment(
            segment_id="T1",
            doc_id="board_doc",
            text="Paul Scully served as Independent Director, appointed 30 May 2002 and retired 30 June 2011.",
            page_number=None,
            paragraph_number=1,
            sentence_index=1,
        )
        facts = extractor.extract_from_segment(seg, fact_counter_start=1)
        by_pred = {f.predicate: f for f in facts}
        self.assertIn("serves_as", by_pred)
        self.assertEqual(by_pred["serves_as"].valid_from, "30 May 2002")
        self.assertEqual(by_pred["serves_as"].valid_to, "30 June 2011")
        self.assertEqual(by_pred["appointed_on"].object, "30 May 2002")
        self.assertEqual(by_pred["retired_on"].object, "30 June 2011")

    def test_entity_alias_and_unambiguous_honorific_resolution(self) -> None:
        kb = KnowledgeBase()
        k_full = kb._register_entity("Paul Scully")
        k_mr = kb._register_entity("Mr Scully")
        self.assertEqual(k_full, k_mr)
        self.assertEqual(kb.entity_ids[k_full], "ENT0001")

        # Ambiguity safety: when two Mercers exist, 'Mr Mercer' must NOT merge arbitrarily
        k_j = kb._register_entity("John Mercer")
        k_e = kb._register_entity("Elena Mercer")
        k_amb = kb._register_entity("Mr Mercer")
        self.assertNotIn(k_amb, {k_j, k_e})

        # Explicit parenthetical acronym alias registration
        self.assertTrue(kb.register_alias("PCL", "Photonics Core Lab"))
        self.assertEqual(kb._register_entity("PCL"), kb._register_entity("Photonics Core Lab"))

    def test_multisource_provenance_and_incremental_deletion(self) -> None:
        kb = KnowledgeBase()
        shared_a = Fact(
            fact_id="S1",
            subject="Aster University",
            predicate="located_in",
            object="Bengaluru",
            source_sentence="Aster University is located in Bengaluru.",
            doc_id="doc_a.txt",
            location="Paragraph 1, Sentence 1",
            rule_id="EXT_LOCATED_IN_1",
        )
        shared_b = Fact(
            fact_id="S2",
            subject="Aster University",
            predicate="located_in",
            object="Bengaluru",
            source_sentence="Aster University is located in Bengaluru.",
            doc_id="doc_b.png",
            location="Page 1, Paragraph 1, Sentence 1",
            rule_id="EXT_LOCATED_IN_1",
        )
        conflict_b = Fact(
            fact_id="C1",
            subject="Aster University",
            predicate="founded_in",
            object="2012",
            source_sentence="Aster University was founded in 2012.",
            doc_id="doc_a.txt",
            location="Paragraph 1, Sentence 2",
            rule_id="EXT_FOUNDED_IN_1",
        )
        conflict_b2 = Fact(
            fact_id="C2",
            subject="Aster University",
            predicate="founded_in",
            object="2014",
            source_sentence="Aster University was founded in 2014.",
            doc_id="doc_b.png",
            location="Page 1, Paragraph 2, Sentence 1",
            rule_id="EXT_FOUNDED_IN_1",
        )
        kb.add_facts([shared_a, shared_b, conflict_b, conflict_b2])
        self.assertEqual(kb.duplicate_count, 1)
        self.assertEqual(len(kb.conflicts), 1)
        loc_fact = kb.query_facts(subject="Aster University", predicate="located_in")[0]
        self.assertEqual(len(loc_fact.supporting_sources), 2)

        # Incremental deletion of doc_b.png removes conflict + doc_b source but keeps shared fact under doc_a.txt
        removed = kb.remove_document("doc_b.png")
        self.assertGreaterEqual(removed, 1)
        self.assertEqual(len(kb.conflicts), 0)
        remaining_loc = kb.query_facts(subject="Aster University", predicate="located_in")[0]
        self.assertEqual(remaining_loc.doc_id, "doc_a.txt")
        self.assertEqual(len(remaining_loc.supporting_sources), 1)

    def test_ocr_runon_false_positive_regression(self) -> None:
        from app.ocr_extractor import OCRExtractor

        # Guard 1: extractor rejects embedded finite verbs or banner prefixes in captured subject
        self.assertFalse(
            RuleBasedExtractor._is_boundary_safe(
                "MEDCORE CLINICAL NETWORK - SCANNED ACCREDITATION CERTIFICATE MedCore Clinical Network",
                "Bengaluru",
            )
        )
        self.assertFalse(
            RuleBasedExtractor._is_boundary_safe(
                "MedCore Clinical Network supports Oncology Imaging Diagnostics Oncology Imaging Lab",
                "St. Jude Diagnostics Center",
            )
        )

        # Guard 2: OCR layout reconstruction flushes ALL-CAPS headings and non-period declarative lines separately
        fake_items = [
            {"text": "MEDCORE CLINICAL NETWORK - CERTIFICATE", "x1": 40, "x2": 520, "y1": 20, "y2": 45, "yc": 32.5, "h": 25.0, "confidence": 0.94},
            {"text": "MedCore Clinical Network supports Oncology Imaging", "x1": 40, "x2": 500, "y1": 55, "y2": 75, "yc": 65.0, "h": 20.0, "confidence": 0.95},
            {"text": "Oncology Imaging Lab is part of St. Jude Center.", "x1": 40, "x2": 490, "y1": 85, "y2": 105, "yc": 95.0, "h": 20.0, "confidence": 0.93},
        ]
        _, blocks = OCRExtractor._reconstruct_ocr_layout(fake_items, page_width=800, min_conf=0.55)
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0]["text"], "MEDCORE CLINICAL NETWORK - CERTIFICATE")
        self.assertEqual(blocks[1]["text"], "MedCore Clinical Network supports Oncology Imaging")
        self.assertEqual(blocks[2]["text"], "Oncology Imaging Lab is part of St. Jude Center.")


class TestPhase5QuestionParserAndReasoning(unittest.TestCase):
    """Phase 5 unit and integration tests for structured QuestionParser, PredicateRegistry, and Reasoning."""

    def _build_demo_kb(self) -> tuple[KnowledgeBase, SymbolicReasoningEngine, QuestionProcessor, AnswerGenerator]:
        kb = KnowledgeBase()
        kb.add_facts(
            [
                Fact("F1", "Quantum Optics Center", "located_in", "Pune", "QOC is located in Pune.", "d1", "P1", "EXT_LOCATED_IN_1"),
                Fact("F2", "OpticCore North", "city", "Chandigarh", "OpticCore North | City -> Chandigarh", "d1", "T1", "EXT_TABLE_CELL"),
                Fact("F3", "Cryo-SNSPD Detector", "created_by", "Dr. Anita Deshmukh", "Created by Dr. Anita Deshmukh.", "d1", "P2", "EXT_CREATED_BY_1"),
                Fact("F4", "Cryo-SNSPD Detector", "supplied_by", "Photonics Supply Corp", "Supplied by Photonics Supply Corp.", "d1", "P2", "EXT_MANUFACTURED_BY_1"),
                Fact("F5", "Gamma Vault", "managed_by", "Operations West", "Gamma Vault is managed by Operations West.", "d1", "P3", "EXT_MANAGED_BY"),
                Fact("F6", "Quantum Optics Center", "inpatient_beds", "120", "Quantum Optics Center has 120 inpatient beds.", "d1", "P3", "EXT_QUANT_INPATIENT_BEDS"),
                Fact("F7", "Adaptive Mirror Array", "power_kw", "12.5", "AMA | Power -> 12.5", "d1", "T1", "EXT_TABLE_CELL"),
                Fact("F8", "Cryo-SNSPD Detector", "power_kw", "3.4", "SNSPD | Power -> 3.4", "d1", "T1", "EXT_TABLE_CELL"),
                Fact("F9", "LaserBench Lab", "calibration_interval_days", "120 days", "LBL cal 120 days.", "d1", "T2", "EXT_QUANT_CAL_INTERVAL"),
                Fact("F10", "Adaptive Mirror Array", "calibration_interval_days", "45 days", "AMA cal 45 days.", "d1", "T2", "EXT_QUANT_CAL_INTERVAL"),
                Fact("F11", "Quantum Optics Center", "founded_in", "2014", "QOC founded in 2014.", "d1", "P4", "EXT_FOUNDED_IN_1"),
                Fact("F12", "Quantum Optics Center", "certified_in", "2018", "QOC certified in 2018.", "d1", "P4", "EXT_TEMPORAL_CERTIFIED"),
                Fact("F13", "unshielded maintenance", "permits", "open beam alignment", "Unshielded maintenance is not permitted during open beam alignment.", "d1", "P5", "EXT_NEG_PERMITTED", polarity="negative"),
                Fact("F14", "Cryo-SNSPD Detector", "is_a", "Optical Amplifier", "Cryo-SNSPD Detector is not an Optical Amplifier.", "d1", "P5", "EXT_NEG_COPULA_1", polarity="negative"),
                Fact("F15", "LaserBench Lab", "is_part_of", "Quantum Optics Center", "LaserBench Lab is part of Quantum Optics Center.", "d1", "P6", "EXT_PART_OF_1"),
                Fact("F16", "LaserBench Lab", "uses", "Cryo-SNSPD Detector", "LaserBench Lab uses Cryo-SNSPD Detector.", "d1", "P6", "EXT_USES_1"),
                Fact("F17", "Dr. Ravi Kulkarni", "role", "Director of Optics", "Dr. Ravi Kulkarni serves as Director of Optics.", "d1", "P7", "EXT_SERVES_AS_1"),
            ]
        )
        engine = SymbolicReasoningEngine(kb)
        engine.run_forward_chaining()
        qp = QuestionProcessor(kb)
        ag = AnswerGenerator(engine)
        return kb, engine, qp, ag

    def test_structured_parsed_question_schema_and_backward_compat(self) -> None:
        from app.models import ParsedQuestion

        # Legacy positional/keyword construction continues mirroring into subject_entities & canonical_predicates
        legacy = ParsedQuestion(
            raw_question="Where is Aster located?",
            question_type="location",
            target_entities=["Aster"],
            goal_predicates=["located_in"],
        )
        self.assertEqual(legacy.subject_entities, ["Aster"])
        self.assertEqual(legacy.canonical_predicates, ["located_in"])

        _, _, qp, _ = self._build_demo_kb()
        parsed = qp.parse("How many inpatient beds does Quantum Optics Center have?")
        self.assertEqual(parsed.intent, "quantitative")
        self.assertIn("Quantum Optics Center", parsed.subject_entities)
        self.assertIn("inpatient_beds", parsed.canonical_predicates)
        self.assertIsNotNone(parsed.quantitative_constraint)
        self.assertGreater(parsed.parser_confidence, 0.5)

    def test_predicate_registry_synonyms_and_strict_boundaries(self) -> None:
        from app.predicate_registry import are_predicates_compatible

        self.assertTrue(are_predicates_compatible("city", "located_in"))
        self.assertTrue(are_predicates_compatible("role", "serves_as"))
        self.assertTrue(are_predicates_compatible("has_quantity", "inpatient_beds", "how many inpatient beds"))
        self.assertFalse(are_predicates_compatible("has_quantity", "inpatient_beds", "how many staff"))
        self.assertFalse(are_predicates_compatible("created_by", "supplied_by"))
        self.assertFalse(are_predicates_compatible("owned_by", "managed_by"))

        _, _, qp, ag = self._build_demo_kb()
        # city <-> located_in works transparently
        ans_city = ag.answer(qp.parse("Where is OpticCore North located?"))
        self.assertTrue(ans_city.answerable)
        self.assertIn("Chandigarh", ans_city.direct_answer)

        # role <-> serves_as works cleanly without losing director answer
        ans_role = ag.answer(qp.parse("What is the role of Dr. Ravi Kulkarni?"))
        self.assertTrue(ans_role.answerable)
        self.assertIn("Director of Optics", ans_role.direct_answer)

        # created_by NEVER leaks supplier; owned_by NEVER leaks managed_by
        ans_creator = ag.answer(qp.parse("Who created Cryo-SNSPD Detector?"))
        self.assertIn("Dr. Anita Deshmukh", ans_creator.direct_answer)
        self.assertNotIn("Photonics Supply Corp", ans_creator.direct_answer)

        ans_owner = ag.answer(qp.parse("Who is the owner of Gamma Vault?"))
        self.assertFalse(ans_owner.answerable)
        self.assertEqual(ans_owner.status, "Abstained (Insufficient Evidence)")

    def test_temporal_filtering_and_ordering_reasoning(self) -> None:
        _, _, qp, ag = self._build_demo_kb()
        ans_ord = ag.answer(qp.parse("Was Quantum Optics Center founded before obtaining ISO 17025 certification?"))
        self.assertTrue(ans_ord.answerable)
        self.assertIn("Yes", ans_ord.direct_answer)
        self.assertEqual(len(ans_ord.supporting_facts), 2)

    def test_quantitative_comparison_argmax_and_difference(self) -> None:
        _, _, qp, ag = self._build_demo_kb()
        ans_max = ag.answer(qp.parse("Which equipment model has the highest power rating?"))
        self.assertTrue(ans_max.answerable)
        self.assertIn("Adaptive Mirror Array", ans_max.direct_answer)

        ans_diff = ag.answer(qp.parse("What is the difference in calibration interval between LaserBench Lab and Adaptive Mirror Array?"))
        self.assertTrue(ans_diff.answerable)
        self.assertIn("75", ans_diff.direct_answer)

    def test_compositional_multihop_and_list_aggregation(self) -> None:
        _, _, qp, ag = self._build_demo_kb()
        ans_mh = ag.answer(qp.parse("Which vendor supplies the detector used by LaserBench Lab?"))
        self.assertTrue(ans_mh.answerable)
        self.assertIn("Photonics Supply Corp", ans_mh.direct_answer)

    def test_negation_verification_without_positive_leakage(self) -> None:
        _, _, qp, ag = self._build_demo_kb()
        ans_neg_type = ag.answer(qp.parse("Is Cryo-SNSPD Detector not an Optical Amplifier?"))
        self.assertTrue(ans_neg_type.answerable)
        self.assertIn("Yes", ans_neg_type.direct_answer)

        ans_neg_act = ag.answer(qp.parse("What actions are not permitted during unshielded maintenance?"))
        self.assertTrue(ans_neg_act.answerable)
        self.assertIn("open beam alignment", ans_neg_act.direct_answer)

    def test_conflict_explanation_and_ambiguity_clarification(self) -> None:
        kb, engine, qp, ag = self._build_demo_kb()
        kb.add_fact(Fact("C1", "Beacon Node", "located_in", "Jaipur", "Beacon Node is in Jaipur.", "d2", "P1", "EXT_LOCATED_IN_1"))
        kb.add_fact(Fact("C2", "Beacon Node", "located_in", "Surat", "Beacon Node is in Surat.", "d3", "P1", "EXT_LOCATED_IN_1"))
        kb.add_fact(Fact("A1", "OpticCore South", "city", "Kochi", "OpticCore South | City -> Kochi", "d3", "T2", "EXT_TABLE_CELL"))

        ans_conf = ag.answer(qp.parse("Where is Beacon Node located across all documents?"))
        self.assertFalse(ans_conf.answerable)
        self.assertEqual(ans_conf.status, "Conflicting evidence")

        ans_amb = ag.answer(qp.parse("Where is OpticCore located?"))
        self.assertFalse(ans_amb.answerable)
        self.assertEqual(ans_amb.status, "Ambiguous query")

    def test_unanswerable_abstention_and_transparency_registry(self) -> None:
        client = TestClient(app)
        resp_t = client.get("/api/transparency")
        self.assertEqual(resp_t.status_code, 200)
        payload = resp_t.json()
        self.assertIn("predicate_registry", payload)
        self.assertGreater(len(payload["predicate_registry"]), 30)

        _, _, qp, ag = self._build_demo_kb()
        parsed_un = qp.parse("What is the annual operating budget of LaserBench Lab?")
        ans_un = ag.answer(parsed_un)
        self.assertFalse(ans_un.answerable)
        self.assertEqual(ans_un.status, "Abstained (Insufficient Evidence)")
        self.assertEqual(ans_un.supporting_facts, [])


class TestPhase51GeneralizationAndQuantitative(unittest.TestCase):
    """Phase 5.1 independent capability, unit conversion, conflict, and abstention guards."""

    @staticmethod
    def _build_p51_fixture():
        kb = KnowledgeBase()
        facts = [
            Fact("Q1", "Turbine Unit A", "power_kw", "2.5 MW", "Turbine Unit A output is 2.5 MW.", "d1", "T1", "EXT_QUANT_POWER"),
            Fact("Q2", "Stepper Unit B", "power_kw", "45.0", "Stepper Unit B | Power (kW) -> 45.0", "d1", "T2", "EXT_TABLE_CELL"),
            Fact("Q3", "Etcher Unit C", "power_kw", "15.0", "Etcher Unit C | Power (kW) -> 15.0", "d1", "T3", "EXT_TABLE_CELL"),
            Fact("Q4", "Mirror Rig D", "power_kw", "45.0", "Mirror Rig D | Power (kW) -> 45.0", "d1", "T4", "EXT_TABLE_CELL"),
            Fact("Q5", "Turbine Unit A", "rotor_speed_rpm", "3000 rpm", "Turbine Unit A rotor speed is 3000 rpm.", "d1", "P1", "EXT_QUANT_RPM"),
            Fact("Q6", "Depot North", "elevation_m", "4.2 km", "Depot North | Elevation -> 4.2 km", "d1", "T5", "EXT_TABLE_CELL"),
            Fact("Q7", "Station South", "elevation_m", "3500 m", "Station South | Elevation -> 3500 m", "d1", "T6", "EXT_TABLE_CELL"),
            Fact("Q8", "Stepper Unit B", "calibration_interval_days", "28 days", "Stepper Unit B interval is 28 days.", "d1", "T7", "EXT_TABLE_CELL"),
            Fact("Q9", "Etcher Unit C", "calibration_interval_days", "2 weeks", "Etcher Unit C interval is 2 weeks.", "d1", "T8", "EXT_TABLE_CELL"),
            Fact("Q10", "Station South", "inpatient_beds", "0", "Station South has 0 inpatient beds.", "d1", "P2", "EXT_QUANT_BEDS"),
            Fact("Q11", "Glacier Flow", "flow_rate_lps", "180 L/s", "In 2019 Glacier Flow recorded 180 L/s.", "d1", "P3", "EXT_QUANT_FLOW", valid_from="2019"),
            Fact("Q12", "Glacier Flow", "flow_rate_lps", "240 L/s", "In 2023 Glacier Flow recorded 240 L/s.", "d1", "P4", "EXT_QUANT_FLOW", valid_from="2023"),
            Fact("Q13", "Optics Cleanroom", "cleanroom_class", "ISO Class 3", "Optics Cleanroom | Cleanroom Class -> ISO Class 3", "d2", "T1", "EXT_TABLE_CELL"),
            Fact("Q14", "Optics Cleanroom", "city", "Gandhinagar", "Optics Cleanroom | City -> Gandhinagar", "d2", "T2", "EXT_TABLE_CELL"),
            Fact("Q15", "Metrology Wing", "is_part_of", "Optics Cleanroom", "Metrology Wing is part of Optics Cleanroom.", "d2", "P1", "EXT_PART_OF_1"),
            Fact("Q16", "NorthBridge Tunnel", "owned_by", "Transit Trust", "NorthBridge Tunnel is owned by Transit Trust.", "d3", "P1", "EXT_OWNED_BY"),
            Fact("Q17", "NorthBridge Tunnel", "managed_by", "Metro Ops", "NorthBridge Tunnel is managed by Metro Ops.", "d3", "P2", "EXT_MANAGED_BY"),
            Fact("Q18", "NorthBridge Viaduct", "managed_by", "Metro Ops", "NorthBridge Viaduct is managed by Metro Ops.", "d3", "P3", "EXT_MANAGED_BY"),
            Fact("Q19", "NorthBridge Tunnel", "load_limit_tonnes", "450 tonnes", "Ops manual lists 450 tonnes.", "d3", "P4", "EXT_QUANT_LOAD"),
            Fact("Q20", "NorthBridge Tunnel", "load_limit_tonnes", "380 tonnes", "Audit report states 380 tonnes.", "d4", "P1", "EXT_QUANT_LOAD"),
            Fact("Q21", "Dr. Sunita", "appointed_on", "12 February 2015", "Dr. Sunita appointed 12 February 2015.", "d5", "P1", "EXT_APP"),
            Fact("Q22", "Dr. Sunita", "retired_on", "31 December 2022", "Dr. Sunita retired 31 December 2022.", "d5", "P1", "EXT_RET"),
            Fact("Q23", "Prof. Menon", "appointed_on", "01 April 2021", "Prof. Menon appointed 01 April 2021.", "d5", "P2", "EXT_APP"),
            Fact("Q24", "Etcher Unit C", "is_a", "Cryo Cooler", "Etcher Unit C is not a Cryo Cooler.", "d1", "P5", "EXT_NEG_COPULA_1", polarity="negative"),
            Fact("Q25", "solvent wiping", "permits", "live panels", "Solvent wiping is not permitted near live panels.", "d2", "P6", "EXT_NEG_PERMIT", polarity="negative"),
            Fact("Q26", "ZeroNode", "power_kw", "0.0", "ZeroNode | Power (kW) -> 0.0", "d1", "T9", "EXT_TABLE_CELL"),
        ]
        kb.add_facts(facts)
        eng = SymbolicReasoningEngine(kb)
        eng.run_forward_chaining()
        return kb, eng, QuestionProcessor(kb), AnswerGenerator(eng)

    def test_unit_conversion_power_length_and_calibration(self) -> None:
        _, _, qp, ag = self._build_p51_fixture()
        a_max = ag.answer(qp.parse("Which equipment model has the highest power rating?"))
        self.assertTrue(a_max.answerable)
        self.assertIn("Turbine Unit A", a_max.direct_answer)

        a_elev = ag.answer(qp.parse("Which site has the highest elevation?"))
        self.assertTrue(a_elev.answerable)
        self.assertIn("Depot North", a_elev.direct_answer)

        a_ediff = ag.answer(qp.parse("What is the elevation difference between Depot North and Station South?"))
        self.assertTrue(a_ediff.answerable)
        self.assertIn("700 m", a_ediff.direct_answer)

        a_cdiff = ag.answer(qp.parse("What is the difference in calibration interval between Stepper Unit B and Etcher Unit C?"))
        self.assertTrue(a_cdiff.answerable)
        self.assertIn("14 days", a_cdiff.direct_answer)

    def test_incompatible_units_guard_and_direct_comparison_check(self) -> None:
        _, _, qp, ag = self._build_p51_fixture()
        a_sum_bad = ag.answer(qp.parse("What is the total of Turbine Unit A power output and rotor speed?"))
        self.assertFalse(a_sum_bad.answerable)

        a_cmp_bad = ag.answer(qp.parse("Can Station South elevation and Turbine Unit A rotor speed be compared directly?"))
        self.assertTrue(a_cmp_bad.answerable)
        self.assertTrue(a_cmp_bad.direct_answer.startswith("No"))

        a_cmp_ok = ag.answer(qp.parse("Can Depot North elevation and Station South elevation be compared directly given their units?"))
        self.assertTrue(a_cmp_ok.answerable)
        self.assertTrue(a_cmp_ok.direct_answer.startswith("Yes"))

    def test_inequality_equality_ratio_percentage_and_zero_denom(self) -> None:
        _, _, qp, ag = self._build_p51_fixture()
        a_gt = ag.answer(qp.parse("Is Stepper Unit B power consumption greater than Turbine Unit A?"))
        self.assertTrue(a_gt.answerable)
        self.assertTrue(a_gt.direct_answer.startswith("No"))

        a_lt = ag.answer(qp.parse("Is Etcher Unit C power consumption less than Stepper Unit B?"))
        self.assertTrue(a_lt.answerable)
        self.assertTrue(a_lt.direct_answer.startswith("Yes"))

        a_eq = ag.answer(qp.parse("Is Stepper Unit B power consumption equal to Mirror Rig D?"))
        self.assertTrue(a_eq.answerable)
        self.assertTrue(a_eq.direct_answer.startswith("Yes"))

        a_pct = ag.answer(qp.parse("What is the percentage difference in power consumption between Stepper Unit B and Etcher Unit C?"))
        self.assertTrue(a_pct.answerable)
        self.assertIn("100.0%", a_pct.direct_answer)

        a_rat = ag.answer(qp.parse("What is the ratio of Stepper Unit B power consumption to Etcher Unit C power consumption?"))
        self.assertTrue(a_rat.answerable)
        self.assertIn("3.0", a_rat.direct_answer)

        a_zden = ag.answer(qp.parse("What is the ratio of Stepper Unit B power consumption to ZeroNode power consumption?"))
        self.assertFalse(a_zden.answerable)

    def test_missing_entity_and_ongoing_tenure_without_cutoff_abstain(self) -> None:
        _, _, qp, ag = self._build_p51_fixture()
        a_miss = ag.answer(qp.parse("What is the difference in power consumption between Stepper Unit B and Depot North?"))
        self.assertFalse(a_miss.answerable)

        a_ten_incomplete = ag.answer(qp.parse("Which director served the longest tenure: Dr. Sunita or Prof. Menon?"))
        self.assertFalse(a_ten_incomplete.answerable)

        a_ten_explicit = ag.answer(qp.parse("Which director served the longest tenure prior to 31 December 2023: Dr. Sunita or Prof. Menon?"))
        self.assertTrue(a_ten_explicit.answerable)
        self.assertIn("Dr. Sunita", a_ten_explicit.direct_answer)

    def test_explicit_zero_strict_year_and_dynamic_predicate_isolation(self) -> None:
        _, _, qp, ag = self._build_p51_fixture()
        a_zero = ag.answer(qp.parse("How many inpatient beds does Station South have?"))
        self.assertTrue(a_zero.answerable)
        self.assertIn("0", a_zero.direct_answer)

        a_yr_ok = ag.answer(qp.parse("What was the peak flow rate of Glacier Flow in 2019?"))
        self.assertTrue(a_yr_ok.answerable)
        self.assertIn("180 L/s", a_yr_ok.direct_answer)

        a_yr_miss = ag.answer(qp.parse("What was the power consumption of Stepper Unit B in 2010?"))
        self.assertFalse(a_yr_miss.answerable)

        a_cls = ag.answer(qp.parse("What is the cleanroom class of Optics Cleanroom?"))
        self.assertTrue(a_cls.answerable)
        self.assertEqual(a_cls.direct_answer, "ISO Class 3.")

        a_no_owner = ag.answer(qp.parse("Who is the owner of NorthBridge Viaduct?"))
        self.assertFalse(a_no_owner.answerable)

        a_mh_city = ag.answer(qp.parse("Where is Metrology Wing located?"))
        self.assertTrue(a_mh_city.answerable)
        self.assertIn("Gandhinagar", a_mh_city.direct_answer)

    def test_scalar_conflict_negative_affirmative_and_partial_ambiguity(self) -> None:
        _, _, qp, ag = self._build_p51_fixture()
        a_conf = ag.answer(qp.parse("Which bridge or tunnel has the highest load limit?"))
        self.assertFalse(a_conf.answerable)
        self.assertEqual(a_conf.status, "Conflicting evidence")

        a_neg_type = ag.answer(qp.parse("Is Etcher Unit C a Cryo Cooler?"))
        self.assertTrue(a_neg_type.answerable)
        self.assertTrue(a_neg_type.direct_answer.startswith("No"))

        a_neg_perm = ag.answer(qp.parse("Is solvent wiping permitted near live panels?"))
        self.assertTrue(a_neg_perm.answerable)
        self.assertTrue(a_neg_perm.direct_answer.startswith("No"))

        a_amb = ag.answer(qp.parse("Who manages NorthBridge?"))
        self.assertFalse(a_amb.answerable)
        self.assertEqual(a_amb.status, "Ambiguous query")

    def test_pipeline_scoped_ask_preserves_registered_aliases(self) -> None:
        pipe = SymbolicQAPipeline()
        doc1 = Path(PROJECT_ROOT / "data" / "sample_university_profile.txt")
        self.assertTrue(doc1.exists())
        pipe.process_file(str(doc1), append=False)
        pipe.kb.register_alias("AU_ALIAS", "Aster University")
        # Trigger multi-doc branch by adding a second synthetic doc
        f2 = Fact("D2F1", "Second Entity", "located_in", "Pune", "Second Entity is located in Pune.", "second.txt", "P1", "EXT_LOCATED_IN_1")
        pipe.kb.add_fact(f2)
        pipe._doc_extracted_facts["second.txt"] = [f2]
        ans = pipe.ask("Where is AU_ALIAS located?", doc_id=doc1.name)
        self.assertTrue(ans.answerable)
        self.assertIn("Bengaluru", ans.direct_answer)


class TestPhase51CorrectiveReliabilityAndDispatch(unittest.TestCase):
    """Corrective audit tests: dispatch uniqueness, abstention reasons, unit labels, and tenure date guards."""

    def test_answer_generator_single_dispatch_no_overwrite(self) -> None:
        from unittest.mock import patch

        _, eng, qp, ag = TestPhase51GeneralizationAndQuantitative._build_p51_fixture()
        parsed = qp.parse("Which equipment model has the highest power rating?")
        with patch.object(eng, "reason_quantitative_and_comparison", wraps=eng.reason_quantitative_and_comparison) as spy_new:
            ans = ag.answer(parsed)
            self.assertEqual(spy_new.call_count, 1)
        self.assertTrue(ans.answerable)
        self.assertIn("Turbine Unit A", ans.direct_answer)

        # Legacy method delegates cleanly to canonical dispatcher with identical output
        legacy_out = eng.reason_comparison_or_quantitative(parsed)
        self.assertEqual(legacy_out.answers, [ans.direct_answer.rstrip(".")])

    def test_unit_suffix_preserved_on_bare_numeric_table_cells(self) -> None:
        kb = KnowledgeBase()
        kb.add_facts([
            Fact("U1", "Impeller A", "lead_time_weeks", "18", "Impeller A | Lead Time (Weeks) -> 18", "d1", "T1", "EXT_TABLE_CELL"),
            Fact("U2", "Liner B", "lead_time_weeks", "10", "Liner B | Lead Time (Weeks) -> 10", "d1", "T2", "EXT_TABLE_CELL"),
            Fact("U3", "MRI X", "power_kw", "68.0", "MRI X | Power (kW) -> 68.0", "d1", "T3", "EXT_TABLE_CELL"),
            Fact("U4", "MRI Y", "power_kw", "14.2", "MRI Y | Power (kW) -> 14.2", "d1", "T4", "EXT_TABLE_CELL"),
        ])
        eng = SymbolicReasoningEngine(kb)
        qp = QuestionProcessor(kb)
        ag = AnswerGenerator(eng)

        a_weeks = ag.answer(qp.parse("Which component has the longest procurement lead time?"))
        self.assertTrue(a_weeks.answerable)
        self.assertIn("18 weeks", a_weeks.direct_answer)

        a_kw = ag.answer(qp.parse("Which equipment model has the highest power rating?"))
        self.assertTrue(a_kw.answerable)
        self.assertIn("68.0 kW", a_kw.direct_answer)

    def test_tenure_date_node_excluded_from_person_entities(self) -> None:
        kb = KnowledgeBase()
        kb.add_facts([
            Fact("D1", "Paul Scully", "appointed_on", "30 May 2002", "Paul Scully appointed 30 May 2002 and retired 30 June 2011.", "d1", "P1", "EXT_APP"),
            Fact("D2", "Paul Scully", "retired_on", "30 June 2011", "Paul Scully retired 30 June 2011.", "d1", "P1", "EXT_RET"),
            Fact("D3", "Kevin McCann", "appointed_on", "23 September 2010", "Kevin McCann appointed 23 September 2010 and retired 30 June 2011.", "d1", "P2", "EXT_APP"),
            Fact("D4", "Kevin McCann", "retired_on", "30 June 2011", "Kevin McCann retired 30 June 2011.", "d1", "P2", "EXT_RET"),
        ])
        eng = SymbolicReasoningEngine(kb)
        qp = QuestionProcessor(kb)
        ag = AnswerGenerator(eng)
        parsed = qp.parse("Which director served the longest tenure prior to 30 June 2011 retirement: Paul Scully or Kevin McCann?")
        self.assertNotIn("30 June 2011", parsed.target_entities)
        ans = ag.answer(parsed)
        self.assertTrue(ans.answerable)
        self.assertIn("Paul Scully", ans.direct_answer)

    def test_compare_ambiguity_not_hijacked_into_comparison(self) -> None:
        _, _, qp, ag = TestPhase51GeneralizationAndQuantitative._build_p51_fixture()
        parsed = qp.parse("Compare NorthBridge and their management.")
        self.assertNotEqual(parsed.intent, "comparison")
        ans = ag.answer(parsed)
        self.assertFalse(ans.answerable)
        self.assertEqual(ans.abstention_reason, "ambiguous_entity")
        self.assertEqual(ans.answer_state, "ambiguous")

    def test_explicit_abstention_reasons_and_answer_states(self) -> None:
        _, _, qp, ag = TestPhase51GeneralizationAndQuantitative._build_p51_fixture()

        a_empty = ag.answer(qp.parse(""))
        self.assertEqual(a_empty.abstention_reason, "unsupported_operation")
        self.assertEqual(a_empty.answer_state, "insufficient_evidence")

        a_conf = ag.answer(qp.parse("What is the load limit of NorthBridge Tunnel?"))
        self.assertEqual(a_conf.abstention_reason, "conflicting_evidence")
        self.assertEqual(a_conf.answer_state, "conflicting")

        a_inc = ag.answer(qp.parse("What is the total of Turbine Unit A power output and rotor speed?"))
        self.assertEqual(a_inc.abstention_reason, "incompatible_units")

        a_yr = ag.answer(qp.parse("What was the power consumption of Stepper Unit B in 2010?"))
        self.assertEqual(a_yr.abstention_reason, "unresolved_temporal_constraint")

        a_ok = ag.answer(qp.parse("What is the cleanroom class of Optics Cleanroom?"))
        self.assertIsNone(a_ok.abstention_reason)
        self.assertEqual(a_ok.answer_state, "fully_answerable")

    def test_inspection_period_cue_and_api_schema_compat(self) -> None:
        client = TestClient(app)
        resp = client.post("/api/ask", json={"question": "Where is Aster University located?"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("abstention_reason", body)
        self.assertIn("answer_state", body)
        self.assertEqual(body["answer_state"], "fully_answerable")

        _, _, qp, ag = TestPhase51GeneralizationAndQuantitative._build_p51_fixture()
        a_insp = ag.answer(qp.parse("What inspection period applies to Stepper Unit B?"))
        self.assertTrue(a_insp.answerable)
        self.assertIn("28 days", a_insp.direct_answer)


class TestPhase61ClauseUnderstanding(unittest.TestCase):
    """Phase 6.1 targeted tests covering all 20 sentence/clause/coordination/boundary/observability cases."""

    @staticmethod
    def _seg(text: str, seg_id: str = "s1", doc_id: str = "doc_p61.txt", ocr: bool = False, ocr_conf: float | None = None):
        from app.models import DocumentSegment

        return DocumentSegment(
            segment_id=seg_id,
            doc_id=doc_id,
            text=text,
            page_number=1,
            paragraph_number=1,
            sentence_index=1,
            ocr_extracted=ocr,
            ocr_confidence=ocr_conf,
            low_confidence_ocr=bool(ocr and ocr_conf is not None and ocr_conf < 0.55),
        )

    def test_01_simple_declarative_sentence(self) -> None:
        ext = RuleBasedExtractor()
        facts = ext.extract_from_segment(self._seg("Aster University is located in Bengaluru."))
        self.assertEqual(len(facts), 1)
        self.assertEqual((facts[0].subject, facts[0].predicate, facts[0].object), ("Aster University", "located_in", "Bengaluru"))
        self.assertEqual(ext.candidate_diagnostics[0].outcome, "ACCEPTED")

    def test_02_subordinate_clause(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Although Vision Lab uses Old Sensor, Robotics Lab uses New Sensor."
        facts = ext.extract_from_segment(self._seg(sent))
        triples = {(f.subject, f.predicate, f.object) for f in facts}
        self.assertIn(("Vision Lab", "uses", "Old Sensor"), triples)
        self.assertIn(("Robotics Lab", "uses", "New Sensor"), triples)
        self.assertTrue(all(f.source_sentence == sent for f in facts))

    def test_03_introductory_framing_clause(self) -> None:
        ext = RuleBasedExtractor()
        sent = "According to the 2024 audit registry, MedCore Clinical Network uses HL7 FHIR Gateway."
        facts = ext.extract_from_segment(self._seg(sent))
        self.assertEqual(len(facts), 1)
        self.assertEqual((facts[0].subject, facts[0].predicate, facts[0].object), ("MedCore Clinical Network", "uses", "HL7 FHIR Gateway"))
        self.assertEqual(facts[0].source_sentence, sent)
        self.assertTrue(any("2024 audit registry" in q for q in ext.candidate_diagnostics[0].framing_qualifiers))

    def test_04_multiple_coordinated_predicates(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Orion Lab uses Optical Sensors and supplies Cryogenic Controllers."
        facts = ext.extract_from_segment(self._seg(sent))
        triples = {(f.subject, f.predicate, f.object) for f in facts}
        self.assertEqual(triples, {("Orion Lab", "uses", "Optical Sensors"), ("Orion Lab", "provides", "Cryogenic Controllers")})
        self.assertTrue(all(c.coordination_relationship == "shared_subject" for c in ext.candidate_diagnostics))

    def test_05_shared_subject_with_different_objects(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Orion Lab provides Vibration Testing and offers Acoustic Calibration."
        facts = ext.extract_from_segment(self._seg(sent))
        objs = {f.object for f in facts}
        self.assertEqual(objs, {"Vibration Testing", "Acoustic Calibration"})

    def test_06_shared_predicate_with_coordinated_objects_and_protected_compound(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Lot 3 covers Asset and Liabilities Management, Liquidity Risk including ILAAP, and Repos."
        facts = ext.extract_from_segment(self._seg(sent))
        objs = [f.object for f in facts]
        self.assertEqual(objs, ["Asset and Liabilities Management", "Liquidity Risk including ILAAP", "Repos"])

    def test_07_relative_clause_trimming_and_qualifier_preservation(self) -> None:
        ext = RuleBasedExtractor()
        non_ess = "Orion Lab uses Laser Tracker, which was discussed earlier."
        f_trim = ext.extract_from_segment(self._seg(non_ess, seg_id="s_trim"))
        self.assertEqual(f_trim[0].object, "Laser Tracker")

        prot = "Orion Lab uses Cryo Rig, which operates at 45 kW."
        f_prot = ext.extract_from_segment(self._seg(prot, seg_id="s_prot"))
        self.assertIn("45 kW", f_prot[0].object)

    def test_08_long_valid_object_phrase_not_rejected_at_15_words(self) -> None:
        ext = RuleBasedExtractor()
        long_sent = (
            "Lot 9 provides Comprehensive Enterprise Treasury Risk Analytics Governance Controls "
            "Framework Training Services with Multi-Currency Portfolio Calibration Modules for Global Banks."
        )
        facts = ext.extract_from_segment(self._seg(long_sent))
        self.assertEqual(len(facts), 1)
        self.assertGreater(len(facts[0].object.split()), 15)

    def test_09_multiple_independent_clauses(self) -> None:
        ext = RuleBasedExtractor()
        sent = "CoreLab Alpha uses Tandem Mass Spectrometer; CoreLab Beta uses X-Ray Diffractometer."
        facts = ext.extract_from_segment(self._seg(sent))
        self.assertEqual(
            {(f.subject, f.object) for f in facts},
            {("CoreLab Alpha", "Tandem Mass Spectrometer"), ("CoreLab Beta", "X-Ray Diffractometer")},
        )

    def test_10_multiple_clauses_with_different_subjects(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Orion Diagnostics uses Mass Spectrometer, and Nova Compliance supports Audit Verification."
        facts = ext.extract_from_segment(self._seg(sent))
        self.assertEqual(
            {(f.subject, f.predicate, f.object) for f in facts},
            {
                ("Orion Diagnostics", "uses", "Mass Spectrometer"),
                ("Nova Compliance", "supports", "Audit Verification"),
            },
        )

    def test_11_nested_subordinate_clause(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Because Cooling Unit, which monitors temperatures, uses Coolant, Pump Alpha supports Cooling Unit."
        facts = ext.extract_from_segment(self._seg(sent))
        triples = {(f.subject, f.predicate, f.object) for f in facts}
        self.assertIn(("Pump Alpha", "supports", "Cooling Unit"), triples)
        self.assertIn(("Cooling Unit", "uses", "Coolant"), triples)

    def test_12_clause_containing_date(self) -> None:
        ext = RuleBasedExtractor()
        sent = "On 15 May 2021, Aster University was founded in Bengaluru."
        facts = ext.extract_from_segment(self._seg(sent))
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].object, "Bengaluru")
        self.assertIn("On 15 May 2021", ext.candidate_diagnostics[0].framing_qualifiers)
        self.assertEqual(facts[0].source_sentence, sent)

    def test_13_clause_containing_quantitative_value(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Although Legacy Portal used Batch Jobs, MedCore Clinical Network maintains an uptime SLA of 99.4%."
        facts = ext.extract_from_segment(self._seg(sent))
        self.assertTrue(any(f.predicate == "uptime_sla" and f.object == "99.4%" for f in facts))

    def test_14_clause_containing_negated_statement(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Cryogenic Valve Testbed does not use Optical Lasers, although Hall Thruster Chamber uses Xenon Feed."
        facts = ext.extract_from_segment(self._seg(sent))
        neg = [f for f in facts if f.subject == "Cryogenic Valve Testbed"]
        pos = [f for f in facts if f.subject == "Hall Thruster Chamber"]
        self.assertEqual(len(neg), 1)
        self.assertEqual(neg[0].polarity, "negative")
        self.assertEqual(neg[0].object, "Optical Lasers")
        self.assertEqual(len(pos), 1)
        self.assertEqual(pos[0].polarity, "positive")

    def test_15_clause_containing_condition_is_guarded(self) -> None:
        ext = RuleBasedExtractor()
        for cond_sent in [
            "Unless safety interlocks are verified, Valve Assembly uses Emergency Bypass.",
            "If chamber pressure rises, Pump Rig supports Venting Protocol.",
        ]:
            facts = ext.extract_from_segment(self._seg(cond_sent))
            self.assertEqual(facts, [])
            self.assertEqual(ext.candidate_diagnostics[-1].outcome, "REJECTED_INVALID_STRUCTURE")
            self.assertEqual(ext.candidate_diagnostics[-1].rejection_reason, "conditional_clause_not_asserted_unconditionally")

    def test_16_sentence_with_no_proposition_explicit_diagnostic(self) -> None:
        ext = RuleBasedExtractor()
        facts = ext.extract_from_segment(self._seg("Engineers inspected the facility schematics carefully."))
        self.assertEqual(facts, [])
        self.assertEqual(ext.candidate_diagnostics[0].outcome, "REJECTED_NO_PATTERN")
        self.assertEqual(ext.get_candidate_diagnostics_summary()["silent_drop_count"], 0)

    def test_17_ambiguous_pronoun_clause(self) -> None:
        ext = RuleBasedExtractor()
        facts = ext.extract_from_segment(self._seg("It uses High-Speed Optical Cameras."))
        self.assertEqual(facts, [])
        self.assertEqual(ext.candidate_diagnostics[0].outcome, "REJECTED_AMBIGUOUS")

    def test_18_ocr_corrupted_and_low_conf_clause(self) -> None:
        from app.models import DocumentIngestionResult

        ext = RuleBasedExtractor(min_ocr_confidence=0.55)
        seg_noise = self._seg("•| MedCore Clinical Network is located in Bengaluru,,", seg_id="s_noise", ocr=True, ocr_conf=0.91)
        seg_low = self._seg("Optical Lab uses Broken Sensor.", seg_id="s_low", ocr=True, ocr_conf=0.41)
        ing = DocumentIngestionResult(
            doc_id="scan_p61.png",
            filename="scan_p61.png",
            file_type=".png",
            success=True,
            segments=[seg_noise, seg_low],
        )
        facts = ext.extract_from_ingestion(ing)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].object, "Bengaluru")
        outcomes = {c.outcome for c in ext.candidate_diagnostics}
        self.assertEqual(outcomes, {"ACCEPTED", "REJECTED_LOW_CONFIDENCE"})

    def test_19_clause_with_punctuation_errors_and_unbalanced_delimiters(self) -> None:
        ext = RuleBasedExtractor()
        f_ok = ext.extract_from_segment(self._seg("Aster University   is located in   Bengaluru .,"))
        self.assertEqual(len(f_ok), 1)
        self.assertEqual(f_ok[0].object, "Bengaluru")

        f_bad = ext.extract_from_segment(self._seg("Aster University uses (Unclosed Sensor Array"))
        self.assertEqual(f_bad, [])
        self.assertEqual(ext.candidate_diagnostics[-1].outcome, "REJECTED_BOUNDARY")
        self.assertEqual(ext.candidate_diagnostics[-1].rejection_reason, "unbalanced_delimiters")

    def test_20_multiple_clauses_with_distinct_evidence_offsets(self) -> None:
        ext = RuleBasedExtractor()
        sent = "Lab Alpha uses Sensor X; Lab Beta uses Sensor Y."
        facts = ext.extract_from_segment(self._seg(sent))
        self.assertEqual(len(facts), 2)
        c1, c2 = ext.candidate_diagnostics[0], ext.candidate_diagnostics[1]
        self.assertLess(c1.start_offset, c1.end_offset)
        self.assertLessEqual(c1.end_offset, c2.start_offset)
        self.assertIn("Lab Alpha", c1.normalized_sentence[c1.start_offset : c1.end_offset])
        self.assertIn("Lab Beta", c2.normalized_sentence[c2.start_offset : c2.end_offset])
        self.assertTrue(all(f.source_sentence == sent for f in facts))


if __name__ == "__main__":
    unittest.main(verbosity=2)
