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



if __name__ == "__main__":
    unittest.main(verbosity=2)
