"""Phase R1 acceptance and regression tests for Parallel Original Evidence Repository."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import fitz
from docx import Document as DocxDocument
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app, pipeline as api_pipeline
from app.pipeline import SymbolicQAPipeline


class TestR1EvidenceRepository(unittest.TestCase):
    """Verifies parallel EvidenceRepository storage, provenance, linking, scoping, and lifecycle."""

    @staticmethod
    def _build_pdf_bytes(text: str) -> bytes:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 540, 780), text, fontsize=11)
        data = doc.tobytes()
        doc.close()
        return data

    @staticmethod
    def _build_docx_bytes(paragraphs: list[str], table_rows: list[list[str]]) -> bytes:
        doc = DocxDocument()
        for p in paragraphs:
            doc.add_paragraph(p)
        if table_rows:
            tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
            for r_i, row in enumerate(table_rows):
                for c_i, val in enumerate(row):
                    tbl.cell(r_i, c_i).text = val
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    def test_unmatched_prose_headings_lists_and_kv_preserved_with_offsets(self) -> None:
        txt = (
            "Eligibility Guidelines\n\n"
            "Deadline: 30 June 2026\n\n"
            "- Minimum 75% attendance required across all semesters.\n\n"
            "Applicants must prepare a technical portfolio before the faculty panel interview. "
            "Late submissions are reviewed only with departmental approval.\n"
        )
        pipe = SymbolicQAPipeline()
        res = pipe.process_bytes(txt.encode("utf-8"), "guidelines.txt", append=False, enable_visual=False, enable_ocr=False)
        self.assertTrue(res["success"])
        units = pipe.evidence_repo.get_units(doc_id="guidelines.txt")
        self.assertGreaterEqual(len(units), 5)

        types = {u.unit_type for u in units}
        self.assertIn("heading", types)
        self.assertIn("key_value", types)
        self.assertIn("list_item", types)
        self.assertIn("paragraph", types)
        self.assertIn("sentence", types)

        kv_units = [u for u in units if u.unit_type == "key_value"]
        self.assertEqual(kv_units[0].key_label, "Deadline")
        self.assertEqual(kv_units[0].value_text, "30 June 2026")
        self.assertEqual(kv_units[0].parent_heading, "Eligibility Guidelines")

        sent_units = [u for u in units if u.unit_type in {"sentence", "key_value", "list_item", "heading"}]
        for u in sent_units:
            self.assertIsNotNone(u.char_start)
            self.assertIsNotNone(u.char_end)
            self.assertGreater(u.char_end, u.char_start)

        stats = pipe.evidence_repo.get_stats("guidelines.txt")
        self.assertGreater(stats["units_searchable_without_kb_triple"], 0)

    def test_pdf_bboxes_and_docx_table_headers_preserved(self) -> None:
        pdf_bytes = self._build_pdf_bytes(
            "Program Overview\n"
            "Orion University is located in Pune.\n"
            "All participants receive workshop certificates upon completion."
        )
        pipe = SymbolicQAPipeline()
        res = pipe.process_bytes(pdf_bytes, "overview.pdf", append=False, enable_visual=False, enable_ocr=False)
        self.assertTrue(res["success"])
        pdf_units = pipe.evidence_repo.get_units(doc_id="overview.pdf", include_paragraphs=False)
        self.assertTrue(any(u.bbox is not None and len(u.bbox) == 4 for u in pdf_units))

        docx_bytes = self._build_docx_bytes(
            paragraphs=["Scholarship Stipend Schedule"],
            table_rows=[
                ["Track", "Monthly Stipend", "Duration"],
                ["Research Fellow", "INR 25000", "6 months"],
                ["Project Intern", "INR 15000", "3 months"],
            ],
        )
        res2 = pipe.process_bytes(docx_bytes, "stipend.docx", append=True, enable_visual=False, enable_ocr=False)
        self.assertTrue(res2["success"])
        tbl_rows = pipe.evidence_repo.get_units(doc_id="stipend.docx", unit_type="table_row")
        self.assertTrue(any(u.col_headers == ["Track", "Monthly Stipend", "Duration"] for u in tbl_rows))
        self.assertTrue(any("Research Fellow" in u.text and "Monthly Stipend: INR 25000" in u.text for u in tbl_rows))

    def test_bidirectional_fact_linking_and_synchronized_delete(self) -> None:
        pipe = SymbolicQAPipeline()
        doc1 = "Aster University is located in Greenfield.\nApplicants must bring original photo identification."
        doc2 = "Boreal Institute is located in Riverdale.\nLibrary hours extend until midnight."
        pipe.process_bytes(doc1.encode("utf-8"), "doc1.txt", append=False, enable_visual=False, enable_ocr=False)
        pipe.process_bytes(doc2.encode("utf-8"), "doc2.txt", append=True, enable_visual=False, enable_ocr=False)

        stats_1 = pipe.evidence_repo.get_stats("doc1.txt")
        self.assertGreaterEqual(stats_1["units_linked_to_kb_facts"], 1)
        self.assertGreaterEqual(stats_1["units_searchable_without_kb_triple"], 1)

        # Deleting doc1 clears doc1 from both EvidenceRepository and KnowledgeBase while retaining doc2
        ok = pipe.delete_document("doc1.txt")
        self.assertTrue(ok)
        self.assertEqual(len(pipe.evidence_repo.get_units(doc_id="doc1.txt")), 0)
        self.assertGreater(len(pipe.evidence_repo.get_units(doc_id="doc2.txt")), 0)
        self.assertFalse(any(f.doc_id == "doc1.txt" for f in pipe.kb.get_all_facts()))

        # Replace mode wipes previous doc2 cleanly
        pipe.process_bytes(doc1.encode("utf-8"), "doc1.txt", append=False, enable_visual=False, enable_ocr=False)
        self.assertEqual(len(pipe.evidence_repo.get_units(doc_id="doc2.txt")), 0)

    def test_api_evidence_endpoints_and_delete_sync(self) -> None:
        client = TestClient(app)
        for d_id in list(api_pipeline.documents.keys()):
            api_pipeline.delete_document(d_id)

        up = client.post(
            "/api/upload?append=false&enable_visual=false&enable_ocr=false",
            files={"file": ("notes.txt", b"Admission Fee: INR 500\nOriginal transcripts must be verified.", "text/plain")},
        )
        self.assertEqual(up.status_code, 200)
        up_json = up.json()
        self.assertGreater(up_json["evidence_units_count"], 0)

        ev = client.get("/api/evidence", params={"doc_id": "notes.txt"})
        self.assertEqual(ev.status_code, 200)
        ev_json = ev.json()
        self.assertGreaterEqual(ev_json["total_matching"], 2)

        ov = client.get("/api/overview").json()
        self.assertIn("evidence_stats", ov)
        self.assertGreater(ov["evidence_stats"]["total_units"], 0)

        dl = client.delete("/api/documents/notes.txt")
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.json()["evidence_stats"]["total_units"], 0)
        # Restore default startup sample so shared api_pipeline tests remain order-independent
        client.post("/api/load-sample", json={"variant": "university", "append": False})


if __name__ == "__main__":
    unittest.main()
