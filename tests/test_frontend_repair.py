"""Regression tests for post-Phase 6.4 frontend and API contract repairs."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import fitz
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app


class TestFrontendAndApiRepair(unittest.TestCase):
    """Verify cache headers, evidence metadata, error payloads, and static UI repairs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def setUp(self) -> None:
        self.client.post("/api/load-sample", json={"variant": "university", "append": False})

    def test_cache_control_headers_on_root_api_and_static(self) -> None:
        root_res = self.client.get("/")
        self.assertEqual(root_res.status_code, 200)
        self.assertIn("no-store", root_res.headers.get("cache-control", "").lower())

        ov_res = self.client.get("/api/overview")
        self.assertEqual(ov_res.status_code, 200)
        self.assertIn("no-store", ov_res.headers.get("cache-control", "").lower())

        js_res = self.client.get("/static/app.js?v=2.3")
        self.assertEqual(js_res.status_code, 200)
        self.assertIn("no-cache", js_res.headers.get("cache-control", "").lower())

    def test_frontend_assets_contain_repair_guards_and_no_stale_static_counts(self) -> None:
        html_text = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        js_text = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")

        self.assertIn("/static/styles.css?v=2.3", html_text)
        self.assertIn("/static/app.js?v=2.3", html_text)
        self.assertIn('id="sysTemplatesTitle"', html_text)
        self.assertIn('id="sysRulesTitle"', html_text)
        self.assertNotIn("(15 Deterministic Patterns)", html_text)
        self.assertNotIn("(11 Rules)", html_text)

        self.assertIn("async function safeFetchJson", js_text)
        self.assertIn("function syncCrossPageNotices", js_text)
        self.assertIn("function renderAskError", js_text)
        self.assertNotIn("&larr;", js_text)

    def test_inspect_evidence_preserves_answer_state_and_confidence(self) -> None:
        first = self.client.post("/api/ask", json={"question": "What does Robotics Laboratory use?"})
        self.assertEqual(first.status_code, 200)
        first_data = first.json()
        self.assertTrue(first_data["answerable"])

        ev = self.client.post("/api/ask", json={"question": "What evidence supports this answer?"})
        self.assertEqual(ev.status_code, 200)
        ev_data = ev.json()
        self.assertTrue(ev_data["answerable"])
        self.assertEqual(ev_data["answer_state"], "fully_answerable")
        self.assertIsNotNone(ev_data["confidence"])
        self.assertEqual(ev_data["confidence"], first_data["confidence"])

    def test_whitespace_ask_returns_400_detail(self) -> None:
        res = self.client.post("/api/ask", json={"question": "   "})
        self.assertEqual(res.status_code, 400)
        self.assertIn("detail", res.json())

    def test_upload_corrupt_and_blank_pdf_return_explicit_400_errors(self) -> None:
        corrupt = self.client.post(
            "/api/upload",
            files={"file": ("corrupt_test.pdf", b"NOT_A_PDF", "application/pdf")},
            data={"append": "true", "enable_visual": "true", "enable_ocr": "true"},
        )
        self.assertEqual(corrupt.status_code, 400)
        self.assertFalse(corrupt.json()["success"])
        self.assertTrue(corrupt.json()["error"])

        img = Image.new("RGB", (400, 500), (255, 255, 255))
        img_buf = io.BytesIO()
        img.save(img_buf, format="PNG")
        doc = fitz.open()
        page = doc.new_page(width=400, height=500)
        page.insert_image(page.rect, stream=img_buf.getvalue())
        blank_pdf_bytes = doc.tobytes()
        doc.close()

        blank = self.client.post(
            "/api/upload",
            files={"file": ("blank_test.pdf", blank_pdf_bytes, "application/pdf")},
            data={"append": "true", "enable_visual": "false", "enable_ocr": "false"},
        )
        self.assertEqual(blank.status_code, 400)
        self.assertFalse(blank.json()["success"])
        self.assertIn("No readable text", blank.json()["error"])


if __name__ == "__main__":
    unittest.main()
