"""Phase 6.4 Live Uvicorn Startup & End-to-End 8-Point Smoke Verification Script."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.test_phase6_3_integration import (
    _build_docx_bytes_with_repeated_header,
    _build_scanned_image_bytes,
    _build_text_pdf_bytes,
)


def main() -> None:
    port = 8097
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    results: Dict[str, Any] = {"server_url": base_url, "startup_ok": False, "smoke_tests": []}
    try:
        # Wait up to 35s for live FastAPI startup (ResNet-18 checkpoint loads at startup)
        client = httpx.Client(base_url=base_url, timeout=30.0)
        for _ in range(70):
            if proc.poll() is not None:
                raise RuntimeError(f"Uvicorn exited early with code {proc.returncode}")
            try:
                r = client.get("/api/health")
                if r.status_code == 200:
                    results["startup_ok"] = True
                    results["health"] = r.json()
                    break
            except httpx.ConnectError:
                time.sleep(0.5)
        if not results["startup_ok"]:
            raise RuntimeError("Timed out waiting for live uvicorn startup")

        # Verify static frontend & overview/system-info
        r_idx = client.get("/")
        r_js = client.get("/static/app.js")
        r_css = client.get("/static/styles.css")
        r_ov = client.get("/api/overview")
        assert r_idx.status_code == 200 and "text/html" in r_idx.headers.get("content-type", "")
        assert r_js.status_code == 200 and "renderAnswerCard" in r_js.text
        assert r_css.status_code == 200
        assert r_ov.status_code == 200
        results["frontend_assets"] = {
            "index_status": r_idx.status_code,
            "app_js_bytes": len(r_js.content),
            "styles_css_bytes": len(r_css.content),
            "initial_kb_facts": r_ov.json().get("kb_facts"),
        }

        tests: List[Dict[str, Any]] = []

        # 1. TXT upload + question
        txt = b"1. Facility Overview\n\nMeridian Research Center is located in Mysuru.\nMeridian Research Center uses Ion Traps.\n"
        u1 = client.post("/api/upload", files={"file": ("smoke.txt", txt, "text/plain")}, data={"append": "false", "enable_visual": "false", "enable_ocr": "false"})
        q1 = client.post("/api/ask", json={"question": "What does Meridian Research Center use?"}).json()
        tests.append({"id": "SMOKE-1_TXT", "upload_http": u1.status_code, "answer": q1["direct_answer"], "answerable": q1["answerable"], "confidence": q1["confidence"], "evidence_count": len(q1["supporting_facts"]), "passed": u1.status_code == 200 and q1["answerable"] and "Ion Traps" in q1["direct_answer"]})

        # 2. DOCX upload + table question
        docx_b = _build_docx_bytes_with_repeated_header()
        u2 = client.post("/api/upload", files={"file": ("smoke_table.docx", docx_b, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}, data={"append": "false", "enable_visual": "false", "enable_ocr": "false"})
        q2 = client.post("/api/ask", json={"question": "What is the power of VX-40 Pump?"}).json()
        tests.append({"id": "SMOKE-2_DOCX_TABLE", "upload_http": u2.status_code, "answer": q2["direct_answer"], "answerable": q2["answerable"], "confidence": q2["confidence"], "evidence_count": len(q2["supporting_facts"]), "passed": u2.status_code == 200 and q2["answerable"] and "28.5" in q2["direct_answer"]})

        # 3 & 6 & 7. PDF upload + direct + multi-hop + unanswerable abstention
        pdf_b = _build_text_pdf_bytes()
        u3 = client.post("/api/upload", files={"file": ("smoke_helios.pdf", pdf_b, "application/pdf")}, data={"append": "false", "enable_visual": "true", "enable_ocr": "true"})
        q3 = client.post("/api/ask", json={"question": "When was Helios Robotics Institute founded?"}).json()
        q6 = client.post("/api/ask", json={"question": "Where is Nexus Sensor Wing located?"}).json()
        q7 = client.post("/api/ask", json={"question": "Who is the Chief Financial Officer of Helios Robotics Institute?"}).json()
        tests.append({"id": "SMOKE-3_PDF_DIRECT", "upload_http": u3.status_code, "answer": q3["direct_answer"], "answerable": q3["answerable"], "confidence": q3["confidence"], "passed": u3.status_code == 200 and q3["answerable"] and "2016" in q3["direct_answer"]})
        tests.append({"id": "SMOKE-6_MULTIHOP", "answer": q6["direct_answer"], "status": q6["status"], "confidence": q6["confidence"], "evidence_count": len(q6["supporting_facts"]), "passed": q6["answerable"] and "Pune" in q6["direct_answer"] and q6["status"] in {"Inferred", "Multi-hop derived"}})
        tests.append({"id": "SMOKE-7_UNANSWERABLE_ABSTENTION", "answer": q7["direct_answer"], "answerable": q7["answerable"], "answer_state": q7["answer_state"], "abstention_reason": q7["abstention_reason"], "confidence": q7["confidence"], "passed": (not q7["answerable"]) and q7["answer_state"] == "insufficient_evidence" and q7["confidence"] == 0.0})

        # 5 & 8. Conflicting second document -> conflict detection -> DELETE -> KG update
        u5 = client.post("/api/upload", files={"file": ("smoke_conflict.txt", b"Helios Robotics Institute is located in Chennai.\n", "text/plain")}, data={"append": "true", "enable_visual": "false", "enable_ocr": "false"})
        q5 = client.post("/api/ask", json={"question": "Where is Helios Robotics Institute located?"}).json()
        d8 = client.delete("/api/documents/smoke_conflict.txt")
        q8 = client.post("/api/ask", json={"question": "Where is Nexus Sensor Wing located?"}).json()
        tests.append({"id": "SMOKE-5_CONFLICT_DETECTION", "upload_http": u5.status_code, "answerable": q5["answerable"], "answer_state": q5["answer_state"], "abstention_reason": q5["abstention_reason"], "conflicts_count": len(q5["conflicts"]), "passed": (not q5["answerable"]) and q5["answer_state"] == "conflicting" and len(q5["conflicts"]) >= 1})
        tests.append({"id": "SMOKE-8_DELETE_AND_KG_UPDATE", "delete_http": d8.status_code, "restored_answer": q8["direct_answer"], "restored_answerable": q8["answerable"], "passed": d8.status_code == 200 and q8["answerable"] and "Pune" in q8["direct_answer"]})

        # 4. Scanned PNG upload + ResNet-18 + RapidOCR + QA
        png_b = _build_scanned_image_bytes(include_table=True)
        u4 = client.post("/api/upload", files={"file": ("smoke_scan.png", png_b, "image/png")}, data={"append": "false", "enable_visual": "true", "enable_ocr": "true"})
        q4 = client.post("/api/ask", json={"question": "What is the power of Laser Bench L1?"}).json()
        tests.append({"id": "SMOKE-4_SCANNED_PNG_OCR_TABLE", "upload_http": u4.status_code, "ocr_used": u4.json()["ingestion"]["ocr_used"], "ocr_avg_confidence": u4.json()["ingestion"]["ocr_avg_confidence"], "answer": q4["direct_answer"], "answerable": q4["answerable"], "confidence": q4["confidence"], "passed": u4.status_code == 200 and q4["answerable"] and "19.5" in q4["direct_answer"]})

        # 9. API error handling
        e_ask = client.post("/api/ask", json={"question": "   "})
        e_up = client.post("/api/upload", files={"file": ("empty.txt", b"   ", "text/plain")})
        e_del = client.delete("/api/documents/nonexistent_doc_999.txt")
        tests.append({"id": "SMOKE-9_API_ERRORS", "empty_ask_http": e_ask.status_code, "empty_upload_http": e_up.status_code, "missing_delete_http": e_del.status_code, "passed": e_ask.status_code == 400 and e_up.status_code == 400 and e_del.status_code == 404})

        results["smoke_tests"] = tests
        results["all_passed"] = all(t["passed"] for t in tests)
        out_path = PROJECT_ROOT / "docs" / "PHASE6_4_SMOKE_RESULTS.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2))
        assert results["all_passed"], "One or more live smoke tests failed!"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
