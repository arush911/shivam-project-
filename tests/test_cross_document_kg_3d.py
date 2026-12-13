"""Comprehensive Phase 10 tests for Unified Cross-Document KG, Entity Resolution, BFS Explorer, Integrity, and Click-to-Source Navigation."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import PROJECT_ROOT, app, workspace_manager
from app.pipeline import SymbolicQAPipeline
from app.workspace_manager import WorkspaceManager


class TestUnifiedCrossDocumentKGAnd3DExplorer(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.ws_id = "ws_crossdoc_test_suite"

    def tearDown(self) -> None:
        shutil.rmtree(workspace_manager.workspaces_dir / self.ws_id, ignore_errors=True)
        workspace_manager._cache.pop(self.ws_id, None)

    def _upload_txt(self, filename: str, text: str, append: bool = True) -> dict:
        resp = self.client.post(
            "/api/upload",
            headers={"X-Workspace-Id": self.ws_id},
            files={"file": (filename, text.encode("utf-8"), "text/plain")},
            data={
                "append": "true" if append else "false",
                "enable_visual": "false",
                "enable_ocr": "false",
            },
        )
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        return resp.json()

    def test_cross_document_chain_resolution_bfs_and_click_to_source(self) -> None:
        # Doc A: X -> Y; Doc B: Y -> Z; Doc C: Z -> W
        self._upload_txt("doc_a.txt", "Controller X manages Motor Y.\nController-X is located in Bengaluru.", append=False)
        self._upload_txt("doc_b.txt", "Motor Y is installed in Robotic System Z.\nRobotic System Z uses Gripper G.", append=True)
        self._upload_txt("doc_c.txt", "Robotic System Z uses Sensor W.\nController X manages Motor Y.", append=True)

        # 1. Unified graph & cross-doc bridges
        ug_res = self.client.get("/api/kg/unified", headers={"X-Workspace-Id": self.ws_id})
        self.assertEqual(ug_res.status_code, 200)
        ug = ug_res.json()
        self.assertEqual(ug["stats"]["total_nodes"] >= 5, True)
        self.assertGreaterEqual(ug["stats"]["cross_doc_entities"], 3)  # Controller X, Motor Y, Robotic System Z

        # Verify conservative punctuation fold resolved Controller-X into Controller X cleanly
        nodes_by_label = {n["label"]: n for n in ug["nodes"]}
        self.assertIn("Controller X", nodes_by_label)
        self.assertIn("Motor Y", nodes_by_label)
        self.assertIn("Robotic System Z", nodes_by_label)
        self.assertIn("Sensor W", nodes_by_label)
        self.assertGreaterEqual(nodes_by_label["Robotic System Z"]["doc_count"], 2)

        # Verify corroborated multi-doc relationship (`Controller X` / `Motor Y` across doc_a & doc_c)
        corrob = [e for e in ug["edges"] if e.get("predicate") == "managed_by" and e.get("supporting_doc_count", 0) >= 2]
        self.assertTrue(corrob, "Expected corroborated (Motor Y, managed_by, Controller X) across doc_a and doc_c")

        # 2. Cross-doc intelligence endpoint
        cd = self.client.get("/api/kg/cross-document", headers={"X-Workspace-Id": self.ws_id}).json()
        self.assertEqual(cd["total_documents"], 3)
        self.assertGreaterEqual(len(cd["document_pairs"]), 2)
        self.assertGreaterEqual(len(cd["multi_doc_relationships"]), 1)
        self.assertEqual(cd["disconnected_documents"], [])

        # 3. Cross-doc BFS path X -> W (Controller X -> Motor Y -> Robotic System Z -> Sensor W)
        bfs = self.client.get(
            "/api/kg/path",
            params={"source": "Controller X", "target": "Sensor W", "max_depth": 4},
            headers={"X-Workspace-Id": self.ws_id},
        ).json()
        self.assertTrue(bfs["success"], msg=bfs)
        self.assertTrue(bfs["is_cross_document"])
        self.assertGreaterEqual(len(bfs["docs_spanned"]), 3)
        self.assertEqual(len(bfs["paths"][0]), 3)
        for hop in bfs["paths"][0]:
            self.assertTrue(hop["fact_id"])
            self.assertTrue(hop["doc_id"])
            self.assertTrue(hop["source_sentence"])
            self.assertIsNotNone(hop["char_start"])
            self.assertIsNotNone(hop["char_end"])

        # 4. Node Click -> Entity Profile -> Source Navigation
        prof = self.client.get("/api/kg/entity/Robotic System Z", headers={"X-Workspace-Id": self.ws_id}).json()
        doc_ids_for_z = {d["doc_id"] for d in prof["documents"]}
        self.assertIn("doc_b.txt", doc_ids_for_z)
        self.assertIn("doc_c.txt", doc_ids_for_z)

        # Entity in single doc only (Sensor W -> doc_c.txt only)
        prof_w = self.client.get("/api/kg/entity/Sensor W", headers={"X-Workspace-Id": self.ws_id}).json()
        self.assertEqual([d["doc_id"] for d in prof_w["documents"]], ["doc_c.txt"])
        self.assertFalse(prof_w["entity"]["is_cross_doc"])

        # 5. Edge Click -> Open Exact Source with char_start/char_end offsets
        edge_hop = bfs["paths"][0][2]
        src_nav = self.client.get(
            f"/api/documents/{edge_hop['doc_id']}/source",
            params={"fact_id": edge_hop["fact_id"]},
            headers={"X-Workspace-Id": self.ws_id},
        ).json()
        tgt = src_nav["target"]
        self.assertEqual(src_nav["doc_id"], edge_hop["doc_id"])
        self.assertIsNotNone(tgt["char_start"])
        self.assertIsNotNone(tgt["char_end"])
        self.assertIn(tgt["precision_level"], {"exact_coordinates", "exact_span"})
        extracted_span = src_nav["raw_text"][tgt["char_start"]:tgt["char_end"]]
        self.assertIn("Sensor W", extracted_span)

        # 6. Graph Integrity validation passes cleanly
        integ = self.client.get("/api/kg/integrity", headers={"X-Workspace-Id": self.ws_id}).json()
        self.assertTrue(integ["integrity_passed"], msg=integ)
        self.assertEqual(integ["checks"]["duplicate_entities"]["count"], 0)
        self.assertEqual(integ["checks"]["orphan_facts"]["count"], 0)
        self.assertEqual(integ["checks"]["edges_without_evidence"]["count"], 0)
        self.assertEqual(integ["checks"]["broken_document_ids"]["count"], 0)
        self.assertEqual(integ["checks"]["duplicate_relationships"]["count"], 0)

        # 7. Delete Doc B -> graph disconnects cleanly and stays integrity-clean
        del_res = self.client.delete("/api/documents/doc_b.txt", headers={"X-Workspace-Id": self.ws_id})
        self.assertEqual(del_res.status_code, 200)
        bfs_after = self.client.get(
            "/api/kg/path",
            params={"source": "Controller X", "target": "Sensor W", "max_depth": 4},
            headers={"X-Workspace-Id": self.ws_id},
        ).json()
        self.assertFalse(bfs_after["success"])
        integ_after = self.client.get("/api/kg/integrity", headers={"X-Workspace-Id": self.ws_id}).json()
        self.assertTrue(integ_after["integrity_passed"])

    def test_uncertain_matches_not_auto_merged_and_contradictions_preserved(self) -> None:
        self._upload_txt(
            "sim_a.txt",
            "Sensor W1 monitors Turbine Alpha.\nDelta Robotics is located in Bengaluru.",
            append=False,
        )
        self._upload_txt(
            "sim_b.txt",
            "Sensor W2 monitors Turbine Beta.\nDelta Robotic is located in Chennai.\nDelta Robotics is located in Hyderabad.",
            append=True,
        )

        ug = self.client.get("/api/kg/unified", headers={"X-Workspace-Id": self.ws_id}).json()
        labels = {n["label"] for n in ug["nodes"]}
        # Similar names must NOT auto-merge silently!
        self.assertIn("Sensor W1", labels)
        self.assertIn("Sensor W2", labels)
        self.assertIn("Delta Robotics", labels)
        self.assertIn("Delta Robotic", labels)

        # Contradictory location across sim_a & sim_b must stay visible
        cd = self.client.get("/api/kg/cross-document", headers={"X-Workspace-Id": self.ws_id}).json()
        self.assertGreaterEqual(len(cd["conflicts"]), 1)

        # Possible uncertain matches must include pending candidates
        pending = [m for m in ug["possible_matches"] if m["status"] == "pending"]
        self.assertTrue(pending, "Expected pending uncertain candidate matches between similar names")

        # Test explicit rejection preserves separation
        m0 = pending[0]
        rej = self.client.post(
            "/api/kg/entity-match/reject",
            headers={"X-Workspace-Id": self.ws_id},
            json={"match_id": m0["match_id"]},
        )
        self.assertEqual(rej.status_code, 200)
        self.assertEqual(rej.json()["match"]["status"], "rejected")

        # Confirm Delta Robotics <-> Delta Robotic if present as pending candidate
        delta_match = next(
            (m for m in pending if "delta" in m["entity_a_key"] and "delta" in m["entity_b_key"]),
            None,
        )
        if delta_match:
            conf = self.client.post(
                "/api/kg/entity-match/confirm",
                headers={"X-Workspace-Id": self.ws_id},
                json={"match_id": delta_match["match_id"]},
            )
            self.assertEqual(conf.status_code, 200)
            self.assertTrue(conf.json()["success"])

    def test_multipage_pdf_and_ocr_image_click_to_source_coordinates(self) -> None:
        import pymupdf as fitz
        from PIL import Image, ImageDraw, ImageFont

        # Build genuine 2-page PDF in memory
        pdf_doc = fitz.open()
        p1 = pdf_doc.new_page(width=595, height=842)
        p1.insert_text((72, 100), "Orion Satellite uses Ion Thruster.", fontsize=14)
        p2 = pdf_doc.new_page(width=595, height=842)
        p2.insert_text((72, 140), "Ion Thruster is located in Propulsion Module.", fontsize=14)
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        up_pdf = self.client.post(
            "/api/upload",
            headers={"X-Workspace-Id": self.ws_id},
            files={"file": ("spacecraft.pdf", pdf_bytes, "application/pdf")},
            data={"append": "false", "enable_visual": "false", "enable_ocr": "false"},
        )
        self.assertEqual(up_pdf.status_code, 200)

        kb = self.client.get("/api/kb", headers={"X-Workspace-Id": self.ws_id}).json()
        p2_fact = next((f for f in kb["facts"] if "Propulsion Module" in f["object"]), None)
        self.assertIsNotNone(p2_fact)
        self.assertEqual(p2_fact["page_number"], 2)

        src_pdf = self.client.get(
            f"/api/documents/{p2_fact['doc_id']}/source",
            params={"fact_id": p2_fact["fact_id"]},
            headers={"X-Workspace-Id": self.ws_id},
        ).json()
        self.assertEqual(src_pdf["target"]["page_number"], 2)
        self.assertTrue(src_pdf["page_image_available"])
        self.assertTrue(src_pdf["target"]["pdf_highlight_rects"], "Expected PDF page highlight rects on page 2")

        png_resp = self.client.get(
            f"/api/documents/{p2_fact['doc_id']}/page/2",
            headers={"X-Workspace-Id": self.ws_id},
        )
        self.assertEqual(png_resp.status_code, 200)
        self.assertEqual(png_resp.headers["content-type"], "image/png")

        # Also test scanned PNG with OCR bbox coordinates
        img = Image.new("RGB", (920, 320), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 26)
        except Exception:
            font = ImageFont.load_default()
        draw.text((60, 110), "Kestrel Radar uses Antenna Array.", fill=(15, 23, 42), font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        up_img = self.client.post(
            "/api/upload",
            headers={"X-Workspace-Id": self.ws_id},
            files={"file": ("radar_scan.png", buf.getvalue(), "image/png")},
            data={"append": "true", "enable_visual": "true", "enable_ocr": "true"},
        )
        self.assertEqual(up_img.status_code, 200)

        kb2 = self.client.get("/api/kb", headers={"X-Workspace-Id": self.ws_id}).json()
        scan_fact = next((f for f in kb2["facts"] if "Antenna Array" in f["object"]), None)
        if scan_fact:
            src_img = self.client.get(
                f"/api/documents/{scan_fact['doc_id']}/source",
                params={"fact_id": scan_fact["fact_id"]},
                headers={"X-Workspace-Id": self.ws_id},
            ).json()
            self.assertEqual(src_img["target"]["page_number"], 1)
            self.assertTrue(src_img["page_image_available"])
            self.assertIsNotNone(src_img["target"]["bbox"])

        # Persistent workspace reload retains cross-doc KB & Entity IDs
        with tempfile.TemporaryDirectory() as tmpdir:
            st_dir = Path(tmpdir) / "store"
            mgr1 = WorkspaceManager(project_root=PROJECT_ROOT, storage_dir=st_dir)
            e1 = mgr1.get_entry("ws_persist_3d")
            raw_a = b"NodeAlpha controls NodeBeta."
            raw_b = b"NodeBeta is installed in NodeGamma."
            e1.pipeline.process_bytes(raw_a, "p_a.txt", append=False, enable_visual=False, enable_ocr=False)
            mgr1.record_ingestion("ws_persist_3d", "p_a.txt", "p_a.txt", raw_a, append=False, enable_visual=False, enable_ocr=False)
            e1.pipeline.process_bytes(raw_b, "p_b.txt", append=True, enable_visual=False, enable_ocr=False)
            mgr1.record_ingestion("ws_persist_3d", "p_b.txt", "p_b.txt", raw_b, append=True, enable_visual=False, enable_ocr=False)

            mgr2 = WorkspaceManager(project_root=PROJECT_ROOT, storage_dir=st_dir)
            e2 = mgr2.get_entry("ws_persist_3d")
            bfs_p = e2.pipeline.analytics.bfs_explore("NodeAlpha", "NodeGamma", max_depth=3)
            self.assertTrue(bfs_p["success"])
            self.assertTrue(bfs_p["is_cross_document"])


if __name__ == "__main__":
    unittest.main()
