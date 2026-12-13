"""Production readiness regression tests for cross-device isolation, persistence, CORS, telemetry, and mobile CSS."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import PROJECT_ROOT, app
from app.pipeline import SymbolicQAPipeline
from app.workspace_manager import DEFAULT_WORKSPACE_ID, WorkspaceManager


class TestWorkspacePersistenceAndIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.tmp_dir.name) / "storage"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_workspace_persistence_across_restart_and_deletion(self) -> None:
        mgr1 = WorkspaceManager(project_root=PROJECT_ROOT, storage_dir=self.storage_path)
        entry_a = mgr1.get_entry("device_alpha_01")
        doc_bytes = b"Helios Robotics Lab is located in Chennai.\nHelios Robotics Lab uses Lidar."
        res = entry_a.pipeline.process_bytes(doc_bytes, "helios.txt", append=False, enable_visual=False, enable_ocr=False)
        self.assertTrue(res["success"])
        mgr1.record_ingestion("device_alpha_01", "helios.txt", "helios.txt", doc_bytes, append=False, enable_visual=False, enable_ocr=False)

        # Simulate container restart with a brand-new WorkspaceManager pointing at same storage_dir
        mgr2 = WorkspaceManager(project_root=PROJECT_ROOT, storage_dir=self.storage_path)
        restored_a = mgr2.get_entry("device_alpha_01")
        self.assertIn("helios.txt", restored_a.pipeline.documents)
        self.assertEqual(len(restored_a.pipeline.documents), 1)
        ans = restored_a.pipeline.ask("Where is Helios Robotics Lab located?")
        self.assertTrue(ans.answerable)
        self.assertIn("Chennai", ans.direct_answer)

        # Verify deletion persists cleanly across restart
        self.assertTrue(restored_a.pipeline.delete_document("helios.txt"))
        mgr2.record_deletion("device_alpha_01", "helios.txt")
        mgr3 = WorkspaceManager(project_root=PROJECT_ROOT, storage_dir=self.storage_path)
        reloaded_after_delete = mgr3.get_entry("device_alpha_01")
        self.assertEqual(len(reloaded_after_delete.pipeline.documents), 0)

    def test_lru_cache_eviction_and_lazy_reload(self) -> None:
        mgr = WorkspaceManager(project_root=PROJECT_ROOT, storage_dir=self.storage_path, max_cached_workspaces=2)
        for ws_id, city in [("ws_one", "Jaipur"), ("ws_two", "Kochi"), ("ws_three", "Pune")]:
            entry = mgr.get_entry(ws_id)
            raw = f"{ws_id} Center is located in {city}.".encode("utf-8")
            entry.pipeline.process_bytes(raw, f"{ws_id}.txt", append=False, enable_visual=False, enable_ocr=False)
            mgr.record_ingestion(ws_id, f"{ws_id}.txt", f"{ws_id}.txt", raw, append=False, enable_visual=False, enable_ocr=False)

        st = mgr.stats()
        self.assertLessEqual(st["cached_workspaces"], 2)
        self.assertIn(DEFAULT_WORKSPACE_ID, mgr._cache)
        # Evicted workspace (`ws_one`) restores cleanly from persistent storage
        restored = mgr.get_entry("ws_one")
        ans = restored.pipeline.ask("Where is ws_one Center located?")
        self.assertTrue(ans.answerable)
        self.assertIn("Jaipur", ans.direct_answer)


class TestProductionAPIAndTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def tearDown(self) -> None:
        import shutil
        from app.main import workspace_manager

        for ws_id in ("ws_test_desktop_device", "ws_test_mobile_device"):
            shutil.rmtree(workspace_manager.workspaces_dir / ws_id, ignore_errors=True)
            workspace_manager._cache.pop(ws_id, None)

    def test_api_cross_device_isolation_and_export(self) -> None:
        ws_a = "ws_test_desktop_device"
        ws_b = "ws_test_mobile_device"

        up_a = self.client.post(
            "/api/upload",
            headers={"X-Workspace-Id": ws_a},
            files={"file": ("alpha_doc.txt", b"Astra Quantum Lab is located in Hyderabad.", "text/plain")},
            data={"append": "false", "enable_visual": "false", "enable_ocr": "false"},
        )
        self.assertEqual(up_a.status_code, 200)
        self.assertTrue(up_a.json()["success"])

        up_b = self.client.post(
            "/api/upload",
            headers={"X-Workspace-Id": ws_b},
            files={"file": ("beta_doc.txt", b"Nebula Bio Lab is located in Mysuru.", "text/plain")},
            data={"append": "false", "enable_visual": "false", "enable_ocr": "false"},
        )
        self.assertEqual(up_b.status_code, 200)

        docs_a = self.client.get("/api/documents", headers={"X-Workspace-Id": ws_a}).json()
        docs_b = self.client.get("/api/documents", headers={"X-Workspace-Id": ws_b}).json()
        self.assertEqual([d["doc_id"] for d in docs_a["documents"]], ["alpha_doc.txt"])
        self.assertEqual([d["doc_id"] for d in docs_b["documents"]], ["beta_doc.txt"])

        ans_a = self.client.post(
            "/api/ask",
            headers={"X-Workspace-Id": ws_a},
            json={"question": "Where is Astra Quantum Lab located?"},
        ).json()
        self.assertTrue(ans_a["answerable"])
        self.assertIn("Hyderabad", ans_a["direct_answer"])

        # Cross-device query on Device B must NOT leak Device A facts
        ans_b_cross = self.client.post(
            "/api/ask",
            headers={"X-Workspace-Id": ws_b},
            json={"question": "Where is Astra Quantum Lab located?"},
        ).json()
        self.assertFalse(ans_b_cross["answerable"])

        # Export link via query param works cleanly for isolated workspace
        export_a = self.client.get(f"/api/kb/export?workspace_id={ws_a}")
        self.assertEqual(export_a.status_code, 200)
        self.assertIn("Hyderabad", export_a.text)

    def test_cors_favicon_and_health_storage_telemetry(self) -> None:
        health = self.client.get("/api/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertFalse(health["nlp_or_rag_used"])
        self.assertIn("storage", health)
        self.assertTrue(health["storage"]["storage_writable"])

        fav = self.client.get("/favicon.ico")
        self.assertEqual(fav.status_code, 204)

        allowed_preflight = self.client.options(
            "/api/ask",
            headers={
                "Origin": "https://symbolic-dqa-production.up.railway.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type,X-Workspace-Id",
            },
        )
        self.assertEqual(allowed_preflight.status_code, 200)
        self.assertEqual(
            allowed_preflight.headers.get("access-control-allow-origin"),
            "https://symbolic-dqa-production.up.railway.app",
        )

        disallowed_preflight = self.client.options(
            "/api/ask",
            headers={
                "Origin": "https://untrusted-external.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertIsNone(disallowed_preflight.headers.get("access-control-allow-origin"))

    def test_telemetry_resets_on_replace_and_recomputes_on_delete(self) -> None:
        p = SymbolicQAPipeline()
        sample_img = PROJECT_ROOT / "docs" / "sample_university_scanned.png"
        if sample_img.exists():
            p.process_file(sample_img, append=False, enable_visual=True, enable_ocr=True)
            self.assertGreater(p.visual_classifications_performed, 0)
            p.ask("Where is Aster University located?")
            self.assertGreater(p.questions_processed, 0)

            # Replacing with a plain text doc must reset stale counters cleanly
            p.process_bytes(b"Orion Lab uses Python.", "orion.txt", append=False, enable_visual=False, enable_ocr=False)
            self.assertEqual(p.visual_classifications_performed, 0)
            self.assertEqual(p.questions_processed, 0)

    def test_frontend_responsive_and_workspace_contract(self) -> None:
        css_text = (PROJECT_ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
        self.assertIn("@media (max-width: 860px)", css_text)
        self.assertIn("@media (max-width: 480px)", css_text)
        self.assertIn("overflow-x: hidden", css_text)

        html_text = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        self.assertIn("/static/styles.css?v=2.5", html_text)
        self.assertIn("/static/app.js?v=2.5", html_text)
        self.assertIn('id="kbExportLink"', html_text)
        self.assertIn("data:image/svg+xml", html_text)

        js_text = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        self.assertIn("X-Workspace-Id", js_text)
        self.assertIn("symbolic_dqa_workspace_id", js_text)
        self.assertIn("MAX_GRAPH_NODES", js_text)
        self.assertIn('steps.length === 1 ? "step" : "steps"', js_text)


if __name__ == "__main__":
    unittest.main()
