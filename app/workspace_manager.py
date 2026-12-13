"""Thread-safe per-workspace session management and atomic disk persistence.

Provides isolated `SymbolicQAPipeline` instances keyed by sanitized workspace IDs
(e.g. `X-Workspace-Id` header or `dqa_workspace_id` cookie), backed by persistent
storage on disk (`DQA_STORAGE_DIR` / Railway `/app/storage` volume) so uploaded
documents survive container restarts without cross-device interference.

No NLP, RAG, LLM, or vector-database dependencies are introduced.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.pipeline import SymbolicQAPipeline

DEFAULT_WORKSPACE_ID = "default"
_VALID_WS_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_workspace_id(raw_id: Optional[str]) -> str:
    """Return a filesystem-safe workspace identifier, defaulting to `default`."""
    if not raw_id:
        return DEFAULT_WORKSPACE_ID
    cleaned = _VALID_WS_RE.sub("", raw_id.strip())[:64]
    return cleaned or DEFAULT_WORKSPACE_ID


def resolve_storage_dir(project_root: Path) -> Path:
    """Resolve persistent storage directory cleanly across local and Railway deployments."""
    env_dir = os.environ.get("DQA_STORAGE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    railway_volume = Path("/app/storage")
    if railway_volume.exists() and railway_volume.is_dir():
        return railway_volume
    return project_root / "storage"


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes atomically using a temporary file + os.replace in target directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target_path.parent), prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target_path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def _atomic_write_json(target_path: Path, payload: Dict[str, Any]) -> None:
    """Serialize JSON atomically to disk with UTF-8 encoding."""
    encoded = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    _atomic_write_bytes(target_path, encoded)


@dataclass
class WorkspaceEntry:
    """In-memory handle combining a workspace's pipeline and re-entrant lock."""

    workspace_id: str
    pipeline: SymbolicQAPipeline
    lock: threading.RLock = field(default_factory=threading.RLock)


class WorkspaceManager:
    """Bounded LRU + disk-persistent manager for multi-device SymbolicQAPipeline sessions."""

    def __init__(
        self,
        project_root: Path,
        storage_dir: Optional[Path] = None,
        max_cached_workspaces: int = 8,
        seed_default_sample: bool = True,
    ) -> None:
        self.project_root = Path(project_root)
        self.data_dir = self.project_root / "data"
        self.storage_dir = Path(storage_dir) if storage_dir else resolve_storage_dir(self.project_root)
        self.workspaces_dir = self.storage_dir / "workspaces"
        self.max_cached_workspaces = max(2, int(max_cached_workspaces))
        self.seed_default_sample = seed_default_sample

        self._global_lock = threading.RLock()
        self._cache: OrderedDict[str, WorkspaceEntry] = OrderedDict()

        # Ensure storage directory tree exists when writable
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)

        # Pin `default` workspace in memory so existing direct `app.main.pipeline` imports stay valid
        self.default_entry = self._load_or_create_unlocked(DEFAULT_WORKSPACE_ID, persist_initial=False)

    @property
    def default_pipeline(self) -> SymbolicQAPipeline:
        return self.default_entry.pipeline

    def check_storage_writable(self) -> bool:
        """Verify persistent storage volume accepts atomic create/delete operations."""
        probe = self.workspaces_dir / ".health_probe"
        try:
            self.workspaces_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(probe, b"ok")
            probe.unlink(missing_ok=True)
            return True
        except Exception:
            return False

    def _ws_dir(self, workspace_id: str) -> Path:
        return self.workspaces_dir / sanitize_workspace_id(workspace_id)

    def _manifest_path(self, workspace_id: str) -> Path:
        return self._ws_dir(workspace_id) / "manifest.json"

    def _seed_sample_pipeline(self, pipeline: SymbolicQAPipeline) -> None:
        default_sample = self.data_dir / "sample_university_profile.txt"
        if default_sample.exists():
            pipeline.process_file(default_sample, append=False)

    def _restore_from_manifest(self, workspace_id: str, pipeline: SymbolicQAPipeline) -> bool:
        manifest_path = self._manifest_path(workspace_id)
        if not manifest_path.exists():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return False

        docs = manifest.get("documents") or []
        if not docs:
            # Explicit empty collection preserved across restarts
            return True

        ws_dir = self._ws_dir(workspace_id)
        loaded_any = False
        for idx, rec in enumerate(docs):
            rel_path = rec.get("stored_rel_path", "")
            file_path = ws_dir / rel_path if rel_path else None
            if not file_path or not file_path.exists():
                continue
            raw_bytes = file_path.read_bytes()
            filename = rec.get("filename") or file_path.name
            res = pipeline.process_bytes(
                raw_bytes=raw_bytes,
                filename=filename,
                append=(idx > 0 and loaded_any),
                enable_visual=bool(rec.get("enable_visual", True)),
                enable_ocr=bool(rec.get("enable_ocr", True)),
            )
            if res.get("success"):
                loaded_any = True
        for act in manifest.get("match_actions", []):
            action = act.get("action")
            mid = act.get("match_id")
            if action == "confirm" and mid:
                pipeline.kb.confirm_entity_match(mid)
            elif action == "reject" and mid:
                pipeline.kb.reject_entity_match(mid)
        return loaded_any

    def _load_or_create_unlocked(self, workspace_id: str, persist_initial: bool = False) -> WorkspaceEntry:
        ws_id = sanitize_workspace_id(workspace_id)
        if ws_id in self._cache:
            self._cache.move_to_end(ws_id)
            return self._cache[ws_id]

        pipe = SymbolicQAPipeline()
        restored = self._restore_from_manifest(ws_id, pipe)
        if not restored and self.seed_default_sample:
            self._seed_sample_pipeline(pipe)
            if persist_initial:
                self._persist_sample_manifest_unlocked(ws_id)

        entry = WorkspaceEntry(workspace_id=ws_id, pipeline=pipe)
        self._cache[ws_id] = entry
        self._evict_if_needed_unlocked()
        return entry

    def _evict_if_needed_unlocked(self) -> None:
        evicted = False
        while len(self._cache) > self.max_cached_workspaces:
            victim_id: Optional[str] = None
            for candidate_id in self._cache.keys():
                if candidate_id != DEFAULT_WORKSPACE_ID:
                    victim_id = candidate_id
                    break
            if victim_id is None:
                break
            entry = self._cache.pop(victim_id)
            del entry
            evicted = True
        if evicted:
            gc.collect()

    def get_entry(self, workspace_id: Optional[str]) -> WorkspaceEntry:
        """Fetch or restore the isolated WorkspaceEntry for `workspace_id`."""
        ws_id = sanitize_workspace_id(workspace_id)
        with self._global_lock:
            return self._load_or_create_unlocked(ws_id, persist_initial=False)

    def _read_manifest_unlocked(self, ws_id: str) -> Dict[str, Any]:
        m_path = self._manifest_path(ws_id)
        if m_path.exists():
            try:
                return json.loads(m_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"workspace_id": ws_id, "documents": []}

    def _persist_sample_manifest_unlocked(self, ws_id: str) -> None:
        default_sample = self.data_dir / "sample_university_profile.txt"
        if not default_sample.exists():
            return
        self.record_ingestion(
            workspace_id=ws_id,
            doc_id=default_sample.name,
            filename=default_sample.name,
            raw_bytes=default_sample.read_bytes(),
            append=False,
            enable_visual=True,
            enable_ocr=True,
        )

    def record_ingestion(
        self,
        workspace_id: str,
        doc_id: str,
        filename: str,
        raw_bytes: bytes,
        append: bool,
        enable_visual: bool,
        enable_ocr: bool,
    ) -> None:
        """Persist an uploaded/sample document file and update workspace manifest atomically."""
        ws_id = sanitize_workspace_id(workspace_id)
        with self._global_lock:
            ws_dir = self._ws_dir(ws_id)
            files_dir = ws_dir / "files"
            if not append and files_dir.exists():
                shutil.rmtree(files_dir, ignore_errors=True)
            files_dir.mkdir(parents=True, exist_ok=True)

            safe_name = Path(filename or doc_id).name
            safe_name = re.sub(r"[^a-zA-Z0-9._ -]+", "_", safe_name) or "document.txt"
            target_file = files_dir / safe_name
            _atomic_write_bytes(target_file, raw_bytes)

            manifest = {"workspace_id": ws_id, "documents": []} if not append else self._read_manifest_unlocked(ws_id)
            docs = [d for d in manifest.get("documents", []) if d.get("doc_id") != doc_id]
            docs.append(
                {
                    "doc_id": doc_id,
                    "filename": filename,
                    "stored_rel_path": f"files/{safe_name}",
                    "enable_visual": bool(enable_visual),
                    "enable_ocr": bool(enable_ocr),
                    "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
            )
            manifest["workspace_id"] = ws_id
            manifest["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            manifest["documents"] = docs
            _atomic_write_json(self._manifest_path(ws_id), manifest)

    def record_deletion(self, workspace_id: str, doc_id: str) -> None:
        """Remove deleted document artifact and update workspace manifest atomically."""
        ws_id = sanitize_workspace_id(workspace_id)
        with self._global_lock:
            ws_dir = self._ws_dir(ws_id)
            manifest = self._read_manifest_unlocked(ws_id)
            docs = manifest.get("documents", [])
            remaining = []
            for rec in docs:
                if rec.get("doc_id") == doc_id:
                    rel = rec.get("stored_rel_path")
                    if rel:
                        victim = ws_dir / rel
                        if victim.exists():
                            try:
                                victim.unlink()
                            except OSError:
                                pass
                else:
                    remaining.append(rec)
            manifest["workspace_id"] = ws_id
            manifest["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            manifest["documents"] = remaining
            _atomic_write_json(self._manifest_path(ws_id), manifest)

    def record_match_action(self, workspace_id: str, action: str, match_id: str) -> None:
        """Persist explicit entity-match confirm/reject decisions to workspace manifest."""
        ws_id = sanitize_workspace_id(workspace_id)
        with self._global_lock:
            manifest = self._read_manifest_unlocked(ws_id)
            actions = list(manifest.get("match_actions", []))
            actions.append({"action": action, "match_id": match_id})
            manifest["match_actions"] = actions
            manifest["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            _atomic_write_json(self._manifest_path(ws_id), manifest)

    def stats(self) -> Dict[str, Any]:
        """Return safe non-sensitive storage and workspace cache telemetry."""
        with self._global_lock:
            persisted_count = 0
            try:
                if self.workspaces_dir.exists():
                    persisted_count = sum(1 for p in self.workspaces_dir.iterdir() if p.is_dir())
            except OSError:
                persisted_count = 0
            return {
                "storage_dir": str(self.storage_dir),
                "storage_writable": self.check_storage_writable(),
                "cached_workspaces": len(self._cache),
                "max_cached_workspaces": self.max_cached_workspaces,
                "persisted_workspaces": persisted_count,
            }
