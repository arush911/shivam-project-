"""FastAPI backend for the Hybrid Symbolic Document Question Answering System
with ResNet-18 Visual Document Understanding.
"""

from __future__ import annotations

import gc
import io
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.evaluation import EvaluationRunner
from app.knowledge_base import normalize_key
from app.ocr_extractor import get_ocr_extractor
from app.pipeline import SymbolicQAPipeline
from app.visual_document_classifier import detect_compute_device, get_visual_classifier
from app.workspace_manager import DEFAULT_WORKSPACE_ID, WorkspaceManager, sanitize_workspace_id

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATA_DIR = PROJECT_ROOT / "data"


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get(
        "CORS_ALLOWED_ORIGINS",
        "https://symbolic-dqa-production.up.railway.app,http://127.0.0.1:8097,http://localhost:8097",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(
    title="Hybrid Symbolic Document Question Answering System",
    description=(
        "Research-oriented Document Intelligence platform combining ResNet-18 visual layout "
        "classification (CUDA/CPU), deterministic rule extraction, Knowledge Graphs, forward/backward "
        "chaining, and BFS graph traversal (Zero NLP / Zero RAG)."
    ),
    version="2.0.0",
)

workspace_manager = WorkspaceManager(project_root=PROJECT_ROOT)
# Preserve module-level `pipeline` reference for backward-compatible direct imports/tests
pipeline = workspace_manager.default_pipeline

_EVAL_LOCK = threading.RLock()
_EVAL_CACHE: Optional[Dict[str, Any]] = None


def _resolve_workspace_id(request: Request) -> str:
    candidate = (
        request.headers.get("X-Workspace-Id")
        or request.query_params.get("workspace_id")
        or request.cookies.get("dqa_workspace_id")
    )
    return sanitize_workspace_id(candidate)


def _should_persist_workspace(ws_id: str) -> bool:
    if ws_id != DEFAULT_WORKSPACE_ID:
        return True
    return bool(os.environ.get("DQA_STORAGE_DIR", "").strip() or os.environ.get("DQA_PERSIST_DEFAULT", "").strip())


def _get_ws_entry(request: Request):
    return workspace_manager.get_entry(_resolve_workspace_id(request))


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.middleware("http")
async def add_cache_control_headers(request: Request, call_next):
    """Prevent stale browser caching of API telemetry or HTML entrypoints."""
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/api/") or path == "/":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    elif path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    ws_id = _resolve_workspace_id(request)
    if ws_id != DEFAULT_WORKSPACE_ID and path.startswith("/api/"):
        response.headers["X-Workspace-Id"] = ws_id
    return response


_cors_origins = _parse_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Workspace-Id", "Authorization"],
)


@app.exception_handler(Exception)
async def safe_unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log internal failures server-side and return a safe non-leaking JSON error."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "detail": "Internal server error while processing the document request.",
        },
    )


class QuestionRequest(BaseModel):
    question: str
    doc_id: Optional[str] = None


class SampleLoadRequest(BaseModel):
    variant: str = "university"  # "university" | "conflict" | "scanned"
    append: bool = False


class MatchActionRequest(BaseModel):
    match_id: str


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health_check(request: Request) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        kb_stats = entry.pipeline.kb.get_stats()
        ev_stats = entry.pipeline.evidence_repo.get_stats()
    return {
        "status": "ok",
        "system": "Hybrid Symbolic Document QA + ResNet-18 Visual Document Understanding",
        "nlp_or_rag_used": False,
        "workspace_id": entry.workspace_id,
        "storage": workspace_manager.stats(),
        "kb_stats": kb_stats,
        "evidence_stats": ev_stats,
        "device_info": detect_compute_device(),
    }


@app.get("/api/overview")
def get_overview(request: Request) -> Dict[str, Any]:
    vis_status = get_visual_classifier().get_status()
    entry = _get_ws_entry(request)
    with entry.lock:
        ws_pipe = entry.pipeline
        kb_stats = ws_pipe.kb.get_stats()
        ingested_count = sum(1 for d in ws_pipe.documents.values() if d.get("status") == "ingested")
        return {
            "workspace_id": entry.workspace_id,
            "ingested_documents": ingested_count,
            "total_document_records": len(ws_pipe.documents),
            "kb_facts": kb_stats["total_facts"],
            "extracted_facts": kb_stats["extracted_facts"],
            "inferred_facts": kb_stats["inferred_facts"],
            "entity_count": kb_stats["entity_count"],
            "conflict_count": kb_stats["conflict_count"],
            "evidence_stats": ws_pipe.evidence_repo.get_stats(),
            "visual_classifications_performed": ws_pipe.visual_classifications_performed,
            "questions_processed": ws_pipe.questions_processed,
            "reasoning_engine_status": "Ready (Forward + Backward + BFS)",
            "resnet_model_status": vis_status["model_status"],
            "resnet_architecture": vis_status["architecture"],
            "active_device": vis_status["device_info"]["device"],
            "device_name": vis_status["device_info"]["device_name"],
            "cuda_available": vis_status["device_info"]["cuda_available"],
            "recent_operations": ws_pipe.recent_operations,
        }


@app.post("/api/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    append: bool = Form(False),
    enable_visual: bool = Form(True),
    enable_ocr: bool = Form(True),
) -> JSONResponse:
    filename = file.filename or "uploaded.txt"
    raw_bytes = await file.read()
    entry = _get_ws_entry(request)

    def _run_upload() -> Dict[str, Any]:
        with entry.lock:
            result = entry.pipeline.process_bytes(raw_bytes, filename, append, enable_visual, enable_ocr)
            if result.get("success") and _should_persist_workspace(entry.workspace_id):
                doc_id = (result.get("ingestion") or {}).get("doc_id") or Path(filename).name
                workspace_manager.record_ingestion(
                    workspace_id=entry.workspace_id,
                    doc_id=doc_id,
                    filename=filename,
                    raw_bytes=raw_bytes,
                    append=append,
                    enable_visual=enable_visual,
                    enable_ocr=enable_ocr,
                )
            return result

    result = await run_in_threadpool(_run_upload)
    status_code = 200 if result["success"] else 400
    resp = JSONResponse(content=result, status_code=status_code)
    if entry.workspace_id != DEFAULT_WORKSPACE_ID:
        resp.set_cookie("dqa_workspace_id", entry.workspace_id, samesite="lax")
    return resp


@app.post("/api/load-sample")
async def load_sample_document(request: Request, req: SampleLoadRequest) -> Dict[str, Any]:
    if req.variant == "conflict":
        target = DATA_DIR / "sample_conflict_doc.txt"
        sample_filename = target.name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Sample document not found: {target.name}")
        raw_bytes = target.read_bytes()
    elif req.variant == "scanned":
        target = PROJECT_ROOT / "docs" / "sample_university_scanned.png"
        sample_filename = "sample_university_scanned.png"
        if target.exists():
            raw_bytes = target.read_bytes()
        else:
            profile_src = DATA_DIR / "sample_university_profile.txt"
            if not profile_src.exists():
                raise HTTPException(status_code=404, detail="Sample source profile missing.")
            raw_bytes = EvaluationRunner(project_root=PROJECT_ROOT)._build_scanned_benchmark_png(profile_src)
    else:
        target = DATA_DIR / "sample_university_profile.txt"
        sample_filename = target.name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Sample document not found: {target.name}")
        raw_bytes = target.read_bytes()

    entry = _get_ws_entry(request)

    def _run_sample() -> Dict[str, Any]:
        with entry.lock:
            result = entry.pipeline.process_bytes(
                raw_bytes=raw_bytes,
                filename=sample_filename,
                append=req.append,
                enable_visual=True,
                enable_ocr=True,
            )
            if result.get("success") and _should_persist_workspace(entry.workspace_id):
                doc_id = (result.get("ingestion") or {}).get("doc_id") or sample_filename
                workspace_manager.record_ingestion(
                    workspace_id=entry.workspace_id,
                    doc_id=doc_id,
                    filename=sample_filename,
                    raw_bytes=raw_bytes,
                    append=req.append,
                    enable_visual=True,
                    enable_ocr=True,
                )
            return result

    return await run_in_threadpool(_run_sample)


@app.get("/api/documents")
def list_documents(request: Request) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    docs = []
    with entry.lock:
        for _, info in entry.pipeline.documents.items():
            summary = dict(info)
            # Keep payload tidy; full segments available via /api/documents/{doc_id}
            summary.pop("segments", None)
            docs.append(summary)
    return {"documents": docs, "count": len(docs), "workspace_id": entry.workspace_id}


@app.get("/api/documents/{doc_id}")
def get_document_detail(request: Request, doc_id: str) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        if doc_id not in entry.pipeline.documents:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return entry.pipeline.documents[doc_id]


@app.get("/api/documents/{doc_id}/source")
def get_document_source_navigation(
    request: Request,
    doc_id: str,
    segment_id: Optional[str] = Query(None),
    fact_id: Optional[str] = Query(None),
    unit_id: Optional[str] = Query(None),
    page_number: Optional[int] = Query(None),
    char_start: Optional[int] = Query(None),
    char_end: Optional[int] = Query(None),
) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        payload = entry.pipeline.analytics.get_source_navigation_payload(
            doc_id=doc_id,
            segment_id=segment_id,
            fact_id=fact_id,
            unit_id=unit_id,
            page_number=page_number,
            char_start=char_start,
            char_end=char_end,
        )
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return payload


@app.get("/api/documents/{doc_id}/page/{page_num}")
def render_document_page_image(request: Request, doc_id: str, page_num: int) -> Response:
    entry = _get_ws_entry(request)
    with entry.lock:
        doc_info = entry.pipeline.documents.get(doc_id)
        if not doc_info:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        raw_bytes = entry.pipeline.get_raw_document_bytes(doc_id)
        file_type = str(doc_info.get("file_type", "")).lower()

    if not raw_bytes:
        raise HTTPException(status_code=404, detail=f"Original binary bytes unavailable for '{doc_id}'.")

    if file_type == ".pdf":
        try:
            import pymupdf as fitz

            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            if len(doc) == 0:
                doc.close()
                raise HTTPException(status_code=400, detail="PDF has 0 pages.")
            idx = max(0, min(len(doc) - 1, int(page_num) - 1))
            pix = doc[idx].get_pixmap(dpi=150)
            png_bytes = pix.tobytes("png")
            pw, ph = pix.width, pix.height
            doc.close()
            return Response(
                content=png_bytes,
                media_type="image/png",
                headers={"X-Page-Width": str(pw), "X-Page-Height": str(ph)},
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not render PDF page: {exc}")

    if file_type in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb = img.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                return Response(
                    content=buf.getvalue(),
                    media_type="image/png",
                    headers={"X-Page-Width": str(rgb.width), "X-Page-Height": str(rgb.height)},
                )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not render image document: {exc}")

    raise HTTPException(status_code=404, detail="Visual page rendering applies to PDF and image documents.")


@app.delete("/api/documents/{doc_id}")
def delete_document(request: Request, doc_id: str) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        ok = entry.pipeline.delete_document(doc_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        if _should_persist_workspace(entry.workspace_id):
            workspace_manager.record_deletion(entry.workspace_id, doc_id)
        return {
            "deleted": True,
            "doc_id": doc_id,
            "workspace_id": entry.workspace_id,
            "kb_stats": entry.pipeline.kb.get_stats(),
            "evidence_stats": entry.pipeline.evidence_repo.get_stats(),
        }


@app.get("/api/evidence")
def get_evidence_repository(
    request: Request,
    doc_id: Optional[str] = Query(None, description="Filter evidence units by document ID"),
    unit_type: Optional[str] = Query(None, description="Filter by unit_type (sentence, heading, list_item, table_row, key_value, paragraph)"),
    limit: int = Query(200, ge=1, le=2000),
) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.get_evidence_overview(doc_id=doc_id, unit_type=unit_type, limit=limit)


@app.get("/api/search")
def search_document_evidence(
    request: Request,
    q: str = Query(..., description="User question or lexical search query"),
    doc_id: Optional[str] = Query(None, description="Optional document ID scope"),
    top_k: int = Query(8, ge=1, le=50),
) -> Dict[str, Any]:
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Search query must not be empty.")
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.search_evidence(q, doc_id=doc_id, top_k=top_k)


@app.get("/api/kb")
def get_knowledge_base(
    request: Request,
    fact_type: Optional[str] = Query(None, description="Filter by extracted or inferred"),
    predicate: Optional[str] = Query(None, description="Filter by predicate"),
    entity: Optional[str] = Query(None, description="Filter facts involving entity substring"),
    doc_id: Optional[str] = Query(None, description="Filter facts by source document ID"),
) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        ws_pipe = entry.pipeline
        facts = ws_pipe.kb.get_all_facts(fact_type=fact_type if fact_type in {"extracted", "inferred"} else None)
        if predicate:
            p_norm = normalize_key(predicate)
            facts = [f for f in facts if f.predicate == p_norm]
        if entity:
            e_norm = normalize_key(entity)
            facts = [
                f
                for f in facts
                if e_norm in normalize_key(f.subject) or e_norm in normalize_key(f.object)
            ]
        if doc_id and doc_id != "all":
            facts = [f for f in facts if doc_id in f.doc_id]

        return {
            "workspace_id": entry.workspace_id,
            "stats": ws_pipe.kb.get_stats(),
            "entities": ws_pipe.kb.get_all_entities(),
            "facts": [f.to_dict() for f in facts],
            "conflicts": [c.to_dict() for c in ws_pipe.kb.conflicts.values()],
            "last_ingestion": ws_pipe.last_ingestion.to_dict() if ws_pipe.last_ingestion else None,
        }


@app.get("/api/kb/search")
def search_knowledge_base(request: Request, q: str = Query("", description="Entity or triple substring query")) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        ws_pipe = entry.pipeline
        matched_entities = ws_pipe.kb.search_entities(q)
        q_norm = normalize_key(q)
        matched_facts = [
            f.to_dict()
            for f in ws_pipe.kb.get_all_facts()
            if not q_norm
            or q_norm in normalize_key(f.subject)
            or q_norm in normalize_key(f.predicate)
            or q_norm in normalize_key(f.object)
        ]
        return {
            "query": q,
            "entities": matched_entities,
            "facts": matched_facts,
        }


@app.get("/api/kb/graph")
def get_knowledge_graph(request: Request) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.kb.to_graph_data()


@app.get("/api/kg/unified")
def get_unified_knowledge_graph(
    request: Request,
    doc_id: Optional[str] = Query(None),
    entity_type: Optional[str] = Query(None),
    predicate: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    max_nodes: int = Query(120, ge=10, le=500),
    include_possible_matches: bool = Query(True),
) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.analytics.get_unified_graph(
            doc_id=doc_id,
            entity_type=entity_type,
            predicate=predicate,
            search=search,
            max_nodes=max_nodes,
            include_possible_matches=include_possible_matches,
        )


@app.get("/api/kg/path")
def explore_kg_path(
    request: Request,
    source: str = Query(..., description="Source entity ID or name"),
    target: Optional[str] = Query(None, description="Optional target entity ID or name"),
    max_depth: int = Query(4, ge=1, le=6),
) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.analytics.bfs_explore(source=source, target=target, max_depth=max_depth)


@app.get("/api/kg/cross-document")
def get_cross_document_intelligence(request: Request) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.analytics.get_cross_document_intelligence()


@app.get("/api/kg/integrity")
def get_kg_integrity_report(request: Request) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.analytics.get_graph_integrity_report()


@app.get("/api/kg/entity/{entity_ref:path}")
def get_kg_entity_profile(request: Request, entity_ref: str) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        prof = entry.pipeline.analytics.get_entity_profile(entity_ref)
        if prof is None:
            raise HTTPException(status_code=404, detail=f"Entity '{entity_ref}' not found in Knowledge Graph.")
        return prof


@app.post("/api/kg/entity-match/confirm")
def confirm_kg_entity_match(request: Request, req: MatchActionRequest) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        res = entry.pipeline.kb.confirm_entity_match(req.match_id)
        if not res.get("success"):
            raise HTTPException(status_code=404, detail=res.get("error", "Match confirmation failed."))
        if entry.pipeline.kb.facts:
            entry.pipeline.engine.recompute_inferences()
        if _should_persist_workspace(entry.workspace_id):
            workspace_manager.record_match_action(entry.workspace_id, "confirm", req.match_id)
        entry.pipeline._log_op("Entity Match Confirmed", f"Merged candidate {req.match_id}: {res.get('merged_from')} -> {res.get('merged_into')}", status="ok")
        return res


@app.post("/api/kg/entity-match/reject")
def reject_kg_entity_match(request: Request, req: MatchActionRequest) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        res = entry.pipeline.kb.reject_entity_match(req.match_id)
        if not res.get("success"):
            raise HTTPException(status_code=404, detail=res.get("error", "Match rejection failed."))
        if _should_persist_workspace(entry.workspace_id):
            workspace_manager.record_match_action(entry.workspace_id, "reject", req.match_id)
        entry.pipeline._log_op("Entity Match Rejected", f"Marked candidate {req.match_id} as distinct entities.", status="warn")
        return res


@app.get("/api/kb/export")
def export_knowledge_base(request: Request) -> JSONResponse:
    entry = _get_ws_entry(request)
    with entry.lock:
        payload = entry.pipeline.kb.to_dict()
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": 'attachment; filename="knowledge_base.json"'},
    )


@app.post("/api/ask")
def ask_question(request: Request, req: QuestionRequest) -> Dict[str, Any]:
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Question text must not be empty.")
    entry = _get_ws_entry(request)
    with entry.lock:
        answer = entry.pipeline.ask(req.question, doc_id=req.doc_id)
        return answer.to_dict()


@app.get("/api/ask/suggestions")
def get_ask_suggestions(
    request: Request,
    doc_id: Optional[str] = Query(None, description="Optional document ID filter"),
) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.get_suggested_questions(doc_id=doc_id)


@app.get("/api/reasoning/explorer")
def get_reasoning_explorer(request: Request) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.get_reasoning_explorer_data()


@app.get("/api/device")
def get_device_info() -> Dict[str, Any]:
    return detect_compute_device()


@app.get("/api/visual/status")
def get_visual_status() -> Dict[str, Any]:
    return get_visual_classifier().get_status()


@app.post("/api/visual/classify")
async def classify_visual_document(
    request: Request,
    file: UploadFile = File(...),
    segment_regions: bool = Form(True),
) -> JSONResponse:
    """Run ResNet-18 visual classification on an uploaded document image or first PDF page."""
    filename = file.filename or "document.png"
    ext = Path(filename).suffix.lower()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    entry = _get_ws_entry(request)

    def _run_classify() -> Dict[str, Any]:
        classifier = get_visual_classifier()
        pages_out = []

        if ext == ".pdf":
            try:
                import pymupdf as fitz

                doc = fitz.open(stream=raw_bytes, filetype="pdf")
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Could not open PDF for visual analysis: {exc}")
            if len(doc) == 0:
                doc.close()
                raise HTTPException(status_code=400, detail="PDF has 0 pages.")
            try:
                for p_idx in range(min(3, len(doc))):
                    pix = doc[p_idx].get_pixmap(dpi=140)
                    pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    if segment_regions:
                        res = classifier.classify_page_and_regions(
                            pil_img, doc_id=filename, page_number=p_idx + 1, max_regions=10, include_previews=True
                        )
                    else:
                        single = classifier.classify_image(
                            pil_img, region_id=f"{filename}#page{p_idx+1}_full", page_number=p_idx + 1, include_preview=True
                        ).to_dict()
                        res = {
                            "doc_id": filename,
                            "page_number": p_idx + 1,
                            "region_count": 1,
                            "class_summary": {single["predicted_class"]: 1},
                            "total_inference_ms": single["inference_time_ms"],
                            "device_used": single["device_used"],
                            "model_status": classifier.model_status,
                            "annotated_page_data_url": single["preview_data_url"],
                            "regions": [single],
                        }
                    pages_out.append(res)
            finally:
                doc.close()
        elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    pil_img = img.convert("RGB")
            except (UnidentifiedImageError, Exception) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}")

            if segment_regions:
                res = classifier.classify_page_and_regions(
                    pil_img, doc_id=filename, page_number=1, max_regions=12, include_previews=True
                )
            else:
                single = classifier.classify_image(
                    pil_img, region_id=f"{filename}#full", page_number=1, include_preview=True
                ).to_dict()
                res = {
                    "doc_id": filename,
                    "page_number": 1,
                    "region_count": 1,
                    "class_summary": {single["predicted_class"]: 1},
                    "total_inference_ms": single["inference_time_ms"],
                    "device_used": single["device_used"],
                    "model_status": classifier.model_status,
                    "annotated_page_data_url": single["preview_data_url"],
                    "regions": [single],
                }
            pages_out.append(res)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Visual classification requires an image (.png/.jpg/.bmp/.tiff) or .pdf file, got '{ext}'.",
            )

        total_regions = sum(p["region_count"] for p in pages_out)
        with entry.lock:
            entry.pipeline.visual_classifications_performed += total_regions
            entry.pipeline._log_op(
                "Visual Classification",
                f"ResNet-18 classified {total_regions} region(s) in '{filename}' on {classifier.device_info['device']}.",
            )
        return {
            "filename": filename,
            "model_status": classifier.model_status,
            "device_used": classifier.device_info["device"],
            "device_name": classifier.device_info["device_name"],
            "pages": pages_out,
        }

    payload = await run_in_threadpool(_run_classify)
    return JSONResponse(content=payload)


@app.get("/api/visual/results")
def get_visual_results(request: Request, doc_id: Optional[str] = Query(None)) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    results = []
    with entry.lock:
        for did, doc_info in entry.pipeline.documents.items():
            if doc_id and did != doc_id:
                continue
            if doc_info.get("visual_pages"):
                results.append(
                    {
                        "doc_id": did,
                        "filename": doc_info["filename"],
                        "visual_summary": doc_info.get("visual_summary", {}),
                        "pages": doc_info.get("visual_pages", []),
                    }
                )
    return {"documents_with_visual_analysis": results, "count": len(results)}


@app.get("/api/visual/evaluation")
def get_visual_evaluation() -> Dict[str, Any]:
    return EvaluationRunner(project_root=PROJECT_ROOT).load_experiment_b()


@app.get("/api/evaluate")
@app.post("/api/evaluate")
async def run_evaluation(force: bool = Query(False, description="Force fresh recomputation of Experiments A, B, and C")) -> Dict[str, Any]:
    def _run_or_load_eval() -> Dict[str, Any]:
        global _EVAL_CACHE
        cache_file = workspace_manager.storage_dir / "eval_cache.json"
        with _EVAL_LOCK:
            if not force and _EVAL_CACHE is not None:
                return _EVAL_CACHE
            if not force and cache_file.exists():
                try:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    if isinstance(cached, dict) and cached.get("metrics"):
                        _EVAL_CACHE = cached
                        return cached
                except Exception:
                    pass

            runner = EvaluationRunner(project_root=PROJECT_ROOT)
            result = runner.run()
            _EVAL_CACHE = result
            try:
                from app.workspace_manager import _atomic_write_json

                _atomic_write_json(cache_file, result)
            except Exception:
                pass
            gc.collect()
            return result

    return await run_in_threadpool(_run_or_load_eval)


@app.get("/api/transparency")
def get_transparency(request: Request) -> Dict[str, Any]:
    entry = _get_ws_entry(request)
    with entry.lock:
        return entry.pipeline.get_transparency_metadata()


@app.get("/api/system-info")
def get_system_info(request: Request) -> Dict[str, Any]:
    vis = get_visual_classifier().get_status()
    manifest_path = DATA_DIR / "doclaynet_regions" / "manifest.json"
    dataset_manifest = (
        None if not manifest_path.exists() else json.loads(manifest_path.read_text(encoding="utf-8"))
    )
    entry = _get_ws_entry(request)
    with entry.lock:
        transparency = entry.pipeline.get_transparency_metadata()
    return {
        "system_name": "Hybrid Symbolic Document Question Answering System",
        "version": "2.0.0",
        "workspace_id": entry.workspace_id,
        "device_info": vis["device_info"],
        "resnet_status": vis,
        "ocr_available": get_ocr_extractor().is_available(),
        "ocr_engine": "RapidOCR (ONNX PP-OCR, zero NLP/LLM)",
        "dataset_manifest": dataset_manifest,
        "transparency": transparency,
    }
