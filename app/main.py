"""FastAPI backend for the Hybrid Symbolic Document Question Answering System
with ResNet-18 Visual Document Understanding.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATA_DIR = PROJECT_ROOT / "data"

app = FastAPI(
    title="Hybrid Symbolic Document Question Answering System",
    description=(
        "Research-oriented Document Intelligence platform combining ResNet-18 visual layout "
        "classification (CUDA/CPU), deterministic rule extraction, Knowledge Graphs, forward/backward "
        "chaining, and BFS graph traversal (Zero NLP / Zero RAG)."
    ),
    version="2.0.0",
)

pipeline = SymbolicQAPipeline()
_default_sample = DATA_DIR / "sample_university_profile.txt"
if _default_sample.exists():
    pipeline.process_file(_default_sample, append=False)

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
    return response


class QuestionRequest(BaseModel):
    question: str
    doc_id: Optional[str] = None


class SampleLoadRequest(BaseModel):
    variant: str = "university"  # "university" | "conflict" | "scanned"
    append: bool = False


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "system": "Hybrid Symbolic Document QA + ResNet-18 Visual Document Understanding",
        "nlp_or_rag_used": False,
        "kb_stats": pipeline.kb.get_stats(),
        "evidence_stats": pipeline.evidence_repo.get_stats(),
        "device_info": detect_compute_device(),
    }


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    vis_status = get_visual_classifier().get_status()
    kb_stats = pipeline.kb.get_stats()
    ingested_count = sum(1 for d in pipeline.documents.values() if d.get("status") == "ingested")
    return {
        "ingested_documents": ingested_count,
        "total_document_records": len(pipeline.documents),
        "kb_facts": kb_stats["total_facts"],
        "extracted_facts": kb_stats["extracted_facts"],
        "inferred_facts": kb_stats["inferred_facts"],
        "entity_count": kb_stats["entity_count"],
        "conflict_count": kb_stats["conflict_count"],
        "evidence_stats": pipeline.evidence_repo.get_stats(),
        "visual_classifications_performed": pipeline.visual_classifications_performed,
        "questions_processed": pipeline.questions_processed,
        "reasoning_engine_status": "Ready (Forward + Backward + BFS)",
        "resnet_model_status": vis_status["model_status"],
        "resnet_architecture": vis_status["architecture"],
        "active_device": vis_status["device_info"]["device"],
        "device_name": vis_status["device_info"]["device_name"],
        "cuda_available": vis_status["device_info"]["cuda_available"],
        "recent_operations": pipeline.recent_operations,
    }


@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    append: bool = Form(False),
    enable_visual: bool = Form(True),
    enable_ocr: bool = Form(True),
) -> JSONResponse:
    filename = file.filename or "uploaded.txt"
    raw_bytes = await file.read()
    result = await run_in_threadpool(
        pipeline.process_bytes,
        raw_bytes,
        filename,
        append,
        enable_visual,
        enable_ocr,
    )
    status_code = 200 if result["success"] else 400
    return JSONResponse(content=result, status_code=status_code)


@app.post("/api/load-sample")
async def load_sample_document(req: SampleLoadRequest) -> Dict[str, Any]:
    if req.variant == "conflict":
        target = DATA_DIR / "sample_conflict_doc.txt"
    elif req.variant == "scanned":
        target = PROJECT_ROOT / "docs" / "sample_university_scanned.png"
        if not target.exists():
            runner = EvaluationRunner(project_root=PROJECT_ROOT)
            png_bytes = runner._build_scanned_benchmark_png(DATA_DIR / "sample_university_profile.txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(png_bytes)
    else:
        target = DATA_DIR / "sample_university_profile.txt"

    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Sample document not found: {target.name}")

    return await run_in_threadpool(pipeline.process_file, target, req.append)


@app.get("/api/documents")
def list_documents() -> Dict[str, Any]:
    docs = []
    for doc_id, info in pipeline.documents.items():
        summary = dict(info)
        # Keep payload tidy; full segments available via /api/documents/{doc_id}
        summary.pop("segments", None)
        docs.append(summary)
    return {"documents": docs, "count": len(docs)}


@app.get("/api/documents/{doc_id}")
def get_document_detail(doc_id: str) -> Dict[str, Any]:
    if doc_id not in pipeline.documents:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return pipeline.documents[doc_id]


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> Dict[str, Any]:
    ok = pipeline.delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {
        "deleted": True,
        "doc_id": doc_id,
        "kb_stats": pipeline.kb.get_stats(),
        "evidence_stats": pipeline.evidence_repo.get_stats(),
    }


@app.get("/api/evidence")
def get_evidence_repository(
    doc_id: Optional[str] = Query(None, description="Filter evidence units by document ID"),
    unit_type: Optional[str] = Query(None, description="Filter by unit_type (sentence, heading, list_item, table_row, key_value, paragraph)"),
    limit: int = Query(200, ge=1, le=2000),
) -> Dict[str, Any]:
    return pipeline.get_evidence_overview(doc_id=doc_id, unit_type=unit_type, limit=limit)


@app.get("/api/search")
def search_document_evidence(
    q: str = Query(..., description="User question or lexical search query"),
    doc_id: Optional[str] = Query(None, description="Optional document ID scope"),
    top_k: int = Query(8, ge=1, le=50),
) -> Dict[str, Any]:
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Search query must not be empty.")
    return pipeline.search_evidence(q, doc_id=doc_id, top_k=top_k)


@app.get("/api/kb")
def get_knowledge_base(
    fact_type: Optional[str] = Query(None, description="Filter by extracted or inferred"),
    predicate: Optional[str] = Query(None, description="Filter by predicate"),
    entity: Optional[str] = Query(None, description="Filter facts involving entity substring"),
    doc_id: Optional[str] = Query(None, description="Filter facts by source document ID"),
) -> Dict[str, Any]:
    facts = pipeline.kb.get_all_facts(fact_type=fact_type if fact_type in {"extracted", "inferred"} else None)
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
        "stats": pipeline.kb.get_stats(),
        "entities": pipeline.kb.get_all_entities(),
        "facts": [f.to_dict() for f in facts],
        "conflicts": [c.to_dict() for c in pipeline.kb.conflicts.values()],
        "last_ingestion": pipeline.last_ingestion.to_dict() if pipeline.last_ingestion else None,
    }


@app.get("/api/kb/search")
def search_knowledge_base(q: str = Query("", description="Entity or triple substring query")) -> Dict[str, Any]:
    matched_entities = pipeline.kb.search_entities(q)
    q_norm = normalize_key(q)
    matched_facts = [
        f.to_dict()
        for f in pipeline.kb.get_all_facts()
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
def get_knowledge_graph() -> Dict[str, Any]:
    return pipeline.kb.to_graph_data()


@app.get("/api/kb/export")
def export_knowledge_base() -> JSONResponse:
    return JSONResponse(
        content=pipeline.kb.to_dict(),
        headers={"Content-Disposition": 'attachment; filename="knowledge_base.json"'},
    )


@app.post("/api/ask")
def ask_question(req: QuestionRequest) -> Dict[str, Any]:
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Question text must not be empty.")
    answer = pipeline.ask(req.question, doc_id=req.doc_id)
    return answer.to_dict()


@app.get("/api/ask/suggestions")
def get_ask_suggestions(doc_id: Optional[str] = Query(None, description="Optional document ID filter")) -> Dict[str, Any]:
    return pipeline.get_suggested_questions(doc_id=doc_id)


@app.get("/api/reasoning/explorer")
def get_reasoning_explorer() -> Dict[str, Any]:
    return pipeline.get_reasoning_explorer_data()


@app.get("/api/device")
def get_device_info() -> Dict[str, Any]:
    return detect_compute_device()


@app.get("/api/visual/status")
def get_visual_status() -> Dict[str, Any]:
    return get_visual_classifier().get_status()


@app.post("/api/visual/classify")
async def classify_visual_document(
    file: UploadFile = File(...),
    segment_regions: bool = Form(True),
) -> JSONResponse:
    """Run ResNet-18 visual classification on an uploaded document image or first PDF page."""
    filename = file.filename or "document.png"
    ext = Path(filename).suffix.lower()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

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
                raise HTTPException(status_code=400, detail="PDF has 0 pages.")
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
        pipeline.visual_classifications_performed += total_regions
        pipeline._log_op(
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
def get_visual_results(doc_id: Optional[str] = Query(None)) -> Dict[str, Any]:
    results = []
    for did, doc_info in pipeline.documents.items():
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
async def run_evaluation() -> Dict[str, Any]:
    runner = EvaluationRunner(project_root=PROJECT_ROOT)
    return await run_in_threadpool(runner.run)


@app.get("/api/transparency")
def get_transparency() -> Dict[str, Any]:
    return pipeline.get_transparency_metadata()


@app.get("/api/system-info")
def get_system_info() -> Dict[str, Any]:
    vis = get_visual_classifier().get_status()
    manifest_path = DATA_DIR / "doclaynet_regions" / "manifest.json"
    dataset_manifest = (
        None if not manifest_path.exists() else __import__("json").loads(manifest_path.read_text(encoding="utf-8"))
    )
    return {
        "system_name": "Hybrid Symbolic Document Question Answering System",
        "version": "2.0.0",
        "device_info": vis["device_info"],
        "resnet_status": vis,
        "ocr_available": get_ocr_extractor().is_available(),
        "ocr_engine": "RapidOCR (ONNX PP-OCR, zero NLP/LLM)",
        "dataset_manifest": dataset_manifest,
        "transparency": pipeline.get_transparency_metadata(),
    }
