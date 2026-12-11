"""Deterministic document ingestion for TXT, DOCX, and PDF files.

No NLP libraries or statistical tokenizers are used. Text extraction preserves
page and paragraph references and performs deterministic sentence boundary
segmentation while handling empty, malformed, and large files gracefully.
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError
from PIL import Image, UnidentifiedImageError
from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError

from app.models import DocumentIngestionResult, DocumentSegment


MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB safeguard
MAX_SEGMENTS = 20000

_ABBREVIATIONS = (
    "Dr",
    "Prof",
    "Mr",
    "Mrs",
    "Ms",
    "Sr",
    "Jr",
    "Inc",
    "Ltd",
    "Univ",
    "Dept",
    "Fig",
    "No",
    "Vol",
    "St",
    "vs",
    "e.g",
    "i.e",
    "etc",
)


def split_sentences_deterministic(paragraph: str) -> List[str]:
    """Split a paragraph into sentences using deterministic boundary rules.

    Protects decimal numbers and common abbreviations using temporary ASCII
    sentinel markers before splitting on terminal punctuation [.!?].
    """
    cleaned = re.sub(r"\s+", " ", paragraph).strip()
    if not cleaned:
        return []

    protected = cleaned
    # Protect decimal numbers such as 3.14 or 2024.5
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    # Protect dotted initialisms like U.S.A. or e.g. / i.e.
    protected = re.sub(r"\b([A-Za-z])\.([A-Za-z])\.", r"\1<DOT>\2<DOT>", protected)

    for abbr in _ABBREVIATIONS:
        pattern = rf"\b{re.escape(abbr)}\."
        protected = re.sub(pattern, f"{abbr}<DOT>", protected)

    # Split at sentence-ending punctuation followed by whitespace and uppercase/quote/digit
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", protected)
    sentences: List[str] = []
    for part in parts:
        restored = part.replace("<DOT>", ".").strip()
        if restored:
            sentences.append(restored)
    return sentences


class DocumentIngestor:
    """Extracts structured text segments from TXT, DOCX, PDF, and image files."""

    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    SUPPORTED_EXTENSIONS = {".txt", ".docx", ".pdf"} | IMAGE_EXTENSIONS

    def __init__(self, max_file_bytes: int = MAX_FILE_BYTES, max_segments: int = MAX_SEGMENTS) -> None:
        self.max_file_bytes = max_file_bytes
        self.max_segments = max_segments

    def ingest_file(
        self,
        file_path: str | Path,
        doc_id: Optional[str] = None,
        enable_visual: bool = True,
        enable_ocr: bool = True,
    ) -> DocumentIngestionResult:
        """Ingest a document from disk."""
        path = Path(file_path)
        resolved_doc_id = doc_id or path.name

        if not path.exists() or not path.is_file():
            return DocumentIngestionResult(
                doc_id=resolved_doc_id,
                filename=path.name,
                file_type=path.suffix.lower(),
                success=False,
                error=f"File does not exist: {path}",
            )

        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            return DocumentIngestionResult(
                doc_id=resolved_doc_id,
                filename=path.name,
                file_type=path.suffix.lower(),
                success=False,
                error=f"Failed to read file '{path.name}': {exc}",
            )

        return self.ingest_bytes(
            raw_bytes,
            filename=path.name,
            doc_id=resolved_doc_id,
            enable_visual=enable_visual,
            enable_ocr=enable_ocr,
        )

    def ingest_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        doc_id: Optional[str] = None,
        enable_visual: bool = True,
        enable_ocr: bool = True,
    ) -> DocumentIngestionResult:
        """Ingest document bytes given an explicit filename."""
        resolved_doc_id = doc_id or filename
        ext = os.path.splitext(filename)[1].lower()

        if ext not in self.SUPPORTED_EXTENSIONS:
            return DocumentIngestionResult(
                doc_id=resolved_doc_id,
                filename=filename,
                file_type=ext or "unknown",
                success=False,
                error=(
                    f"Unsupported file type '{ext}'. Supported formats: "
                    ".txt, .docx, .pdf, .png, .jpg, .jpeg, .bmp, .tiff."
                ),
            )

        if not raw_bytes or len(raw_bytes.strip()) == 0:
            return DocumentIngestionResult(
                doc_id=resolved_doc_id,
                filename=filename,
                file_type=ext,
                success=False,
                error=f"Document '{filename}' is empty (0 usable bytes).",
            )

        warnings: List[str] = []
        if len(raw_bytes) > self.max_file_bytes:
            return DocumentIngestionResult(
                doc_id=resolved_doc_id,
                filename=filename,
                file_type=ext,
                success=False,
                error=(
                    f"Document '{filename}' ({len(raw_bytes)} bytes) exceeds "
                    f"maximum allowed size of {self.max_file_bytes} bytes."
                ),
            )

        if ext == ".txt":
            return self._parse_txt(raw_bytes, filename, resolved_doc_id, warnings)
        if ext == ".docx":
            return self._parse_docx(raw_bytes, filename, resolved_doc_id, warnings)
        if ext == ".pdf":
            return self._parse_pdf(
                raw_bytes, filename, resolved_doc_id, warnings, enable_visual=enable_visual, enable_ocr=enable_ocr
            )
        return self._parse_image(
            raw_bytes, filename, resolved_doc_id, ext, warnings, enable_visual=enable_visual, enable_ocr=enable_ocr
        )

    def _build_segments_from_blocks(
        self,
        blocks: List[Tuple[Optional[int], int, str] | Tuple[Optional[int], int, str, Optional[str], Optional[float], bool]],
        doc_id: str,
        warnings: List[str],
    ) -> Tuple[List[DocumentSegment], str]:
        segments: List[DocumentSegment] = []
        raw_parts: List[str] = []

        for block in blocks:
            if len(block) == 3:
                page_num, para_num, para_text = block
                v_cls, v_conf, ocr_flag = None, None, False
            else:
                page_num, para_num, para_text, v_cls, v_conf, ocr_flag = block
            cleaned_para = para_text.strip()
            if not cleaned_para:
                continue
            raw_parts.append(cleaned_para)
            sentences = split_sentences_deterministic(cleaned_para)
            for idx, sent in enumerate(sentences, start=1):
                if len(segments) >= self.max_segments:
                    warnings.append(
                        f"Segment limit ({self.max_segments}) reached; remaining sentences were truncated."
                    )
                    return segments, "\n\n".join(raw_parts)
                seg_id = f"{doc_id}#p{page_num or 0}_par{para_num}_s{idx}"
                segments.append(
                    DocumentSegment(
                        segment_id=seg_id,
                        doc_id=doc_id,
                        text=sent,
                        page_number=page_num,
                        paragraph_number=para_num,
                        sentence_index=idx,
                        visual_region_class=v_cls,
                        visual_confidence=v_conf,
                        ocr_extracted=ocr_flag,
                    )
                )

        return segments, "\n\n".join(raw_parts)

    def _parse_txt(
        self,
        raw_bytes: bytes,
        filename: str,
        doc_id: str,
        warnings: List[str],
    ) -> DocumentIngestionResult:
        if b"\x00" in raw_bytes:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".txt",
                success=False,
                error=f"Text file '{filename}' appears to contain binary/corrupted null bytes.",
            )

        decoded: Optional[str] = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded = raw_bytes.decode(encoding)
                if encoding != "utf-8-sig" and encoding != "utf-8":
                    warnings.append(f"Decoded '{filename}' using fallback encoding '{encoding}'.")
                break
            except UnicodeDecodeError:
                continue

        if decoded is None:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".txt",
                success=False,
                error=f"Unable to decode '{filename}' with UTF-8 or Latin-1 encodings.",
            )

        normalized = decoded.replace("\r\n", "\n").replace("\r", "\n")
        # Split on blank lines first; if single-spaced lines represent distinct facts/paragraphs, preserve non-empty blocks
        raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
        if not raw_paragraphs:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".txt",
                success=False,
                error=f"Document '{filename}' contains only whitespace.",
            )

        blocks: List[Tuple[Optional[int], int, str]] = []
        for p_idx, para in enumerate(raw_paragraphs, start=1):
            # Merge wrapped lines inside a paragraph into spaces while keeping separate sentences intact
            merged_para = re.sub(r"\s*\n\s*", " ", para).strip()
            blocks.append((None, p_idx, merged_para))

        segments, raw_text = self._build_segments_from_blocks(blocks, doc_id, warnings)
        if not segments:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".txt",
                success=False,
                error=f"No readable sentences could be segmented from '{filename}'.",
            )

        return DocumentIngestionResult(
            doc_id=doc_id,
            filename=filename,
            file_type=".txt",
            success=True,
            raw_text=raw_text,
            segments=segments,
            page_count=1,
            paragraph_count=len(blocks),
            char_count=len(raw_text),
            warnings=warnings,
        )

    def _parse_docx(
        self,
        raw_bytes: bytes,
        filename: str,
        doc_id: str,
        warnings: List[str],
    ) -> DocumentIngestionResult:
        try:
            doc = DocxDocument(io.BytesIO(raw_bytes))
        except (PackageNotFoundError, Exception) as exc:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".docx",
                success=False,
                error=f"Failed to parse DOCX '{filename}': file may be corrupted or invalid ({exc}).",
            )

        blocks: List[Tuple[Optional[int], int, str]] = []
        para_idx = 0
        for p in doc.paragraphs:
            text = p.text.strip()
            if text:
                para_idx += 1
                blocks.append((None, para_idx, text))

        # Also inspect table cells in case structured document content is inside tables
        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    para_idx += 1
                    blocks.append((None, para_idx, " ".join(row_cells)))

        if not blocks:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".docx",
                success=False,
                error=f"DOCX document '{filename}' contains no extractable text.",
            )

        segments, raw_text = self._build_segments_from_blocks(blocks, doc_id, warnings)
        return DocumentIngestionResult(
            doc_id=doc_id,
            filename=filename,
            file_type=".docx",
            success=True,
            raw_text=raw_text,
            segments=segments,
            page_count=1,
            paragraph_count=len(blocks),
            char_count=len(raw_text),
            warnings=warnings,
        )

    def _parse_pdf(
        self,
        raw_bytes: bytes,
        filename: str,
        doc_id: str,
        warnings: List[str],
        enable_visual: bool = True,
        enable_ocr: bool = True,
    ) -> DocumentIngestionResult:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
        except (PdfReadError, Exception) as exc:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".pdf",
                success=False,
                error=f"Failed to parse PDF '{filename}': file may be corrupted or encrypted ({exc}).",
            )

        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    return DocumentIngestionResult(
                        doc_id=doc_id,
                        filename=filename,
                        file_type=".pdf",
                        success=False,
                        error=f"PDF '{filename}' is password-protected and cannot be read.",
                    )
            except Exception as exc:
                return DocumentIngestionResult(
                    doc_id=doc_id,
                    filename=filename,
                    file_type=".pdf",
                    success=False,
                    error=f"Unable to decrypt PDF '{filename}': {exc}",
                )

        num_pages = len(reader.pages)
        if num_pages == 0:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".pdf",
                success=False,
                error=f"PDF '{filename}' has 0 pages.",
            )

        fitz_doc = None
        if enable_visual or enable_ocr:
            try:
                import pymupdf as fitz

                fitz_doc = fitz.open(stream=raw_bytes, filetype="pdf")
            except Exception:
                fitz_doc = None

        blocks: List[Any] = []
        total_paragraphs = 0
        ocr_used = False
        ocr_confs: List[float] = []
        visual_pages: List[Dict[str, Any]] = []

        for page_num, page in enumerate(reader.pages, start=1):
            page_image: Optional[Image.Image] = None
            if fitz_doc is not None and page_num <= len(fitz_doc) and (enable_visual or enable_ocr):
                try:
                    pix = fitz_doc[page_num - 1].get_pixmap(dpi=140)
                    page_image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                except Exception:
                    page_image = None

            page_visual_info: Optional[Dict[str, Any]] = None
            if enable_visual and page_image is not None and page_num <= 5:
                try:
                    from app.visual_document_classifier import get_visual_classifier

                    page_visual_info = get_visual_classifier().classify_page_and_regions(
                        page_image,
                        doc_id=doc_id,
                        page_number=page_num,
                        max_regions=10,
                        include_previews=True,
                    )
                    visual_pages.append(page_visual_info)
                except Exception as exc:
                    warnings.append(f"Visual classification skipped on Page {page_num}: {exc}")

            try:
                page_text = page.extract_text() or ""
            except Exception as exc:
                warnings.append(f"Could not extract text from Page {page_num}: {exc}")
                page_text = ""

            page_ocr_flag = False
            if not page_text.strip():
                if enable_ocr and page_image is not None:
                    from app.ocr_extractor import get_ocr_extractor

                    ocr_res = get_ocr_extractor().extract_from_image(page_image)
                    if ocr_res.success and ocr_res.text.strip():
                        page_text = ocr_res.text
                        ocr_used = True
                        page_ocr_flag = True
                        ocr_confs.append(ocr_res.avg_confidence)
                        warnings.append(
                            f"Page {page_num} had no embedded text layer; extracted text via {ocr_res.engine_used}."
                        )
                    else:
                        warnings.append(f"Page {page_num} yielded no extractable text or OCR output.")
                        continue
                else:
                    warnings.append(f"Page {page_num} yielded no extractable text (possibly scanned image).")
                    continue

            normalized = page_text.replace("\r\n", "\n").replace("\r", "\n")
            raw_paras = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
            if not raw_paras:
                raw_paras = [normalized.strip()]

            dominant_cls: Optional[str] = None
            dominant_conf: Optional[float] = None
            if page_visual_info and page_visual_info.get("regions"):
                top_r = max(page_visual_info["regions"], key=lambda r: r.get("confidence", 0.0))
                dominant_cls = top_r.get("predicted_class")
                dominant_conf = top_r.get("confidence")

            for local_p_idx, para in enumerate(raw_paras, start=1):
                total_paragraphs += 1
                merged = re.sub(r"\s*\n\s*", " ", para).strip()
                blocks.append((page_num, local_p_idx, merged, dominant_cls, dominant_conf, page_ocr_flag))

        if fitz_doc is not None:
            fitz_doc.close()

        if not blocks:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=".pdf",
                success=False,
                page_count=num_pages,
                warnings=warnings,
                visual_pages=visual_pages,
                visual_summary=self._summarize_visual_pages(visual_pages),
                error=f"No readable text could be extracted from PDF '{filename}' across {num_pages} page(s).",
            )

        segments, raw_text = self._build_segments_from_blocks(blocks, doc_id, warnings)
        return DocumentIngestionResult(
            doc_id=doc_id,
            filename=filename,
            file_type=".pdf",
            success=True,
            raw_text=raw_text,
            segments=segments,
            page_count=num_pages,
            paragraph_count=total_paragraphs,
            char_count=len(raw_text),
            warnings=warnings,
            ocr_used=ocr_used,
            ocr_avg_confidence=round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None,
            visual_pages=visual_pages,
            visual_summary=self._summarize_visual_pages(visual_pages),
        )

    def _parse_image(
        self,
        raw_bytes: bytes,
        filename: str,
        doc_id: str,
        ext: str,
        warnings: List[str],
        enable_visual: bool = True,
        enable_ocr: bool = True,
    ) -> DocumentIngestionResult:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb_img = img.convert("RGB")
        except (UnidentifiedImageError, Exception) as exc:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=ext,
                success=False,
                error=f"Failed to decode image '{filename}': file may be corrupted ({exc}).",
            )

        visual_pages: List[Dict[str, Any]] = []
        blocks: List[Any] = []
        ocr_confs: List[float] = []
        ocr_used = False

        if enable_visual:
            from app.visual_document_classifier import get_visual_classifier, segment_page_regions

            classifier = get_visual_classifier()
            page_vis = classifier.classify_page_and_regions(
                rgb_img,
                doc_id=doc_id,
                page_number=1,
                max_regions=12,
                include_previews=True,
            )
            visual_pages.append(page_vis)
            detected_crops = segment_page_regions(rgb_img, max_regions=12)

            if enable_ocr:
                from app.ocr_extractor import get_ocr_extractor

                ocr = get_ocr_extractor()
                para_num = 0
                for reg_info, (_, crop_img) in zip(page_vis["regions"], detected_crops):
                    pred_cls = reg_info["predicted_class"]
                    conf = reg_info["confidence"]
                    # Skip non-textual figure regions from fact extraction unless no text regions yield OCR
                    if pred_cls == "Figure / Image" and not reg_info["low_confidence_fallback"]:
                        warnings.append(
                            f"Region {reg_info['region_id']} classified as 'Figure / Image' "
                            f"(confidence={conf:.2f}); excluded from declarative fact extraction."
                        )
                        continue

                    ocr_res = ocr.extract_from_image(crop_img)
                    if ocr_res.success and ocr_res.text.strip():
                        ocr_used = True
                        ocr_confs.append(ocr_res.avg_confidence)
                        for para in [p.strip() for p in re.split(r"\n\s*\n", ocr_res.text) if p.strip()]:
                            para_num += 1
                            blocks.append((1, para_num, para, pred_cls, conf, True))

        # Full-page OCR fallback if visual layout segmentation disabled or crops yielded empty text
        if enable_ocr and not blocks:
            from app.ocr_extractor import get_ocr_extractor

            ocr_res = get_ocr_extractor().extract_from_image(rgb_img)
            if ocr_res.success and ocr_res.text.strip():
                ocr_used = True
                ocr_confs.append(ocr_res.avg_confidence)
                for p_idx, para in enumerate(
                    [p.strip() for p in re.split(r"\n\s*\n", ocr_res.text) if p.strip()], start=1
                ):
                    blocks.append((1, p_idx, para, None, None, True))
            elif not ocr_res.success:
                warnings.append(ocr_res.error or "OCR extraction failed.")

        if not blocks:
            return DocumentIngestionResult(
                doc_id=doc_id,
                filename=filename,
                file_type=ext,
                success=False,
                page_count=1,
                warnings=warnings,
                ocr_used=ocr_used,
                visual_pages=visual_pages,
                visual_summary=self._summarize_visual_pages(visual_pages),
                error=f"No readable text could be extracted via OCR from image '{filename}'.",
            )

        segments, raw_text = self._build_segments_from_blocks(blocks, doc_id, warnings)
        return DocumentIngestionResult(
            doc_id=doc_id,
            filename=filename,
            file_type=ext,
            success=True,
            raw_text=raw_text,
            segments=segments,
            page_count=1,
            paragraph_count=len(blocks),
            char_count=len(raw_text),
            warnings=warnings,
            ocr_used=ocr_used,
            ocr_avg_confidence=round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None,
            visual_pages=visual_pages,
            visual_summary=self._summarize_visual_pages(visual_pages),
        )

    @staticmethod
    def _summarize_visual_pages(visual_pages: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not visual_pages:
            return {
                "analyzed_pages": 0,
                "total_regions": 0,
                "class_counts": {},
                "total_inference_ms": 0.0,
                "device_used": None,
                "model_status": None,
            }
        class_counts: Dict[str, int] = {}
        total_regions = 0
        total_ms = 0.0
        for p in visual_pages:
            total_regions += int(p.get("region_count", 0))
            total_ms += float(p.get("total_inference_ms", 0.0))
            for k, v in p.get("class_summary", {}).items():
                class_counts[k] = class_counts.get(k, 0) + int(v)
        return {
            "analyzed_pages": len(visual_pages),
            "total_regions": total_regions,
            "class_counts": class_counts,
            "total_inference_ms": round(total_ms, 3),
            "device_used": visual_pages[0].get("device_used"),
            "model_status": visual_pages[0].get("model_status"),
        }
