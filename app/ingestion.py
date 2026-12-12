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

import numpy as np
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
    # Protect decimal numbers such as 3.14 or 2024.5 and leading section numbers like '1. Overview'
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    protected = re.sub(r"^(\d{1,3})\.(?=\s+[A-Z])", r"\1<DOT>", protected)
    # Protect dotted initialisms like U.S.A. or e.g. / i.e.
    protected = re.sub(r"\b([A-Za-z])\.([A-Za-z])\.", r"\1<DOT>\2<DOT>", protected)

    for abbr in _ABBREVIATIONS:
        pattern = rf"\b{re.escape(abbr)}\."
        protected = re.sub(pattern, f"{abbr}<DOT>", protected)

    # Split at sentence-ending punctuation followed by whitespace and uppercase/quote/digit,
    # or lowercase technical identifier starting a declarative sentence.
    parts = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9\"'(]|[a-z_]{2,}\s+(?:returns|allocates|fills|interfaces|provides|uses|frees|creates|zeroes)\b)",
        protected,
    )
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

    @staticmethod
    def _is_heading_line(text: str, visual_cls: Optional[str] = None, style_name: str = "") -> bool:
        cleaned = text.strip()
        if not cleaned or len(cleaned) > 120:
            return False
        if cleaned.startswith(("-", "*", "•", "–")):
            return False
        if style_name.lower().startswith("heading"):
            return True
        if (
            visual_cls == "Heading / Title"
            and not cleaned.endswith((".", "!", "?", ";"))
            and not re.search(r"\b(?:is|are|was|were|has|have|uses|supports|provides|covers|requires|operates)\b", cleaned.lower())
        ):
            return True
        if re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s\-&/:,()]+$", cleaned) and not cleaned.endswith("."):
            return True
        words = cleaned.split()
        _heading_stop = {"of", "and", "in", "on", "for", "to", "with", "at", "by", "from", "the", "a", "an", "&", "-", "/"}
        if (
            1 <= len(words) <= 10
            and cleaned[0].isupper()
            and not cleaned.endswith((".", "!", "?", ";"))
            and " | " not in cleaned
            and not re.search(r"\b(?:is|are|was|were|has|have|uses|supports|provides|covers|requires|operates)\b", cleaned.lower())
            and not any(w.islower() and w not in _heading_stop for w in words[:2])
        ):
            return True
        return False

    def _build_segments_from_blocks(
        self,
        blocks: List[Any],
        doc_id: str,
        warnings: List[str],
    ) -> Tuple[List[DocumentSegment], str]:
        """Normalize heterogeneous text/table/OCR blocks into provenance-tracked segments."""
        segments: List[DocumentSegment] = []
        raw_parts: List[str] = []
        current_section: Optional[str] = None
        cursor = 0

        for block in blocks:
            if isinstance(block, dict):
                page_num = block.get("page_number")
                para_num = int(block.get("paragraph_number", 1))
                para_text = str(block.get("text", ""))
                v_cls = block.get("visual_region_class")
                v_conf = block.get("visual_confidence")
                ocr_flag = bool(block.get("ocr_extracted", False))
                ocr_conf = block.get("ocr_confidence")
                low_ocr = bool(block.get("low_confidence_ocr", False))
                is_table_row = bool(block.get("is_table_row", False))
                explicit_sec = block.get("section_title")
                style_name = str(block.get("style_name", ""))
                block_bbox = block.get("bbox")
            elif len(block) == 3:
                page_num, para_num, para_text = block
                v_cls, v_conf, ocr_flag, ocr_conf, low_ocr, is_table_row, explicit_sec, style_name, block_bbox = (
                    None, None, False, None, False, False, None, "", None
                )
            else:
                page_num, para_num, para_text, v_cls, v_conf, ocr_flag = block
                ocr_conf, low_ocr, is_table_row, explicit_sec, style_name, block_bbox = None, False, False, None, "", None

            cleaned_para = para_text.strip()
            if not cleaned_para:
                continue
            is_heading = False
            if is_table_row:
                seg_section: Optional[str] = explicit_sec or "Structured Data Table"
            elif explicit_sec:
                current_section = str(explicit_sec)
                seg_section = current_section
            elif (
                not re.match(r"^[A-Za-z][A-Za-z0-9\s/&().\-]{1,45}:\s+\S+", cleaned_para)
                and self._is_heading_line(cleaned_para, visual_cls=v_cls, style_name=style_name)
            ):
                current_section = cleaned_para.rstrip(".")
                seg_section = current_section
                is_heading = True
            else:
                seg_section = current_section

            para_start = cursor + (2 if raw_parts else 0)
            raw_parts.append(cleaned_para)
            cursor = para_start + len(cleaned_para)
            sentences = [cleaned_para] if is_table_row else split_sentences_deterministic(cleaned_para)
            sent_search_pos = 0
            for idx, sent in enumerate(sentences, start=1):
                if len(segments) >= self.max_segments:
                    warnings.append(
                        f"Segment limit ({self.max_segments}) reached; remaining sentences were truncated."
                    )
                    return segments, "\n\n".join(raw_parts)
                found_rel = cleaned_para.find(sent, sent_search_pos)
                if found_rel < 0:
                    found_rel = sent_search_pos
                char_start = para_start + found_rel
                char_end = char_start + len(sent)
                sent_search_pos = found_rel + len(sent)

                if is_table_row:
                    u_kind = "table_row"
                elif is_heading and idx == 1 and len(sentences) == 1:
                    u_kind = "heading"
                elif sent.lstrip().startswith(("-", "*", "•", "–", "▪")) or v_cls == "List item":
                    u_kind = "list_item"
                elif re.match(r"^[A-Za-z][A-Za-z0-9\s/&().\-]{1,45}:\s+\S+", sent) and len(sent) <= 180:
                    u_kind = "key_value"
                else:
                    u_kind = "sentence"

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
                        ocr_confidence=ocr_conf,
                        low_confidence_ocr=low_ocr,
                        is_table_row=is_table_row,
                        section_title=seg_section,
                        bbox=list(block_bbox) if isinstance(block_bbox, (list, tuple)) and len(block_bbox) == 4 else None,
                        char_start=char_start,
                        char_end=char_end,
                        unit_kind=u_kind,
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
        p_idx = 0
        for para in raw_paragraphs:
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            has_structured_lines = len(lines) > 1 and any(
                ln.startswith(("-", "*", "•", "–", "▪"))
                or re.match(r"^[A-Za-z][A-Za-z0-9\s/&().\-]{1,45}:\s+\S+", ln)
                for ln in lines
            )
            if has_structured_lines:
                for ln in lines:
                    p_idx += 1
                    blocks.append((None, p_idx, ln))
            else:
                # Merge wrapped lines inside a prose paragraph into spaces while keeping separate sentences intact
                p_idx += 1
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

        blocks: List[Any] = []
        tables_out: List[Dict[str, Any]] = []
        para_idx = 0
        for p in doc.paragraphs:
            text = p.text.strip()
            if text:
                para_idx += 1
                style_name = getattr(getattr(p, "style", None), "name", "") or ""
                blocks.append(
                    {
                        "page_number": None,
                        "paragraph_number": para_idx,
                        "text": text,
                        "style_name": style_name,
                    }
                )

        # Preserve multi-row table headers and cells while keeping single-row prose tables intact
        for t_idx, table in enumerate(doc.tables, start=1):
            parsed_rows = [
                [cell.text.strip().replace("\n", " ") for cell in row.cells]
                for row in table.rows
            ]
            parsed_rows = [r for r in parsed_rows if any(c for c in r)]
            if not parsed_rows:
                continue

            if len(parsed_rows) >= 2 and len(parsed_rows[0]) >= 2:
                headers = [h if h else f"Col{i+1}" for i, h in enumerate(parsed_rows[0])]
                hdr_sig = [h.strip().lower() for h in headers]
                data_rows = [
                    r for r in parsed_rows[1:]
                    if [c.strip().lower() for c in r[: len(headers)]] != hdr_sig
                ]
                tables_out.append(
                    {
                        "table_id": f"{doc_id}#table_{t_idx}",
                        "page_number": None,
                        "headers": headers,
                        "rows": data_rows,
                    }
                )
                para_idx += 1
                blocks.append(
                    {
                        "page_number": None,
                        "paragraph_number": para_idx,
                        "text": " | ".join(headers),
                        "visual_region_class": "Table",
                        "is_table_row": True,
                        "section_title": "Structured Data Table",
                    }
                )
                for row_vals in data_rows:
                    para_idx += 1
                    blocks.append(
                        {
                            "page_number": None,
                            "paragraph_number": para_idx,
                            "text": " | ".join(row_vals),
                            "visual_region_class": "Table",
                            "is_table_row": True,
                            "section_title": "Structured Data Table",
                        }
                    )
            else:
                for row_vals in parsed_rows:
                    non_empty = [c for c in row_vals if c]
                    if non_empty:
                        para_idx += 1
                        blocks.append((None, para_idx, " ".join(non_empty)))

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
            tables=tables_out,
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
        try:
            import pymupdf as fitz

            fitz_doc = fitz.open(stream=raw_bytes, filetype="pdf")
        except Exception:
            fitz_doc = None

        blocks: List[Any] = []
        tables_out: List[Dict[str, Any]] = []
        total_paragraphs = 0
        ocr_used = False
        ocr_confs: List[float] = []
        visual_pages: List[Dict[str, Any]] = []
        preproc_notes: List[Dict[str, Any]] = []

        for page_num, page in enumerate(reader.pages, start=1):
            fitz_page = fitz_doc[page_num - 1] if (fitz_doc is not None and page_num <= len(fitz_doc)) else None
            page_image: Optional[Image.Image] = None
            if fitz_page is not None and (enable_visual or enable_ocr):
                try:
                    pix = fitz_page.get_pixmap(dpi=150)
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

            dominant_cls: Optional[str] = None
            dominant_conf: Optional[float] = None
            if page_visual_info and page_visual_info.get("regions"):
                top_r = max(page_visual_info["regions"], key=lambda r: r.get("confidence", 0.0))
                dominant_cls = top_r.get("predicted_class")
                dominant_conf = top_r.get("confidence")

            # Prefer PyMuPDF layout blocks + tables for reading order & table preservation
            extracted_page_blocks: List[Dict[str, Any]] = []
            if fitz_page is not None:
                extracted_page_blocks, page_tables = self._extract_pdf_page_layout(
                    fitz_page,
                    doc_id=doc_id,
                    page_num=page_num,
                    table_start_idx=len(tables_out) + 1,
                    default_vis_cls=dominant_cls,
                    default_vis_conf=dominant_conf,
                )
                tables_out.extend(page_tables)

            if not extracted_page_blocks:
                try:
                    page_text = page.extract_text() or ""
                except Exception as exc:
                    warnings.append(f"Could not extract text from Page {page_num}: {exc}")
                    page_text = ""

                if page_text.strip():
                    normalized = page_text.replace("\r\n", "\n").replace("\r", "\n")
                    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
                    if not raw_paras:
                        raw_paras = [normalized.strip()]
                    for para in raw_paras:
                        merged = re.sub(r"\s*\n\s*", " ", para).strip()
                        extracted_page_blocks.append(
                            {
                                "page_number": page_num,
                                "text": merged,
                                "visual_region_class": dominant_cls,
                                "visual_confidence": dominant_conf,
                                "ocr_extracted": False,
                                "is_table_row": False,
                            }
                        )
                elif enable_ocr and page_image is not None:
                    ocr_blocks, page_confs, pre_meta = self._extract_ocr_blocks_with_visual_context(
                        page_image,
                        doc_id=doc_id,
                        page_num=page_num,
                        page_visual_info=page_visual_info,
                        warnings=warnings,
                    )
                    if ocr_blocks:
                        ocr_used = True
                        ocr_confs.extend(page_confs)
                        preproc_notes.append({"page": page_num, **pre_meta})
                        ocr_tbls = self._extract_tables_from_ocr_blocks(
                            ocr_blocks, doc_id=doc_id, page_num=page_num, table_start_idx=len(tables_out) + 1
                        )
                        tables_out.extend(ocr_tbls)
                        extracted_page_blocks.extend(ocr_blocks)
                        warnings.append(
                            f"Page {page_num} had no embedded text layer; extracted text via RapidOCR (ONNX)."
                        )
                    else:
                        warnings.append(f"Page {page_num} yielded no extractable text or OCR output.")
                        continue
                else:
                    warnings.append(f"Page {page_num} yielded no extractable text (possibly scanned image).")
                    continue

            for local_p_idx, blk in enumerate(extracted_page_blocks, start=1):
                total_paragraphs += 1
                blk["paragraph_number"] = local_p_idx
                blocks.append(blk)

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
            tables=tables_out,
            preprocessing_metadata={"pdf_ocr_pages": preproc_notes} if preproc_notes else {},
        )

    @staticmethod
    def _extract_pdf_page_layout(
        fitz_page: Any,
        doc_id: str,
        page_num: int,
        table_start_idx: int,
        default_vis_cls: Optional[str],
        default_vis_conf: Optional[float],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Extract PDF page text blocks and structured tables in reading order via PyMuPDF."""
        table_rects: List[Tuple[float, float, float, float]] = []
        layout_items: List[Tuple[float, float, List[Dict[str, Any]]]] = []
        tables_found: List[Dict[str, Any]] = []

        if hasattr(fitz_page, "find_tables"):
            try:
                finder = fitz_page.find_tables()
                for t_idx, tbl in enumerate(getattr(finder, "tables", []), start=table_start_idx):
                    rows = tbl.extract() or []
                    clean_rows = [
                        [str(cell or "").replace("\n", " ").strip() for cell in r]
                        for r in rows
                        if any(str(cell or "").strip() for cell in r)
                    ]
                    if len(clean_rows) >= 2 and len(clean_rows[0]) >= 2:
                        tx0, ty0, tx1, ty1 = tbl.bbox
                        table_rects.append((tx0, ty0, tx1, ty1))

                        # Word-level table extraction prevents character slicing when text nears cell borders
                        word_rows = DocumentIngestor._extract_pdf_table_by_words(fitz_page, tbl, clean_rows)
                        headers = [h if h else f"Col{i+1}" for i, h in enumerate(word_rows[0])]
                        hdr_sig = [h.strip().lower() for h in headers]
                        data_rows = [
                            r for r in word_rows[1:]
                            if [c.strip().lower() for c in r[: len(headers)]] != hdr_sig
                        ]
                        tables_found.append(
                            {
                                "table_id": f"{doc_id}#table_{t_idx}",
                                "page_number": page_num,
                                "headers": headers,
                                "rows": data_rows,
                            }
                        )
                        t_blocks = [
                            {
                                "page_number": page_num,
                                "text": " | ".join(headers),
                                "visual_region_class": "Table",
                                "visual_confidence": default_vis_conf,
                                "ocr_extracted": False,
                                "is_table_row": True,
                                "section_title": "Structured Data Table",
                            }
                        ]
                        for r_vals in data_rows:
                            t_blocks.append(
                                {
                                    "page_number": page_num,
                                    "text": " | ".join(r_vals),
                                    "visual_region_class": "Table",
                                    "visual_confidence": default_vis_conf,
                                    "ocr_extracted": False,
                                    "is_table_row": True,
                                    "section_title": "Structured Data Table",
                                }
                            )
                        layout_items.append((ty0, tx0, t_blocks))
            except Exception:
                pass

        try:
            raw_blocks = fitz_page.get_text("blocks") or []
        except Exception:
            raw_blocks = []

        # Group contiguous y-sorted prose lines/blocks not inside already-extracted tables
        from app.visual_document_classifier import sort_boxes_reading_order

        prose_candidates: List[Tuple[Tuple[int, int, int, int], str]] = []
        page_w = max(1, int(getattr(fitz_page.rect, "width", 595)))
        for b in raw_blocks:
            if len(b) < 7 or b[6] != 0:  # text block only
                continue
            bx0, by0, bx1, by1, btext = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4]).strip()
            if not btext:
                continue
            bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            inside_table = any(
                (tx0 - 4) <= bcx <= (tx1 + 4) and (ty0 - 4) <= bcy <= (ty1 + 4)
                for tx0, ty0, tx1, ty1 in table_rects
            )
            if inside_table:
                continue
            cleaned = re.sub(r"\s*\n\s*", " ", btext).strip()
            prose_candidates.append(
                ((int(round(bx0)), int(round(by0)), max(1, int(round(bx1 - bx0))), max(1, int(round(by1 - by0)))), cleaned)
            )

        if prose_candidates:
            ordered_boxes = sort_boxes_reading_order([item[0] for item in prose_candidates], page_width=page_w)
            box_to_texts: Dict[Tuple[int, int, int, int], List[str]] = {}
            for bbox_key, txt in prose_candidates:
                box_to_texts.setdefault(bbox_key, []).append(txt)
            for bbox_key in ordered_boxes:
                txt = box_to_texts[bbox_key].pop(0)
                layout_items.append(
                    (
                        float(bbox_key[1]),
                        float(bbox_key[0]),
                        [
                            {
                                "page_number": page_num,
                                "text": txt,
                                "visual_region_class": default_vis_cls,
                                "visual_confidence": default_vis_conf,
                                "ocr_extracted": False,
                                "is_table_row": False,
                                "bbox": [float(bbox_key[0]), float(bbox_key[1]), float(bbox_key[0] + bbox_key[2]), float(bbox_key[1] + bbox_key[3])],
                            }
                        ],
                    )
                )

        layout_items.sort(key=lambda item: (round(item[0] / 12.0), item[1]))
        ordered_blocks: List[Dict[str, Any]] = []
        for _, _, blk_list in layout_items:
            ordered_blocks.extend(blk_list)
        return ordered_blocks, tables_found

    @staticmethod
    def _extract_pdf_table_by_words(
        fitz_page: Any,
        tbl: Any,
        fallback_rows: List[List[str]],
    ) -> List[List[str]]:
        """Assign intact PyMuPDF spans/segments to column bins without slicing cell text."""
        try:
            tx0, ty0, tx1, ty1 = tbl.bbox
            raw_dict = fitz_page.get_text("rawdict") or {}
            tsegments: List[Tuple[float, float, str]] = []

            for blk in raw_dict.get("blocks", []):
                for ln in blk.get("lines", []):
                    for sp in ln.get("spans", []):
                        chars = sp.get("chars", [])
                        if not chars:
                            continue
                        sx0, sy0, sx1, sy1 = sp.get("bbox", (0.0, 0.0, 0.0, 0.0))
                        syc = 0.5 * (sy0 + sy1)
                        if not ((tx0 - 4.0) <= sx0 <= (tx1 + 4.0) and (ty0 - 2.0) <= syc <= (ty1 + 2.0)):
                            continue

                        # Split concatenated multi-column spans when character x0 steps backward or resets at cell seam
                        cur_chars: List[str] = []
                        cur_start_x: Optional[float] = None
                        prev_x0: Optional[float] = None
                        for ch in chars:
                            cx0 = float(ch["bbox"][0])
                            c_str = str(ch.get("c", ""))
                            if cur_start_x is None:
                                cur_start_x = cx0
                            elif prev_x0 is not None and cx0 < prev_x0 - 0.1:
                                part = "".join(cur_chars).strip()
                                if part:
                                    tsegments.append((cur_start_x, syc, part))
                                cur_chars = []
                                cur_start_x = cx0
                            cur_chars.append(c_str)
                            prev_x0 = cx0
                        part = "".join(cur_chars).strip()
                        if part and cur_start_x is not None:
                            tsegments.append((cur_start_x, syc, part))

            if not tsegments or not getattr(tbl, "rows", None):
                return fallback_rows

            n_cols = len(fallback_rows[0])
            row0_cells = tbl.rows[0].cells if tbl.rows else []
            if len(row0_cells) == n_cols and all(c is not None for c in row0_cells):
                col_starts = [float(c[0]) for c in row0_cells]
            else:
                step = (tx1 - tx0) / max(1, n_cols)
                col_starts = [tx0 + i * step for i in range(n_cols)]

            rebuilt: List[List[str]] = []
            for row_obj in tbl.rows:
                ry0, ry1 = float(row_obj.bbox[1]), float(row_obj.bbox[3])
                rspans = [sp for sp in tsegments if (ry0 - 2.0) <= sp[1] <= (ry1 + 2.0)]
                rspans.sort(key=lambda sp: sp[0])
                cols: List[List[str]] = [[] for _ in range(n_cols)]
                for sx0, _, stxt in rspans:
                    c_idx = 0
                    for idx, cs in enumerate(col_starts):
                        if sx0 >= cs - 4.0:
                            c_idx = idx
                    cols[c_idx].append(stxt)
                row_strs = [" ".join(tokens).strip() for tokens in cols]
                if any(row_strs):
                    rebuilt.append(row_strs)

            return rebuilt if len(rebuilt) >= 2 else fallback_rows
        except Exception:
            return fallback_rows

    def _extract_ocr_blocks_with_visual_context(
        self,
        rgb_img: Image.Image,
        doc_id: str,
        page_num: int,
        page_visual_info: Optional[Dict[str, Any]],
        warnings: List[str],
        already_deskewed: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[float], Dict[str, Any]]:
        """Run preprocessed full-page OCR once and map blocks to ResNet visual region labels."""
        from app.ocr_extractor import get_ocr_extractor

        ocr = get_ocr_extractor()
        ocr_res = ocr.extract_from_image(rgb_img, already_deskewed=already_deskewed)
        if not ocr_res.success:
            warnings.append(ocr_res.error or f"OCR failed on Page {page_num}.")
            return [], [], ocr_res.preprocessing_applied
        if not ocr_res.text.strip():
            return [], [], ocr_res.preprocessing_applied

        regions = (page_visual_info or {}).get("regions", [])
        figure_bboxes: List[Tuple[List[int], str, float]] = []
        non_figure_regions: List[Dict[str, Any]] = []
        for reg in regions:
            if reg.get("predicted_class") == "Figure / Image" and not reg.get("low_confidence_fallback"):
                fb = reg.get("bbox", [0, 0, 0, 0])
                fx, fy, fw, fh = fb
                # Evidence-aware visual check: if a framed text page/block is misclassified as Figure/Image
                # but contains >= 2 high-confidence multi-word OCR prose lines, retain those lines cleanly.
                prose_inside = 0
                for line_info in ocr_res.lines:
                    pts = line_info.get("bbox", [])
                    if len(pts) < 4:
                        continue
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
                    if fx <= cx <= fx + fw and fy <= cy <= fy + fh:
                        if float(line_info.get("confidence", 0.0)) >= 0.78 and len(line_info.get("text", "").split()) >= 3:
                            prose_inside += 1
                if prose_inside >= 2:
                    warnings.append(
                        f"Region {reg.get('region_id', '')} predicted as 'Figure / Image' "
                        f"(confidence={float(reg.get('confidence', 0.0)):.2f}) contains {prose_inside} high-confidence "
                        "OCR prose lines; retained via evidence-aware visual override."
                    )
                    non_figure_regions.append(reg)
                else:
                    figure_bboxes.append((fb, reg.get("region_id", ""), float(reg.get("confidence", 0.0))))
            else:
                non_figure_regions.append(reg)

        if figure_bboxes:
            for _, rid, fconf in figure_bboxes:
                warnings.append(
                    f"Region {rid} classified as 'Figure / Image' (confidence={fconf:.2f}); "
                    "lines inside Figure bounds excluded from declarative fact extraction."
                )

        # Keep lines outside Figure / Image bounds, and associate each line with best overlapping visual region
        kept_items: List[Dict[str, Any]] = []
        page_w = rgb_img.size[0]
        raw_boxes_for_filter: List[Dict[str, Any]] = []
        for line_info in ocr_res.lines:
            pts = line_info.get("bbox", [])
            if len(pts) >= 4:
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            else:
                x1, x2, y1, y2, cx, cy = 0.0, 0.0, 0.0, 0.0, -1.0, -1.0

            inside_fig = False
            if non_figure_regions and cx >= 0:
                for fb, _, _ in figure_bboxes:
                    fx, fy, fw, fh = fb
                    if fx <= cx <= fx + fw and fy <= cy <= fy + fh:
                        inside_fig = True
                        break
            if inside_fig:
                continue

            matched_cls = None
            matched_conf = None
            for reg in non_figure_regions:
                rx, ry, rw, rh = reg.get("bbox", [0, 0, 0, 0])
                if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                    matched_cls = reg.get("predicted_class")
                    matched_conf = float(reg.get("confidence", 0.0))
                    break

            raw_boxes_for_filter.append(
                {
                    "text": line_info["text"],
                    "confidence": float(line_info["confidence"]),
                    "low_confidence": bool(line_info.get("low_confidence", False)),
                    "bbox": pts,
                    "x1": x1,
                    "x2": x2,
                    "y1": y1,
                    "y2": y2,
                    "yc": cy,
                    "h": max(1.0, y2 - y1),
                    "vis_cls": matched_cls,
                    "vis_conf": matched_conf,
                }
            )

        if not raw_boxes_for_filter:
            return [], [], ocr_res.preprocessing_applied

        from app.ocr_extractor import OCRExtractor

        _, rec_blocks = OCRExtractor._reconstruct_ocr_layout(
            raw_boxes_for_filter,
            page_width=page_w,
            min_conf=ocr.config.min_line_confidence,
        )

        # Attach dominant visual class per reconstructed paragraph/table block
        out_blocks: List[Dict[str, Any]] = []
        confs: List[float] = []
        default_cls = regions[0].get("predicted_class") if regions else None
        default_conf = float(regions[0].get("confidence", 0.0)) if regions else None

        low_cnt = 0
        for b in rec_blocks:
            b_text = b["text"]
            matched_v_cls = default_cls
            matched_v_conf = default_conf
            for it in raw_boxes_for_filter:
                if it["text"] in b_text and it.get("vis_cls"):
                    matched_v_cls = it["vis_cls"]
                    matched_v_conf = it["vis_conf"]
                    break
            b_conf = float(b["confidence"])
            is_low = bool(b.get("low_confidence", False))
            if is_low:
                low_cnt += 1
            confs.append(b_conf)
            matching_lines = [it for it in raw_boxes_for_filter if it["text"] in b_text]
            if matching_lines:
                blk_bbox = [
                    round(min(float(it["x1"]) for it in matching_lines), 1),
                    round(min(float(it["y1"]) for it in matching_lines), 1),
                    round(max(float(it["x2"]) for it in matching_lines), 1),
                    round(max(float(it["y2"]) for it in matching_lines), 1),
                ]
            else:
                blk_bbox = None
            out_blocks.append(
                {
                    "page_number": page_num,
                    "text": b_text,
                    "visual_region_class": "Table" if b.get("is_table_row") else matched_v_cls,
                    "visual_confidence": matched_v_conf,
                    "ocr_extracted": True,
                    "ocr_confidence": b_conf,
                    "low_confidence_ocr": is_low,
                    "is_table_row": bool(b.get("is_table_row", False)),
                    "section_title": "Structured Data Table" if b.get("is_table_row") else None,
                    "bbox": blk_bbox,
                }
            )

        if low_cnt > 0:
            warnings.append(
                f"Page {page_num}: {low_cnt} OCR segment(s) below confidence threshold "
                f"({ocr.config.min_line_confidence:.2f}) flagged and excluded from fact extraction."
            )
        return out_blocks, confs, ocr_res.preprocessing_applied

    @staticmethod
    def _extract_tables_from_ocr_blocks(
        ocr_blocks: List[Dict[str, Any]],
        doc_id: str,
        page_num: int,
        table_start_idx: int = 1,
    ) -> List[Dict[str, Any]]:
        """Group contiguous OCR multi-column blocks into relational tables, contextual lists, or profile columns."""
        tables_found: List[Dict[str, Any]] = []
        t_idx = table_start_idx
        i = 0
        n = len(ocr_blocks)

        def _is_banner_fragment_block(rows_list: List[List[str]]) -> bool:
            if not rows_list or len(rows_list) > 3:
                return False
            cells = [c.strip() for row in rows_list for c in row if c.strip()]
            if not cells or any(":" in c for c in cells) or any(re.search(r"\d", c) for c in cells):
                return False
            alpha_all = [ch for ch in " ".join(cells) if ch.isalpha()]
            if not alpha_all:
                return False
            upper_ratio = sum(1 for ch in alpha_all if ch.isupper()) / len(alpha_all)
            return upper_ratio >= 0.72 and all(len(c.split()) <= 3 for c in cells)

        def _is_contextual_bullet_list(rows_list: List[List[str]], lead_text: str) -> bool:
            if len(rows_list) < 2 or len(rows_list[0]) < 2:
                return False
            cells = [c.strip() for row in rows_list for c in row if c.strip()]
            bullet_hits = sum(1 for c in cells if re.match(r"^(?:[-*•▪‣●]|—)\s+", c))
            if bullet_hits >= 2:
                return True
            lead_low = lead_text.lower()
            has_list_intro = bool(
                lead_low.rstrip().endswith(":")
                and re.search(r"\b(?:areas|opportunities|services|benefits|engagement|activities|objectives|disciplines|topics|offerings|programs)\b", lead_low)
            )
            if has_list_intro:
                first_row_words = [len(c.strip().split()) for c in rows_list[0] if c.strip()]
                has_digit_col = any(re.search(r"\d", c) for c in rows_list[0])
                if first_row_words and min(first_row_words) >= 3 and not has_digit_col:
                    return True
            return False

        def _is_stacked_profile_columns(rows_list: List[List[str]]) -> bool:
            if len(rows_list) < 3 or len(rows_list[0]) < 2:
                return False
            hdrs = [c.strip() for c in rows_list[0]]
            for_hdr_cnt = sum(1 for h in hdrs if re.match(r"^(?:for|approved\s+by|prepared\s+by|submitted\s+by|signed\s+by)\b", h, flags=re.IGNORECASE))
            if for_hdr_cnt >= 2:
                return True
            row1 = [c.strip() for c in rows_list[1]]
            row2 = [c.strip() for c in rows_list[2]]
            role_kw = re.compile(r"\b(?:mentor|lead|member|initiator|coordinator|director|chairman|ceo|professor|assoc|officer|manager|head|founder|dean|principal)\b", re.IGNORECASE)
            person_like = sum(1 for c in row1 if re.match(r"^(?:Dr\.|Prof\.|Mr\.|Ms\.)|[A-Z][a-z]+\s+[A-Z]", c))
            role_like = sum(1 for c in row2 if role_kw.search(c))
            return person_like >= 2 and role_like >= 1

        while i < n:
            if not ocr_blocks[i].get("is_table_row"):
                i += 1
                continue
            j = i
            while j < n and ocr_blocks[j].get("is_table_row"):
                j += 1
            group = ocr_blocks[i:j]
            parsed_rows = [[c.strip() for c in str(b.get("text", "")).split(" | ")] for b in group]

            # Gather immediately preceding 1-2 non-table context sentences/headings
            lead_parts: List[str] = []
            for k in range(max(0, i - 2), i):
                t_prev = str(ocr_blocks[k].get("text", "")).strip()
                if t_prev and not ocr_blocks[k].get("is_table_row"):
                    lead_parts.append(t_prev)
            lead_context = " ".join(lead_parts).strip()

            confs = [float(b.get("ocr_confidence", 0.0)) for b in group if b.get("ocr_confidence") is not None]
            avg_tbl_conf = round(sum(confs) / len(confs), 4) if confs else None

            if _is_banner_fragment_block(parsed_rows):
                for b in group:
                    b["is_table_row"] = False
                    b["text"] = str(b.get("text", "")).replace(" | ", " ")
                    b["section_title"] = None
            elif _is_contextual_bullet_list(parsed_rows, lead_context):
                tables_found.append(
                    {
                        "table_id": f"{doc_id}#list_{t_idx}",
                        "page_number": page_num,
                        "table_kind": "contextual_list",
                        "lead_in_context": lead_context,
                        "headers": [f"Col{k+1}" for k in range(max(len(r) for r in parsed_rows))],
                        "rows": parsed_rows,
                        "ocr_extracted": True,
                        "ocr_confidence": avg_tbl_conf,
                    }
                )
                t_idx += 1
            elif len(group) >= 2 and len(parsed_rows[0]) >= 2:
                col_n = len(parsed_rows[0])
                headers = [h if h else f"Col{k+1}" for k, h in enumerate(parsed_rows[0])]
                hdr_sig = [h.lower() for h in headers]
                data_rows: List[List[str]] = []
                for r in parsed_rows[1:]:
                    if len(r) < 2:
                        continue
                    padded = (r + [""] * col_n)[:col_n] if len(r) < col_n else r[:col_n]
                    if [c.lower() for c in padded] != hdr_sig:
                        data_rows.append(padded)
                if data_rows:
                    t_kind = "stacked_profile_columns" if _is_stacked_profile_columns(parsed_rows) else "relational"
                    tables_found.append(
                        {
                            "table_id": f"{doc_id}#table_{t_idx}",
                            "page_number": page_num,
                            "table_kind": t_kind,
                            "lead_in_context": lead_context,
                            "headers": headers,
                            "rows": data_rows,
                            "ocr_extracted": True,
                            "ocr_confidence": avg_tbl_conf,
                        }
                    )
                    t_idx += 1
                else:
                    for b in group:
                        b["is_table_row"] = False
                        b["section_title"] = None
            else:
                for b in group:
                    b["is_table_row"] = False
                    b["text"] = str(b.get("text", "")).replace(" | ", " ")
                    b["section_title"] = None
            i = j
        return tables_found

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
        preproc_meta: Dict[str, Any] = {}

        # Step 1: Deterministic page-level deskew once BEFORE segmentation so both
        # OpenCV morphology boxes and RapidOCR operate on an upright coordinate frame.
        work_img = rgb_img
        deskewed_once = False
        if enable_ocr or enable_visual:
            try:
                import cv2 as _cv2
                from app.ocr_extractor import estimate_skew_angle_deg

                arr = np.array(rgb_img)
                gray = _cv2.cvtColor(arr, _cv2.COLOR_RGB2GRAY)
                est_deg = estimate_skew_angle_deg(gray)
                if abs(est_deg) >= 0.35:
                    h_i, w_i = arr.shape[:2]
                    mat = _cv2.getRotationMatrix2D((w_i / 2.0, h_i / 2.0), est_deg, 1.0)
                    rot = _cv2.warpAffine(
                        arr,
                        mat,
                        (w_i, h_i),
                        flags=_cv2.INTER_CUBIC,
                        borderMode=_cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255),
                    )
                    work_img = Image.fromarray(rot)
                    deskewed_once = True
                    preproc_meta["pre_segmentation_deskew_deg"] = est_deg
                    warnings.append(f"Detected and corrected page skew ({est_deg:+.2f} deg) prior to layout segmentation.")
            except Exception as exc:
                warnings.append(f"Pre-segmentation deskew skipped: {exc}")

        # Step 2: Single segmentation + ResNet-18 classification pass (eliminates duplicate segmentation)
        page_vis: Optional[Dict[str, Any]] = None
        if enable_visual:
            from app.visual_document_classifier import get_visual_classifier

            classifier = get_visual_classifier()
            page_vis, _single_pass_crops = classifier.classify_page_and_regions(
                work_img,
                doc_id=doc_id,
                page_number=1,
                max_regions=12,
                include_previews=True,
                return_crops=True,
            )
            visual_pages.append(page_vis)

        # Step 3: Single preprocessed full-page OCR pass mapped cleanly to visual regions
        tables_out: List[Dict[str, Any]] = []
        if enable_ocr:
            ocr_blocks, ocr_confs, ocr_pre_meta = self._extract_ocr_blocks_with_visual_context(
                work_img,
                doc_id=doc_id,
                page_num=1,
                page_visual_info=page_vis,
                warnings=warnings,
                already_deskewed=deskewed_once,
            )
            preproc_meta.update(ocr_pre_meta)
            if ocr_blocks:
                ocr_used = True
                tables_out = self._extract_tables_from_ocr_blocks(
                    ocr_blocks, doc_id=doc_id, page_num=1, table_start_idx=1
                )
                for p_idx, blk in enumerate(ocr_blocks, start=1):
                    blk["paragraph_number"] = p_idx
                    blocks.append(blk)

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
                preprocessing_metadata=preproc_meta,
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
            tables=tables_out,
            preprocessing_metadata=preproc_meta,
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
