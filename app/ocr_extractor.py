"""Deterministic OCR extraction module for scanned PDFs and document images.

Kept strictly modular and separate from ResNet-18 visual layout classification.
Uses RapidOCR (ONNX PP-OCR detection/recognition — pure computer vision OCR,
zero NLP/LLM/RAG) with caching and graceful error reporting.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRLine:
    text: str
    confidence: float
    bbox: List[List[float]] = field(default_factory=list)


@dataclass
class OCRResult:
    success: bool
    text: str = ""
    lines: List[Dict[str, Any]] = field(default_factory=list)
    avg_confidence: float = 0.0
    engine_used: str = "RapidOCR (ONNX)"
    elapsed_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OCRExtractor:
    """Cached OCR engine wrapper for image and scanned-PDF text extraction."""

    def __init__(self) -> None:
        self._engine = None
        self._init_error: Optional[str] = None

    def _get_engine(self):
        if self._engine is not None:
            return self._engine
        if self._init_error is not None:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
            return self._engine
        except Exception as exc:
            self._init_error = str(exc)
            logger.warning("RapidOCR initialization failed: %s", exc)
            return None

    def is_available(self) -> bool:
        return self._get_engine() is not None

    def extract_from_image(self, pil_image: Image.Image) -> OCRResult:
        """Run OCR over a PIL image and return ordered text lines + confidence."""
        engine = self._get_engine()
        if engine is None:
            return OCRResult(
                success=False,
                engine_used="RapidOCR (unavailable)",
                error=f"OCR engine unavailable: {self._init_error or 'not installed'}",
            )

        rgb = pil_image.convert("RGB")
        arr = np.array(rgb)

        t0 = time.perf_counter()
        try:
            raw_result, _elapse = engine(arr)
        except Exception as exc:
            return OCRResult(
                success=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error=f"OCR execution failed: {exc}",
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not raw_result:
            return OCRResult(
                success=True,
                text="",
                lines=[],
                avg_confidence=0.0,
                elapsed_ms=round(elapsed_ms, 3),
            )

        # Sort OCR lines in reading order: top-to-bottom (y // 16), left-to-right (x)
        def sort_key(item):
            box = item[0]
            ys = [pt[1] for pt in box]
            xs = [pt[0] for pt in box]
            return (int(min(ys) // 16), min(xs))

        ordered = sorted(raw_result, key=sort_key)
        lines: List[Dict[str, Any]] = []
        texts: List[str] = []
        confs: List[float] = []

        for box, txt, score in ordered:
            cleaned = str(txt).strip()
            if not cleaned:
                continue
            conf = float(score)
            lines.append(
                {
                    "text": cleaned,
                    "confidence": round(conf, 4),
                    "bbox": [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in box],
                }
            )
            texts.append(cleaned)
            confs.append(conf)

        avg_conf = sum(confs) / len(confs) if confs else 0.0
        # Join lines into clean paragraphs preserving sentence endings
        joined = self._join_ocr_lines(texts)
        return OCRResult(
            success=True,
            text=joined,
            lines=lines,
            avg_confidence=round(avg_conf, 4),
            elapsed_ms=round(elapsed_ms, 3),
        )

    @staticmethod
    def _join_ocr_lines(lines: List[str]) -> str:
        if not lines:
            return ""
        paragraphs: List[str] = []
        current: List[str] = []
        for line in lines:
            current.append(line)
            if line.endswith((".", "!", "?", ";")):
                paragraphs.append(" ".join(current))
                current = []
        if current:
            paragraphs.append(" ".join(current))
        return "\n\n".join(paragraphs)


_CACHED_OCR: Optional[OCRExtractor] = None


def get_ocr_extractor() -> OCRExtractor:
    """Return singleton OCRExtractor instance."""
    global _CACHED_OCR
    if _CACHED_OCR is None:
        _CACHED_OCR = OCRExtractor()
    return _CACHED_OCR
