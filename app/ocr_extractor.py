"""Deterministic OCR extraction module for scanned PDFs and document images.

Kept strictly modular and separate from ResNet-18 visual layout classification.
Uses RapidOCR (ONNX PP-OCR detection/recognition — pure computer vision OCR,
zero NLP/LLM/RAG) with controlled OpenCV preprocessing (projection-profile
deskewing, conditional noise/contrast normalization, scaling, quiet-border
padding), column/table-aware reading order, and line-level confidence tracking.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRPreprocessingConfig:
    """Explicit, reversible configuration for deterministic OCR image preprocessing."""

    enable_deskew: bool = True
    enable_denoise: bool = True
    enable_contrast: bool = True
    enable_scaling: bool = True
    min_short_side: int = 640
    max_long_side: int = 2400
    quiet_border_px: int = 20
    min_skew_apply_deg: float = 0.35
    max_skew_search_deg: float = 8.0
    min_line_confidence: float = 0.55


@dataclass
class OCRLine:
    text: str
    confidence: float
    bbox: List[List[float]] = field(default_factory=list)


@dataclass
class OCRBlock:
    """Reconstructed paragraph or tabular row with aggregated OCR confidence."""

    text: str
    confidence: float
    low_confidence: bool = False
    is_table_row: bool = False


@dataclass
class OCRResult:
    success: bool
    text: str = ""
    lines: List[Dict[str, Any]] = field(default_factory=list)
    blocks: List[Dict[str, Any]] = field(default_factory=list)
    avg_confidence: float = 0.0
    low_confidence_line_count: int = 0
    engine_used: str = "RapidOCR (ONNX)"
    elapsed_ms: float = 0.0
    preprocessing_applied: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_skew_angle_deg(gray: np.ndarray, max_deg: float = 8.0) -> float:
    """Estimate page skew angle via horizontal ink projection-profile sharpness.

    A horizontal text page maximizes sum_y (row_ink_count[y] ** 2) when lines
    align horizontally and inter-line whitespace rows remain near zero.
    Downsamples to max 480 px so search completes in < 15 ms on CPU.
    """
    h, w = gray.shape[:2]
    if min(h, w) < 40:
        return 0.0

    scale = min(1.0, 480.0 / float(max(h, w)))
    small = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)

    # Suppress outer border frames so page borders do not dominate projection energy
    thresh = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10)
    sh, sw = thresh.shape[:2]
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    for lbl in range(1, num_lbl):
        _, _, bw, bh, area = stats[lbl]
        if bw > 0.78 * sw and bh > 0.78 * sh and area < 0.12 * (sw * sh):
            thresh[labels == lbl] = 0

    if int(np.count_nonzero(thresh)) < 25:
        return 0.0

    center = (sw / 2.0, sh / 2.0)

    def score_angle(deg: float) -> float:
        mat = cv2.getRotationMatrix2D(center, deg, 1.0)
        rot = cv2.warpAffine(thresh, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = np.sum(rot > 0, axis=1, dtype=np.float64)
        return float(np.sum(proj * proj))

    # Coarse grid 0.5 deg -> fine grid 0.1 deg around best angle
    best_deg = 0.0
    best_score = score_angle(0.0)
    for deg in np.arange(-max_deg, max_deg + 0.01, 0.5):
        s = score_angle(float(deg))
        if s > best_score:
            best_score = s
            best_deg = float(deg)

    fine_center = best_deg
    for deg in np.arange(fine_center - 0.6, fine_center + 0.61, 0.1):
        s = score_angle(float(deg))
        if s > best_score:
            best_score = s
            best_deg = float(deg)

    return round(float(best_deg), 2)


def preprocess_page_for_ocr(
    pil_image: Image.Image,
    config: Optional[OCRPreprocessingConfig] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply controlled preprocessing (deskew, conditional denoise/CLAHE, scale, quiet border).

    Returns (preprocessed_rgb_array, metadata_dict) where metadata records the
    scale factor and border padding for bounding-box back-projection.
    """
    cfg = config or OCRPreprocessingConfig()
    rgb = np.array(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]

    deskew_deg = 0.0
    deskew_applied = False
    if cfg.enable_deskew and min(h, w) >= 80:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        est_deg = estimate_skew_angle_deg(gray, max_deg=cfg.max_skew_search_deg)
        if abs(est_deg) >= cfg.min_skew_apply_deg:
            center = (w / 2.0, h / 2.0)
            mat = cv2.getRotationMatrix2D(center, est_deg, 1.0)
            rgb = cv2.warpAffine(
                rgb,
                mat,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            deskew_deg = est_deg
            deskew_applied = True

    denoise_applied = False
    if cfg.enable_denoise:
        gray_post = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Estimate high-frequency noise via Laplacian MAD before smoothing so sharp scans stay untouched
        lap = cv2.Laplacian(gray_post, cv2.CV_64F)
        noise_est = float(np.median(np.abs(lap)) / 0.6745) if lap.size else 0.0
        if noise_est > 8.5:
            # Bilateral filter suppresses grain while keeping glyph edges & periods sharp
            rgb = cv2.bilateralFilter(rgb, d=5, sigmaColor=35, sigmaSpace=35)
            denoise_applied = True

    contrast_applied = False
    if cfg.enable_contrast:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_std = float(np.std(l_chan))
        l_med = float(np.median(l_chan))
        # Apply CLAHE only on genuinely dim or washed-out scans; bright white/pastel pages degrade under CLAHE
        if l_med < 205.0 and l_std < 48.0:
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
            l_chan = clahe.apply(l_chan)
            rgb = cv2.cvtColor(cv2.merge([l_chan, a_chan, b_chan]), cv2.COLOR_LAB2RGB)
            contrast_applied = True

    scale_factor = 1.0
    if cfg.enable_scaling:
        sh, sw = rgb.shape[:2]
        short_side = min(sh, sw)
        long_side = max(sh, sw)
        if short_side < cfg.min_short_side:
            candidate = min(2.0, cfg.min_short_side / float(max(1, short_side)))
            if long_side * candidate > cfg.max_long_side:
                candidate = cfg.max_long_side / float(max(1, long_side))
            if candidate > 1.05:
                rgb = cv2.resize(
                    rgb,
                    (max(1, int(round(sw * candidate))), max(1, int(round(sh * candidate)))),
                    interpolation=cv2.INTER_CUBIC,
                )
                scale_factor = round(float(candidate), 4)
        elif long_side > cfg.max_long_side:
            candidate = cfg.max_long_side / float(max(1, long_side))
            if candidate < 0.95:
                rgb = cv2.resize(
                    rgb,
                    (max(1, int(round(sw * candidate))), max(1, int(round(sh * candidate)))),
                    interpolation=cv2.INTER_AREA,
                )
                scale_factor = round(float(candidate), 4)

    border = max(0, int(cfg.quiet_border_px))
    if border > 0:
        rgb = cv2.copyMakeBorder(
            rgb,
            top=border,
            bottom=border,
            left=border,
            right=border,
            borderType=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )

    meta = {
        "deskew_applied": deskew_applied,
        "estimated_skew_deg": deskew_deg,
        "denoise_applied": denoise_applied,
        "contrast_applied": contrast_applied,
        "scale_factor": scale_factor,
        "quiet_border_px": border,
    }
    return rgb, meta


class OCRExtractor:
    """Cached OCR engine wrapper for image and scanned-PDF text extraction."""

    def __init__(self, config: Optional[OCRPreprocessingConfig] = None) -> None:
        self._engine = None
        self._init_error: Optional[str] = None
        self.config = config or OCRPreprocessingConfig()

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

    def extract_from_image(
        self,
        pil_image: Image.Image,
        preprocess_config: Optional[OCRPreprocessingConfig] = None,
        already_deskewed: bool = False,
        recover_missed_bands: bool = True,
    ) -> OCRResult:
        """Run preprocessed OCR over a PIL image returning ordered lines, blocks & confidences."""
        engine = self._get_engine()
        if engine is None:
            return OCRResult(
                success=False,
                engine_used="RapidOCR (unavailable)",
                error=f"OCR engine unavailable: {self._init_error or 'not installed'}",
            )

        cfg = preprocess_config or self.config
        if already_deskewed and cfg.enable_deskew:
            cfg = OCRPreprocessingConfig(
                enable_deskew=False,
                enable_denoise=cfg.enable_denoise,
                enable_contrast=cfg.enable_contrast,
                enable_scaling=cfg.enable_scaling,
                min_short_side=cfg.min_short_side,
                max_long_side=cfg.max_long_side,
                quiet_border_px=cfg.quiet_border_px,
                min_line_confidence=cfg.min_line_confidence,
            )

        t0 = time.perf_counter()
        proc_arr, pre_meta = preprocess_page_for_ocr(pil_image, config=cfg)

        try:
            raw_result, _elapse = engine(proc_arr)
        except Exception as exc:
            return OCRResult(
                success=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                preprocessing_applied=pre_meta,
                error=f"OCR execution failed: {exc}",
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not raw_result:
            return OCRResult(
                success=True,
                text="",
                lines=[],
                blocks=[],
                avg_confidence=0.0,
                elapsed_ms=round(elapsed_ms, 3),
                preprocessing_applied=pre_meta,
            )

        pad = float(pre_meta["quiet_border_px"])
        inv_scale = 1.0 / float(pre_meta["scale_factor"])
        proc_w = proc_arr.shape[1]

        parsed_items: List[Dict[str, Any]] = []
        for box, txt, score in raw_result:
            cleaned = str(txt).strip()
            if not cleaned:
                continue
            conf = float(score)
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            orig_box = [
                [round(max(0.0, (float(pt[0]) - pad) * inv_scale), 1), round(max(0.0, (float(pt[1]) - pad) * inv_scale), 1)]
                for pt in box
            ]
            parsed_items.append(
                {
                    "text": cleaned,
                    "confidence": round(conf, 4),
                    "low_confidence": conf < cfg.min_line_confidence,
                    "bbox": orig_box,
                    "x1": min(xs),
                    "x2": max(xs),
                    "y1": min(ys),
                    "y2": max(ys),
                    "yc": 0.5 * (min(ys) + max(ys)),
                    "h": max(1.0, max(ys) - min(ys)),
                }
            )

        if not parsed_items:
            return OCRResult(
                success=True,
                text="",
                lines=[],
                blocks=[],
                avg_confidence=0.0,
                elapsed_ms=round(elapsed_ms, 3),
                preprocessing_applied=pre_meta,
            )

        # Residual horizontal ink-band recovery: catch dense lines skipped by DBNet
        if recover_missed_bands:
            recovered = self._recover_uncovered_ink_bands(engine, proc_arr, parsed_items, pad, inv_scale, cfg.min_line_confidence)
            if recovered:
                parsed_items.extend(recovered)
                pre_meta["residual_bands_recovered"] = len(recovered)

        ordered_items, blocks = self._reconstruct_ocr_layout(parsed_items, page_width=proc_w, min_conf=cfg.min_line_confidence)
        lines_out = [
            {
                "text": item["text"],
                "confidence": item["confidence"],
                "low_confidence": item["low_confidence"],
                "bbox": item["bbox"],
            }
            for item in ordered_items
        ]
        confs = [item["confidence"] for item in ordered_items]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        low_conf_cnt = sum(1 for item in ordered_items if item["low_confidence"])
        joined = "\n\n".join(b["text"] for b in blocks if b["text"])

        return OCRResult(
            success=True,
            text=joined,
            lines=lines_out,
            blocks=blocks,
            avg_confidence=round(avg_conf, 4),
            low_confidence_line_count=low_conf_cnt,
            elapsed_ms=round(elapsed_ms, 3),
            preprocessing_applied=pre_meta,
        )

    @staticmethod
    def _recover_uncovered_ink_bands(
        engine: Any,
        proc_arr: np.ndarray,
        parsed_items: List[Dict[str, Any]],
        pad: float,
        inv_scale: float,
        min_conf: float,
    ) -> List[Dict[str, Any]]:
        """Detect horizontal text bands missed by full-page DBNet and re-run OCR locally."""
        gray = cv2.cvtColor(proc_arr, cv2.COLOR_RGB2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10)
        ph, pw = thresh.shape[:2]

        # Zero out outer frame rectangles & large geometric rectangles (e.g., schematic diagrams)
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
        for lbl in range(1, num_lbl):
            _, _, bw, bh, area = stats[lbl]
            if (bw > 0.78 * pw and bh > 0.78 * ph and area < 0.12 * (pw * ph)) or (bh > 110 and area < 0.25 * bw * bh):
                thresh[labels == lbl] = 0

        # Mask out detected OCR boxes using exact box bounds so tightly spaced lines keep intact
        for it in parsed_items:
            y1 = max(0, int(it["y1"]) - 1)
            y2 = min(ph, int(it["y2"]) + 1)
            x1 = max(0, int(it["x1"]) - 2)
            x2 = min(pw, int(it["x2"]) + 2)
            thresh[y1:y2, x1:x2] = 0

        # Find contiguous horizontal ink bands (>= 10 px tall) missed by DBNet
        row_sums = np.sum(thresh > 0, axis=1)
        bands: List[Tuple[int, int, int]] = []
        in_band = False
        b_start = 0
        for y in range(ph):
            if row_sums[y] >= 35 and not in_band:
                in_band = True
                b_start = y
            elif row_sums[y] < 12 and in_band:
                in_band = False
                if 10 <= (y - b_start) <= 180:
                    bands.append((b_start, y, int(np.sum(row_sums[b_start:y]))))
        if in_band and 10 <= (ph - b_start) <= 180:
            bands.append((b_start, ph, int(np.sum(row_sums[b_start:ph]))))

        # Prioritize bands with highest foreground ink volume (paragraph lines over tiny specks)
        bands.sort(key=lambda item: -item[2])
        grouped: List[Tuple[int, int]] = [(s_y, e_y) for s_y, e_y, _ in bands[:10]]

        recovered: List[Dict[str, Any]] = []
        for s_y, e_y in grouped[:8]:
            sub = thresh[s_y:e_y, :]
            xs_nz = np.where(np.sum(sub > 0, axis=0) > 0)[0]
            if xs_nz.size < 60:
                continue
            cx1 = max(0, int(xs_nz[0]) - 20)
            cx2 = min(pw, int(xs_nz[-1]) + 20)
            cy1 = max(0, s_y - 6)
            cy2 = min(ph, e_y + 6)
            crop_raw = proc_arr[cy1:cy2, cx1:cx2].copy()
            # White-mask previously captured neighbor lines overlapping the padding window
            for it in parsed_items:
                iy1 = max(0, int(it["y1"]) - cy1 - 1)
                iy2 = min(crop_raw.shape[0], int(it["y2"]) - cy1 + 1)
                ix1 = max(0, int(it["x1"]) - cx1 - 2)
                ix2 = min(crop_raw.shape[1], int(it["x2"]) - cx1 + 2)
                if iy2 > iy1 and ix2 > ix1:
                    crop_raw[iy1:iy2, ix1:ix2] = 255

            vpad = max(36, (240 - crop_raw.shape[0]) // 2)
            crop = cv2.copyMakeBorder(crop_raw, vpad, vpad, 32, 32, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            sub_res = None
            used_direct_rec = False
            try:
                sub_res, _ = engine(crop)
            except Exception:
                sub_res = None

            # If DBNet skipped an ultra-wide crisp single line inside a tight band, run CRNN direct rec
            if not sub_res and (e_y - s_y) <= 56 and (cx2 - cx1) >= 120:
                try:
                    sub_res, _ = engine(crop_raw, use_det=False, use_cls=False, use_rec=True)
                    used_direct_rec = bool(sub_res)
                except Exception:
                    sub_res = None
            if not sub_res:
                continue

            for item in sub_res:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                if len(item) >= 3:
                    box, txt, score = item[0], item[1], item[2]
                else:
                    box, txt, score = None, item[0], item[1]
                cleaned = str(txt).strip()
                if not cleaned:
                    continue
                conf = float(score)
                if used_direct_rec and conf < max(0.70, min_conf):
                    continue
                if used_direct_rec or box is None:
                    mapped_box = [
                        [float(cx1), float(cy1)],
                        [float(cx2), float(cy1)],
                        [float(cx2), float(cy2)],
                        [float(cx1), float(cy2)],
                    ]
                else:
                    mapped_box = [[float(pt[0]) - 32.0 + cx1, float(pt[1]) - float(vpad) + cy1] for pt in box]
                xs = [pt[0] for pt in mapped_box]
                ys = [pt[1] for pt in mapped_box]
                nx1, nx2 = min(xs), max(xs)
                yc = 0.5 * (min(ys) + max(ys))
                # Reject duplicates overlapping horizontally & vertically with an existing line
                dup = False
                for prev in parsed_items + recovered:
                    if abs(prev["yc"] - yc) <= max(10.0, 0.5 * prev["h"]):
                        ov_w = min(nx2, prev["x2"]) - max(nx1, prev["x1"])
                        if ov_w > 0.35 * max(1.0, min(nx2 - nx1, prev["x2"] - prev["x1"])):
                            dup = True
                            break
                if dup:
                    continue
                orig_box = [
                    [round(max(0.0, (pt[0] - pad) * inv_scale), 1), round(max(0.0, (pt[1] - pad) * inv_scale), 1)]
                    for pt in mapped_box
                ]
                recovered.append(
                    {
                        "text": cleaned,
                        "confidence": round(conf, 4),
                        "low_confidence": conf < min_conf,
                        "bbox": orig_box,
                        "x1": nx1,
                        "x2": nx2,
                        "y1": min(ys),
                        "y2": max(ys),
                        "yc": yc,
                        "h": max(1.0, max(ys) - min(ys)),
                    }
                )
        return recovered

    @classmethod
    def _reconstruct_ocr_layout(
        cls,
        items: List[Dict[str, Any]],
        page_width: int,
        min_conf: float = 0.55,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Sort OCR boxes in column-aware reading order and reconstruct paragraphs/table rows."""
        ordered = cls._sort_column_aware(items, page_width)
        if not ordered:
            return [], []

        heights = sorted(it["h"] for it in ordered)
        med_h = heights[len(heights) // 2]
        row_tol = max(8.0, med_h * 0.55)
        table_gap_thresh = max(32.0, med_h * 2.1)

        # Group items sharing a visual baseline row
        visual_rows: List[List[Dict[str, Any]]] = []
        cur_row: List[Dict[str, Any]] = [ordered[0]]
        cur_yc = ordered[0]["yc"]
        for it in ordered[1:]:
            if abs(it["yc"] - cur_yc) <= row_tol and it["x1"] >= cur_row[-1]["x1"] - 20:
                cur_row.append(it)
            elif abs(it["yc"] - cur_yc) <= row_tol and abs(it["x1"] - cur_row[-1]["x2"]) < page_width * 0.45:
                cur_row.append(it)
            else:
                visual_rows.append(sorted(cur_row, key=lambda r: r["x1"]))
                cur_row = [it]
                cur_yc = it["yc"]
        if cur_row:
            visual_rows.append(sorted(cur_row, key=lambda r: r["x1"]))

        flat_ordered: List[Dict[str, Any]] = []
        blocks: List[Dict[str, Any]] = []
        para_texts: List[str] = []
        para_confs: List[float] = []

        def flush_para() -> None:
            if not para_texts:
                return
            avg_c = round(sum(para_confs) / len(para_confs), 4)
            min_c = min(para_confs)
            blocks.append(
                {
                    "text": " ".join(para_texts),
                    "confidence": avg_c,
                    "min_confidence": round(min_c, 4),
                    "low_confidence": avg_c < min_conf,
                    "is_table_row": False,
                }
            )
            para_texts.clear()
            para_confs.clear()

        def is_all_caps_heading(text: str) -> bool:
            alpha = [c for c in text if c.isalpha()]
            if len(alpha) < 4 or text.endswith((".", "!", "?", ";")):
                return False
            upper_ratio = sum(1 for c in alpha if c.isupper()) / len(alpha)
            return upper_ratio >= 0.72 and len(text.split()) <= 14

        new_clause_re = re.compile(
            r"^[A-Z][A-Za-z0-9\s\-&'.()]{1,48}\s+(?:is|are|was|were|has|have|uses|supports|provides|requires|operates|maintains|contains)\b"
        )

        prev_row_y1: Optional[float] = None
        prev_row_y2: Optional[float] = None

        for row in visual_rows:
            flat_ordered.extend(row)
            row_y1 = min(r["y1"] for r in row)
            row_y2 = max(r["y2"] for r in row)

            # Detect columnar / table gaps between horizontally adjacent boxes on the same baseline
            has_table_gap = False
            pieces: List[str] = [row[0]["text"]]
            for prev_it, cur_it in zip(row, row[1:]):
                gap = cur_it["x1"] - prev_it["x2"]
                if gap >= table_gap_thresh:
                    has_table_gap = True
                    pieces.append(" | " + cur_it["text"])
                else:
                    pieces.append(" " + cur_it["text"])

            row_text = "".join(pieces).strip()
            row_confs = [r["confidence"] for r in row]
            row_avg = round(sum(row_confs) / len(row_confs), 4)

            if has_table_gap:
                flush_para()
                blocks.append(
                    {
                        "text": row_text,
                        "confidence": row_avg,
                        "min_confidence": round(min(row_confs), 4),
                        "low_confidence": row_avg < min_conf,
                        "is_table_row": True,
                    }
                )
            else:
                if para_texts and prev_row_y1 is not None and prev_row_y2 is not None:
                    vertical_gap = row_y1 - prev_row_y2
                    column_jump = row_y1 < (prev_row_y1 - med_h)
                    prev_unterminated = not para_texts[-1].endswith((".", "!", "?", ";", ","))
                    if (
                        column_jump
                        or vertical_gap > max(10.0, med_h * 1.25)
                        or is_all_caps_heading(row_text)
                        or (prev_unterminated and len(para_texts[-1].split()) >= 3 and bool(new_clause_re.match(row_text)))
                    ):
                        flush_para()

                para_texts.append(row_text)
                para_confs.extend(row_confs)
                if row_text.endswith((".", "!", "?", ";")) or is_all_caps_heading(row_text):
                    flush_para()

            prev_row_y1 = row_y1
            prev_row_y2 = row_y2

        flush_para()
        return flat_ordered, blocks

    @classmethod
    def _sort_column_aware(cls, items: List[Dict[str, Any]], page_width: int) -> List[Dict[str, Any]]:
        if len(items) <= 2:
            return sorted(items, key=lambda r: (r["y1"], r["x1"]))

        min_gutter = max(24.0, page_width * 0.04)
        by_x = sorted(items, key=lambda r: r["x1"])
        best_split_x: Optional[float] = None
        best_gap = 0.0
        for i in range(len(by_x) - 1):
            left = by_x[: i + 1]
            right = by_x[i + 1 :]
            if len(left) < 2 or len(right) < 2:
                continue
            gap = min(r["x1"] for r in right) - max(r["x2"] for r in left)
            if gap >= min_gutter and gap > best_gap:
                best_gap = gap
                best_split_x = 0.5 * (max(r["x2"] for r in left) + min(r["x1"] for r in right))

        if best_split_x is not None:
            left = [r for r in items if 0.5 * (r["x1"] + r["x2"]) < best_split_x]
            right = [r for r in items if 0.5 * (r["x1"] + r["x2"]) >= best_split_x]
            if left and right:
                heights = sorted(r["h"] for r in items)
                med_h = heights[len(heights) // 2]
                row_tol = max(8.0, med_h * 0.55)
                right_cell_like = len(right) >= 2 and all(
                    len(str(r.get("text", "")).split()) <= 4
                    and not str(r.get("text", "")).endswith((".", "!", "?"))
                    and any(abs(r["yc"] - l["yc"]) <= row_tol for l in left)
                    for r in right
                )
                multi_col_left = sum(
                    1 for r in right if sum(1 for l in left if abs(l["yc"] - r["yc"]) <= row_tol) >= 2
                ) >= 2
                has_numeric_col = any(any(ch.isdigit() for ch in str(r.get("text", ""))) for r in right)
                if not (right_cell_like and (multi_col_left or has_numeric_col)):
                    return cls._sort_column_aware(left, page_width) + cls._sort_column_aware(right, page_width)

        heights = sorted(r["h"] for r in items)
        med_h = heights[len(heights) // 2]
        row_tol = max(8.0, med_h * 0.55)
        y_sorted = sorted(items, key=lambda r: (r["yc"], r["x1"]))
        out: List[Dict[str, Any]] = []
        row: List[Dict[str, Any]] = [y_sorted[0]]
        ref_y = y_sorted[0]["yc"]
        for it in y_sorted[1:]:
            if abs(it["yc"] - ref_y) <= row_tol:
                row.append(it)
            else:
                out.extend(sorted(row, key=lambda r: r["x1"]))
                row = [it]
                ref_y = it["yc"]
        if row:
            out.extend(sorted(row, key=lambda r: r["x1"]))
        return out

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
