"""Visual Document Understanding module using ResNet-18 transfer learning.

Responsibilities:
- Automatic device selection (CUDA when compatible GPU + CUDA PyTorch exist, else CPU).
- Cached model loading (no per-request weight reloads).
- ImageNet-pretrained ResNet-18 backbone with custom document layout classification head.
- Page and OpenCV-segmented region visual classification with confidence-thresholded
  'Other / Unknown' fallback.

Important scope note:
ResNet-18 performs VISUAL document layout classification ONLY (e.g., Paragraph/Text,
Heading/Title, Table, Figure/Image, List/Structured Block). It does NOT parse text
semantics or perform question answering.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "resnet18_doclaynet.pt"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "models" / "resnet18_config.json"

DEFAULT_CLASS_FOLDERS: List[str] = [
    "Paragraph_Text",
    "Heading_Title",
    "Table",
    "Figure_Image",
    "List_Structured",
]

CLASS_DISPLAY_MAP: Dict[str, str] = {
    "Paragraph_Text": "Paragraph / Text",
    "Heading_Title": "Heading / Title",
    "Table": "Table",
    "Figure_Image": "Figure / Image",
    "List_Structured": "List / Structured Block",
}

FALLBACK_CLASS_LABEL = "Other / Unknown"
DEFAULT_CONFIDENCE_THRESHOLD = 0.45


def detect_compute_device() -> Dict[str, Any]:
    """Detect whether CUDA is available and compatible, falling back cleanly to CPU."""
    cuda_available = bool(torch.cuda.is_available())
    device_name = "CPU"
    selected = "cpu"
    cuda_version = getattr(torch.version, "cuda", None)

    if cuda_available:
        try:
            idx = torch.cuda.current_device()
            device_name = torch.cuda.get_device_name(idx)
            # Quick tensor sanity check to ensure compatible CUDA execution
            probe = torch.zeros(1, device=f"cuda:{idx}")
            _ = probe + 1
            selected = f"cuda:{idx}"
        except Exception as exc:
            logger.warning("CUDA reported available but failed runtime probe (%s); falling back to CPU.", exc)
            cuda_available = False
            selected = "cpu"
            device_name = "CPU (CUDA probe failed)"

    return {
        "device": selected,
        "cuda_available": cuda_available,
        "device_name": device_name,
        "torch_version": torch.__version__,
        "cuda_toolkit_version": cuda_version,
    }


def build_resnet18_model(num_classes: int, use_imagenet_weights: bool = True) -> Tuple[nn.Module, str]:
    """Build ResNet-18 with ImageNet pretrained backbone and custom classification head."""
    weights_desc = "ImageNet-1K (ResNet18_Weights.DEFAULT)"
    if use_imagenet_weights:
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception as exc:
            logger.warning("Could not load ImageNet pretrained weights (%s); initializing random weights.", exc)
            model = models.resnet18(weights=None)
            weights_desc = "Random initialization (pretrained weights unavailable offline)"
    else:
        model = models.resnet18(weights=None)
        weights_desc = "Checkpoint-loaded architecture"

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(in_features, num_classes),
    )
    return model, weights_desc


def get_eval_transform() -> transforms.Compose:
    """Standard ImageNet-normalized evaluation transform for ResNet-18."""
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def sort_boxes_reading_order(
    boxes: List[Tuple[int, int, int, int]],
    page_width: int,
) -> List[Tuple[int, int, int, int]]:
    """Order 2D bounding boxes deterministically using recursive X/Y gutter cuts.

    Detects clean vertical column gutters (>= 3.5% of page width with >= 2 boxes on
    both left and right sides) so multi-column pages read column-by-column rather
    than interleaving across gutters, and sorts within each column top-to-bottom.
    """
    if len(boxes) <= 1:
        return list(boxes)

    # Search for a vertical gutter that partitions boxes cleanly into left/right sets
    min_gutter = max(16, int(page_width * 0.035))
    sorted_x = sorted(boxes, key=lambda b: b[0])
    best_split_x: Optional[float] = None
    best_gap = 0

    for i in range(len(sorted_x) - 1):
        left_group = sorted_x[: i + 1]
        right_group = sorted_x[i + 1 :]
        if len(left_group) < 2 or len(right_group) < 2:
            continue
        max_left_right_edge = max(b[0] + b[2] for b in left_group)
        min_right_left_edge = min(b[0] for b in right_group)
        gap = min_right_left_edge - max_left_right_edge
        if gap >= min_gutter and gap > best_gap:
            best_gap = gap
            best_split_x = (max_left_right_edge + min_right_left_edge) / 2.0

    if best_split_x is not None:
        left = [b for b in boxes if (b[0] + b[2] / 2.0) < best_split_x]
        right = [b for b in boxes if (b[0] + b[2] / 2.0) >= best_split_x]
        if left and right:
            return sort_boxes_reading_order(left, page_width) + sort_boxes_reading_order(right, page_width)

    # Single column / row strip: cluster by vertical center proximity rather than fixed pixel bins
    heights = sorted(b[3] for b in boxes)
    med_h = heights[len(heights) // 2]
    row_tol = max(18, int(med_h * 0.45))

    y_sorted = sorted(boxes, key=lambda b: (b[1], b[0]))
    ordered: List[Tuple[int, int, int, int]] = []
    cur_row: List[Tuple[int, int, int, int]] = [y_sorted[0]]
    row_ref_y = y_sorted[0][1]

    for b in y_sorted[1:]:
        if abs(b[1] - row_ref_y) <= row_tol:
            cur_row.append(b)
        else:
            ordered.extend(sorted(cur_row, key=lambda item: item[0]))
            cur_row = [b]
            row_ref_y = b[1]
    if cur_row:
        ordered.extend(sorted(cur_row, key=lambda item: item[0]))
    return ordered


def _suppress_outer_page_frame(gray_thresh: np.ndarray) -> np.ndarray:
    """Remove thin outer border rectangles (>=78% span) so internal text/tables segment cleanly."""
    h, w = gray_thresh.shape[:2]
    cleaned = gray_thresh.copy()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    for lbl in range(1, num_labels):
        bx, by, bw, bh, area = stats[lbl]
        if bw > 0.78 * w and bh > 0.78 * h and area < 0.12 * (w * h):
            cleaned[labels == lbl] = 0
    return cleaned


def _merge_vertically_close_boxes(
    boxes: List[Tuple[int, int, int, int]],
    y_gap_tol: int = 10,
) -> List[Tuple[int, int, int, int]]:
    """Merge overlapping or tightly aligned horizontal text-strip boxes to avoid line slicing."""
    if len(boxes) <= 1:
        return list(boxes)
    merged: List[Tuple[int, int, int, int]] = []
    for bx, by, bw, bh in sorted(boxes, key=lambda b: (b[1], b[0])):
        x1, y1, x2, y2 = bx, by, bx + bw, by + bh
        placed = False
        for i, (mx, my, mw, mh) in enumerate(merged):
            mx2, my2 = mx + mw, my + mh
            # Check substantial horizontal overlap and touching/overlapping vertical bands
            horiz_overlap = min(x2, mx2) - max(x1, mx)
            min_w = min(bw, mw)
            v_gap = max(0, max(y1 - my2, my - y2))
            if horiz_overlap >= 0.45 * min_w and v_gap <= y_gap_tol:
                nx1 = min(x1, mx)
                ny1 = min(y1, my)
                nx2 = max(x2, mx2)
                ny2 = max(y2, my2)
                merged[i] = (nx1, ny1, nx2 - nx1, ny2 - ny1)
                placed = True
                break
        if not placed:
            merged.append((bx, by, bw, bh))
    return merged


def segment_page_regions(
    pil_image: Image.Image,
    max_regions: int = 12,
    min_area_ratio: float = 0.008,
    crop_pad: Optional[int] = None,
) -> List[Tuple[Tuple[int, int, int, int], Image.Image]]:
    """Deterministically detect layout regions on a document page via OpenCV morphology.

    Uses adaptive thresholding, outer-border frame suppression, horizontal/vertical
    morphological dilation, proportional boundary padding (>= 16 px by default to
    prevent line/character clipping), and column-aware reading-order sorting.
    """
    rgb = pil_image.convert("RGB")
    w, h = rgb.size
    page_area = float(w * h)
    arr = np.array(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Invert binary mask: foreground ink = 255, background = 0
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    thresh = _suppress_outer_page_frame(thresh)

    # Dilate gently in 1 iteration so multi-word lines join horizontally into paragraphs
    # without over-merging distinct separated blocks into a single monolithic box.
    kx = max(14, int(w * 0.024))
    ky = max(5, int(h * 0.008))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area / page_area < min_area_ratio:
            continue
        if bw < 28 or bh < 18:
            continue
        # Skip degenerate full-page border boxes covering >92% of the page
        if area / page_area > 0.92 and len(contours) > 1:
            continue
        boxes.append((bx, by, bw, bh))

    boxes = _merge_vertically_close_boxes(boxes, y_gap_tol=max(4, int(h * 0.003)))
    boxes = sort_boxes_reading_order(boxes, page_width=w)
    boxes = boxes[:max_regions]

    if not boxes:
        boxes = [(0, 0, w, h)]

    # Phase 3 fix: generous proportional padding (>= 16 px) instead of tight 4 px so
    # ascenders, descenders, edge characters, and periods are never sliced off.
    pad = crop_pad if crop_pad is not None else max(16, int(min(w, h) * 0.015))
    regions: List[Tuple[Tuple[int, int, int, int], Image.Image]] = []
    for bx, by, bw, bh in boxes:
        x1 = max(0, bx - pad)
        y1 = max(0, by - pad)
        x2 = min(w, bx + bw + pad)
        y2 = min(h, by + bh + pad)
        regions.append(((x1, y1, x2 - x1, y2 - y1), rgb.crop((x1, y1, x2, y2))))
    return regions


@dataclass
class RegionClassification:
    """Visual classification result for a single page or document region."""

    region_id: str
    page_number: int
    bbox: List[int]
    predicted_class: str
    raw_top_class: str
    confidence: float
    low_confidence_fallback: bool
    class_probabilities: Dict[str, float]
    device_used: str
    inference_time_ms: float
    model_info: Dict[str, Any]
    preview_data_url: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VisualDocumentClassifier:
    """Cached ResNet-18 visual layout classifier with automatic CUDA/CPU support."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        config_path: Path = DEFAULT_CONFIG_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path)
        self.confidence_threshold = confidence_threshold
        self.device_info = detect_compute_device()
        self.device = torch.device(self.device_info["device"])
        self.transform = get_eval_transform()

        self.class_keys: List[str] = list(DEFAULT_CLASS_FOLDERS)
        self.class_display: List[str] = [CLASS_DISPLAY_MAP[k] for k in self.class_keys]
        self.model_status: str = "uninitialized"
        self.pretrained_source: str = "ImageNet-1K (ResNet18_Weights.DEFAULT)"
        self.training_metadata: Dict[str, Any] = {}
        self.model: Optional[nn.Module] = None

        self._load_model()

    def _load_model(self) -> None:
        """Load trained checkpoint if available, else initialize ImageNet backbone cleanly."""
        if self.config_path.exists():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
                self.training_metadata = cfg
                if cfg.get("class_keys"):
                    self.class_keys = list(cfg["class_keys"])
                    self.class_display = [CLASS_DISPLAY_MAP.get(k, k) for k in self.class_keys]
            except Exception as exc:
                logger.warning("Failed to parse ResNet config %s: %s", self.config_path, exc)

        if self.checkpoint_path.exists():
            try:
                ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
                if isinstance(ckpt, dict) and "class_keys" in ckpt:
                    self.class_keys = list(ckpt["class_keys"])
                    self.class_display = [CLASS_DISPLAY_MAP.get(k, k) for k in self.class_keys]
                model, _ = build_resnet18_model(len(self.class_keys), use_imagenet_weights=False)
                state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                model.load_state_dict(state_dict)
                model.to(self.device)
                model.eval()
                self.model = model
                self.model_status = "trained_transfer_learning"
                logger.info("Loaded trained ResNet-18 checkpoint on device '%s'.", self.device)
                return
            except Exception as exc:
                logger.error("Failed to load ResNet-18 checkpoint %s: %s", self.checkpoint_path, exc)

        # Fallback: ImageNet pretrained backbone with untrained custom classification head
        model, weights_desc = build_resnet18_model(len(self.class_keys), use_imagenet_weights=True)
        model.to(self.device)
        model.eval()
        self.model = model
        self.pretrained_source = weights_desc
        self.model_status = "untrained_classification_head"
        logger.warning(
            "No trained checkpoint at %s; ResNet-18 loaded with untrained head on %s.",
            self.checkpoint_path,
            self.device,
        )

    def reload(self) -> None:
        """Reload model weights from disk (e.g., after training completes)."""
        self.device_info = detect_compute_device()
        self.device = torch.device(self.device_info["device"])
        self._load_model()

    def get_status(self) -> Dict[str, Any]:
        return {
            "architecture": "ResNet-18 (CNN, Transfer Learning)",
            "role_scope": "Visual document layout region classification only (no NLP or QA).",
            "model_status": self.model_status,
            "checkpoint_exists": self.checkpoint_path.exists(),
            "checkpoint_path": str(self.checkpoint_path),
            "pretrained_source": self.pretrained_source,
            "classes": self.class_display,
            "fallback_class": FALLBACK_CLASS_LABEL,
            "confidence_threshold": self.confidence_threshold,
            "device_info": self.device_info,
            "training_metadata": self.training_metadata,
        }

    def classify_image(
        self,
        pil_image: Image.Image,
        region_id: str = "page_1_full",
        page_number: int = 1,
        bbox: Optional[List[int]] = None,
        include_preview: bool = False,
    ) -> RegionClassification:
        """Classify a single PIL image or cropped region with ResNet-18."""
        assert self.model is not None
        rgb = pil_image.convert("RGB")
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        prob_map = {
            self.class_display[i]: round(float(probs[i]), 4)
            for i in range(len(self.class_display))
        }
        top_idx = int(np.argmax(probs))
        raw_top = self.class_display[top_idx]
        confidence = round(float(probs[top_idx]), 4)

        low_conf = confidence < self.confidence_threshold
        predicted = FALLBACK_CLASS_LABEL if low_conf else raw_top

        preview_url: Optional[str] = None
        if include_preview:
            preview_url = self._make_thumbnail_data_url(rgb)

        w, h = rgb.size
        return RegionClassification(
            region_id=region_id,
            page_number=page_number,
            bbox=bbox if bbox is not None else [0, 0, w, h],
            predicted_class=predicted,
            raw_top_class=raw_top,
            confidence=confidence,
            low_confidence_fallback=low_conf,
            class_probabilities=prob_map,
            device_used=self.device_info["device"],
            inference_time_ms=round(elapsed_ms, 3),
            model_info={
                "architecture": "ResNet-18",
                "model_status": self.model_status,
                "device_name": self.device_info["device_name"],
            },
            preview_data_url=preview_url,
        )

    def classify_page_and_regions(
        self,
        pil_image: Image.Image,
        doc_id: str,
        page_number: int = 1,
        max_regions: int = 10,
        include_previews: bool = True,
        presegmented_regions: Optional[List[Tuple[Tuple[int, int, int, int], Image.Image]]] = None,
        return_crops: bool = False,
    ) -> Any:
        """Segment a page deterministically (or reuse presegmented crops) and run ResNet-18."""
        regions = (
            presegmented_regions
            if presegmented_regions is not None
            else segment_page_regions(pil_image, max_regions=max_regions)
        )
        region_results: List[RegionClassification] = []
        total_ms = 0.0

        for idx, ((bx, by, bw, bh), crop_img) in enumerate(regions, start=1):
            rid = f"{doc_id}#page{page_number}_reg{idx}"
            res = self.classify_image(
                crop_img,
                region_id=rid,
                page_number=page_number,
                bbox=[bx, by, bw, bh],
                include_preview=include_previews,
            )
            region_results.append(res)
            total_ms += res.inference_time_ms

        annotated_preview = self._make_annotated_page_data_url(pil_image, region_results) if include_previews else None

        class_counts: Dict[str, int] = {}
        for r in region_results:
            class_counts[r.predicted_class] = class_counts.get(r.predicted_class, 0) + 1

        payload = {
            "doc_id": doc_id,
            "page_number": page_number,
            "region_count": len(region_results),
            "class_summary": class_counts,
            "total_inference_ms": round(total_ms, 3),
            "device_used": self.device_info["device"],
            "model_status": self.model_status,
            "annotated_page_data_url": annotated_preview,
            "regions": [r.to_dict() for r in region_results],
        }
        if return_crops:
            return payload, regions
        return payload

    @staticmethod
    def _make_thumbnail_data_url(rgb: Image.Image, max_dim: int = 260) -> str:
        copy = rgb.copy()
        copy.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        copy.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    @staticmethod
    def _make_annotated_page_data_url(
        rgb: Image.Image,
        results: List[RegionClassification],
        max_dim: int = 720,
    ) -> str:
        arr = np.array(rgb.convert("RGB")).copy()
        palette = {
            "Paragraph / Text": (30, 58, 95),
            "Heading / Title": (146, 64, 14),
            "Table": (4, 120, 87),
            "Figure / Image": (109, 40, 217),
            "List / Structured Block": (15, 118, 110),
            "Other / Unknown": (100, 116, 139),
        }
        for idx, r in enumerate(results, start=1):
            x, y, w, h = r.bbox
            color = palette.get(r.predicted_class, (51, 65, 85))
            cv2.rectangle(arr, (x, y), (x + w, y + h), color, 2)
            label = f"R{idx}: {r.predicted_class.split('/')[0].strip()} ({r.confidence:.2f})"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ly = max(th + 6, y - 4)
            cv2.rectangle(arr, (x, ly - th - 6), (x + tw + 8, ly + 2), color, -1)
            cv2.putText(
                arr,
                label,
                (x + 4, ly - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        annotated = Image.fromarray(arr)
        annotated.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"


_CACHED_CLASSIFIER: Optional[VisualDocumentClassifier] = None


def get_visual_classifier() -> VisualDocumentClassifier:
    """Return process-wide cached VisualDocumentClassifier instance."""
    global _CACHED_CLASSIFIER
    if _CACHED_CLASSIFIER is None:
        _CACHED_CLASSIFIER = VisualDocumentClassifier()
    return _CACHED_CLASSIFIER
