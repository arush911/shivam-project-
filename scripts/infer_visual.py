"""Standalone visual document region classification inference script."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.visual_document_classifier import get_visual_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description="ResNet-18 Visual Document Layout Classifier Inference")
    parser.add_argument("--image", required=True, help="Path to document page or region image (PNG/JPG).")
    parser.add_argument(
        "--segment-regions",
        action="store_true",
        help="Run OpenCV layout region segmentation and classify each detected region.",
    )
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise SystemExit(f"Image file not found: {img_path}")

    classifier = get_visual_classifier()
    with Image.open(img_path) as img:
        if args.segment_regions:
            result = classifier.classify_page_and_regions(
                img, doc_id=img_path.name, page_number=1, include_previews=False
            )
        else:
            result = classifier.classify_image(img, region_id=img_path.name, include_preview=False).to_dict()

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
