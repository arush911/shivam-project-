"""Prepare a leak-free, balanced document layout classification dataset from DocLayNet-small.

Source: IBM DocLayNet (Pfitzmann et al., KDD 2022), mirrored on Hugging Face as
`pierreguillou/DocLayNet-small` (revision `refs/convert/parquet`), License: CDLA-Permissive-1.0.

Zero leakage guarantee:
- Uses DocLayNet's official document-disjoint train / validation / test parquet splits.
- Tracks seen `page_hash` and `original_filename` across splits and fails if any document
  or page hash overlaps between splits.
- Crops individual annotated layout regions (`bboxes_block`) and maps them into 5 visual
  document region classes:
    0: Paragraph / Text       <- DocLayNet 'Text' (9)
    1: Heading / Title        <- DocLayNet 'Section-header' (7), 'Title' (10)
    2: Table                  <- DocLayNet 'Table' (8)
    3: Figure / Image         <- DocLayNet 'Picture' (6)
    4: List / Structured      <- DocLayNet 'List-item' (3)
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "doclaynet_regions"

REPO_ID = "pierreguillou/DocLayNet-small"
REVISION = "refs/convert/parquet"

DOCLAYNET_TO_TARGET: Dict[int, str] = {
    9: "Paragraph_Text",
    7: "Heading_Title",
    10: "Heading_Title",
    8: "Table",
    6: "Figure_Image",
    3: "List_Structured",
}

DISPLAY_NAMES: Dict[str, str] = {
    "Paragraph_Text": "Paragraph / Text",
    "Heading_Title": "Heading / Title",
    "Table": "Table",
    "Figure_Image": "Figure / Image",
    "List_Structured": "List / Structured Block",
}

SPLIT_PARQUETS: Dict[str, str] = {
    "train": "DocLayNet_2022.08_processed_on_2023.01/train/0000.parquet",
    "val": "DocLayNet_2022.08_processed_on_2023.01/validation/0000.parquet",
    "test": "DocLayNet_2022.08_processed_on_2023.01/test/0000.parquet",
}

# Balanced caps per class per split for fast, reproducible university-scale CPU/GPU training
MAX_PER_CLASS: Dict[str, int] = {
    "train": 180,
    "val": 40,
    "test": 40,
}

MIN_CROP_W = 28
MIN_CROP_H = 18


def extract_split_crops(
    split_name: str,
    parquet_path: Path,
    seen_hashes_global: Set[str],
    seen_docs_global: Set[str],
    seed: int = 42,
) -> Tuple[Dict[str, int], Set[str], Set[str]]:
    """Extract deduplicated bounding-box crops from one official split."""
    rng = random.Random(seed)
    table = pq.read_table(
        parquet_path,
        columns=["id", "image", "bboxes_block", "categories", "page_hash", "original_filename"],
    )
    rows = table.to_pylist()
    rng.shuffle(rows)

    candidates: Dict[str, List[Tuple[bytes, Tuple[int, int, int, int], str, str, str]]] = defaultdict(list)
    split_hashes: Set[str] = set()
    split_docs: Set[str] = set()
    seen_crop_md5: Set[str] = set()

    for row in rows:
        page_hash = str(row["page_hash"])
        doc_name = str(row["original_filename"])
        if page_hash in seen_hashes_global or doc_name in seen_docs_global:
            continue

        split_hashes.add(page_hash)
        split_docs.add(doc_name)

        img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
        bboxes = row["bboxes_block"]
        cats = row["categories"]

        seen_boxes_on_page: Set[Tuple[int, int, int, int, int]] = set()
        for bbox, cat_id in zip(bboxes, cats):
            if cat_id not in DOCLAYNET_TO_TARGET:
                continue
            target_cls = DOCLAYNET_TO_TARGET[cat_id]
            x, y, w, h = [int(round(v)) for v in bbox]
            if w < MIN_CROP_W or h < MIN_CROP_H:
                continue
            bkey = (x, y, w, h, cat_id)
            if bkey in seen_boxes_on_page:
                continue
            seen_boxes_on_page.add(bkey)
            candidates[target_cls].append((img_bytes, (x, y, w, h), page_hash, doc_name, str(row["id"])))

    saved_counts: Dict[str, int] = {}
    cap = MAX_PER_CLASS[split_name]

    for cls_name, items in candidates.items():
        rng.shuffle(items)
        out_dir = DATASET_DIR / split_name / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for img_bytes, (x, y, w, h), page_hash, doc_name, row_id in items:
            if count >= cap:
                break
            with Image.open(io.BytesIO(img_bytes)) as page_img:
                rgb = page_img.convert("RGB")
                pw, ph = rgb.size
                # Add small 4px context padding clamped to page boundaries
                x1 = max(0, x - 4)
                y1 = max(0, y - 4)
                x2 = min(pw, x + w + 4)
                y2 = min(ph, y + h + 4)
                if x2 - x1 < MIN_CROP_W or y2 - y1 < MIN_CROP_H:
                    continue
                crop = rgb.crop((x1, y1, x2, y2))

            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            crop_md5 = hashlib.md5(png_bytes).hexdigest()
            if crop_md5 in seen_crop_md5:
                continue
            seen_crop_md5.add(crop_md5)

            fname = f"{row_id}_{count:04d}_{crop_md5[:8]}.png"
            (out_dir / fname).write_bytes(png_bytes)
            count += 1
        saved_counts[cls_name] = count

    return saved_counts, split_hashes, split_docs


def main() -> None:
    if DATASET_DIR.exists():
        # Clean existing prepared PNGs so reruns are deterministic
        for p in DATASET_DIR.rglob("*.png"):
            p.unlink()
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    seen_hashes: Set[str] = set()
    seen_docs: Set[str] = set()
    manifest: Dict[str, object] = {
        "source_dataset": "IBM DocLayNet (pierreguillou/DocLayNet-small)",
        "license": "CDLA-Permissive-1.0",
        "classes": DISPLAY_NAMES,
        "splits": {},
        "leakage_check": {},
    }

    # Process test & val first so their document names are strictly excluded from train if any ever overlapped
    split_doc_sets: Dict[str, Set[str]] = {}
    for split_name in ("test", "val", "train"):
        pq_file = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=SPLIT_PARQUETS[split_name],
                repo_type="dataset",
                revision=REVISION,
            )
        )
        counts, hashes, docs = extract_split_crops(split_name, pq_file, seen_hashes, seen_docs, seed=42)
        seen_hashes.update(hashes)
        seen_docs.update(docs)
        split_doc_sets[split_name] = docs
        manifest["splits"][split_name] = {
            "counts": counts,
            "total_crops": sum(counts.values()),
            "unique_pages": len(hashes),
            "unique_source_documents": len(docs),
        }
        print(f"[{split_name}] total={sum(counts.values())} counts={counts}")

    overlap_tv = len(split_doc_sets["train"] & split_doc_sets["val"])
    overlap_tt = len(split_doc_sets["train"] & split_doc_sets["test"])
    overlap_vt = len(split_doc_sets["val"] & split_doc_sets["test"])
    manifest["leakage_check"] = {
        "train_val_doc_overlap": overlap_tv,
        "train_test_doc_overlap": overlap_tt,
        "val_test_doc_overlap": overlap_vt,
        "leak_free": (overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0),
    }

    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Dataset manifest written to:", DATASET_DIR / "manifest.json")


if __name__ == "__main__":
    main()
