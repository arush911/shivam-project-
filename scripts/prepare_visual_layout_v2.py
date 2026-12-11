"""Phase 2: Leak-free, near-duplicate-aware Visual Document Layout Dataset Builder (v2).

Sources (both CDLA-Permissive-1.0):
1. IBM DocLayNet-base (`pierreguillou/DocLayNet-base`, `refs/convert/parquet`):
   Human-annotated layout blocks across 6 document domains (financial reports, manuals,
   laws/regulations, scientific articles, patents, government tenders).
   Supports 9 well-populated unified layout classes:
     - Paragraph_Text     (DocLayNet 9: Text)
     - Heading_Title      (DocLayNet 7: Section-header, 10: Title)
     - Table              (DocLayNet 8: Table)
     - Figure_Image       (DocLayNet 6: Picture)
     - List_Structured    (DocLayNet 3: List-item)
     - Caption            (DocLayNet 0: Caption)
     - Header             (DocLayNet 5: Page-header)
     - Footer             (DocLayNet 4: Page-footer)
     - Formula_Equation   (DocLayNet 2: Formula)
   Excluded from training classes due to insufficient/absent annotations:
     - Footnote (only 32 test / 43 val blocks in DocLayNet-base)
     - Page Number (0 standalone annotations in DocLayNet / PubLayNet / DocBank)

2. IBM PubLayNet (`creative-graphic-design/PubLayNet`, `validation-00000-of-00008.parquet`):
   Machine-annotated biomedical articles (5 classes: text, title, list, table, figure).
   Kept cleanly separated as `publaynet_cross_domain` evaluation split so 5-class PubLayNet
   annotations do not contaminate 9-class DocLayNet ground truth.

Leakage & Near-Duplicate Guards:
- Preserves official document-disjoint DocLayNet train/validation/test splits.
- Rejects any document (`original_filename`) or page (`page_hash`) overlapping across splits.
- Deduplicates crops both by exact MD5 and 64-bit perceptual difference hash (dHash Hamming <= 4)
  across test -> val -> train so boilerplate headers/footers/logos cannot leak across splits.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_V2_DIR = PROJECT_ROOT / "data" / "visual_layout_v2"

DOCLAYNET_REPO = "pierreguillou/DocLayNet-base"
DOCLAYNET_REV = "refs/convert/parquet"

PUBLAYNET_REPO = "creative-graphic-design/PubLayNet"

DOCLAYNET_TO_UNIFIED: Dict[int, str] = {
    9: "Paragraph_Text",
    7: "Heading_Title",
    10: "Heading_Title",
    8: "Table",
    6: "Figure_Image",
    3: "List_Structured",
    0: "Caption",
    5: "Header",
    4: "Footer",
    2: "Formula_Equation",
}

PUBLAYNET_TO_UNIFIED: Dict[int, str] = {
    0: "Paragraph_Text",
    1: "Heading_Title",
    2: "List_Structured",
    3: "Table",
    4: "Figure_Image",
}

UNIFIED_DISPLAY_NAMES: Dict[str, str] = {
    "Paragraph_Text": "Paragraph / Text",
    "Heading_Title": "Heading / Title",
    "Table": "Table",
    "Figure_Image": "Figure / Image",
    "List_Structured": "List / Structured Block",
    "Caption": "Caption",
    "Header": "Header",
    "Footer": "Footer",
    "Formula_Equation": "Formula / Equation",
}

DOCLAYNET_SPLIT_FILES: Dict[str, List[str]] = {
    "test": ["DocLayNet_2022.08_processed_on_2023.01/test/0000.parquet"],
    "val": ["DocLayNet_2022.08_processed_on_2023.01/validation/0000.parquet"],
    "train": [
        "DocLayNet_2022.08_processed_on_2023.01/train/0000.parquet",
        "DocLayNet_2022.08_processed_on_2023.01/train/0005.parquet",
    ],
}

# Balanced class caps per split (high enough for strong representation without extreme skew)
MAX_PER_CLASS: Dict[str, int] = {
    "test": 160,
    "val": 180,
    "train": 650,
}

MIN_CROP_W = 24
MIN_CROP_H = 14
DHASH_HAMMING_THRESHOLD = 4


def compute_dhash64(rgb_img: Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash (dHash) for near-duplicate detection."""
    gray = rgb_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def hamming_distance64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class DeduplicationIndex:
    """Tracks exact MD5 and per-class perceptual dHash signatures across splits."""

    def __init__(self, hamming_threshold: int = DHASH_HAMMING_THRESHOLD) -> None:
        self.seen_md5: Set[str] = set()
        # Bucket dHashes by top 12 bits? At ~7k crops (~800/class), linear scan over class list is <0.1ms
        self.dhashes_by_class: Dict[str, List[int]] = defaultdict(list)
        self.hamming_threshold = hamming_threshold
        self.exact_dups_skipped = 0
        self.near_dups_skipped = 0

    def is_duplicate_and_register(self, cls_name: str, png_bytes: bytes, rgb_img: Image.Image) -> Tuple[bool, str]:
        md5 = hashlib.md5(png_bytes).hexdigest()
        if md5 in self.seen_md5:
            self.exact_dups_skipped += 1
            return True, md5

        dh = compute_dhash64(rgb_img)
        for prev_dh in self.dhashes_by_class[cls_name]:
            if hamming_distance64(dh, prev_dh) <= self.hamming_threshold:
                self.near_dups_skipped += 1
                return True, md5

        self.seen_md5.add(md5)
        self.dhashes_by_class[cls_name].append(dh)
        return False, md5


def extract_doclaynet_split(
    split_name: str,
    parquet_filenames: List[str],
    seen_hashes_global: Set[str],
    seen_docs_global: Set[str],
    dedup: DeduplicationIndex,
    seed: int = 42,
) -> Tuple[Dict[str, int], Set[str], Set[str], Dict[str, int]]:
    rng = random.Random(seed)
    candidates: Dict[str, List[Tuple[bytes, Tuple[int, int, int, int], str, str, str, str]]] = defaultdict(list)
    split_hashes: Set[str] = set()
    split_docs: Set[str] = set()
    raw_eligible_counts: Dict[str, int] = Counter()

    for fn in parquet_filenames:
        pq_path = Path(
            hf_hub_download(repo_id=DOCLAYNET_REPO, filename=fn, repo_type="dataset", revision=DOCLAYNET_REV)
        )
        table = pq.read_table(
            pq_path,
            columns=["id", "image", "bboxes_block", "categories", "page_hash", "original_filename", "doc_category"],
        )
        rows = table.to_pylist()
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
            doc_cat = str(row.get("doc_category", "unknown"))

            seen_boxes_on_page: Set[Tuple[int, int, int, int, int]] = set()
            for bbox, cat_id in zip(bboxes, cats):
                if cat_id not in DOCLAYNET_TO_UNIFIED:
                    continue
                target_cls = DOCLAYNET_TO_UNIFIED[cat_id]
                x, y, w, h = [int(round(v)) for v in bbox]
                if w < MIN_CROP_W or h < MIN_CROP_H:
                    continue
                bkey = (x, y, w, h, cat_id)
                if bkey in seen_boxes_on_page:
                    continue
                seen_boxes_on_page.add(bkey)
                raw_eligible_counts[target_cls] += 1
                candidates[target_cls].append(
                    (img_bytes, (x, y, w, h), page_hash, doc_name, str(row["id"]), doc_cat)
                )

    saved_counts: Dict[str, int] = {}
    cap = MAX_PER_CLASS[split_name]
    domain_counts: Dict[str, int] = Counter()

    for cls_name in sorted(UNIFIED_DISPLAY_NAMES.keys()):
        items = candidates.get(cls_name, [])
        rng.shuffle(items)
        out_dir = DATASET_V2_DIR / split_name / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0

        for img_bytes, (x, y, w, h), page_hash, doc_name, row_id, doc_cat in items:
            if count >= cap:
                break
            with Image.open(io.BytesIO(img_bytes)) as page_img:
                rgb = page_img.convert("RGB")
                pw, ph = rgb.size
                x1 = max(0, x - 8)
                y1 = max(0, y - 8)
                x2 = min(pw, x + w + 8)
                y2 = min(ph, y + h + 8)
                if x2 - x1 < MIN_CROP_W or y2 - y1 < MIN_CROP_H:
                    continue
                crop = rgb.crop((x1, y1, x2, y2))

            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            png_bytes = buf.getvalue()

            is_dup, crop_md5 = dedup.is_duplicate_and_register(cls_name, png_bytes, crop)
            if is_dup:
                continue

            fname = f"dln_{row_id}_{count:04d}_{crop_md5[:8]}.png"
            (out_dir / fname).write_bytes(png_bytes)
            domain_counts[doc_cat] += 1
            count += 1

        saved_counts[cls_name] = count

    return saved_counts, split_hashes, split_docs, dict(domain_counts)


def extract_publaynet_cross_domain(
    dedup: DeduplicationIndex,
    cap_per_class: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Extract a clean 5-class cross-domain evaluation set from PubLayNet validation."""
    rng = random.Random(seed)
    local_cached = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "datasets--creative-graphic-design--PubLayNet"
        / "local_parquet"
        / "validation-00000-of-00008.parquet"
    )
    if local_cached.exists():
        pq_path = local_cached
    else:
        pq_path = Path(
            hf_hub_download(
                repo_id=PUBLAYNET_REPO,
                filename="data/validation-00000-of-00008.parquet",
                repo_type="dataset",
                revision="main",
            )
        )
    table = pq.read_table(pq_path, columns=["image_id", "file_name", "image", "annotations"])
    rows = table.to_pylist()

    candidates: Dict[str, List[Tuple[bytes, Tuple[int, int, int, int], str]]] = defaultdict(list)
    unique_pages: Set[str] = set()

    for row in rows:
        fname = str(row["file_name"])
        unique_pages.add(fname)
        img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
        anns = row["annotations"]
        # Handle either list-of-dicts or dict-of-lists pyarrow schema
        if isinstance(anns, dict):
            bboxes = anns.get("bbox", [])
            cats = anns.get("category", [])
            for b, cobj in zip(bboxes, cats):
                # HF PubLayNet stores 0-indexed ClassLabel in cobj["name"] (0:text..4:figure)
                # and 1-indexed COCO id in cobj["category_id"] (1..5).
                if isinstance(cobj, dict):
                    cid = int(cobj["name"]) if "name" in cobj else int(cobj["category_id"]) - 1
                else:
                    cid = int(cobj) - 1
                if cid not in PUBLAYNET_TO_UNIFIED:
                    continue
                x, y, w, h = [int(round(v)) for v in b]
                if w >= MIN_CROP_W and h >= MIN_CROP_H:
                    candidates[PUBLAYNET_TO_UNIFIED[cid]].append((img_bytes, (x, y, w, h), str(row["image_id"])))
        elif isinstance(anns, list):
            for ann in anns:
                cobj = ann.get("category")
                if isinstance(cobj, dict):
                    cid = int(cobj["name"]) if "name" in cobj else int(cobj.get("category_id", 0)) - 1
                else:
                    cid = int(ann.get("category_id", 0)) - 1
                if cid not in PUBLAYNET_TO_UNIFIED:
                    continue
                x, y, w, h = [int(round(v)) for v in ann["bbox"]]
                if w >= MIN_CROP_W and h >= MIN_CROP_H:
                    candidates[PUBLAYNET_TO_UNIFIED[cid]].append((img_bytes, (x, y, w, h), str(row["image_id"])))

    saved_counts: Dict[str, int] = {}
    for cls_name in sorted(set(PUBLAYNET_TO_UNIFIED.values())):
        items = candidates.get(cls_name, [])
        rng.shuffle(items)
        out_dir = DATASET_V2_DIR / "publaynet_cross_domain" / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for img_bytes, (x, y, w, h), img_id in items:
            if count >= cap_per_class:
                break
            with Image.open(io.BytesIO(img_bytes)) as page_img:
                rgb = page_img.convert("RGB")
                pw, ph = rgb.size
                x1, y1 = max(0, x - 8), max(0, y - 8)
                x2, y2 = min(pw, x + w + 8), min(ph, y + h + 8)
                if x2 - x1 < MIN_CROP_W or y2 - y1 < MIN_CROP_H:
                    continue
                crop = rgb.crop((x1, y1, x2, y2))

            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            is_dup, crop_md5 = dedup.is_duplicate_and_register(cls_name, png_bytes, crop)
            if is_dup:
                continue
            (out_dir / f"pub_{img_id}_{count:04d}_{crop_md5[:8]}.png").write_bytes(png_bytes)
            count += 1
        saved_counts[cls_name] = count

    return {
        "source": "IBM PubLayNet (creative-graphic-design/PubLayNet, validation-00000)",
        "license": "CDLA-Permissive-1.0",
        "counts": saved_counts,
        "total_crops": sum(saved_counts.values()),
        "unique_source_pages_scanned": len(unique_pages),
    }


def main() -> None:
    if DATASET_V2_DIR.exists():
        for p in DATASET_V2_DIR.rglob("*.png"):
            p.unlink()
    DATASET_V2_DIR.mkdir(parents=True, exist_ok=True)

    seen_hashes: Set[str] = set()
    seen_docs: Set[str] = set()
    dedup = DeduplicationIndex(hamming_threshold=DHASH_HAMMING_THRESHOLD)

    manifest: Dict[str, Any] = {
        "dataset_version": "visual_layout_v2",
        "sources": [
            {
                "name": "IBM DocLayNet-base (pierreguillou/DocLayNet-base)",
                "license": "CDLA-Permissive-1.0",
                "role": "Primary 9-class train / validation / held-out test splits",
            },
            {
                "name": "IBM PubLayNet (creative-graphic-design/PubLayNet)",
                "license": "CDLA-Permissive-1.0",
                "role": "Separate 5-class biomedical cross-domain generalization split",
            },
        ],
        "unified_classes": UNIFIED_DISPLAY_NAMES,
        "excluded_classes_rationale": {
            "Footnote": "Insufficient held-out support in DocLayNet-base (32 test / 43 val blocks).",
            "Page_Number": "No standalone annotation class in DocLayNet, PubLayNet, or DocBank.",
        },
        "preprocessing": {
            "crop_context_padding_px": 8,
            "min_crop_size_px": [MIN_CROP_W, MIN_CROP_H],
            "aspect_ratio_preserved_on_disk": True,
        },
        "splits": {},
        "deduplication": {},
        "leakage_check": {},
    }

    split_doc_sets: Dict[str, Set[str]] = {}
    for split_name in ("test", "val", "train"):
        counts, hashes, docs, dom_counts = extract_doclaynet_split(
            split_name,
            DOCLAYNET_SPLIT_FILES[split_name],
            seen_hashes,
            seen_docs,
            dedup,
            seed=42,
        )
        seen_hashes.update(hashes)
        seen_docs.update(docs)
        split_doc_sets[split_name] = docs
        manifest["splits"][split_name] = {
            "counts": counts,
            "total_crops": sum(counts.values()),
            "unique_pages": len(hashes),
            "unique_source_documents": len(docs),
            "domain_distribution": dom_counts,
        }
        print(f"[{split_name}] total={sum(counts.values())} docs={len(docs)} counts={counts}", flush=True)

    pub_summary = extract_publaynet_cross_domain(dedup, cap_per_class=100, seed=42)
    manifest["splits"]["publaynet_cross_domain"] = pub_summary
    print(f"[publaynet_cross_domain] total={pub_summary['total_crops']} counts={pub_summary['counts']}", flush=True)

    manifest["deduplication"] = {
        "exact_md5_duplicates_skipped": dedup.exact_dups_skipped,
        "near_duplicate_dhash_skipped": dedup.near_dups_skipped,
        "dhash_hamming_threshold": DHASH_HAMMING_THRESHOLD,
        "unique_crops_retained": len(dedup.seen_md5),
    }

    overlap_tv = len(split_doc_sets["train"] & split_doc_sets["val"])
    overlap_tt = len(split_doc_sets["train"] & split_doc_sets["test"])
    overlap_vt = len(split_doc_sets["val"] & split_doc_sets["test"])
    manifest["leakage_check"] = {
        "train_val_doc_overlap": overlap_tv,
        "train_test_doc_overlap": overlap_tt,
        "val_test_doc_overlap": overlap_vt,
        "leak_free": (overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0),
    }

    (DATASET_V2_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Manifest written to:", DATASET_V2_DIR / "manifest.json")
    print("Deduplication:", manifest["deduplication"])


if __name__ == "__main__":
    main()
