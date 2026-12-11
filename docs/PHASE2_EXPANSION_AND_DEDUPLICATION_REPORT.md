# Phase 2 Deliverable 2: Dataset Expansion & Deduplication Report

## 1. Visual Dataset Expansion Summary (`data/visual_layout_v2/`)

Built deterministically (`seed=42`) by [`scripts/prepare_visual_layout_v2.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/prepare_visual_layout_v2.py):

- **Baseline (`data/doclaynet_regions/`)**: `1,215` crops across `5` classes (`900` train / `161` val / `154` test) from `DocLayNet-small`. Preserved completely untouched.
- **Expanded v2 (`data/visual_layout_v2/`)**: **`6,851`** unique region crops (`5.64x` expansion):
  - `6,351` crops across **9 human-annotated classes** (`Paragraph_Text`, `Heading_Title`, `Table`, `Figure_Image`, `List_Structured`, `Caption`, `Header`, `Footer`, `Formula_Equation`) drawn from **975 unique source PDFs** (`2,857` unique pages) across `DocLayNet-base` `test/0000`, `validation/0000`, `train/0000`, and `train/0005`.
  - `500` crops across **5 shared classes** (`100` per class) in the separate **`publaynet_cross_domain`** generalization split (`1,406` PubLayNet validation pages scanned).

## 2. Two-Stage Deduplication & Leakage Prevention Pipeline

### Stage A — Document & Page Isolation (Split Ordering: `test -> val -> train`)
1. Preserves IBM DocLayNet's official document-level partition (`test`, `validation`, `train`).
2. Tracks `seen_hashes_global` (`page_hash`) and `seen_docs_global` (`original_filename`) sequentially from `test -> val -> train`. Any page or document identifier previously seen in an earlier split is dropped before cropping.
3. Verified cross-split document overlaps:
   - `train_val_doc_overlap = 0`
   - `train_test_doc_overlap = 0`
   - `val_test_doc_overlap = 0`
   - `leak_free = true`

### Stage B — Crop Preprocessing & Near-Duplicate Filtering
1. **Aspect-ratio-preserving crops**: Regions are extracted with `+8 px` page-clamped context padding and saved natively without pre-stretching (minimum box filter: `24x14 px`), allowing Phase 3 experiments to compare aspect-preserving padding vs. direct resizing during data loading.
2. **Exact MD5 Deduplication**: Computes the MD5 digest of every encoded crop PNG globally across splits (`seen_md5`).
3. **Perceptual 64-bit Difference Hash (`dHash`) Near-Duplicate Filtering**: Converts each crop to `9x8` grayscale bilinear thumbnails, computes 64 horizontal gradient bits (`compute_dhash64`), and rejects any candidate within the same class whose Hamming distance to any previously retained crop is `<= 4`.

### Measured Deduplication Totals
| Metric | Verified Count |
|---|---|
| Exact MD5 duplicates skipped | `170` |
| Near-duplicate perceptual `dHash` (`<= 4` bits) skipped | `795` |
| Unique crops retained on disk | `6,851` |
| Independent post-build disk check: cross-split MD5 overlap (`train`/`val`/`test`) | `0` |
| Independent post-build disk check: cross-split `dHash <= 4` overlap (`train`/`val`/`test`) | `0` |

## 3. Class Imbalance Profile & Mitigation Plan for Phase 3

Notice that after `dHash <= 4` deduplication removed boilerplate headers, footers, and identical captions from `train`:
- `Heading_Title`, `List_Structured`, `Paragraph_Text`, and `Table` each reach the split cap (`650` train / `180` val / `160` test).
- `Figure_Image` (`432` train), `Formula_Equation` (`363` train), `Caption` (`266` train), `Header` (`181` train), and `Footer` (`142` train) remain minority classes (max/min train ratio `4.58 : 1`).

In Phase 3, class imbalance will be handled cleanly via inverse-frequency class-weighted cross-entropy (`w_c = N / (K * n_c)`) or weighted random sampling on `train` only, without oversampling/duplicating held-out `val` or `test`.

## 4. PubLayNet Category Schema Correction Caught During Validation
Initial inspection of `creative-graphic-design/PubLayNet` (`validation-00000-of-00008.parquet`) revealed that COCO `category_id` is 1-indexed (`1..5`), whereas HF `ClassLabel` stores the 0-indexed ID in `category.name` (`0: text, 1: title, 2: list, 3: table, 4: figure`). Reading `category_id` directly caused a temporary `+1` shift and `0` `Paragraph_Text` crops; [`scripts/prepare_visual_layout_v2.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/prepare_visual_layout_v2.py#L276-L300) was corrected to read `cobj["name"]` and the entire `visual_layout_v2` build was re-executed and re-verified (`100` crops per class across all 5 classes).
