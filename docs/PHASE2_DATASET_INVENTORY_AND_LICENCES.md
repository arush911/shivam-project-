# Phase 2 Deliverable 1: Dataset Inventory & Licence Report

## 1. Visual Document Layout Datasets Evaluated

| Dataset | Source Identifier | Maintainer / Attribution | Licence | Annotation Format | Corpus Size & Domains | Inclusion Decision |
|---|---|---|---|---|---|---|
| **IBM DocLayNet-small** *(v1 Baseline)* | `pierreguillou/DocLayNet-small` (`refs/convert/parquet`) | IBM Research (Pfitzmann et al., KDD 2022) / Hugging Face Parquet mirror | `CDLA-Permissive-1.0` | COCO-style block polygons & `bboxes_block`, line-level `texts`, 11 layout classes (`categories` `0..10`), `page_hash`, `original_filename` | 804 pages (`691` train / `64` val / `49` test; `7,547` blocks); 6 domains (`financial_reports`, `manuals`, `laws_and_regulations`, `scientific_articles`, `patents`, `government_tenders`) | **Retained unchanged for v1 baseline** (`data/doclaynet_regions/`) + source of verbatim `real_source` text excerpts (`8` pages) in QA Benchmark v2. |
| **IBM DocLayNet-base** *(v2 Primary)* | `pierreguillou/DocLayNet-base` (`refs/convert/parquet`) | IBM Research / HF Parquet mirror | `CDLA-Permissive-1.0` | Human-annotated block bounding boxes (`bboxes_block`), 11 classes, `page_hash`, `original_filename`, `doc_category` | `test/0000` (`499` pages, `116` docs, `4,955` blocks), `validation/0000` (`648` pages, `102` docs, `6,962` blocks), `train/0000` + `train/0005` (`1,710` pages, `757` unique extracted docs, `160,334` raw blocks) | **Selected as Primary 9-Class Source** (`data/visual_layout_v2/{train,val,test}`). Permissive licence, human-verified bounding boxes, diverse 6-domain pages, document IDs enabling strict leak-free splitting. |
| **IBM PubLayNet** *(v2 Cross-Domain)* | `creative-graphic-design/PubLayNet` (`main`) | IBM Research (Zhong et al., ICDAR 2019) / HF Parquet mirror | `CDLA-Permissive-1.0` | COCO `bbox` (`[x,y,w,h]`), `category.name` (`0: text, 1: title, 2: list, 3: table, 4: figure`), `image_id`, `file_name` | Biomedical PubMed Central open-access papers (`validation-00000-of-00008.parquet`: `435.2 MB`, `1,406` pages scanned) | **Selected as Separate Cross-Domain Evaluation Split** (`data/visual_layout_v2/publaynet_cross_domain`, `500` crops). Not merged into 9-class training because machine-generated biomedical annotations lack `Caption`, `Header`, `Footer`, and `Formula_Equation` labels and could introduce label-taxonomy noise. |
| **TableBank** | `liminghao1630/TableBank` | Microsoft Research | `Apache-2.0` | Binary/single-class `Table` bounding boxes (`Word` and `LaTeX` subsets) | `23+ GB` multi-part archive across Word/LaTeX splits | **Excluded**: Disproportionate storage/bandwidth footprint (`23+ GB`) and single-class (`Table`) scope already well-covered by `DocLayNet-base` (`35,045` raw table blocks in cached train shards). |
| **DocBank** | `Heliosoph/DocBank` | Microsoft Research (Li et al., COLING 2020) | `Apache-2.0` | Token-level bounding boxes from arXiv LaTeX (`5,000` train / `1,000` test) | arXiv academic papers only | **Excluded from Visual Region Crops**: Token-level boxes require heuristic block aggregation rather than native layout-block ground truth; arXiv-only single domain already covered alongside 5 non-academic domains in DocLayNet-base. |

## 2. Unified 9-Class Visual Layout Taxonomy & Justification

| Unified Class | Display Name | DocLayNet-base Mapping (`categories`) | PubLayNet Mapping (`category.name`, Cross-Domain Split Only) | Inclusion / Exclusion Rationale |
|---|---|---|---|---|
| `Paragraph_Text` | Paragraph / Text | `9` (`Text`) | `0` (`text`) | Core prose block; well-populated (`160` test / `180` val / `650` train). |
| `Heading_Title` | Heading / Title | `7` (`Section-header`), `10` (`Title`) | `1` (`title`) | Structural section/document headers; high support (`160` test / `180` val / `650` train). |
| `Table` | Table | `8` (`Table`) | `3` (`table`) | Primary target for tabular extraction routing (`160` test / `180` val / `650` train). |
| `Figure_Image` | Figure / Image | `6` (`Picture`) | `4` (`figure`) | Separates non-OCR visual plates from text/tables (`121` test / `159` val / `432` train). |
| `List_Structured` | List / Structured Block | `3` (`List-item`) | `2` (`list`) | Captures itemized/bulleted blocks (`160` test / `180` val / `650` train). |
| `Caption` | Caption | `0` (`Caption`) | *Not present* | Added in v2; sufficient human-annotated support (`74` test / `141` val / `266` train). |
| `Header` | Header | `5` (`Page-header`) | *Not present* | Added in v2 to filter running page headers from body prose (`70` test / `49` val / `181` train). |
| `Footer` | Footer | `4` (`Page-footer`) | *Not present* | Added in v2 to isolate running footers/disclaimers (`62` test / `39` val / `142` train). |
| `Formula_Equation` | Formula / Equation | `2` (`Formula`) | *Not present* | Added in v2 to guard OCR/triple extraction on mathematical display equations (`135` test / `157` val / `363` train). |
| *Excluded: Footnote* | — | `1` (`Footnote`) | *Not present* | **Excluded**: Insufficient held-out support in `DocLayNet-base` (`32` test / `43` val blocks before dedup). |
| *Excluded: Page Number* | — | *None* | *Not present* | **Excluded**: Zero standalone page-number annotations exist in DocLayNet, PubLayNet, or DocBank; adding a synthetic class would fabricate visual ground truth. |

## 3. Licence & Assignment Compliance Notes
- Both `DocLayNet-base` and `PubLayNet` are distributed under `CDLA-Permissive-1.0`, permitting academic research, cropping, derived feature extraction, and local benchmarking without model-training restrictions.
- All v2 visual assets are purely computer-vision bounding-box crops; **zero NLP pipelines, LLMs, tokenizers, or embeddings** are involved.
- Full machine-readable provenance is recorded in [`data/visual_layout_v2/manifest.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/visual_layout_v2/manifest.json) and [`data/expanded_qa_benchmark_v2/benchmark_manifest.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/expanded_qa_benchmark_v2/benchmark_manifest.json).
