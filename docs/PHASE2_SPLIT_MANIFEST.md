# Phase 2 Deliverable 3: Training / Validation / Test Split Manifest

Machine-readable manifests:
- Visual Layout v2: [`data/visual_layout_v2/manifest.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/visual_layout_v2/manifest.json)
- Expanded QA v2: [`data/expanded_qa_benchmark_v2/benchmark_manifest.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/expanded_qa_benchmark_v2/benchmark_manifest.json)

## 1. Visual Layout Dataset v2 (`data/visual_layout_v2/`) Split Distribution

| Class | `train` | `val` | `test` *(Held-Out)* | Total (9-Class DocLayNet) | `publaynet_cross_domain` |
|---|---:|---:|---:|---:|---:|
| `Caption` | 266 | 141 | 74 | 481 | — |
| `Figure_Image` | 432 | 159 | 121 | 712 | 100 |
| `Footer` | 142 | 39 | 62 | 243 | — |
| `Formula_Equation` | 363 | 157 | 135 | 655 | — |
| `Header` | 181 | 49 | 70 | 300 | — |
| `Heading_Title` | 650 | 180 | 160 | 990 | 100 |
| `List_Structured` | 650 | 180 | 160 | 990 | 100 |
| `Paragraph_Text` | 650 | 180 | 160 | 990 | 100 |
| `Table` | 650 | 180 | 160 | 990 | 100 |
| **Total Crops** | **3,984** | **1,265** | **1,102** | **6,351** | **500** |
| **Unique Pages** | 1,710 | 648 | 499 | 2,857 | 1,406 *(scanned)* |
| **Unique Source Docs** | 757 | 102 | 116 | 975 | — |

### DocLayNet-base Domain Distribution per Split
| Document Category | `train` | `val` | `test` |
|---|---:|---:|---:|
| `financial_reports` | 1,193 | 345 | 324 |
| `scientific_articles` | 755 | 264 | 296 |
| `laws_and_regulations` | 744 | 351 | 202 |
| `manuals` | 671 | 120 | 99 |
| `government_tenders` | 315 | 77 | 92 |
| `patents` | 306 | 108 | 89 |

## 2. Expanded Symbolic QA Benchmark v2 (`data/expanded_qa_benchmark_v2/`) Split Distribution

| Split | Files | Source Docs | Total Questions | `real_source` | `manually_authored` | `structured_synthetic` | Triple Subject Overlap w/ Other Split |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dev Split** *(Rule/Parser Engineering)* | [`dev_questions.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/expanded_qa_benchmark_v2/dev_questions.json) | 15 | **360** | 74 | 236 | 50 | `0` |
| **Frozen Held-Out Test Split** *(Phase 7 Evaluation Only)* | [`frozen_test_questions.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/expanded_qa_benchmark_v2/frozen_test_questions.json) | 11 | **240** | 32 | 168 | 40 | `0` |
| **Total v2 Corpus** | — | **26** | **600** | **106** | **404** | **90** | **0** |

### v1 Baseline Preservation Check
- `data/evaluation_dataset.json` (`20` questions, `22` triples, Aster University) has `0` entity overlap with `dev` (`86` subjects) and `0` entity overlap with `frozen_test` (`53` subjects), and remains completely unmodified on disk.
