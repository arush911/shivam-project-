# Phase 2 Deliverable 5: Baseline vs. Expanded Dataset Comparison

## 1. Visual Layout Dataset: v1 vs. v2

| Dimension | Phase 1 Baseline (`data/doclaynet_regions/`) | Phase 2 Expanded (`data/visual_layout_v2/`) | Validity of Direct Metric Comparison |
|---|---|---|---|
| **Source Corpora** | `IBM DocLayNet-small` (`804` pages scanned) | `IBM DocLayNet-base` (`2,857` pages / `975` docs) + `IBM PubLayNet` cross-domain split (`1,406` pages scanned) | **Invalid to compare directly**: different label count, broader page diversity, and cross-domain split. Baseline v1 ResNet-18 must be re-evaluated on v2 `test` (on the 5 shared classes or retrained on 9 classes) for fair Phase 3 comparison. |
| **Target Classes** | `5` classes (`Paragraph_Text`, `Heading_Title`, `Table`, `Figure_Image`, `List_Structured`) | `9` classes (+`Caption`, `Header`, `Footer`, `Formula_Equation`) + `5`-class `publaynet_cross_domain` | 5-class baseline v1 weights (`macro-F1 = 0.8697` on v1 test) cannot output the 4 new classes without Phase 3 retraining. |
| **Sample Size (`train`/`val`/`test`)** | `900 / 161 / 154` (**`1,215`** total) | `3,984 / 1,265 / 1,102` + `500` cross-domain (**`6,851`** total) | `5.64x` overall expansion (`7.16x` larger held-out DocLayNet test set). |
| **Deduplication** | Document/page tracking + exact MD5 crop hash | Document/page tracking + exact MD5 (`170` skipped) + perceptual `dHash <= 4` (`795` near-dups skipped) | Stronger leakage protection against repeated headers/footers/logos. |
| **Disk Preprocessing** | Aspect-ratio crop padding | Aspect-ratio `+8 px` context padding (`min 24x14 px`) preserved on disk | Compatible; enables aspect-preserving vs. stretch ablations in Phase 3. |

## 2. Symbolic QA Benchmark: v1 vs. v2

| Dimension | Phase 1 Baseline (`data/evaluation_dataset.json`) | Phase 2 Expanded (`data/expanded_qa_benchmark_v2/`) | Validity of Direct Metric Comparison |
|---|---|---|---|
| **Status** | Preserved untouched (`git` verified) | Newly constructed (`dev` + `frozen_test`) | v1 remains the historical baseline regression suite (Exp A/C); v2 measures generalization (Exp D–I). **Never merge or compare `100%` v1 score directly against v2 accuracy.** |
| **Questions** | `20` questions (`1` domain) | `600` questions (`510` non-synthetic `real_source` + `manually_authored`, `90` `structured_synthetic`) | `30x` total expansion (`25.5x` non-synthetic). |
| **Documents & Formats** | `1` authored `.txt` + `1` clean `.png` scan (`docs/sample_university_scanned.png`) + `1` conflict `.txt` | `26` documents (`18` TXT incl. `8` verbatim DocLayNet-small excerpts, `4` DOCX w/ tables, `2` PDF w/ tables, `4` PNG clean+skewed scans) | Adds tabular, temporal, quantitative, cross-document, real-world PDF text, and skewed/noisy OCR regimes absent in v1. |
| **Entity / Split Isolation** | Single in-memory benchmark (`22` gold triples) | Strict split separation: `360 dev` (`86` entities, `15` docs) vs `240 frozen_test` (`53` entities, `11` docs), `0` overlap | Prevents rule overfitting; v1 baseline (`100%` text / `55%` scanned) was measured on rules co-designed with the 20 v1 templates. |
| **Categories** | `direct_factual`, `relational`, `inference`, `multi_hop`, `unanswerable` | All `11` categories in both splits (`single_hop`, `multi_hop`, `multi_doc`, `table`, `temporal`, `quantitative`, `conflict`, `ambiguity`, `missing_info`, `unanswerable`, `scanned`) | Directly supports Phase 4–7 ablation and error-analysis experiments. |
