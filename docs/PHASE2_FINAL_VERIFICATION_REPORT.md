# Phase 2 Final Verification & Sign-Off Report

**Verification Date:** 2026-12-11  
**Verified Tags & Commit Hashes:**
- `phase-1-baseline`: annotated tag object `4dd7101b9dd68de0610fdac09f1ef146d1eebe75` -> commit `d2f91f8` (`Phase 1 baseline checkpoint before Project Omega Phase 2`)
- `phase-2-datasets`: lightweight tag / commit `723ef5eeb0e09ec85cbfc7221582b308b0349400` (`Phase 2: Visual layout v2 dataset (6,851 crops) and Expanded QA Benchmark v2 (600 questions)`)

---

## 1. Baseline Integrity Verification
`git diff --name-only phase-1-baseline -- app/ models/ data/evaluation_dataset.json data/doclaynet_regions/ scripts/prepare_doclaynet_dataset.py scripts/train_resnet18.py scripts/infer_visual.py` returned **empty output** (`0` modified files). All Phase 1 source code, trained ResNet-18 weights, 1,215-crop v1 dataset, and 20-question evaluation benchmark remain intact.

---

## 2. QA Benchmark v2 Deep Audit (`600` Questions)

| Audit Dimension | Result | Verified Measurement |
|---|---|---|
| Question Overlap (`v1` vs `dev` vs `frozen_test`) | **Pass** | `0` exact question overlaps across `dev` (`360`), `frozen_test` (`240`), and `v1` (`20`) |
| Expected Triple `(s, p, o)` Overlap (`dev` vs `frozen_test`) | **Pass** | `0` shared triples (`[]`) |
| Entity Overlap (`subj ∪ obj`, `dev` vs `frozen_test`) | **Pass** | `0` shared named entities; only generic literal numbers/years (`12`, `120`, `180`, `2016`–`2022`) occur independently in unrelated domains |
| Supporting Sentence & Semantic Overlap (`dev` vs `frozen_test`) | **Pass** | `0` exact overlaps; `0` pairs with token Jaccard similarity `>= 0.60` |
| Answer vs `expected_answer_contains` Alignment | **Pass** | `0` mismatches across all `504` answerable items |
| Triples & Reasoning Path Completeness | **Pass** | `0` missing expected triples on answerable items; `0` empty reasoning paths |
| Verbatim Document Grounding | **Pass** | `100%` of `supporting_sentences` verified verbatim in disk files (`validation passed: 600/600`) |
| Evidence Uniqueness *(Granularity Audit)* | **Verified w/ Note** | Within `dev` (`310` non-synthetic): `204` unique evidence sets (`39` multi-aspect clusters share a sentence/table row across distinct attribute queries). Within `frozen_test` (`200` non-synthetic): `128` unique evidence sets (`27` shared multi-attribute clusters). |

---

## 3. Nine-Class Visual Dataset Distribution & Support Audit (`visual_layout_v2`)

| Class | `train` | `val` | `test` *(Held-Out)* | Assessment |
|---|---:|---:|---:|---|
| `Heading_Title` | 650 | 180 | 160 | Well-supported across all splits |
| `List_Structured` | 650 | 180 | 160 | Well-supported across all splits |
| `Paragraph_Text` | 650 | 180 | 160 | Well-supported across all splits |
| `Table` | 650 | 180 | 160 | Well-supported across all splits |
| `Figure_Image` | 432 | 159 | 121 | Sufficient support |
| `Formula_Equation` | 363 | 157 | 135 | Sufficient support |
| `Caption` | 266 | 141 | 74 | Moderate support (near-dup reduction on boilerplate captions) |
| `Header` | 181 | 49 | 70 | **Minority class** after `dHash<=4` running-header dedup (`49` val / `70` test) |
| `Footer` | 142 | 39 | 62 | **Minority class** after `dHash<=4` running-footer dedup (`39` val / `62` test; `4.58:1` train imbalance vs capped classes) |

Plus `publaynet_cross_domain`: `500` crops (`100` each across `Figure_Image`, `Heading_Title`, `List_Structured`, `Paragraph_Text`, `Table`). Zero cross-split MD5 or `dHash <= 4` near-duplicate leakage confirmed (`leak_free: true`).

---

## 4. Licences & Attribution Compliance
- `IBM DocLayNet-base` and `IBM DocLayNet-small` (`pierreguillou/DocLayNet-base`, `pierreguillou/DocLayNet-small`): `CDLA-Permissive-1.0` (IBM Research, Pfitzmann et al., KDD 2022).
- `IBM PubLayNet` (`creative-graphic-design/PubLayNet`): `CDLA-Permissive-1.0` (IBM Research, Zhong et al., ICDAR 2019).
- All real-source document excerpts in `expanded_qa_benchmark_v2` retain exact filename, page number, and `CDLA-Permissive-1.0` source attribution in [`benchmark_manifest.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/expanded_qa_benchmark_v2/benchmark_manifest.json).

---

## 5. Remaining Limitations Disclosed
1. **Minority-Class Sample Size (`Footer` / `Header`)**: Aggressive `dHash <= 4` deduplication across repeated document headers/footers reduced `Footer` to `39` validation / `62` test crops and `Header` to `49` validation / `70` test crops. Per-class confidence intervals and class-weighted training will be required when Phase 4 (Visual Classification) runs.
2. **Multi-Attribute Evidence Reuse**: Multi-column table rows and compound financial sentences legitimately support 2–4 distinct attribute queries inside the same split (`39` dev / `27` test clusters). Evaluation metrics will report both `structured_synthetic`-excluded (`n=510`) and full (`n=600`) breakdowns.
3. **Simulated Degraded Scans vs. Physical Camera Photos**: The 4 scanned PNG documents in `expanded_qa_benchmark_v2` were deterministically rendered (`200` DPI clean + `2.0°–2.4°` affine rotation/Gaussian noise), complementing the real baseline scan `docs/sample_university_scanned.png`; physical camera-captured warped pages remain outside the current disk corpus.
4. **DocLayNet-base Training Shard Subset**: Only cached shards `train/0000` + `train/0005` (`1,710` pages, `160,334` blocks) were cropped because all 4 majority classes already saturated their `650` caps cleanly and all `9` classes far exceeded `dHash`-filtered uniqueness quotas.
