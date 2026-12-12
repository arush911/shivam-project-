# Phase 6.2 Staged Ablation & Evaluation Report

**Project:** AI-Based Document Question Answering System  
**Phase:** 6.2 — Entity and Relation Understanding  
**Machine-Readable Artifacts:**
- [`docs/PHASE6_2_RESULTS.json`](PHASE6_2_RESULTS.json)
- [`docs/PHASE6_2_PRECISION_AUDIT.json`](PHASE6_2_PRECISION_AUDIT.json)

---

## 1. Benchmark Classification & Epistemic Labels

| Benchmark / Audit | Role & Classification | Independence Status |
|---|---|---|
| **DEV Corpus (15 docs, 360 questions)** | Development evaluation & staged ablation corpus | Used for development and forensic analysis |
| **Phase 1 Fixed Suite (20 questions)** | Historical smoke regression benchmark | Historical smoke test |
| **Capability Suite (122 cases)** | Development regression suite | **Not independent** (internally authored during Phase 5.1) |
| **Precision Audit (`N = 107` Stage 3 / `115` Union)** | Internal stratified evidence audit with 95% Wilson CI | **Internal session audit only**; **Independent Third-Party Precision = `NOT INDEPENDENTLY MEASURED`** |
| **Historical Frozen Holdout (240 questions)** | Longitudinal aggregate regression verification | **Run ONCE post-lock; zero tuning performed on frozen items** |

---

## 2. Staged Ablation Configuration (Controlled Identical DEV Ingestion Cache)

All 15 DEV documents were ingested once (`dev_ingestion_ms = 21,623.49 ms`) with ResNet-18 layout classification and RapidOCR enabled (`min_ocr_confidence = 0.55`). Four cumulative stages were evaluated over the exact same ingestion objects:

| Stage | Entity Boundary & Res V2 | Voice / Negation / Coord V2 | Conflict-Safe Inference |
|---|:-:|:-:|:-:|
| `Stage_0_Phase61_Baseline` | Off | Off | Off |
| `Stage_1_Entity_And_Resolution` | **On** | Off | Off |
| `Stage_2_Voice_Negation_Coordination` | **On** | **On** | Off |
| `Stage_3_Full_Phase62_Conflict_Safe` (Production Default) | **On** | **On** | **On** |

---

## 3. Separated Knowledge Base Populations, Voice & Conflict Telemetry

| Stage | Raw Facts (Prose / Table) | KB Deduped Extracted | KB Inferred | Conflicted Inferred | Suppressed Conflict Inferences | KB Entities | KB Aliases | Extract+KB Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stage_0_Phase61_Baseline` | `218` (`163` / `55`) | `214` | `22` | `2` (`INF0004`, `INF0018`) | `0` | `231` | `13` | `235.51` |
| `Stage_1_Entity_And_Resolution` | `218` (`163` / `55`) | `214` | `22` | `2` | `0` | `231` | `12` | `46.82` |
| `Stage_2_Voice_Negation_Coordination` | `231` (`176` / `55`) | `227` | `22` | `2` | `0` | `246` | `14` | `75.04` |
| `Stage_3_Full_Phase62_Conflict_Safe` | `231` (`176` / `55`) | `227` | `20` | **`0`** | **`2`** | `246` | `14` | **`65.15`** |

- **Provenance Completeness (`Stage_3`):** `247 / 247` (`100%`) KB facts carry complete `doc_id`, `location`, `source_sentence`, and `rule_id` (`248/248` when single backward-chained goal is retained in isolated audit).
- **Voice Distribution (`Stage_3` Raw):** `active=149`, `table=55`, `passive=18`, `copular=5`, `passive_to_prohibition=2`, `passive_participle=1`, `passive_modal_prohibition=1` (vs. `Stage_0`: `active=149`, `passive=14`, `table=55`).
- **Oncology Imaging Lab Conflict Probe:**
  - `Stage_0` (`conflict_safe=False`): `"Whitefield, Bengaluru, Bengaluru, Mysuru."` (`13` supporting facts, polluted by `INF0004` & `INF0018` derived from conflicted `St. Jude Diagnostics Center` premises `F0008`/`F0112`).
  - `Stage_3` (`conflict_safe=True`): **`"Bengaluru."`** (`7` supporting facts; both conflicting premises suppressed cleanly during forward chaining, backward chaining, and multi-hop reasoning).

---

## 4. Strict Normalized Gold Recovery, Precision Audit & QA Progression

Gold-triple recovery (`212` unique DEV gold triples) uses Phase 6.1's strict token-normalized matcher without substring inflation, separated across populations:

| Stage | Gold Direct Strict (`N=212`) | Gold Direct Family (`N=212`) | Gold QA Supported (`N=212`) | Stratified Internal Audited Precision (`95% Wilson CI`) | Heuristic Proxy (`non_defective / raw`) | DEV Scoped QA (`360`) | DEV Unsupported (`360`) | Median / P95 QA Latency (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Stage_0` | `167` (`78.77%`) | `170` (`80.19%`) | `181` (`85.38%`) | `91/94 = 96.81%` `[0.9103, 0.9891]` | `208/218 = 95.41%` | `297/360` (`82.50%`) | `0/360` (`0.00%`) | `1.17` / `22.52` |
| `Stage_1` | `168` (`79.25%`) | `171` (`80.66%`) | `181` (`85.38%`) | `92/94 = 97.87%` `[0.9257, 0.9941]` | `212/218 = 97.25%` | `297/360` (`82.50%`) | `0/360` (`0.00%`) | `0.93` / `17.62` |
| `Stage_2` | `169` (`79.72%`) | `173` (`81.60%`) | `182` (`85.85%`) | **`106/107 = 99.07%`** `[0.9490, 0.9983]` | `227/231 = 98.27%` | **`298/360`** (`82.78%`) | `1/360` (`0.28%`)* | `0.98` / `19.72` |
| `Stage_3` | **`169`** (`79.72%`) | **`173`** (`81.60%`) | **`182`** (`85.85%`) | **`106/107 = 99.07%`** `[0.9490, 0.9983]` | **`227/231 = 98.27%`** | **`298/360`** (`82.78%`) | `1/360` (`0.28%`)* | **`0.95` / `18.25`** |

\* **Disclosure on `DEV Unsupported = 1/360` (`V2-DEV-0253`):**  
Question `V2-DEV-0253` (*"What audit record identifies discrepancies in MedCore legacy documentation?"*) carries `expected_answer: "AUD-2025-MC09"` and supporting sentence *"Audit Record Reference AUD-2025-MC09 identifies discrepancies in legacy documentation."*, yet its Phase 2 metadata has `expected_answerable: false` (`expected_abstention_status: "conflict_detected"`). `Stage_0` missed extracting `EXT_AUDITS_1` (`P60-DROP-06`), so it abstained and was credited by accident. `Stage_2`/`Stage_3` accurately extracted `("Audit Record Reference AUD-2025-MC09", "audits", "legacy documentation")` and returned the grounded answer `"Audit Record Reference AUD-2025-MC09."` (`1` supporting fact). Removing `Stage_0`'s accidental extraction miss reveals an inherited annotation inconsistency rather than an ungrounded generation (`0/360` ungrounded hallucinations). Per benchmark preservation rules, `dev_questions.json` was not edited.

### Newly Introduced Phase 6.2 Facts Stratified Subset (`N = 21`)
- `20 / 21` = **`95.24%`** (`Wilson 95% CI: [0.7733, 0.9915]`).
- Single residual conservative `FP`: `AUD62_090` — `Ervin Graf | deceased_date | 20 July` (`dev_doc_10_real_otc_stkaf_2002.txt`), where honorific subject normalization (`Ervin Graf`, `surface_subject="Mr Ervin Graf"`) and point-event interval (`valid_to=None`) were repaired, leaving only the cross-sentence missing year `2002` explicitly deferred.

### Global (Unscoped) DEV QA & Abstention (`Stage_0` vs `Stage_3`)
- `Stage_0` Global DEV QA: `292 / 360` (`81.11%`), `0` unsupported.
- `Stage_3` Global DEV QA: **`294 / 360`** (`81.67%`), `1` (`V2-DEV-0253` annotation conflict).
- Scoped DEV Abstention (`Stage_3`): Precision `56.36%` (`62/110`), Recall `98.41%` (`62/63`, `1` = `V2-DEV-0253`), Specificity `83.84%`, Covered Accuracy `94.40%` (`236/250`), Canonical Comparison (`C_DEV-10`) `9/10` (`90.00%`).

### DEV Category Breakdown (`Stage_0 -> Stage_3`)
- `single_hop`: `97/113 (85.84%) -> 99/113 (87.61%)` (**`+2`**)
- `conflict`: `11/11 (100.00%) -> 10/11 (90.91%)` (`V2-DEV-0253` annotation artifact)
- All other 9 categories preserved identically: `ambiguity 17/17`, `missing_info 18/18`, `unanswerable 17/17`, `table 41/41`, `temporal 32/36`, `multi_hop 22/35`, `quantitative 24/33`, `scanned 10/20`, `multi_doc 8/19`.

---

## 5. Two-Run Determinism & Longitudinal Regressions

### Determinism (`Stage_3` Run 1 vs Run 2 & Cap 122 Run 1 vs Run 2)
- `dev_360_raw_facts_two_run_exact`: **`True`**
- `dev_360_entities_two_run_exact`: **`True`**
- `dev_360_aliases_two_run_exact`: **`True`**
- `dev_360_inferred_two_run_exact` (post-ingestion KB snapshot): **`True`**
- `dev_360_suppressed_conflicts_two_run_exact`: **`True`**
- `dev_360_qa_scoped_two_run_exact`: **`True`**
- `capability_122_two_run_exact`: **`True`**

### Longitudinal Regression Summary (Stage 3 Production Defaults)
- **Phase 1 Fixed Suite:** **`20 / 20`** (`100%`)
- **Capability Suite (122 cases, non-independent):** **`122 / 122`** (`100%`), `0/122` unsupported answers, abstention precision/recall `1.0000 / 1.0000`.
- **Historical Frozen Holdout (240 questions, single post-lock run, aggregate only):**
  - **Scoped QA:** **`152 / 240`** (`63.33%`), `0 / 240` unsupported (`0.00%`), Canonical Comparison `3 / 10` (`30.00%`), Covered Accuracy `119 / 130` (`91.54%`).
  - **Global QA:** **`147 / 240`** (`61.25%`), `0 / 240` unsupported (`0.00%`).
  - **Frozen KB Summary:** `111` entities, `2` aliases, `2` direct conflicts, `16` inferred facts, **`0` conflicted inferred facts**, `0` suppressed conflict inferences.
