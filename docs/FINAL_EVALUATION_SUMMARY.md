# Final Evaluation Summary & Metric Reconciliation

**Project:** AI-Based Document Question Answering System  
**Primary Sources Verified:** [`docs/EXPERIMENT_B_RESNET18.json`](EXPERIMENT_B_RESNET18.json), [`docs/PHASE3_OCR_INGESTION_RESULTS.json`](PHASE3_OCR_INGESTION_RESULTS.json), [`docs/PHASE4_EXTRACTION_KG_RESULTS.json`](PHASE4_EXTRACTION_KG_RESULTS.json), [`docs/PHASE5_1_CORRECTIVE_RESULTS.json`](PHASE5_1_CORRECTIVE_RESULTS.json), [`docs/PHASE6_1_CORRECTED_RESULTS.json`](PHASE6_1_CORRECTED_RESULTS.json), [`docs/PHASE6_2_RESULTS.json`](PHASE6_2_RESULTS.json), [`docs/PHASE6_3_RESULTS.json`](PHASE6_3_RESULTS.json)

---

## 1. Metric Definitions (Never Conflated)

- **QA Accuracy:** `correct_answers / total_questions`, crediting grounded expected answers and verified safe abstentions on unanswerable items.
- **Exact Match:** `exact_match_count / total_questions`, case-insensitive exact normalized string equality between `direct_answer` and `expected_answer`.
- **Covered Accuracy:** `covered_correct / answered_questions`, accuracy strictly among questions the system chose not to abstain on.
- **Unsupported Answer Rate:** `(false_answerable_on_unanswerable + ungrounded_answers) / total_questions`.
- **Abstention Precision & Recall:** Binary classification of true unanswerability (`TP`: rightly abstained; `FP`: conservative over-abstention on answerable items; `FN`: answered when unanswerable).
- **Direct Strict Gold-Triple Recovery (`N = 212`):** Exact token-normalized subject, predicate, and object match over extracted KB triples only (zero substring inflation).
- **Direct Predicate-Family Gold Recovery (`N = 212`):** Allows mapped ontology equivalents via `are_predicates_compatible` over extracted triples (distinct from Phase 4's relaxed `question_triple_recall`).
- **Internal Stratified Extraction Precision (`N = 107`):** Evidence-checked precision across extracted triples sampled inside the engineering session with 95% Wilson CI (**not** independent third-party validation).

---

## 2. Final Reconciled Benchmark Metrics (Phase 6.3 / 6.4 Final Implementation)

| Benchmark Split | Classification | Accuracy / Recovery | Coverage / Additional Metrics | Notes |
|---|---|---:|---|---|
| **Visual Layout Test (`154` DocLayNet crops)** | Held-out test split | **`85.71%`** Acc; **`0.8697`** Macro-F1 | `Figure F1 = 1.000`, `Table F1 = 1.000`, `43.60 ms/crop` CPU | Active 5-class ResNet-18 checkpoint |
| **Phase 1 Digital Suite (`20`)** | Historical smoke test | **`20 / 20` (`100.0%`)** | Extraction `F1 = 1.000`, Multi-hop `3/3`, Abstention `5/5` | Preserved continuously Phases 1–6.4 |
| **Phase 1 Scanned Suite (`20`)** | Historical scanned benchmark | **`16 / 20` (`80.0%`)** (up from `55.0%`) | `CER 0.2643 -> 0.0755`, `WER 0.2817 -> 0.0753`, `F1 0.7368 -> 0.8780` | Phase 3 OCR upgrade |
| **Capability Suite (`122`)** | Non-independent regression suite | **`122 / 122` (`100.0%`)** | Unsupported `0/122`, Abstention P/R `1.000 / 1.000`, Latency `1.66 ms` mean | Two-run exact match `True` |
| **DEV Scoped QA (`360`)** | Development corpus | **`298 / 360` (`82.78%`)** | Covered Acc `236/250 (94.40%)`; Abs P/R `56.36% / 98.41%`; Median `0.98 ms` / P95 `21.44 ms` | `1/360` flagged (`V2-DEV-0253`) |
| **DEV Global QA (`360`)** | Unscoped cross-doc DEV | **`294 / 360` (`81.67%`)** | Median `18.92 ms` / P95 `26.90 ms`; KB immutable `True` | No single-doc filtering |
| **DEV Gold Triples (`212`)** | Token-normalized DEV triples | Strict **`169/212` (`79.72%`)**; Family **`173/212` (`81.60%`)** | QA-supported gold `182/212 (85.85%)`; Conflicted inferred **`0/20`** (`2` suppressed) | Phase 6.1 strict -> 6.3 (`+2` strict, `+3` family) |
| **DEV Internal Precision (`107`)** | Session-internal audit | **`106 / 107` (`99.07%`)** | Wilson 95% CI `[0.9490, 0.9983]`; New P6.2 subset `20/21` (`95.24%`) | External audit: `NOT INDEPENDENTLY MEASURED` |
| **Frozen Scoped Holdout (`240`)** | Historical locked holdout (run once post-6.3 lock) | **`152 / 240` (`63.33%`)** | **Unsupported `0/240` (`0.00%`)**; Covered Acc `119/130 (91.54%)`; Abs P/R `30.00% / 100.00%`; Comp `3/10`; Median `1.53 ms` | Zero tuning performed on frozen items |
| **Frozen Global Holdout (`240`)** | Unscoped historical holdout | **`147 / 240` (`61.25%`)** | **Unsupported `0/240` (`0.00%`)** | Reused directly from locked 6.3 evaluation |

---

## 3. Dataset Integrity, Annotation Quirk & Limitations Table

- **Document-Level Split Hygiene:** Zero overlapping `original_filename` or `page_hash` across ResNet-18 train (`900`), val (`161`), and test (`154`) splits; DEV (`15` docs) and Frozen (`11` docs) remain document-disjoint.
- **`V2-DEV-0253` Disclosure:** `dev_questions.json` marks `V2-DEV-0253` (*"What audit record identifies discrepancies in MedCore legacy documentation?"*) `expected_answerable: false` despite stating `expected_answer: "AUD-2025-MC09"` supported verbatim in `dev_doc_06`. Following Phase 6.2 recovery of `EXT_AUDITS_1`, the system returns `"Audit Record Reference AUD-2025-MC09."`, counting `1/360` automated `"unsupported"` against the preserved official label. Independent adjudication is required; gold labels were never modified.

| Limitation Category | Verified Impact | Status |
|---|---|---|
| Confidence Calibration | Scores are uncalibrated deterministic heuristics (`0.90 * min`), not statistical posteriors | Documented in code (`confidence_note`), UI & paper |
| External Validation | Internal precision audit (`106/107`) & Cap 122 (`122/122`) lack third-party independence | `NOT INDEPENDENTLY MEASURED` (protocol drafted) |
| Model / Hardware | Active ResNet-18 uses 5 DocLayNet classes; execution verified on CPU (`CUDA untested`) | Explicitly disclosed in paper & docs |
| Frozen Unseen Phrasing | Frozen QA reaches `63.33%` (`3/10` comparison, `19/40` frozen table, `8/18` frozen scan) | Conservative abstention (`0/240` unsupported) |
| Deferred Extraction Rules | 10 complex backlog cases (cross-sentence `"They"`, `Ervin Graf` year `2002`, dense handbook clauses) | Intentionally deferred out of rule bloat |
