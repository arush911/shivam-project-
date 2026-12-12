# Phase 6 Technical Risk Register & Open Human Decisions (`Part G & H`)

**Project:** AI-Based Document Question Answering System  
**Baseline Anchor:** `phase-5.1-corrective-accepted` (`e3c844c5128cfc44be189aeddab5cfd0515d818d`)

---

## 1. Technical Risk Register

| ID | Risk Description | Likelihood | Impact | Deterministic Mitigation Strategy | Detection Metric |
|---|---|---|---|---|---|
| **R1** | **Precision regression from broader extraction rules:** Adding passive-voice and clause-splitting rules extracts noisy/spurious SPO triples from complex sentences. | High | High | Gate every candidate triple through `FactValidator` (`PredicateSpec.value_type`), balanced punctuation checks, and strict calibrated acceptance thresholds; measure triple Precision alongside Recall at every stage. | DEV Extraction Precision dropping `< 0.92` OR Unsupported Answers `> 0` |
| **R2** | **Coreference / Section-header misbinding:** Carrying an entity forward across sentences attaches attributes to the wrong facility/organization. | Medium | High | Restrict pronoun/section carry-over to **unique** in-scope entities (`len(candidates) == 1`) within paragraph/section bounds; abstain (`uncertain_reference`) whenever `>=2` entities are active. | False conflict rate & entity misattribution in DEV `FP`/`FN` audit |
| **R3** | **ResNet-18 layout misclassification degrading text extraction:** A noisy paragraph misclassified as `Figure` or `Table` gets routed to the wrong parser. | Medium | Medium | Preserve fallback-to-prose whenever visual softmax confidence `< 0.55` or region OCR produces normal multi-sentence text without columnar alignment. | OCR+Extraction F1 delta on `Ablation D` vs `Baseline A` |
| **R4** | **Rule maintenance & regex interaction conflicts:** Expanding extractor rules beyond ~60 patterns triggers unintended shadowing or priority collisions. | Medium | Medium | Enforce declarative `ExtractionRule` unit registry, automated priority-collision lint tests, and modular pre-normalized pipeline (`Clause -> Passive -> SPO`) rather than monolithic regex stacking (`Chiticariu et al., 2013`). | Regression failures on Phase 1 (`20`), Phase 5 (`23`), 122-suite, or unit tests |
| **R5** | **Scope creep violating assignment Non-NLP / Non-RAG constraints:** Dependency or utility introduced for parsing violates zero-NLP mandate. | Low | Critical | Restrict runtime exclusively to Python stdlib, NumPy/OpenCV/PyTorch (ResNet-18 vision only), RapidOCR, PyMuPDF/PyPDF2/python-docx; gate merges with `rg` prohibited-import check (`spacy`, `nltk`, `transformers`, etc.). | Automated CI/grep check fails if non-zero hits |
| **R6** | **DEV overfitting & lack of generalization to external blind docs:** Tuning solely on `dev_doc_01..15` yields inflated DEV scores without gains on unseen PDFs. | High | High | Require syntactic rule generality tests (`no document-specific vocabulary hacks`), evaluate cross-domain on `200` externally authored unseen documents (`Part C`), and never tune on frozen/external tests. | Divergence between DEV QA accuracy and External Validation QA accuracy |
| **R7** | **Empirical confidence overfitting on sparse rules:** Histogram/isotonic calibration fits noise for rules triggered `< 10` times on DEV. | Medium | Medium | Pool rare rules into rule-family priors (`copula`, `passive`, `table_cell`, `quant`) with Laplace smoothing rather than fitting separate bins per individual rule ID. | Cross-validated ECE variance across DEV folds |
| **R8** | **Pipeline ingestion latency regression:** Added clause/passive/table passes inflate ingestion times on large PDFs. | Low | Medium | Keep all text passes linear $O(n)$ regex/finite-state automata and preserve `MAX_SEGMENTS = 20000` safeguards; benchmark ingestion ms/doc alongside QA ms/query. | Ingestion & QA latency delta in `Ablation F` |

---

## 2. Recommended Phase 6 Execution Order (`Part H10`)

1. **Before coding Stage 6.1:** Commission/administer the **External Validation Baseline (`200` questions, `Part C`)** against frozen `phase-5.1-corrective-accepted` (optional but ideal if an external collaborator is available, giving a clean pre-Phase-6 external anchor).
2. Execute **Stage 6.0** (build DEV triple ground truth + silent-drop audit log) **before** changing any extraction rule.
3. Implement extraction upgrades strictly in modular order: **Stage 6.1 (Clauses/Lists) -> Stage 6.2 (Passive/Negation) -> Stage 6.3 (Layout-Gated Tables/Units) -> Stage 6.4 (Section/Temporal) -> Stage 6.5 (Validation/Calibration)**.
4. Lock `app/`, run full **Stage 6.6 Ablations A–F + Two-Run Reproducibility + External Blind Execution**, and finish **Stage 6.7**.

---

## 3. Unresolved Questions Requiring Human Approval Before Phase 6 Begins (`Part H11`)

1. **External Evaluator Availability:** Who will author and dual-review the `200`-question unseen validation suite (`Part C`), and what target document formats/domains should be prioritized?
2. **Quarantined Low-Confidence Fact Handling:** When Stage 6.5 marks a candidate extracted triple as `UNCERTAIN` (`v_type == WARN` or borderline OCR `0.45–0.55`), should the system (a) exclude it strictly from reasoning while exposing it only in `Document Processing / KB Inspector`, or (b) allow retrieval solely as non-assertive `"low_confidence_candidate"` warnings? *(Default recommendation: strict exclusion from positive QA assertions to preserve `0` unsupported answers.)*
3. **ResNet-18 Scope Expansion (`Part D1`):** Should Phase 6 keep ResNet-18's existing `9`-class checkpoint unchanged and integrate its predictions into `RuleBasedExtractor`, or also re-evaluate ResNet-18 vs. lightweight CNN baselines (`ResNet-34`/`MobileNetV3`) under the external scanned test set?
4. **Partial Answer UX Policy (`Part E3`):** For multi-clause questions where Clause A succeeds cleanly and Clause B is absent (`partially_answerable`), should DEV/external evaluators score partial answers as `"abstained"` unless explicitly flagged partial, or enable optional partial reporting via `answer_state == "partially_answerable"`?
5. **CUDA Verification Environment:** Will a CUDA-capable GPU test host be available during Phase 6 Stage 6.6 to benchmark GPU vs. CPU visual latency, or should CUDA remain documented as environment-unavailable/untested?
