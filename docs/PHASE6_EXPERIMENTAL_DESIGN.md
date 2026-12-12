# Phase 6 Experimental Design & Ablation Plan (`Part E`)

**Project:** AI-Based Document Question Answering System  
**Baseline Anchor:** `phase-5.1-corrective-accepted` (`e3c844c5128cfc44be189aeddab5cfd0515d818d`)

---

## 1. Strict Dataset Governance (Zero Leakage Rule)

| Dataset Split | Permissible Role in Phase 6 | Locking Rule |
|---|---|---|
| **Phase 1 Fixed Benchmark (`20` QA, `22` Gold Triples)** | Historical regression check | Immutable — verify `20/20` QA and `Extraction F1 = 1.0` after every stage |
| **DEV Corpus (`15` docs, `360` questions)** + **Document-level DEV Gold Triples** | **Primary development & ablation testbed** for all Stage 6.1–6.6 rules and confidence binning | Permitted for error analysis & rule iteration |
| **Phase 5.1 Regression Suite (`122`)** & **Phase 5 Controlled (`23`)** | Automated parser/reasoning regression checks (`58+` unit tests) | Must pass `122/122` and `>=22/23` (`0` unsupported) with zero weakening |
| **Historical Frozen Corpus (`240` questions)** | **Longitudinal reporting ONLY** — run **once** strictly after Phase 6 lock | **NEVER inspected or used for Phase 6 tuning** |
| **New External Independent Corpus (`200` questions, `Part C`)** | True third-party blind test administered once by external evaluator strictly post-lock | **Zero developer exposure before final locked execution** |

---

## 2. Controlled Ablation Configurations (`Part E`)

To test whether each deterministic extraction subsystem actually improves both **Extraction F1** and **Downstream QA / Abstention** without increasing unsupported answers:

| System Variant | Description | Key Hypothesis Tested |
|---|---|---|
| **Baseline A (`phase-5.1-corrective-accepted`)** | Untouched frozen Phase 5.1 (`DEV Scoped: 297/360 = 82.50%`, `FP=50`, `Unsupported=0`). | Reference baseline |
| **Ablation B (+Segmentation & Framing)** | Baseline + Stage 6.1 clause framing trimmer, subordinate clause rescue, & bullet-list item binding. | Improves DEV recall on dense prose (`dev_doc_10/12/15`) without boundary-overreach FPs. |
| **Ablation C (+Passive & Negation Scope)** | Baseline + Stage 6.2 canonical passive voice normalizer & `NegEx`-style negation windowing + `PredicateSpec` schema validation. | Captures passive relations (`acquired by`, `prohibited by`, `required in`) cleanly without role inversion errors. |
| **Ablation D (+Layout-Gated Table & Unit Extraction)** | Baseline + Stage 6.3 2D/key-value tables, unit-in-header extraction, and layout region gating (`Title`/`Table`/`List`/`Paragraph`). | Lifts `table` and `quantitative` extraction coverage on multi-format docs. |
| **Ablation E (+Section/Temporal & Confidence Calibration)** | Baseline + Stage 6.4 bounded section/pronoun entity resolution, prepositional temporal binding, and DEV-calibrated confidence gating. | Resolves section-anchored metrics (`dev_doc_08/09`) safely while blocking low-confidence hallucinated triples. |
| **System F (Combined Phase 6 Architecture)** | All validated Stages 6.1–6.5 combined cleanly under unified `EvidenceValidator` + `KnowledgeBase`. | Measures super-additive vs. interfering interactions across all modules. |

---

## 3. Co-Optimized Evaluation Metrics (`Part E`)

No variant is judged solely by DEV QA accuracy. Every ablation run (`A` through `F`) reports:

1. **Direct Fact Extraction Quality (against annotated DEV gold triples):**
   - Triple Precision ($\frac{\text{TP}}{\text{TP}+\text{FP}}$), Recall ($\frac{\text{TP}}{\text{TP}+\text{FN}}$), Macro/Micro $F_1$, and Negative/Temporal Slot Exactness.
2. **Knowledge Graph Hygiene:**
   - Duplicate rate, spurious contradiction count, boundary-rejection rate, quarantined segment count.
3. **Downstream Scoped & Global DEV QA (`360`):**
   - Overall accuracy, Exact Match accuracy, Evidence Correctness rate, `Canonical Comparison` ($C_{\text{DEV-10}}$), `multi_hop`, `scanned`, `table`, `quantitative`, `temporal`.
4. **Abstention & Non-Hallucination Safety:**
   - Standard Abstention Precision (`FP` false abstentions must decrease cleanly), Abstention Recall (`100%` target), Specificity, $F_1$, Coverage, Covered Accuracy, and **Unsupported Answers (`0` strict safety invariant)**.
5. **Compute Overhead & Reproducibility:**
   - End-to-end document ingestion latency (ms/doc), QA query median/P95 latency (ms/q), peak RAM, and 2-run bit-identical determinism check.
