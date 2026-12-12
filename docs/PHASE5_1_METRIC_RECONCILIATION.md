# Phase 5 & Phase 5.1 Evaluation Metric & Comparison Denominator Reconciliation

**Project:** AI-Based Document Question Answering System  
**Audit Date:** 2026-12-12  
**Commits Audited:** `phase-4-extraction-kg` (`2e2acd8`), `phase-5-question-reasoning` (`937c683`), `phase-5.1-validation` (`3ff55d2`)  
**Scope:** Reconciling comparison denominators, abstention metric definitions, and single-document scoping rules across `dev_questions.json` (`360`) and `frozen_test_questions.json` (`240`).

---

## 1. Root Cause Summary of the Denominator Discrepancy

The underlying evaluation datasets (`data/expanded_qa_benchmark_v2/dev_questions.json`, `360` questions; `data/expanded_qa_benchmark_v2/frozen_test_questions.json`, `240` questions) were **completely unchanged** between Phase 4, Phase 5, and Phase 5.1.

Inspection of schema metadata shows that **neither dataset contains a `category == "comparison"` label**. Both splits contain exactly the same 11 category labels:

- **DEV (`360` total; `297` answerable, `63` unanswerable/conflict/ambiguous):** `ambiguity` (`17`), `conflict` (`11`), `missing_info` (`18`), `multi_doc` (`19`), `multi_hop` (`35`), `quantitative` (`33`), `scanned` (`20`), `single_hop` (`113`), `table` (`41`), `temporal` (`36`), `unanswerable` (`17`).
- **Frozen Test (`240` total; `207` answerable, `33` unanswerable/conflict/ambiguous):** `ambiguity` (`9`), `conflict` (`6`), `missing_info` (`10`), `multi_doc` (`19`), `multi_hop` (`21`), `quantitative` (`19`), `scanned` (`18`), `single_hop` (`76`), `table` (`40`), `temporal` (`14`), `unanswerable` (`8`).

Both [evaluate_phase5_qa.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/evaluate_phase5_qa.py) (line 182) and [evaluate_phase5_1.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/evaluate_phase5_1.py) computed the comparison denominator circularly using the parser's **own predicted intent**:

```python
if q.get("category") == "comparison" or getattr(parsed, "intent", None) == "comparison":
    comp_tot += 1
```

Because `q.get("category") == "comparison"` was always `False`, **`comp_tot` varied dynamically whenever `QuestionProcessor` changed which questions were assigned `intent == "comparison"`**:
- Phase 4 had no `comparison` intent -> `0 / 0`.
- Phase 5 parsed `12` DEV questions and `10` Frozen questions as `intent == "comparison"`.
- Phase 5.1 parsed `10` DEV questions and `12` Frozen questions as `intent == "comparison"`.

---

## 2. Exact Comparison Denominator Reconciliation Table

| Dataset Split | Phase 5 Reported | Phase 5.1 Reported (`3ff55d2`) | Denominator Diff | Exact Question-ID Difference & Root Cause |
|---|---:|---:|---:|---|
| **Phase 4 Baseline DEV** | `0 / 0 (0.0%)` | — | — | Phase 4 `QuestionProcessor` emitted no `intent == "comparison"`, and dataset has `0` questions with `category == "comparison"`. |
| **Phase 5 vs. 5.1 DEV (`360`)** | `7 / 12 (58.33%)` *(scoped)* / `6 / 12 (50.00%)` *(global)* | `8 / 10 (80.00%)` *(mis-scoped global)*; **`9 / 10 (90.00%)`** *(true scoped)* | `12 -> 10 (-2)` | Phase 5 misclassified two single-entity OSHA threshold questions (`V2-DEV-0143`, `V2-DEV-0144`, `category="quantitative"`) as `intent="comparison"` due to `"minimum ..."` (`comp_op="min"`). Phase 5.1 guarded `"What minimum ..."` non-comparisons, leaving the `10` true comparison IDs (`V2-DEV-0036, 0263, 0281, 0282, 0283, 0284, 0285, 0289, 0305, 0306`). |
| **Phase 5 vs. 5.1 Frozen (`240`)** | `1 / 10 (10.00%)` *(scoped & global)* | `5 / 12 (41.67%)` | `10 -> 12 (+2)` | Phase 5.1's `_enhance_comparison_operator` rule `\bcompare\b.+\band\b` ran in Section 4 **before** Section 12 ambiguity resolution, re-classifying **`2` `category="ambiguity"` questions (`V2-TEST-0136`, `V2-TEST-0137`)** from `intent="ambiguous"` to `intent="comparison"`. When those two failed to resolve a concrete comparison entity and abstained (as expected for `ambiguity`), they counted as `2/2` spurious comparison passes, shifting `3/10 (30.00%)` to `5/12 (41.67%)`. |

*(Note: Frozen ID audit checked only `id`, `category`, predicted `intent`, and boolean pass/fail without reading frozen question strings, expected answers, or evidence for tuning.)*

---

## 3. Like-for-Like Fixed Canonical Comparison Evaluation

Evaluating **Phase 5 (`phase-5-question-reasoning`)** and **Phase 5.1 (`3ff55d2`)** on **identical, model-independent fixed question-ID sets** eliminates all circular denominator drift:

### A. DEV Fixed Comparison Subsets (`doc_ids[0]` True Single-Doc Scoping vs. Global)

| Fixed Question-ID Set | Eligibility Definition | Phase 5 (`phase-5-question-reasoning`) | Phase 5.1 (`3ff55d2`) |
|---|---|---:|---:|
| **$C_{\text{DEV-10}}$ (`N = 10`)** | `10` true DEV comparison IDs (`V2-DEV-0036, 0263, 0281–0285, 0289, 0305, 0306`), excluding OSHA single-entity thresholds | Global: `6 / 10 (60.00%)` | Global: `8 / 10 (80.00%)` / Scoped: **`9 / 10 (90.00%)`** |
| **$C_{\text{DEV-P5}}$ (`N = 12`)** | Full Phase 5 predicted set (`C_DEV-10` + `V2-DEV-0143`, `0144`) | Global: `6 / 12 (50.00%)` / Reported Scoped: `7 / 12 (58.33%)` | Global: `8 / 12 (66.67%)` / Scoped: `9 / 12 (75.00%)` |

### B. Frozen Test Fixed Comparison Subsets *(Historical Post-Lock Aggregate Audit)*

| Fixed Question-ID Set | Eligibility Definition | Phase 5 (`phase-5-question-reasoning`, Scoped) | Phase 5.1 (`3ff55d2`, Scoped) |
|---|---|---:|---:|
| **$C_{\text{TEST-10}}$ (`N = 10`)** | Fixed canonical Phase 5 comparison IDs (`V2-TEST-0025, 0080, 0098, 0099, 0108, 0117, 0147, 0173, 0177, 0238`), **excluding** `ambiguity` cases `0136, 0137` | **`1 / 10 (10.00%)`** | **`3 / 10 (30.00%)`** |
| **$C_{\text{TEST-12}}$ (`N = 12`)** | Union ($C_{\text{TEST-10}} \cup \{\text{V2-TEST-0136, 0137}\}$) | `3 / 12 (25.00%)` | `5 / 12 (41.67%)` |

**Key Correction:** True comparison improvement on Frozen Test is **`+20.00 pp` (`1/10 -> 3/10`, `30.00%`)**, NOT `5/12 (41.67%)`, confirming Part F's concern that comparison reliability on unseen documents remains limited (`3/10`) due to upstream extraction/entity/unit gaps.

---

## 4. Two Additional Historical Evaluator Bugs Reconciled

### 1. Document-Scoping Key Mismatch in `scripts/evaluate_phase5_1.py` (`3ff55d2`)
- **Defect:** `evaluate_phase5_1.py` line `277` extracted `stem = q.get("doc_stem") or Path(q.get("doc_id", "")).stem`, whereas both `dev_questions.json` and `frozen_test_questions.json` store **`"doc_ids": ["dev_doc_..."]`**.
- **Consequence:** `stem` evaluated to `""` on every question, causing `phase5_1_scoped` in `PHASE5_1_RESULTS.json` to fall back to `global_pipeline.kb`, producing identical scoped & global metrics (`291/360 = 80.83%` DEV; `147/240 = 61.25%` Frozen) — and falsely flagging single-document MedCore questions (`V2-DEV-0003`, `0015`, `0017`, `0018`) as cross-document conflicts with `dev_doc_06_medcore_audit_conflict.txt`.
- **True `doc_ids[0]` Scoped DEV Score (`3ff55d2`):** **`296 / 360 (82.22%)`** (vs. `291 / 360 = 80.83%` global, Comparison `9 / 10 = 90.00%`, Standard Abstention `TP=63, FP=52, FN=0, TN=245, Precision=54.78%, Recall=100.00%, Specificity=82.49%`).

### 2. Swapped `abs_fp` / `abs_fn` in Historical `scripts/evaluate_phase5_qa.py`
- **Preserved Historical Error:** `evaluate_phase5_qa.py` (lines `140–153`) reversed False Positives and False Negatives for the positive abstention class, reporting `Precision = 1.0, Recall = 0.5385` (DEV) and `Precision = 1.0, Recall = 0.2391` (Frozen).
- **Canonical Corrected Definition:**
  - $\text{TP}$: `expected_answerable == False` and system abstained (`not ans.answerable`)
  - $\text{FP}$: `expected_answerable == True` and system falsely abstained (`not ans.answerable`)
  - $\text{FN}$: `expected_answerable == False` and system failed to abstain (`ans.answerable == True`)
  - $\text{TN}$: `expected_answerable == True` and system answered (`ans.answerable == True`)
  All corrective reports use this exact standard definition with full `TP / FP / FN / TN` confusion counts.
