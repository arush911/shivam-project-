# Phase 6.2 Known Limitations & Boundary Conditions

**Project:** AI-Based Document Question Answering System  
**Phase:** 6.2 — Entity and Relation Understanding

---

## 1. Epistemic & Validation Scope Limitations

1. **Independent Third-Party Precision Status:**  
   **`NOT INDEPENDENTLY MEASURED`**. While [`docs/PHASE6_2_PRECISION_AUDIT.json`](PHASE6_2_PRECISION_AUDIT.json) provides a reproducible stratified internal evidence audit (`106/107 = 99.07%`, Wilson 95% CI `[0.9490, 0.9983]`; new facts subset `20/21 = 95.24%`), all verdicts were assigned within the engineering session. True blind external human validation remains future work under [`docs/INDEPENDENT_EXTERNAL_VALIDATION_PROTOCOL.md`](INDEPENDENT_EXTERNAL_VALIDATION_PROTOCOL.md).
2. **Development Regression Suite (122 Cases):**  
   The `122 / 122` (`100%`) capability suite was authored during Phase 5.1 development and acts solely as a non-independent regression guard.
3. **Historical Frozen Holdout (240 Questions):**  
   Because the frozen 240-question set was previously evaluated in Phases 5, 5.1, and 6.1, it serves for longitudinal aggregate regression confirmation (`152/240 = 63.33%`, `0/240` unsupported) rather than an unseen first-contact test set. Per protocol, zero rule tuning used frozen outputs.

---

## 2. Technical & Extraction Limitations

4. **Deferred 10 Backlog Cases from Phase 6.0 / 6.1:**  
   Per scope lock, 10 of 17 Phase 6.0/6.1 DEV extraction backlog items remain deferred rather than over-engineered via brittle one-off regexes (e.g., cross-sentence anaphoric `"They"` / `"These"`, complex nominalized acquisitions without explicit verbs, multi-line participial appositives, dense handbook threshold prose, and `Lot 3` ultra-long multi-clause enumerations).
5. **Cross-Sentence Year Attachment (`Ervin Graf`, `AUD62_090`):**  
   *"On 20 July, only days after our 50th anniversary, Mr Ervin Graf passed away suddenly."* still yields `deceased_date = "20 July"` without inferring year `"2002"` from document title/context paragraphs.
6. **DEV Annotation Conflict (`V2-DEV-0253`):**  
   `dev_questions.json` marks `V2-DEV-0253` as `expected_answerable: false` despite providing a concrete `expected_answer: "AUD-2025-MC09"` supported directly in `dev_doc_06`. Recovering `EXT_AUDITS_1` produces the exact grounded answer, creating `1/360` automated `"unsupported"` count even though zero hallucinated claims occurred.
7. **Inherited Phase 5.1 Question Parser Gaps:**  
   Object-anchored negation (`"not permitted"`), passive-voice prohibition query phrasing, and `"when querying [term]"` ambiguity remain untouched as outside Phase 6.2 scope.
8. **Hardware & OCR Constraints:**  
   - **CUDA:** Untested (`cpu` execution only in this environment).  
   - **Degraded Scans:** Scanned QA remains constrained (`10/20` DEV, `8/18` Frozen) by OCR character corruption on noisy scans (`CER 0.1639`, `WER 0.1739` measured in Phase 3) and frozen table-to-question alignment gaps (`19/40` Frozen `table`).
