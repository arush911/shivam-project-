# Document-Grounded QA Repair Report (`impulse form .pdf` & Generalizable Pipeline Improvements)

**Project:** AI-Based Document Question Answering System (Deterministic Symbolic & Visual Document Understanding)  
**Baseline Preserved Checkpoint:** `phase-6.4-definition-qa-repaired` (`daefd140832a4944410d9f003cc612f481411e6f`)  
**Actual Source Document Audited:** `C:\Users\arush\Downloads\impulse form .pdf` (`4,607,029` bytes, `1` scanned PDF page, `doc_id = "impulse form .pdf"`)

---

## 1. Executive Summary

Following the earlier definition-only patch (`phase-6.4-definition-qa-repaired`), end-to-end testing with the actual scanned PDF (`impulse form .pdf`) showed that only 1 of the 4 answerable evaluation questions (`"What does IMPULSE stand for?"`) succeeded—and even that answer relied on a cropped header line missing `", Projects,"`. Questions 2–4 failed or abstained due to upstream OCR line dropouts, misclassified layout tables, missing role/discipline/list extraction rules, inverse-role resolution gaps, and modal/UK-spelling normalization gaps, while `Ask Questions` displayed hardcoded Aster University / Robotics Laboratory examples regardless of the uploaded document.

All root causes were fixed using strictly deterministic, explainable computer vision, layout parsing, regex/grammar rules, and symbolic reasoning—without introducing any NLP libraries, LLMs, RAG, embeddings, or vector databases.

---

## 2. Generalizable Root-Cause Fixes Implemented

| Layer | Module | Fix Implemented (Generalizable Mechanism) |
|---|---|---|
| OCR Preprocessing | `app/ocr_extractor.py` | Enforced `max_long_side = 2400` aspect-preserving `cv2.INTER_AREA` downscaling in `preprocess_page_for_ocr()` so oversized scans (`5600 x 8067` px) do not suffer excessive DBNet internal downsampling, reducing OCR latency (~77–272s baseline down to `41.27s` in browser test) and preventing body-line drops. |
| OCR Ink Recovery | `app/ocr_extractor.py` | Upgraded `_recover_uncovered_ink_bands()` with box-level masking (`[y1-1:y2+1, x1-2:x2+2]`), ink-volume band prioritization, and CRNN single-line recognition (`use_det=False, use_cls=False, use_rec=True`) fallback for thin horizontal strips skipped by DBNet. |
| Layout Table / List Parsing | `app/ingestion.py` | Updated `_extract_tables_from_ocr_blocks()` to unwrap banner noise, preserve all rows of two-column bulleted engagement lists (`table_kind = "contextual_list"`, storing preceding `lead_in_context`), and detect stacked signatory/profile columns (`table_kind = "stacked_profile_columns"`). |
| Predicate Registry | `app/predicate_registry.py` | Added `"opportunity"` / `"opportunities"` cues to `"provides"` and registered `PredicateSpec("affiliated_with", ...)` without merging distinct relations. |
| Fact Extraction | `app/extractor.py` | Added `EXT_COVERS_DISCIPLINES_1` (`priority = 20`) with clean serial/`and` splitting; added `contextual_list` (`EXT_LIST_ITEM`) and vertical `stacked_profile_columns` (`EXT_PROFILE_ROLE`, `EXT_PROFILE_ORG`) extractors; stripped leading bullet/quote OCR artifacts (`[-*•▪‣●"']|—`) while keeping minimum length `>= 5` chars so compact OCR tokens are not discarded. |
| Question Parsing | `app/question_processor.py` | Added deterministic UK/US spelling normalization (`organis` -> `organiz`), modal `"can|could|may"` + attribute-noun handling in `What [noun] does/can <X> provide?`, and `inverse_role_lookup` inside `Who/What is X?` queries even when the role phrase is already indexed in `kb.entity_display` as a fact object; included `serves_as`/`role` when querying a Person forward. |
| Answer Generation | `app/answer_generator.py` | Added dedicated `inverse_role_lookup` dispatch matching exact/prefix `(Person, serves_as|role|is_a, Role)` triples while preserving individual supporting facts and provenance. |
| Grounded Suggestions API & UI | `app/pipeline.py`, `app/main.py`, `frontend/index.html`, `frontend/app.js` | Added `SymbolicQAPipeline.get_suggested_questions(doc_id)` and `GET /api/ask/suggestions` returning `document_grounded` suggestions derived solely from active KB facts or `generic` placeholders when empty; replaced hardcoded Aster University presets in HTML with dynamic `#askPresets` updated on navigation, upload, scope change, and deletion. |

---

## 3. Baseline vs. Post-Repair Evaluation (`impulse form .pdf`)

- **Baseline (`phase-6.4-definition-qa-repaired`):** `15` extracted facts (`F0001..F0015`).
- **Post-Repair (Current):** `31` extracted facts (`F0001..F0031`), `ocr_avg_confidence = 0.8862`, `4` visual regions, browser upload latency `41,274.35 ms`.

| # | Question | Baseline Result | Post-Repair Result (Programmatic & Live Chromium) | Grounding & Provenance |
|---|---|---|---|---|
| 1 | `What does IMPULSE stand for?` | `Directly supported` (incomplete header phrase missing `"Projects"`) | `Directly supported`: `Industry-Mapped Plaform for Undergraduate Learning, Projects, Skills & Employment.` | `F0031` (`EXT_ACRONYM_PAREN_REV`), Conf `89.88%` (`90%` in UI), `Page 1, Paragraph 12, Sentence 1` |
| 2 | `Who is the Chief Faculty Mentor?` | `Abstained` (`missing_entity`) | `Directly supported`: `Dr. M.C. Murugesh.` | `F0026` (`EXT_PROFILE_ROLE`), Conf `82.74%` (`83%` in UI), `Page 1, Table impulse form .pdf#table_2, Col 3, Row 2` |
| 3 | `Which disciplines are covered by IMPULSE?` | `Abstained` (`insufficient_evidence`) | `Directly supported`: `Mechanical, Robotics, Electrical, Electronics, Computer Science, Civil, Aerospace, Automotive.` | `8` facts `F0001..F0008` (`EXT_COVERS_DISCIPLINES_1`), Conf `87.86%` (`88%` in UI), `Page 1, Paragraph 13, Sentence 1` |
| 4 | `What opportunities can industry organisations provide?` | `Abstained` (`missing_entity`) | `Directly supported`: `Industry-sponsored capstone and mini-projects, Expert lectures, workshops, and knowledge-sharing sessions, Internship opportunities for undergraduate students, Industryvisitsandexposureprograms, Live industryproblem statements and case studies, Skilldevelopment initiatives aligned with emerging technologies, Technical mentoring and project guidance, Talentidentification and recruitmentopportunities.` | `8` facts `F0009..F0016` (`EXT_LIST_ITEM`), Conf `86.67%` (`87%` in UI), `Page 1, List impulse form .pdf#list_1, Row 1..4` |
| 5 | `Which laboratory equipment is used by the Robotics Department?` | `Abstained` (`missing_entity`) | `Abstained (Insufficient Evidence)` (`incomplete_reasoning_path`, Confidence `0%`): `The provided document does not contain sufficient information in the Knowledge Base to answer this question.` | `0` supporting facts (safe abstention verified) |

---

## 4. Verification Summary

1. **Automated Unit & Integration Suite:**
   - Added 12 targeted tests in `tests/test_impulse_document_qa.py` covering person/role lookup, role ambiguity, discipline lists, contextual opportunity lists (including UK spelling + modal `can` + artifact cleanup), vertical profile columns, ungrounded equipment/person/attribute abstentions, multi-document scope isolation, `Inspect Evidence` multi-fact provenance, `/api/ask/suggestions` before/after delete, and oversized-scan downscaling.
   - Executed `python -m unittest discover -s tests -p "test_*.py" -v`: **Ran 116 tests in 331.463s — OK** (104 prior tests + 12 new tests, 0 failures, 0 errors, 0 skipped).
2. **JavaScript Syntax & Constraint Scan:**
   - `node -c frontend\app.js` passed (`exit code 0`).
   - Repository-wide scan across `app/`, `frontend/`, and `tests/` found zero prohibited NLP, LLM, RAG, embedding, or vector-database imports (the only match for `transformers` is the docstring disclaimer in `app/question_processor.py`).
3. **Live Chromium Browser Verification (`http://127.0.0.1:8097/`):**
   - Uploaded actual `impulse form .pdf` in Replace mode with ResNet-18 layout analysis and OCR enabled (`31 extracted facts, 0 inferred facts, 4 visual regions`, `41274.35 ms`).
   - Verified `0` console/page errors and `0` HTTP >= 500 responses across `50` requests.
   - Verified Ask Questions showed `Document-Grounded Question Suggestions (Derived from Active KB Facts)` with ZERO Aster University / Robotics Laboratory examples.
   - Verified all 5 questions in UI plus `Inspect Evidence` on Q1–Q4 and safe abstention on Q5.
   - Deleted `impulse form .pdf` and confirmed collection dropped to `0` documents / `0` facts and Ask Questions suggestions automatically reverted to `Generic Question Examples`.
   - Restored default demo state cleanly with `Load Sample University Profile`.

---

## 5. Honest Limitations & Disclosed Constraints

1. **Honest Raw OCR Fidelity:** Because silent domain-specific repair of OCR text is prohibited, verbatim RapidOCR artifacts inside `impulse form .pdf` remain visible in extracted triples (e.g., `Plaform`, `Industryvisitsandexposureprograms`, `Skilldevelopment`, `Talentidentification and recruitmentopportunities`, `IMPULSECoreMember`). Generic whitespace/punctuation cleanup preserved readability without altering factual wording.
2. **Heuristic Uncalibrated Confidence Scores:** Confidence scores reflect bounded minimum OCR/extraction heuristic scores and are explicitly labeled as heuristic and uncalibrated.
3. **CPU Execution / CUDA Untested:** All OCR, ResNet-18 visual classification, and QA tests ran on CPU (`device='cpu'`); CUDA acceleration remains untested in this environment.
4. **Static Deliverables Preserved:** Historical git tags (`phase-1-baseline` through `phase-6.4-definition-qa-repaired`), benchmark datasets, and prior evaluation JSON reports remain untouched.

---

## 6. Artifact & Checkpoint Inventory

- `docs/IMPULSE_FULL_QA_FAILURE_AUDIT.md` — Stage-by-stage baseline failure analysis on `impulse form .pdf`
- `docs/IMPULSE_FACT_EXTRACTION_AUDIT.json` — Exported baseline 15-fact trace with provenance and source comparisons
- `docs/IMPULSE_FIVE_QUESTION_EVALUATION.json` — Structured baseline vs. post-repair 5-question metrics & browser check summary
- `docs/DOCUMENT_GROUNDED_QA_REPAIR_REPORT.md` — This final engineering verification report
- `tests/test_impulse_document_qa.py` — 12 deterministic regression tests (part of `116/116` passing tests)
