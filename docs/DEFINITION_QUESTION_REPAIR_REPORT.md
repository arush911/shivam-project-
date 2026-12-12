# Definition & Acronym QA Repair Report

**Project:** Hybrid Symbolic Document Question Answering System  
**Base Checkpoints:** `phase-6.4-final` (`e24431e662635d8c306a1b007c685589d887f041`), `phase-6.4-frontend-repaired` (`0b22d583c206a5e21692607e8fd7b9c91a8dad50`)

---

## 1. Root-Cause Answers (Required Findings)

1. **Was IMPULSE's expansion originally extracted?**
   **No.** Inspecting the live server KB with the uploaded `"impulse form .pdf"` showed `13` extracted facts (`F0001..F0013`), all produced exclusively by `EXT_TABLE_CELL`. Although RapidOCR captured the expansion text at `Page 1, Paragraph 8, Sentence 1` (`"Industry-Mapped Platformfor Undergraduate Learning, Skills&Employment peenya Campus,Bengaluru-560058/impulse.msruas.ac.in"`), zero `stands_for` or definition triples existed in the KB.
2. **Why did the parser reject `"What does IMPULSE stand for?"`?**
   `QuestionProcessor.parse()` had no rule matching `What does X stand for?`, `What is the full form of X?`, `What does X mean?`, `Define X.`, or `What is meant by X?` (and `What/Who is X?` explicitly aborted on `of` at `question_processor.py:1127`), so queries fell through to Section 13 (`unsupported_pattern`, reason `unsupported_operation`).
3. **Did Extraction, Parsing, Reasoning, or multiple components need repair?**
   **Multiple components needed repair:**
   - **Predicate Ontology (`app/predicate_registry.py`):** Added canonical `stands_for` (synonyms `full_form_of`, `expands_to`, `acronym_expansion`) and `benefits`.
   - **Deterministic Extractor (`app/extractor.py`):**
     - Added prose rules `EXT_STANDS_FOR_1` (`X stands for Y`) and `EXT_FULL_FORM_IS_1` (`The full form of X is Y`).
     - Added `_extract_acronym_definition_facts()` supporting reverse parenthetical (`IMPULSE (Full Expansion)` -> `EXT_ACRONYM_PAREN_REV`), forward parenthetical with right-to-left initialism boundary trimming (`Full Expansion (MSRUAS)` -> `EXT_ACRONYM_PAREN_FWD`), and unparenthesized document-anchored header initialisms (`EXT_ACRONYM_HEADER_EXPANSION`) with strict initialism letter matching, `>=75%` uppercase OCR-case tolerance (for OCR glitches such as `IMPULsE` / `MSRUAs`), OCR connector spacing cleanup (`Platformfor`, `Skills&Employment`), ordinary-parenthetical filtering (rejecting `(Sem3)`, `(kW)`, `(CoreMember)`, `(FinalYearMechanical)`), and per-document deduplication.
   - **Question Parser (`app/question_processor.py`):**
     - Updated `SUPPORTED_TEMPLATES` (now `20` patterns) and added deterministic rules for `What does X stand for?`, `What is the full form / expansion of X?`, `What is the meaning of X?`, `What does X mean?`, `What is meant by X?`, `Define X.`, general live-role reverse lookups (`Who is the <Role> of <Org>?` guarded against stealing existing `owner`/`manager`/unmapped-role paths), and passive KB coverage queries (`Which disciplines are covered [by X]?`, `What opportunities are offered [by X]?`).
   - **Document Scoping & Answer Formatting (`app/pipeline.py`, `app/answer_generator.py`):**
     - Preserved `_alias_sources` filtering during multi-doc scoped `ask()` in `app/pipeline.py` so cross-document acronyms never leak when scoped to `impulse form.pdf`.
     - Added grounded `predicate_lookup` execution in `app/answer_generator.py`.

---

## 2. Verification Summary & Provenance

- **Automated Test Suite (`python -m unittest discover -s tests -p "test_*.py"`):** **104/104 PASS** (`45.388s`), including 6 new tests in `tests/test_definition_qa.py` covering `stands_for` extraction, all wording variants (`stand for`, `full form of`, `mean`, `define`, `meant by`, `What is X`), `UNKNOWNXYZ` abstention, strict multi-document isolation, noisy OCR header initialisms, deduplication, and prioritized Section 6 factual templates.
- **Assignment Compliance Scan:** Zero prohibited NLP/RAG/LLM/embedding/vector DB imports across `app/` and `tests/`.
- **Real Chromium Browser Verification (`http://127.0.0.1:8097/`):**
  - On **scanned OCR PDF** (`impulse_form_scanned_repro.pdf`): `What does IMPULSE stand for?` returned `Directly supported` (`85%` confidence, `93%` OCR) -> `"Industry-Mapped Platform for Undergraduate Learning, Skills & Employment."`; `Inspect Evidence` displayed `State: fully_answerable`, `[F0004]`, `EXT_ACRONYM_HEADER_EXPANSION`, source doc, and exact OCR source sentence. `What does MSRUAS stand for?` returned `"M.S. Ramaiah University of Applied Sciences."`. `What does UNKNOWNXYZ stand for?` abstained safely (`missing_entity`).
  - On **text PDF** (`impulse_form_text.pdf`): `What does IMPULSE stand for?`, `What is the full form of IMPULSE?`, and `What does IMPULSE mean?` all returned `"Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment."` (`Directly supported`, `96%`, `EXT_ACRONYM_PAREN_REV`), `Inspect Evidence` confirmed exact provenance (`impulse_form_text.pdf`, `Page 1, Paragraph 1, Sentence 1`), and `UNKNOWNXYZ` abstained safely.

---

## 3. Remaining Honest Limitations

1. **Workspace Absence of Original External PDF Binary:** The user's personal `impulse form.pdf` file was not present on disk in the workspace; verification combined exact OCR segments captured live from the uploaded `"impulse form .pdf"` instance plus reproducible text and scanned-image PDFs tested end-to-end through RapidOCR and Chromium.
2. **Real-Scan OCR Omission of `"Projects,"`:** On the scanned letterhead inspected in `"impulse form .pdf"`, RapidOCR itself omitted `"Projects,"` (`"Undergraduate Learning, Skills&Employment"`). In keeping with non-hallucination rules, the deterministic extractor preserves the exact OCR-grounded phrase rather than synthesizing missing words.
3. **Table-Specific Question Coverage Boundary:** No unconstrained table-guessing parser was added for unmapped cells (`IMPULSECommittee(FinalYearMechanical)`), and unextracted attributes such as `"What are the benefits of IMPULSE?"` abstain cleanly until an explicit `benefits` triple exists in the document.
