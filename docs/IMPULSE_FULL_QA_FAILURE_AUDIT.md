# Full Forensic Failure Audit: Actual `impulse form .pdf` Five-Question Evaluation

**Checkpoint Audited:** `phase-6.4-definition-qa-repaired` (`daefd140832a4944410d9f003cc612f481411e6f`)  
**Actual Source File Tested:** `C:\Users\arush\Downloads\impulse form .pdf` (`4,607,029` bytes, `1` scanned page, `doc_id = "impulse form .pdf"`)

---

## 1. Baseline Five-Question Reproduction Results

| # | Question | Baseline Status | Baseline Answer / Abstention | Correctness |
|---|---|---|---|---|
| 1 | What does IMPULSE stand for? | `Directly supported` | `Industry-Mapped Platform for Undergraduate Learning, Skills & Employment.` | **PARTIAL / WORKS** (captures header OCR phrase, though `", Projects,"` in the header italic and body line was missing because DBNet dropped the full body line `"As part of our commitment ... IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) Initiative."`) |
| 2 | Who is the Chief Faculty Mentor? | `Abstained (Insufficient Evidence)` (`missing_entity`) | `... (unresolved: entity_not_in_kb:Chief Faculty Mentor).` | **FAILED** (source explicitly states `Dr. M.C. Murugesh` / `Chief Faculty Mentor, IMPULSE Committee`) |
| 3 | Which disciplines are covered by IMPULSE? | `Abstained (Insufficient Evidence)` (`insufficient_evidence`) | `The provided document does not contain sufficient information in the Knowledge Base to answer this question.` | **FAILED** (source lists 8 disciplines: `Mechanical, Robotics, Electrical, Electronics, Computer Science, Civil, Aerospace and Automotive`) |
| 4 | What opportunities can industry organisations provide? | `Abstained (Insufficient Evidence)` (`missing_entity`) | `... (unresolved: entity_not_resolved_in_kb).` | **FAILED** (source explicitly lists 8 engagement/opportunity areas across two columns) |
| 5 | Which laboratory equipment is used by the Robotics Department? | `Abstained (Insufficient Evidence)` (`missing_entity`) | `... (unresolved: entity_not_in_kb:Robotics Department).` | **CORRECT ABSTENTION** (source names no specific laboratory equipment) |

---

## 2. Stage-by-Stage Pipeline Failure Diagnosis

### Question 1: `"What does IMPULSE stand for?"`
- **Source PDF:** Contains both header subtitle (`Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment`) and body sentence (`IMPULSE (Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment) Initiative`).
- **OCR / Scaling:** PDF rendered at 150 DPI (`5600 x 8067` px) without `max_long_side` downscaling; `271.98s` latency previously (`~77s` in local trace) and DBNet dropped the body line containing `(Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment)`. Only header Paragraph 8 survived (`Platformfor ... Skills&Employment`), emitting `F0015` via `EXT_ACRONYM_HEADER_EXPANSION` (`confidence=0.8285`).

### Question 2: `"Who is the Chief Faculty Mentor?"`
- **Stages A–C (Source/OCR/Segments):** Source contains a 3-column signature block: Col 3 header `"For M.S. Ramaiah Univ. of Applied Sciences:"`, Row 1 `"Dr. M.C. Murugesh"`, Row 2 `"Chief Faculty Mentor, IMPULSE Committee"`. Both lines exist in OCR (`p1_par20_s1`, `p1_par21_s1`), though OCR at `5600x8067` glued `"ChiefFacultyMentor,iMpULSECommittee"`.
- **Stage D (Fact Extraction — EARLIEST FAILING STAGE):** `_extract_tables_from_ocr_blocks` grouped the 3-column signature block into relational table `impulse form .pdf#table_3`. `EXT_TABLE_CELL` paired rows **horizontally** (`ArushSharma` -> `Dr.M.C.Murugesh` in `F0007`; `IMPULSECoreMember` -> `ChiefFacultyMentor...` in `F0009`) instead of extracting **vertical per-column (Person, Role/Affiliation) relationships**. Consequently, `Dr. M.C. Murugesh` and `Chief Faculty Mentor` were never linked in the KB.
- **Stages F–H (Parsing & Inverse Role Lookup):** `QuestionProcessor` matched `"Who is the Chief Faculty Mentor?"` to `(Chief Faculty Mentor, stands_for | is_a, ?Y)` instead of also resolving inverse role queries `( ?Person, serves_as | role, "Chief Faculty Mentor" )`.

### Question 3: `"Which disciplines are covered by IMPULSE?"`
- **Stage A (Source):** Body Paragraph 2 explicitly states: `"IMPULSE serves as a platform that connects industry with undergraduate students across Mechanical, Robotics, Electrical, Electronics, Computer Science, Civil, Aerospace and Automotive disciplines."`
- **Stage B (OCR Text Extraction — EARLIEST FAILING STAGE):**
  1. `preprocess_page_for_ocr()` in `app/ocr_extractor.py` had `max_long_side: int = 2200` defined in `OCRPreprocessingConfig`, but scaling logic only checked `short_side < min_short_side` and never downscaled `5600 x 8067` images. At 8x–11x internal DBNet downsampling, DBNet dropped `"As part of our commitment ..."` and `"Science, Civil, Aerospace and Automotive disciplines..."`.
  2. `_recover_uncovered_ink_bands()` masked whole-width `y1-6 : y2+6` bands, leaving too few pixels and passing wide strips to DBNet (`det=True`) which still returned `[]`. Running RapidOCR recognition directly (`use_det=False`) on masked line strips recovers both lines at `0.944` and `0.938` confidence.
- **Stage D (Fact Extraction — SECOND FAILURE):** Even after OCR recovery, `RuleBasedExtractor` had no general pattern for `"<Subject> connects ... across <L1, L2, ...> disciplines"` (`EXT_COVERS_1` only matched `<Subject> covers <Obj>`).
- **Stages F–I:** Parser and backward chaining already mapped `"Which disciplines are covered by IMPULSE?"` -> `(IMPULSE, covers, ?Y)` correctly, so they succeed immediately once OCR and extraction emit the 8 `covers` facts.

### Question 4: `"What opportunities can industry organisations provide?"`
- **Stages A–C:** Body introduces `"Through this initiative, organizations can contribute meaningfully..."` + `"We seek your valuable engagement in one or more of the following areas:"`, followed by 8 bulleted areas in a 2-column visual block (`Paragraphs 13–16`).
- **Stage D (Table/List Fact Extraction — EARLIEST FAILING STAGE):**
  1. `_extract_tables_from_ocr_blocks` classified the 2-column bulleted area list as relational table `#table_2`, consuming Row 1 (`Industry-sponsored capstone and mini-projects | Expert lectures, workshops, and knowledge-sharing sessions`) as column headers (`EXT_TABLE_CELL`), discarding 2 of 8 opportunities and misrepresenting the remaining 6 in bogus triples (`F0003..F0005`).
  2. No contextual list-item extractor paired bulleted opportunity/engagement items with `"organizations"` / `"Industry Organizations"` (`provides`).
- **Stages F–H (Question Parser & Spelling Normalization — SECOND FAILURE):**
  1. Modal `"can"` (`What <attr> can <Subj> provide?`) was not handled (`QuestionProcessor` had `What does X provide?` only).
  2. British/American spelling difference (`industry organisations` vs `industry organizations`) and lowercase group actor resolution (`organizations` / `Industry Organizations`) were not normalized into `target_entities`.

### Question 5: `"Which laboratory equipment is used by the Robotics Department?"`
- **Source & KB:** Source contains no laboratory equipment items used by any Robotics Department (`hands-on laboratory experience using relevant tools and technologies` only).
- **Result:** Correctly abstains (`Abstained (Insufficient Evidence)`, `missing_entity`).

### Stage K (Frontend Suggestions):
- `frontend/index.html` statically hardcodes Aster University / Robotics Laboratory preset buttons even when `impulse form .pdf` is the active document.
