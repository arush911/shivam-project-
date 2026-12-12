# Forensic Audit: Definition / Acronym Question Failure (`impulse form .pdf`)

**Inspected Live State:** `http://127.0.0.1:8097/` (after user uploaded `impulse form .pdf`, stored in registry as `"impulse form .pdf"`, `1` page, `13` extracted facts)  
**Target Question:** `"What does IMPULSE stand for?"`

---

## 1. End-to-End 10-Stage Pipeline Trace

| Stage | Observed Behaviour on `impulse form .pdf` | Verdict |
|---|---|---|
| 1. PDF Text Extraction | `impulse form .pdf` had no embedded PDF text layer (`Page 1 had no embedded text layer`). Routed to OCR. | Working (expected fallback) |
| 2. OCR Output | RapidOCR ONNX (`89%` average confidence, `271977.12 ms`) extracted `30` sentences across `29` segments. Paragraph 8 captured: `"Industry-Mapped Platformfor Undergraduate Learning, Skills&Employment peenya Campus,Bengaluru-560058/impulse.msruas.ac.in"`. Paragraph 6 captured `"IMPULSECOMMITTEE(INDUSTRY-ACADEMIA"`. Paragraph 10 captured `"...M.S. Ramaiah University of Applied Sciences (MSRUAS) Bengaluru."` *(Limitation: OCR dropped `, Projects,` in this scan and glued `Platformfor` / `Skills&Employment`.)* | Partially degraded (expansion core present) |
| 3. Document Segmentation | Header lines segmented (`Page 1, Paragraph 6..8, Visual: Table`; `Page 1, Paragraph 10, Visual: Other / Unknown`). Expansion text was NOT dropped during segmentation. | Preserved |
| 4. Fact Candidate Generation | All `13` facts (`F0001..F0013`) were generated exclusively by `EXT_TABLE_CELL`. Zero prose rules or acronym-definition extraction rules matched Paragraph 8 or Paragraph 10. | **FAILED — Missing deterministic acronym/definition extraction rules** |
| 5. Extracted `Fact` Objects | `F0001..F0013` hold only table pairs (e.g. `UNIVERSITY / ramaiah / IMPULSECOMMITTEE(INDUSTRY-ACADEMIA`, `ArushSharma / for_impulsecommittee_lead / Sai GandhiV`). Neither `IMPULSE` nor its expansion became a `Fact`. | **FAILED — Expansion missing from extracted facts** |
| 6. Knowledge Base Admission | 0 `stands_for` / definition triples exist in `kb.facts`. Even `_ACRONYM_DEF_RE` (only used for `kb.register_alias`, not `Fact` emission) only matches `<Full> (<alias>)` order, failing `<ACRONYM> (<Full>)` and unparenthesized header expansions. | **FAILED — Not admitted into KB facts or provenance** |
| 7. Canonical Subject & Predicate Registration | `"IMPULSE"` was not registered as a canonical entity or alias (only compound noise like `IMPULSECoreMember`). `app/predicate_registry.py` had no canonical `stands_for` / acronym-expansion predicate. | **FAILED** |
| 8. `ParsedQuestion` Output | `QuestionProcessor.parse("What does IMPULSE stand for?")` fell through sections 1–12 into Section 13 (`unsupported_pattern`), returning `is_valid=False`, `error_reason="Question structure did not match any supported deterministic symbolic question rule."` | **FAILED — Parser rejected question** |
| 9. Reasoning Dispatch | `AnswerGenerator` abstained immediately due to `is_valid=False` / `unsupported_operation` without querying any definition predicate. *(Additionally, `"What is the full form of X?"`, `"What does X mean?"`, `"Define X."`, `"What is meant by X?"`, generic `"Who is the <Role> of <Org>?"`, passive `"Which disciplines are covered?"`, `"What opportunities are offered?"`, and `"What are the benefits of X?"` lacked deterministic coverage.)* | **FAILED** |
| 10. Frontend Rendering | Correctly displayed the backend abstention message (`"Insufficient information / unsupported question structure..."`, reason `unsupported_operation`). | Working (reflects backend failure) |

---

## 2. Diagnosis Conclusion

Both **Extraction** (`app/extractor.py` + `app/pipeline.py` / `app/predicate_registry.py`) and **Question Parsing** (`app/question_processor.py`) failed independently:
1. Adding only a parser rule would still abstain with `"insufficient information"` because **zero definition/acronym facts** are extracted from `<ACRONYM> (<Full>)`, `<Full> (<ACRONYM>)`, `<ACRONYM> stands for <Full>`, or document-anchored header expansions like Paragraph 8 of `impulse form .pdf`.
2. Conversely, extracting `(IMPULSE, stands_for, ...)` facts without deterministic parser rules + predicate normalization still causes `QuestionProcessor.parse` to reject `"What does IMPULSE stand for?"`, `"What is the full form of IMPULSE?"`, `"What does IMPULSE mean?"`, `"Define IMPULSE."`, and `"What is meant by IMPULSE?"`.
