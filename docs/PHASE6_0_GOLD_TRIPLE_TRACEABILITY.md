# Phase 6.0 Gold Triple Stage-by-Stage Traceability Audit (`Part 3`)

**Project:** AI-Based Document Question Answering System  
**Anchor Checkpoint:** `e3c844c5128cfc44be189aeddab5cfd0515d818d` (`phase-5.1-corrective-accepted`)  
**Dataset:** `data/expanded_qa_benchmark_v2/dev_questions.json` (`360` questions -> `212` unique referenced gold triples; untouched annotations)  
**Source Data:** [PHASE6_0_BASELINE_RESULTS.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_BASELINE_RESULTS.json) (`gold_triple_traceability`)

---

## 1. Stage-by-Stage Recall Funnel (`212` Unique DEV Gold Triples)

Checking exact `(subject, predicate, object, polarity, provenance)` fidelity without weakening definitions:

| Pipeline Stage | Gold Triples Preserved | Loss at Stage | Cumulative Recall | Notes |
|---|---:|---:|---:|---|
| `1. Supporting text in original document` | `212 / 212` | `0` | `100.00%` | Verified against TXT/DOCX/PDF source or DEV `scanned_ground_truth.json` |
| `2. Present in OCR / ingested raw text` | `212 / 212` | `0` | `100.00%` | All key anchor terms survived `RapidOCR` + `PyMuPDF` + `python-docx` (`0` OCR-dropped DEV gold triples) |
| `3. Present after text normalization` | `212 / 212` | `0` | `100.00%` | `normalize_text_for_extraction` preserved all `212` gold triple evidence tokens |
| `4. Relevant sentence segment identified` | `212 / 212` | `0` | `100.00%` | `split_sentences_deterministic` preserved all supporting spans |
| `5. Relevant clause survived pre-clause step` | `212 / 212` | `0` | `100.00%` | No DEV gold sentence matched `_SUBORD_OPENER_RE` (`although/because/...`); losses occurred downstream |
| `6. Subject entity resolved in KB` | `200 / 212` | `-12` | `94.34%` | `12` entities absent from KB (e.g., `Welding shop`, `Welding area`, `Grinding wheel flanges`, `Stockland`, `AeroVanguard Suppliers`, `2001`, doc-ID heading entities) |
| `7. Predicate present for subject in KB` | `177 / 212` | `-23` *(excl. `12` missing entities = `-11` incremental? Wait: `200 -> 177`)* | `83.49%` | Predicate-surface mismatch or unmatched syntactic construction on entity-present sentences |
| `8. Strict Extracted Triple generated` | **`173 / 212`** | **`-4` additional** | **`81.60%`** | Exact `(subj, pred, obj)` match in `RuleBasedExtractor` / `KnowledgeBase` (`81.60%` strict recall) |
| `9. Compatible via `predicate_registry` Family` | `181 / 212` | *(+`8` family-equiv)* | `85.38%` | Downstream `predicate_registry` reconciles `8` synonym pairs (`serves_as` <-> `role`, `covers` <-> `covers_courses`, etc.) |
| `10. Available & Answered Correctly in Scoped QA` | `163 / 212` | `-10` strict (`173 -> 163`) | `76.89%` | `10` strict-present triples belong to QA questions failing in downstream parser/multi-hop/reverse lookup |

*(Note: `0` of the `212` DEV gold triples required forward-chaining `INF` facts strictly absent from extracted triples — all `173` strict KB hits matched `extracted` facts directly.)*

---

## 2. Disaggregated Miss Classification (`39 / 212` Strict Misses)

Grouping the `39` strict misses (`212 - 173`) strictly by verified root cause:

| Failure Classification | Count | % of Misses | Root-Cause Breakdown |
|---|---:|---:|---|
| **`extraction_failure`** *(entity resolved or partially present, rule/clause failed)* | **`19`** | **`48.7%`** | Missing syntactic patterns: passive voice (`acquired`, `prohibited`/`not permitted` direction vs `permits`), unarticled roles (`"is Global Head of..."`, `"is co-founder and..."`), bare multi-role copula (`"was Partner ... and Chairman of"`), quantitative count swallowed into `EXT_USES_1` (`operates 6 dual-arm rigs`), verbose object boundary overrun (`Lot 3` `o_words=16>15`, `savesharedpv` relative clause), unparsed chamber pressure/date (`dev_doc_09`), nominal financial `$250 million` without subject `Stockland`, `Lot 1/2` covers framing |
| **`entity_resolution_and_extraction_failure`** *(neither triple nor canonical subject entered KB)* | **`12`** | **`30.8%`** | Unmatched syntactic subjects: document-level headings (`dev_doc_08`, `dev_doc_09` `has_heading`), modal passives (`Welding shop must be equipped with...`, `Fire extinguishing equipment...`, `No aircraft...`), quantitative ratio (`Grinding wheel flanges... one-third`), universal quantifiers (`All suppliers hold AS9100D...`), word-count prose (`Oncology Imaging Lab maintains three...`), audit target (`AUD-2025-MC09 identifies discrepancies...`), year-as-subject (`2001 presented...`), historical duration (`50 years` in `dev_doc_10`) |
| **`evaluation_annotation_mismatch_predicate_synonym`** *(fact IS in KB under valid canonical synonym)* | **`8`** | **`20.5%`** | Annotation uses `role` vs KB `serves_as` (`Kevin McCann`, `Paul Scully`, `Philip Clark AM`), `inspection_interval` / `inspection_interval_days` vs `calibration_interval_days` (`Helium Leak Mass Spectrometer`), `recognized_in` vs `certified_in` (`Veritas Clearing House`), `covers_courses`/`covers_products` vs `covers` (`Lot 1`, `Lot 2`) — **handled by `app/predicate_registry.py` without changing gold annotations** |
| **OCR failures (`orig=True, ocr=False`)** | **`0`** | **`0.0%`** | Every DEV scanned triple survived RapidOCR recognition |
| **Knowledge-Graph insertion failures** | **`0`** | **`0.0%`** | Every extracted triple entered KB cleanly (`200` unique + `4` dedupe merges) |

---

## 3. Complete Trace of Critical Missed Gold Triples (Sample Verification Across Categories)

| Gold Triple (`[S, P, O]`) | Doc(s) | Linked QA ID(s) | In Doc / OCR / Seg | In KB? | Exact Technical Blocker |
|---|---|---|---:|---:|---|
| `[MedCore Clinical Network, has_quantity, 420 inpatient beds]` | `dev_doc_01` | `V2-DEV-0018/42/296` | Yes / Yes / Yes | Partial (`inpatient_beds=420`) | Predicate/value split: extractor emits `inpatient_beds -> 420`, not `has_quantity -> 420 inpatient beds` (resolved via `predicate_registry` bed scope!) |
| `[Oncology Imaging Lab, modality_count, 3]` | `dev_doc_02` | `V2-DEV-0020` | Yes / Yes / Yes | No | Word-number `"three primary diagnostic modalities"` has no word-to-int rule (`maintains <word_num> ...`) -> silent drop |
| `[Titanium Honeycomb Housing, created_by, Deccan Precision Metallurgy]` | `dev_doc_04` | `V2-DEV-0069` | Yes / Yes / Yes | No (`supplied_by` only) | Semantic partition: source states `"is manufactured by"`, extractor maps to `supplied_by` (`NON_EQUIVALENT_PAIRS` blocks `created_by`) -> QA passes only on `vendor`/`supplied_by` |
| `[Hall Thruster Chamber, verified_pressure, 0.00012 Torr]` | `dev_doc_09` | `V2-DEV-0092/244` | Yes / Yes / Yes | No | No passive past-participle extraction for `"Chamber pressure verified at <val> on <date>"` AND pronoun/contextual NP `"Chamber pressure"` needs section/doc subject `Hall Thruster Chamber` |
| `[Hall Thruster Chamber, verified_date, 14 March 2024]` | `dev_doc_09` | `V2-DEV-0093` | Yes / Yes / Yes | No | Same segment (`dev_doc_09` S6); date prepositional phrase `on 14 March 2024` never extracted |
| `[Stockland Trust Group, acquired, Flinders, Advance and Australian Commercial Property Trusts]` | `dev_doc_10` | `V2-DEV-0129` | Yes / Yes / Yes | No | Framing opener `"2002 was the first full year of X following the acquisition of Y"` uses nominalized acquisition |
| `[Hein Brand, role, Global Head of ING Real Estate Development]` | `dev_doc_11` | `V2-DEV-0136` | Yes / Yes / Yes | No | Clause 2 `"now is Global Head of..."` lacks `"serves as"` and `"a/an"`, exiting silently |
| `[Michael Easson AM, role, Executive Chairman of EG Property Group]` | `dev_doc_11` | `V2-DEV-0137` | Yes / Yes / Yes | No | `"is co-founder and Executive Chairman of..."` misses `EXT_CHAIRMAN_MULTI_1` prefix |
| `[Grinders, used_for, sharpen tools and dress metal]` | `dev_doc_12` | `V2-DEV-0142` | Yes / Yes / Yes | Partial (`F0171`) | Extractor kept 17-word coordinated object `"sharpen tools, dress metal, and perform operations..."`, missing concise gold object string without splitting `split_conjunctions=True` |
| `[Welding operation, minimum_aircraft_distance, 35 feet]` | `dev_doc_12` | `V2-DEV-0143` | Yes / Yes / Yes | No | Negated existential modal `"No aircraft are to be within 35 feet of..."` unparsed |
| `[Welding area, fire_extinguisher_rating, 20B minimum, 80B backup]` | `dev_doc_12` | `V2-DEV-0144` | Yes / Yes / Yes | No | Modal requirement `"Fire extinguishing equipment of a minimum rating of 20B must be..."` unparsed |
| `[Welding operations, prohibits, open fuel tanks and work on fuel systems]` | `dev_doc_12` | `V2-DEV-0233` | Yes / Yes / Yes | Inverted (`permits [NEG]`) | Emitted `(welding operations, permits, ...)` polarity=`negative` instead of `prohibits` -> QA `V2-DEV-0233` fails |
| `[Grinding wheel flanges, diameter_ratio, one-third]` | `dev_doc_12` | `V2-DEV-0145` | Yes / Yes / Yes | No | Modal fraction `"should be one-third the diameter..."` unparsed |
| `[Lot 3, covers, Liquidity Risk including ILAAP, ALMM, Intraday Liquidity Risk]` | `dev_doc_15` | `V2-DEV-0156/301` | Yes / Yes / Yes | Partial (`F0203` only) | Sentence 7 (`"Services provided under Lot 3 cover..."`) rejected by `_is_boundary_safe` (`o_words=16>15`) |
| `[AeroVanguard Suppliers, certification, AS9100D]` | `dev_doc_04` | `V2-DEV-0174` | Yes / Yes / Yes | No | Universal NP `"All suppliers hold AS9100D..."` unparsed without document/section entity binding |
| `[savesharedpv, allocates, duplicate string shared between threads]` | `dev_doc_13` | (`V2-DEV-0150`) | Yes / Yes / Yes | Partial (`F0185`) | Object captured extra `"in memory which is"` phrase, breaking exact triple match though QA string containment holds |
