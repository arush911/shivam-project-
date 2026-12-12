# Phase 6.0 Forensic Extraction Audit & Baseline Establishment

**Project:** AI-Based Document Question Answering System  
**Audit Date:** 2026-12-12  
**Audit Script:** [audit_phase6_extraction.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/audit_phase6_extraction.py)  
**Machine-Readable Telemetry:** [PHASE6_0_BASELINE_RESULTS.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_BASELINE_RESULTS.json)  
**Scope & Compliance:** Phase 6.0 read-only forensic audit (`DEV` corpus `dev_doc_01`..`dev_doc_15`, `dev_questions.json`). Zero modifications to `app/`, `data/`, historical benchmarks, historical Git tags, or frozen test items. Zero NLP/RAG/LLM dependencies.

---

## 1. Part 1 — Accepted Checkpoint, Documentation Commit & SHA-256 Verification

| Item | Verified Value |
|---|---|
| **Accepted Application Commit** | `e3c844c5128cfc44be189aeddab5cfd0515d818d` |
| **Annotated Tag Name & Object Hash** | `phase-5.1-corrective-accepted` (`5a9a8fe8f10d130cfa11aac5fb5d12f96c1692ea` -> dereferences to `e3c844c5128cfc44be189aeddab5cfd0515d818d`) |
| **8 Approved Planning Docs Commit (Separate)** | `715d63ddc74a8c46d219402bda1dc18698d93cc9` (`Docs: Add Phase 5.1 preservation verification, external validation protocol, and Phase 6 architecture specifications`) |
| **Automated Test Command** | `python -m unittest discover -s tests -v` |
| **Automated Test Output (on `e3c844c`)** | `Ran 58 tests in 40.002s — OK` (`0` failures, `0` skipped) |

### Exact SHA-256 Checksums of All 15 `app/*.py` Source Files (Unchanged Across `e3c844c`, `715d63d`, and Phase 6.0)

| File | SHA-256 |
|---|---|
| [__init__.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/__init__.py) | `7be91cc4ad9730991efae24543fd1a344da602ff502330c41e61be4c350492bb` |
| [answer_generator.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/answer_generator.py) | `8fb7913d75184a008f4e5a8f8896c48f39ff4feb2a65524081cc47f744485e7e` |
| [cli.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/cli.py) | `8f75548a1b47c57a2377a3b15a914d5f50c8e744510d66454189cc4fcd577dbf` |
| [evaluation.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/evaluation.py) | `55b7ab7e098b990ee7b9da71460ffb3905a65b1c5bbbcd8d3ca44e21a0f70efd` |
| [extractor.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/extractor.py) | `f63059faf9fdbabd1f741728777680968683907f7e5476b1a7968adf87df4486` |
| [ingestion.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ingestion.py) | `ae0f4a6a24b9f521c60bbc1aa867878987fcbd58554face5e38cc59aa6d0a723` |
| [knowledge_base.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/knowledge_base.py) | `7afa302a057e2705318ac89fe96ba3abdf2e32175628357622c908ef805dec61` |
| [main.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/main.py) | `7c47d2b42083347acfa2df62064db2fb6343550726be90617c350adb9740f4bd` |
| [models.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/models.py) | `b6bb824454a29aae33b46220555748a5724cc753fadfff0e0cfc7eeca881a69b` |
| [ocr_extractor.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ocr_extractor.py) | `304fd90c7b753f0a09221b4870734ed388f130b2eb5bc0cb30001b1066f2e41a` |
| [pipeline.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/pipeline.py) | `af8bdd3ddbf983b65c2e26c44b939d13782cfb7fd31f10bdefbdbc737788b256` |
| [predicate_registry.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/predicate_registry.py) | `273733ed59dd9b53298bf9ab4e960efb1fe2b6949c907289723c05df9d6e7ee4` |
| [question_processor.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/question_processor.py) | `d20e7c720b991cae9cdcb1ae7b0f18f927aeab79015cb43d0397f998d710dd49` |
| [reasoning.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/reasoning.py) | `9337d308d2bd22a40db9337c517c60ff0ad6e1a0934ec8dc63a4ed8fdb41a572` |
| [visual_document_classifier.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/visual_document_classifier.py) | `d20fff72d62e8751307aaa3bc9b126eb4ebee0ec5d39d1c421f832e4acf460d3` |

---

## 2. Part 2 — Independent Reproduction of Corpus Extraction Telemetry

Executing [audit_phase6_extraction.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/audit_phase6_extraction.py) against unmodified `SymbolicQAPipeline(enable_visual=True, enable_ocr=True)` reproduces every baseline aggregate count **to the exact unit**:

- **DEV Documents:** `15` (`9` TXT, `2` DOCX, `1` digital PDF, `2` scanned PNG) — Wait: exact file count is `10` TXT + `2` DOCX + `1` PDF + `2` PNG = `15` documents (`dev_doc_01`..`dev_doc_15`).
- **Total Segments:** `182` (`168` prose segments + `14` table row segments).
- **Raw Extracted Facts (Pre-KB Deduplication):** `204` (`149` prose facts + `55` table facts).
- **Quarantined Segments at `min_ocr_confidence = 0.55`:** `0`.
- **Global KB After `add_facts()` + `run_forward_chaining()`:**
  - `200` deduplicated extracted facts (`204 - 4 = 200`, `4` duplicate merges)
  - `22` inferred facts (`R1_TRANSITIVE_IS_A`, `R2_TRANSITIVE_PART_OF`, `R3_LOCATION_BY_PART`, `R5_TAXONOMIC_INHERITANCE`)
  - `222` total KB facts across `217` canonical entities, `4` recorded conflicts, `3` multi-source facts, `0` incomplete-evidence facts (`doc_id`, `location`, `source_sentence`, and `rule_id` present on `204/204`).
- **Downstream Reconciled DEV Scoped QA Baseline:** `297 / 360 (82.50%)`, `63` non-passing (`50` conservative false abstentions + `13` covered wrong answers), `0 / 360` unsupported answers.
  - Of those `63` non-passing DEV QA cases: **`22 / 63` (`34.92%`) directly depend on missing upstream KB triples**, whereas `41 / 63` have gold triples present (or family-equivalent) in KB and fail due to QA parser/multi-hop/inverse-lookup/conflict gaps (or upstream conjunction packing in `V2-DEV-0301`).

### Per-Document Forensic Telemetry Table (`dev_doc_01`..`dev_doc_15`)

| Document Stem | Fmt | Pages | Vis Regions | OCR Used (Avg Conf) | Segs (Prose / TblRow) | Raw Facts (Prose / Tbl) | Quar. (`<0.55`) | Non-Heading Silent Drops | Logged Rule Rejects | Incomplete Evid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_doc_01_medcore_network` | `.txt` | `1` | `0` | `False` | `20` (`20 / 0`) | `20` (`20 / 0`) | `0` | `1` *(doc title)* | `0` | `0` |
| `dev_doc_02_medcore_equipment` | `.docx` | `1` | `0` | `False` | `11` (`6 / 5`) | `21` (`1 / 20`) | `0` | `3` | `0` | `0` |
| `dev_doc_03_aerovanguard_propulsion` | `.pdf` | `1` | `5` | `False` | `23` (`19 / 4`) | `30` (`15 / 15`) | `0` | `0` | `0` | `0` |
| `dev_doc_04_aerovanguard_suppliers` | `.docx` | `1` | `0` | `False` | `11` (`6 / 5`) | `22` (`2 / 20`) | `0` | `2` | `0` | `0` |
| `dev_doc_05_veritas_fintech` | `.txt` | `1` | `0` | `False` | `17` (`17 / 0`) | `16` (`16 / 0`) | `0` | `1` *(doc title)* | `0` | `0` |
| `dev_doc_06_medcore_audit_conflict` | `.txt` | `1` | `0` | `False` | `6` (`6 / 0`) | `4` (`4 / 0`) | `0` | `2` | `0` | `0` |
| `dev_doc_07_dev_ambiguous_entities` | `.txt` | `1` | `0` | `False` | `11` (`11 / 0`) | `10` (`10 / 0`) | `0` | `1` *(doc title)* | `0` | `0` |
| `dev_doc_08_scanned_medcore_clean` | `.png` | `1` | `8` | `True` (`0.9229`) | `9` (`9 / 0`) | `7` (`7 / 0`) | `0` | `1` *(footer)* | `0` | `0` |
| `dev_doc_09_scanned_aerovanguard_degraded` | `.png` | `1` | `2` | `True` (`0.9192`) | `8` (`8 / 0`) | `4` (`4 / 0`) | `0` | `2` | `0` | `0` |
| `dev_doc_10_real_otc_stkaf_2002` | `.txt` | `1` | `0` | `False` | `10` (`10 / 0`) | `11` (`11 / 0`) | `0` | `5` | `0` | `0` |
| `dev_doc_11_real_asx_ilf_2011` | `.txt` | `1` | `0` | `False` | `14` (`14 / 0`) | `23` (`23 / 0`) | `0` | `3` | `0` | `0` |
| `dev_doc_12_real_amt_handbook` | `.txt` | `1` | `0` | `False` | `10` (`10 / 0`) | `5` (`5 / 0`) | `0` | `5` | `1` (`boundary`) | `0` |
| `dev_doc_13_real_perl_api` | `.txt` | `1` | `0` | `False` | `11` (`11 / 0`) | `12` (`12 / 0`) | `0` | `2` *(headings)* | `0` | `0` |
| `dev_doc_14_robotics_lab_extension` | `.txt` | `1` | `0` | `False` | `13` (`13 / 0`) | `13` (`13 / 0`) | `0` | `1` *(doc title)* | `0` | `0` |
| `dev_doc_15_real_procurement_tor` | `.txt` | `1` | `0` | `False` | `8` (`8 / 0`) | `6` (`6 / 0`) | `0` | `1` *(page hdr)* | `1` (`boundary`) | `0` |
| **Total (`15` Docs)** | — | **`15`** | **`15`** | **`2` OCR docs** | **`182` (`168 / 14`)** | **`204` (`149 / 55`)** | **`0`** | **`30`** | **`2`** | **`0`** |

*(Full 18-dimension trace payloads per document, including bounding boxes, reading order indices, clause splits, and `audit_log` replays, are persisted in [PHASE6_0_BASELINE_RESULTS.json](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_BASELINE_RESULTS.json).)*

---

## 3. Audit of Architectural Mechanisms (`Parts 5.2–5.5`)

*(Visual layout and confidence architecture are audited separately in [PHASE6_0_LAYOUT_INTEGRATION_AUDIT.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_LAYOUT_INTEGRATION_AUDIT.md) and [PHASE6_0_CONFIDENCE_AUDIT.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_CONFIDENCE_AUDIT.md).)*

### 5.2 Sentence & Clause Normalisation (`_SUBORD_OPENER_RE`, `_prepare_candidate_clauses`, `_is_boundary_safe`)
1. **`_SUBORD_OPENER_RE` (`app/extractor.py:139-142`):** Discards entire sentences starting with `although|though|because|since|while|whereas|unless` via `return []` (`extractor.py:842-843`) without saving the main clause (`[, main_clause]`) or inspecting prepositional framing (`"Following the acquisition of..."`, `"On 20 July..."`, `"During welding operations..."`).
2. **`_prepare_candidate_clauses` (`app/extractor.py:833-864`):** Uses two narrow patterns (`_COORD_VERB_CLAUSE_RE` requiring two explicit finite verbs in a tiny closed verb list, and a financial `grew/increased` regex). It fails on:
   - Coordinated NP/copula predicates sharing one `"was"` (`dev_doc_11` S9: `"Mr McCann was Partner from 1970 to 2004 and Chairman of Allens Robinson."` -> silently dropped).
   - Multi-verb infinitive/apposition clauses (`dev_doc_11` S14: `"Mr Easson is co-founder and Executive Chairman of EG Property Group."` -> dropped because neither `is_a` nor `EXT_CHAIRMAN_MULTI_1` handles `"co-founder and Executive Chairman"`).
3. **`_is_boundary_safe` (`app/extractor.py:867-891`):** Enforces blunt word-count cliffs (`len(s_words) > 10` or `len(o_words) > 15`) and rejects any subject containing finite verbs anywhere.
   - **Observed Failure 1 (`dev_doc_15` S7):** `"Services provided under Lot 3 cover Asset and Liabilities Management, Liquidity Risk including ILAAP, ALMM, Intraday Liquidity Risk, Repos, and Valuation Adjustments."` (`o_words = 16 > 15`) is rejected outright (`rejected_boundary`), deleting ALL Lot 3 product facts (`V2-DEV-0156`, `V2-DEV-0301`). Notably, `EXT_COVERS_1` has `split_conjunctions=False`, so long lists cannot be split into atomic items BEFORE length checking.
   - **Observed Failure 2 (`dev_doc_12` S3):** `"The work is secured in the chuck to provide rotary motion..."` matches `EXT_PROVIDES_1` greedily from token 0 (`subject = "The work is secured in the chuck to"`), then fails `embedded_finite_verb_in_subject` because passive purpose infinitives (`is secured ... to provide`) are unmatched.
   - **Why simply raising the word cap is unsafe:** Raising `o_words` from `15` to `30` without relative-clause trimming or list splitting would instead accept long relative/commentary tails inside object strings (`F0012` in `dev_doc_13`: `"duplicate string in memory which is shared between threads"`).

### 5.3 Negation & Polarity (`app/extractor.py`, `app/reasoning.py`)
1. **Subject-role inversion on passive prohibitions (`dev_doc_12` S9):** `EXT_NEG_PERMITTED` transforms `"During welding operations, open fuel tanks and work on fuel systems are not permitted."` into `(welding operations, permits, open fuel tanks) [polarity=negative]`. Downstream `prohibits` gold triples (`[Welding operations, prohibits, ...]`) fail, and object-anchored queries (`"What is not permitted..."`) fail lookup when indexed only by subject.
2. **Negated universal existential constraints missed (`dev_doc_12` S8):** `"No aircraft are to be within 35 feet of the welding operation."` contains neither `does not` nor `is not`, causing silent predicate-matching loss (`V2-DEV-0143` missed).
3. **Coordinated mixed polarity / scope terminators:** No `NegEx`-style scope termination (`"not only ... but"`, `except`, `;`) exists, risking whole-clause polarity inversion or silent drop if mixed-polarity prose appears on unseen documents.
4. **Absence of table-cell negation:** `extract_from_tables()` (`app/extractor.py:1223`) hardcodes `polarity="positive"`, ignoring negative cell values (`No`, `Prohibited`, `Not Permitted`).

### 5.4 Section & Context Tracking (`app/ingestion.py`, `app/extractor.py`)
1. `DocumentIngestor._build_segments_from_blocks()` tracks `current_section` (`ingestion.py:228, 255-258`) and writes `segment.section_title` + `fact.section_context`.
2. **Near-complete disuse downstream:** Across all `46` regex rules in `RuleBasedExtractor`, ONLY `EXT_QUANT_AUDIT` (`extractor.py:957-974`) reads `segment.section_title` (`dev_doc_08`: `"Annual audit score recorded as 98.6 percent..."`). It naive-title-cases ALL-CAPS headers (`"MEDCORE CLINICAL NETWORK"` -> `"Medcore Clinical Network"`).
3. **Resets & Drift Risk:** Plain TXT title lines without blank lines (`dev_doc_01` `"MedCore Clinical Network Institutional Profile."`, trailing `.` -> skipped by `_is_heading_line`) do not set `section_title`. Meanwhile in `dev_doc_08`, the footer line `"Document ID: dev doc 08 scanned medcore clean"` satisfied `_is_heading_line()` and overwrote `current_section` at paragraph 8 (`app/ingestion.py:257-258`). Unchecked header carry-over into non-entity footers would mis-anchor subsequent paragraphs.

### 5.5 Table Extraction (`app/ingestion.py`, `app/ocr_extractor.py`, `app/extractor.py`)
1. On DEV digital tables (`dev_doc_02` `.docx`, `dev_doc_03` `.pdf`, `dev_doc_04` `.docx`), `ingestion.py` + `extract_from_tables()` achieves **`55 / 55` extracted cell triples (`100%`)** with intact multi-word cell text (`4` rows × `5` metric columns in `02/04`; `3` rows × `5` metric columns in `03`).
2. **Rigid Structural Assumptions Left Unaddressed for Unseen Tables:**
   - `extract_from_tables()` (`app/extractor.py:1189-1208`) assumes `len(headers) >= 2`, row 0 is ALWAYS headers, `headers[0]` is ALWAYS the primary entity key, and there are zero multi-level/merged headers or 2-column vertical `Metric | Value` key-value tables.
   - Unit suffixes embedded in column headers (`(kW)`, `(kN)`, `(sec)`, `(Weeks)`) are normalized ONLY into the predicate ID (`power_kw`, `thrust_kn`), while `norm_val` keeps bare numeric strings (`"42.5"`, `"70.0"`) EXCEPT for `calibration_interval_days` (`extractor.py:1208`, hardcoded `+ " days"`).
   - Duplicate overlap (`dev_doc_02`): `"180 days"` appears in both prose (`EXT_QUANT_CAL_INTERVAL`) and table row (`EXT_TABLE_CELL`), accounting for `1` of the `4` KB duplicate skips (`dev_doc_02` `calib_interval` duplicate + `3` cross-doc duplicates across `dev_doc_08`/`09`).
   - OCR-damaged tables: No scanned DEV document (`dev_doc_08`, `dev_doc_09`) contains a table; `OCRExtractor._reconstruct_ocr_layout()` relies on horizontal whitespace gaps `>= max(32, 2.1 * med_h)` without multi-row column-alignment clustering or table-header propagation.
