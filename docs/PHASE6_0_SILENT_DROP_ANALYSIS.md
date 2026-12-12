# Phase 6.0 Silent-Drop & Loss-Stage Analysis (`Part 2`)

**Project:** AI-Based Document Question Answering System  
**Anchor Checkpoint:** `e3c844c5128cfc44be189aeddab5cfd0515d818d` (`phase-5.1-corrective-accepted`)  
**Audited Scope:** All `182` DEV document segments (`168` prose + `14` table rows) and `55` non-header table cells across `dev_doc_01`..`dev_doc_15` via [audit_phase6_extraction.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/audit_phase6_extraction.py).

---

## 1. End-to-End Segment & Cell Disposition Summary

Every single segment and table cell produced by `DocumentIngestor` is accounted for cleanly below (`0` unexplained gaps):

| Audit Classification Stage | Count | Observable Mechanism in Current Code (`e3c844c`) | Audit Trail Visibility |
|---|---:|---|---|
| **Successfully extracted (`prose` segments)** | `124 / 168` (`73.81%`) | Matched `_extract_special_temporal_facts()` or `self._rules` (`149` prose facts emitted) | Logged in `extractor.audit_log` (`status="extracted"`) |
| **Structured table rows delegated (`is_table_row=True`)** | `14 / 182` (`7.69%`) | Skipped in prose loop (`extractor.py:1052`), handled by `extract_from_tables()` (`55 / 55` non-header data cells extracted -> `0` skipped empty `-`/`N/A`) | No per-cell drop; emits `EXT_TABLE_CELL` |
| **Structural headings (`non-propositional`)** | `12 / 168` (`7.14%`) | Short document/section headers (`_is_heading_line()`); no declarative verb; consumed at best as `section_title` | **Silent** (no `audit_log` entry) |
| **Rejected by documented rule (`_is_boundary_safe`)** | `2 / 168` (`1.19%`) | Matched regex, rejected on boundary validation (`dev_doc_12` S3 `embedded_finite_verb_in_subject`, `dev_doc_15` S7 `o_words=16>15`) | Logged (`status="rejected_boundary"`) |
| **Rejected due to low OCR confidence (`< 0.55`)** | `0 / 168` (`0.00%`) | `min_line_confidence = 0.55`; DEV clean/noisy scans yielded OCR confidences `0.8603`..`0.9566` | Quarantined logging active when triggered |
| **Rejected due to structural ambiguity (`subordinate_or_empty`)** | `0 / 168` (`0.00%`) | `_SUBORD_OPENER_RE` gate exists (`extractor.py:842`), didn't trigger on these 15 DEV docs | Logged (`status="skipped"`) |
| **Rejected as pronoun subject (`_looks_like_pronoun`)** | `0 / 168` (`0.00%`) | Bare pronoun rule check (`extractor.py:1086`), didn't trigger because demonstrative phrases (`"This is a..."`, `"This ledger..."`) missed regex patterns upstream | Logged (`status="skipped"`) |
| **Lost during OCR *(body vs. footer inspection)*** | **`0` sentences lost** | Full raw OCR `cer=0.3221/0.514` comes from footer metadata (`Document ID:...`) absent in `scanned_ground_truth.json`; **body-only OCR CER = `0.0024` (`dev_doc_08`) and `0.0000` (`dev_doc_09`)** | Silent if missing; verified zero prose line loss on DEV |
| **SILENT DROP: `lost_during_predicate_matching`** | **`30 / 168` (`17.86%`)** | **Segment passed ingestion, normalization, sentence split, and clause prep cleanly — looped over all `self._rules`, matched NONE, and returned `[]` with ZERO `audit_log` record!** | **COMPLETELY SILENT (`app/extractor.py:1077-1171`)** |
| **Unknown / unexplained loss** | `0` | `124 + 12 + 2 + 30 = 168` prose + `14` table rows = **`182 / 182`** accounted | Complete (`100%`) |

---

## 2. Exact Catalog of All 32 Lost / Rejected Prose Segments (`30` Silent + `2` Boundary-Rejected)

Grouping the `32` non-extracted prose segments (excluding the `12` correctly identified short `Heading / Title` lines, though note heading-type questions `V2-DEV-0297/0298` expect `has_heading` extraction) reveals the exact concrete drops:

### Group A — Benign Non-Factual Titles / Footers Filtered at Extraction (`10 / 30` silent drops)
1–5. Document title sentences ending with `.` (`_is_heading_line` skipped because trailing period `.` disqualifies heading heuristic): `dev_doc_01` S1 (`"MedCore Clinical Network Institutional Profile."`), `dev_doc_05` S1, `dev_doc_07` S1, `dev_doc_14` S1, `dev_doc_06` S1 (`"External Safety Audit Addendum..."`).  
6–9. Section/page title banners containing `.` or numbers: `dev_doc_10` S1 (`"CHAIRMAN'S REPORT."`), `dev_doc_11` S1 (`"Corporate Governance - DIRECTOR INFORMATION - IML BOARD AS AT 30 JUNE 2011."`), `dev_doc_12` S1, `dev_doc_13` S1 (`"CHAPTER 72."`), `dev_doc_13` S2 (`"PERLAPI 72.15 MEMORY MANAGEMENT."`), `dev_doc_15` S1 (`"Terms of Reference CFT-1626 Page 28 of 52."`). *(11 strings across 10+1 headings)*  
10–11. Scanned administrative verification footers (`dev_doc_08` par9, `dev_doc_09` par8: `"Verification Status: Signed Physical Copy - OCR Benchmark Ground Truth Grounded"`). *(Actual informative content: 0 propositional losses; only `has_heading` gold triples `V2-DEV-0297/298` lacked title triples.)*

### Group B — True Factual Losses: **`2` Logged Rejections + `19` Genuine Propositional Silent Drops (`21` Factual Segments Lost)**

| Segment ID | Exact Segment Text | Loss Category (`Root Stage`) | Linked Gold Miss / QA Effect |
|---|---|---|---|
| `dev_doc_02#p0_par2_s1` | `"This ledger complements the MedCore Clinical Network Institutional Profile."` | **Entity / Predicate gap** (`"This ledger complements..."`) | Context link only |
| `dev_doc_02#p0_par3_s1` | `"Oncology Imaging Lab maintains three primary diagnostic modalities certified under ISO 13485."` | **Silent predicate/quant miss** (`word number "three" + "maintains ..."` unmatched) | Misses `modality_count=3`; fails **`V2-DEV-0020`** |
| `dev_doc_02#p0_par4_s1` | `"All imaging telemetry feeds directly into the DICOM Archive Server managed by MedCore Clinical Network."` | **Silent predicate/quantifier miss** (`"All ... feeds directly into ... managed by"`) | Breaks telemetry link; fails **`V2-DEV-0039`, `0241`, `0307`** |
| `dev_doc_04#p0_par2_s1` | `"AeroVanguard Propulsion Systems procures high-temperature alloys and turbomachinery assemblies from certified Tier-1 vendors."` | **Silent predicate miss** (`procures ... from`) | Descriptive summary |
| `dev_doc_04#p0_par5_s1` | `"All suppliers hold AS9100D aerospace quality certification."` | **Silent quantifier-NP miss** (`"All suppliers hold..."`) | Misses `[AeroVanguard Suppliers, certification, AS9100D]`; fails **`V2-DEV-0174`** |
| `dev_doc_06#p0_par1_s2` | `"Audit Record Reference AUD-2025-MC09 identifies discrepancies in legacy documentation."` | **Silent predicate miss** (`identifies discrepancies in`) | Misses `[Audit Record Reference AUD-2025-MC09, audits, MedCore]`; fails **`V2-DEV-0253`** |
| `dev_doc_09#p1_par6_s1` | `"Chamber pressure verified at 0.00012 Torr on 14 March 2024."` | **Silent agentless passive + prepositional date miss** (plus section/doc subject anchor missing) | Misses `verified_pressure` & `verified_date`; fails **`V2-DEV-0092`, `0093`, `0244`** |
| `dev_doc_10#p0_par1_s3` | `"This is a noteworthy achievement, not only to have survived, but also to have grown and prospered over those 50 years..."` | **Anaphoric subject (`This`) + rhetorical coordination** | Misses `operating_years=50 years`; fails **`V2-DEV-0292`** |
| `dev_doc_10#p0_par1_s4` | `"2001 presented two unexpected challenges, namely the bursting of the technology bubble and the horrific events of September 11."` | **Numeric-year subject (`2001`) + word number `"two"`** | Misses `challenge_year=2001`, `unexpected_challenges_count=two`; fails **`V2-DEV-0291`, `0303`** |
| `dev_doc_10#p0_par1_s5` | `"2002 was the first full year of the significantly enlarged Stockland Trust Group following the acquisition of the Flinders, Advance and Australian Commercial Property Trusts."` | **Framing temporal clause + nominalized `acquisition of`** | Misses `[Stockland Trust Group, acquired, Flinders...]` ; fails **`V2-DEV-0129`** |
| `dev_doc_10#p0_par1_s10` | `"2002 was a milestone year for Stockland, it being our 50th year of business."` | **Temporal subject framing + participial appositive** | Misses `[Stockland, milestone_year_50th, 2002]`; fails **`V2-DEV-0128`** |
| `dev_doc_11#p0_par1_s9` | `"Mr McCann was Partner from 1970 to 2004 and Chairman of Allens Robinson."` | **Coordinated NP role + temporal bounds** (`was [NP1 from D1 to D2] and [Chairman of Org]`) | Misses `[Kevin McCann, chairman_of, Allens Robinson]` & `partner_tenure`; fails **`V2-DEV-0212`, `0290`** |
| `dev_doc_11#p0_par1_s14` | `"Mr Easson is co-founder and Executive Chairman of EG Property Group."` | **Role conjunction prefix (`co-founder and Executive Chairman`)** | Misses `[Michael Easson AM, role, Executive Chairman of EG Property Group]`; fails **`V2-DEV-0137`** |
| *(Clause 2 of `dev_doc_11` S12)* | `"Mr Brand joined ING in 1983 and now is Global Head of ING Real Estate Development."` | **Partial drop (Clause 2 dropped silently after Clause 1 succeeded!)** (`"is Global Head of..."` unmatched without `"a/an"` or `"serves as"`) | Misses `[Hein Brand, role, Global Head...]`; fails **`V2-DEV-0136`** |
| `dev_doc_12#p0_par1_s3` | `"The work is secured in the chuck to provide rotary motion, and the forming is done by contact with a securely mounted tool."` | **Logged `rejected_boundary`** (`embedded_finite_verb_in_subject`: `"is"` inside `"The work is secured in the chuck to"`) | Misses `[Lathes, uses_component, chuck for rotary motion]` (needs prior-sentence context too); fails **`V2-DEV-0299`** |
| `dev_doc_12#p0_par1_s6` | `"A welding shop must be equipped with proper tables, ventilation, tool storage, and fire prevention and extinguishing equipment."` | **Silent modal passive miss** (`must be equipped with`) | Misses `[Welding shop, equipped_with, ...]`; fails **`V2-DEV-0232`** |
| `dev_doc_12#p0_par1_s7` | `"Fire extinguishing equipment of a minimum rating of 20B must be in the immediate area with 80B rated equipment as a backup."` | **Silent modal quantitative locative miss** (`of a minimum rating of N must be in`) | Misses `[Welding area, fire_extinguisher_rating, 20B...]`; fails **`V2-DEV-0144`** |
| `dev_doc_12#p0_par1_s8` | `"No aircraft are to be within 35 feet of the welding operation."` | **Silent negated universal distance miss** (`No X are to be within N units of Y`) | Misses `minimum_aircraft_distance=35 feet`; fails **`V2-DEV-0143`** |
| `dev_doc_12#p0_par1_s10` | `"Grinding wheel flanges and compression washers should be one-third the diameter of the wheel."` | **Silent modal ratio/fraction miss** (`should be one-third the ...`) | Misses `diameter_ratio=one-third`; fails **`V2-DEV-0145`** |
| `dev_doc_15#p0_par1_s7` | `"Services provided under Lot 3 cover Asset and Liabilities Management, Liquidity Risk including ILAAP, ALMM, Intraday Liquidity Risk, Repos, and Valuation Adjustments."` | **Logged `rejected_boundary`** (`o_words = 16 > 15` on unsplit object list) | Misses `ILAAP/ALMM/Repo` coverage; fails **`V2-DEV-0156`, `V2-DEV-0301`** |
| *(Headings on scans)* | `dev_doc_08` par1, `dev_doc_09` par1 *(counted in 12 headings)* | **`structural_heading_non_propositional` (never emitted as document title fact)** | Fails **`V2-DEV-0297`, `V2-DEV-0298`** |
