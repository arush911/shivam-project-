# Phase 6.2 Forensic Baseline Report (Stage 0 & Stage 1)

**Project:** AI-Based Document Question Answering System  
**Baseline Anchor:** `e3283eaf1be72ff54526a0b2989d6ce0fe51b806` (built over `phase-6.1-clause-understanding` `188a3be952fd8eea97ffdf9e34caecd4de65b665`)  
**Machine-Readable Telemetry:** [`docs/PHASE6_2_BASELINE_RESULTS.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_2_BASELINE_RESULTS.json)

---

## 1. Stage 0 Integrity Verification

- **Current `HEAD`:** `e3283eaf1be72ff54526a0b2989d6ce0fe51b806`
- **Tags Verified Unchanged:**
  - `phase-6.1-clause-understanding` (`925f93e814055acdd5ca89f6d8e8532f4cf91f95`) -> `188a3be952fd8eea97ffdf9e34caecd4de65b665`
  - `phase-6.0-audit` (`5c2d5c01639045dfeeee857d0561278261a607e4`) -> `c1760450acf36b8e3fc0761e25d356318db49dc4`
  - `phase-5.1-corrective-accepted` (`5a9a8fe8f10d130cfa11aac5fb5d12f96c1692ea`) -> `e3c844c5128cfc44be189aeddab5cfd0515d818d`
  - `phase-1-baseline`..`phase-5.1-validation` intact.
- **Automated Test Suite:** `python -m unittest discover -s tests -v` -> **`Ran 78 tests in 59.729s — OK`** (`0` failures, `0` skipped).
- **Production File Hashes (`app/*.py`):** All 15 hashes verified identical to [`PHASE6_1_CORRECTED_RESULTS.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_CORRECTED_RESULTS.json). Working tree was clean prior to Stage 1 audit docs.

---

## 2. Current Architecture Map (Verified Directly in Code)

| Pipeline Aspect | Current Implementation (`file:line` / symbols) | Identified Weakness / Defect |
|---|---|---|
| **1. Candidate Clauses** | `RuleBasedExtractor._build_clause_candidates()` (`extractor.py:988`) produces `CandidateClause` spans with offset tracking and `framing_qualifiers`. | Subordination/coordination toggles work, but clauses containing passive agents, embedded negations, or non-core verbs exit at rule matching (`REJECTED_NO_PATTERN`). |
| **2. Subject / Object Spans** | Fixed regex groups `subj = [A-Za-z0-9...]{1,85}?`, `obj = [A-Za-z0-9$...]{1,240}?` (`extractor.py:333-334`) + `_clean_phrase()` + `_strip_trailing_qualifiers()` + `_validate_boundary_with_reason()`. | `prefix.title()` (`extractor.py:1418`) mutates uppercase names (`MEDCORE` -> `Medcore`); leading articles stripped unconditionally even inside proper titles; `savesharedpv` tail `which is shared...` missed by comma-only qualifier regex; `Lot 1` keeps leading qualifier `"awareness courses on"` on item 1. |
| **3. Entity Canonicalization** | `KnowledgeBase._register_entity()` (`knowledge_base.py:99-167`) computes `normalize_key()` (NFKC lowercase whitespace-collapsed), assigns `ENT0001...`, and strips honorifics (`_HONORIFIC_RE`). | **Order-dependent irreversible ambiguity bug:** Single-token surname lookup (`lines 134-143`) checks `len(matches) == 1` against *currently loaded* entities only. If `"John Smith"` arrives first, then `"Mr Smith"`, then `"Mary Smith"`, `"Mr Smith"` & bare `"smith"` are permanently locked onto `"John Smith"`. If `"Mr Scully"` arrives *before* `"Paul Scully"`, two separate entities mint cleanly without retroactive merge. |
| **4. Aliases** | `RuleBasedExtractor.extract_explicit_aliases()` (`extractor.py:1897`) via parenthetical `_ACRONYM_DEF_RE` + `KB.register_alias()` + honorific stripping in `KB._register_entity()`. | Parenthetical alias detection checks `len(full.split()) >= 2`, ignores ambiguous colliding acronyms across documents, and `KB.remove_document()` rebuilds aliases via `saved_aliases` checking `c_k in entity_display` without checking whether the supporting doc defining the alias itself was deleted. |
| **5. Relation Predicates** | 40+ regex `ExtractionRule` specs (`extractor.py:337-921`) sorted by priority + `_extract_special_temporal_facts()` (`1347`) + table `_normalize_table_predicate()` (`207`). | Missing active/passive inverse alignment for core verbs (`acquired`/`was acquired by`, `appointed`/`was appointed`, `manages`/`is managed by`, `owns`/`is owned by`, `supplies`/`is supplied by`); `EXT_USES_1` priority `35` matches quantitative counts (`operates 6 dual-arm rigs`). |
| **6. Active & Passive Voice** | Scattered ad-hoc rules (`EXT_CREATED_BY_1`, `EXT_MANUFACTURED_BY_1`, `EXT_USED_FOR_1`, `EXT_FOUNDED_IN_1`). No explicit voice/direction model. | `X created Y` and `Y was created by X` cannot map to one canonical relation direction; passive `Y is managed/owned/supplied/acquired by X` lacks direction validation or dual-`by` disambiguation. |
| **7. Negation Detection** | 5 static rules (`EXT_NEG_LOCATED_IN`, `EXT_NEG_PART_OF`, `EXT_NEG_IS_A`, `EXT_NEG_VERB`, `EXT_NEG_PERMITTED`, `extractor.py:341-410`). | Treats limited regex triggers as complete negation; misses modal uncertainty (`"may not supply"`), absence of evidence (`"No evidence indicates..."`), contrastive (`"did not acquire B but acquired C"`, `"not only ... but also"`), object/passive negation (`"owns no part of"`, `"is not managed by"`, `"managed by B, not C"`). |
| **8. Negation Scope** | `EXT_NEG_PERMITTED` captures prepositional `During <subj>` into `Fact.subject` and emits `(welding operations, permits, ..., neg)` — wrong subject and relation polarity/direction! | No clause/predicate scope analyzer: `"did not confirm that B owns C"` or `"not only a supplier"` could misfire or drop; `"is managed by B, not C"` has zero scope separation. |
| **9. Coordinated Entities** | `CandidateClause` splits coordinated clauses + `_split_object_list()` (`extractor.py:172`) handles serial commas & `and`. | Coordinated subjects (`"A and B acquired C"`) are NOT expanded; mixed temporal sequences (`"A acquired B and later sold C to D"`) drop `Clause 2`; `"is co-founder and Executive Chairman of Org"` fails to bind Org across role conjunction. |
| **10. Provenance** | Every accepted `Fact` gets `doc_id`, `location`, `source_sentence`, `rule_id`, `section_context`, `supporting_sources`, `canonical_subject_id`, `canonical_object_id` (`236/236` on DEV). | Missing pre-insertion provenance gate enforcing span existence, transformation traceability (e.g. passive -> active conversion note), and ambiguous-mention quarantine. |
| **11. Conflicts** | `KB._check_polarity_conflict()` & `_check_conflict()` (`knowledge_base.py:314-389`) detect contradictions across `fact_type == "extracted"` only. | `_check_conflict` ignores `inferred` facts and forward chaining (`SymbolicReasoningEngine.run_forward_chaining`) never checks whether premises belong to active conflicts. |
| **12. Inferred Facts** | 5 fixpoint forward-chaining rules (`R1..R5`, `reasoning.py:47-213`) + backward rule decomposition (`375-470`). | Materializes positive inferences over conflicted premises (`INF0004`, `INF0018` in DEV); backward rule decomposition (`_prove_goal` lines 435-465) similarly walks conflicted edges when forward chaining wasn't pre-run. |
| **13. Uncertain Entries in KG** | `_looks_like_pronoun` and `This/That` checks block bare pronouns; OCR `< 0.55` is quarantined. | Ambiguous surnames arriving before their colliding namesake (`John Smith` -> `Mr Smith` -> `Mary Smith`), speculative modals (`may not supply`), and absence-of-evidence statements (`No evidence indicates...`) have no ambiguity/uncertainty gate in KB insertion. |
| **14. Downstream QA Impact** | `QuestionProcessor` + `SymbolicReasoningEngine` + `AnswerGenerator` achieve `297/360` DEV (`0` unsupported). | Conflicted inference caused `Where is Oncology Imaging Lab located?` to answer `"Whitefield, Bengaluru, Bengaluru, Mysuru."` (`status=Inferred`, hiding the conflict!). `F0169/F0170` caused negative safety checks on welding to carry wrong subject/predicate; unsplit `Grinders`/`savesharedpv`/`operates 6 dual-arm rigs` reduce strict triple fidelity. |

---

## 3. Reproducible Baseline Metrics & Examples

Verified live on DEV (`15` docs, `360` questions, `212` gold triples, `Phase 6.1 E` checkpoint):
- **Extraction & KB (`DEV`):** `218` raw facts (`163` prose + `55` table), `214` deduped extracted, `22` inferred, `236` total KB facts, `231` canonical entities, `13` aliases, `4` conflicts (`CONF::medcore clinical network::certified_in`, `inpatient_beds`, `calibration_interval_days`, `st. jude diagnostics center::located_in`).
- **Gold Recovery (`DEV / 212`):** Direct Strict `167/212 (78.77%)`, Direct Family `170/212 (80.19%)`, Inferred Additional `0/212`, Reasoning QA Supported `181/212 (85.38%)`.
- **Precision (`Internal Stratified Audit N=100`):** `92/97 = 94.85%` (Wilson 95% CI `[0.8850, 0.9778]`); Independent Third-Party Precision = `NOT INDEPENDENTLY MEASURED`.
- **QA & Latency (`DEV / 360`):** `297/360 (82.50%)`, Unsupported `0/360 (0.00%)`, Abstention P/R `55.75% (63/113)` / `100.00% (63/63)`, QA Latency Median `2.1037 ms`, P95 `40.8381 ms` (CPU only; CUDA untested).

### Key Reproducible Defect Examples
1. **Conflicted Inference Propagation:** Querying `"Where is Oncology Imaging Lab located?"` returns `"Whitefield, Bengaluru, Bengaluru, Mysuru."` (`status="Inferred"`) because `INF0018` chained `F0009 (is_part_of St. Jude)` + conflicted `F0112 (St. Jude located_in Mysuru)` without checking `CONF::st. jude diagnostics center::located_in`.
2. **Negation Subject/Direction Inversion:** `"During welding operations, open fuel tanks and work on fuel systems are not permitted."` extracts `("welding operations", "permits", "open fuel tanks", negative)` (`F0169/F0170`).
3. **Order-Dependent Surname Alias:** Inserting `("John Smith", "works_at", "Alpha")`, `("Mr Smith", "located_in", "Pune")`, `("Mary Smith", "works_at", "Beta")` binds `"Mr Smith"` and bare `"Smith"` silently to `"John Smith"` solely due to insertion order.

---

## 4. Seventeen Unresolved Propositional Segments Classification

| # | Segment ID | Classification | Phase 6.2 Scope | Rationale |
|---:|---|---|---|---|
| 1 | `dev_doc_02#p0_par2_s1` | Other (Anaphoric `"This ledger"` + `"complements"`) | Defer (6.3+/Anaphora) | Requires cross-sentence document-role anaphora, not Phase 6.2 entity/relation extraction. |
| 2 | `dev_doc_02#p0_par3_s1` | Relation Pattern Failure (`maintains three ...`) | Out of 6.2 (Quant/Word-Num) | Word-number `"three"` quantitative parser belongs to quantitative/word-number normalization. |
| 3 | `dev_doc_02#p0_par4_s1` | **Relation + Passive Attribution** (`feeds into ... managed by`) | **In Scope (6.2.3/6.2.4)** | Passive modifier `managed by <Entity>` and system data-flow attribution. |
| 4 | `dev_doc_04#p0_par2_s1` | **Relation Pattern Failure** (`procures X from Y`) | **In Scope (6.2.3/6.2.6)** | Direct active domain relation + coordinated objects (`alloys and turbomachinery assemblies`). |
| 5 | `dev_doc_04#p0_par5_s1` | Subject Recognition (`All suppliers hold ...`) | Out of 6.2 (Section Quantifier) | Universal collective quantifier requires document/section set-entity resolution (`Phase 6.3`). |
| 6 | `dev_doc_06#p0_par1_s2` | **Relation + Alphanumeric ID Entity** (`AUD-2025-MC09 identifies discrepancies in`) | **In Scope (6.2.1/6.2.3)** | Entity w/ ID (`Audit Record Reference AUD-2025-MC09`) and active action pattern. |
| 7 | `dev_doc_09#p1_par6_s1` | Agentless Passive + Implicit Section Subject + Date | Defer (6.3 Section Stack) | Subject `Hall Thruster Chamber` is absent from sentence and lives only in earlier paragraph/header. |
| 8 | `dev_doc_10#p0_par1_s3` | Anaphoric Subject (`This`) + Rhetorical Coordination | Out of 6.2 | Cross-sentence discourse anaphora + non-relational evaluative rhetoric. |
| 9 | `dev_doc_10#p0_par1_s4` | Unsupported Construction (Year-as-Subject `"2001 presented..."`) | Out of 6.2 | Temporal narrative metaphor, not clean SPO relation. |
| 10 | `dev_doc_10#p0_par1_s5` | Nominalized Relation (`following the acquisition of ...`) | Out of 6.2 / Partial | Requires event-nominalization + implicit Stockland entity binding. |
| 11 | `dev_doc_10#p0_par1_s10` | Unsupported Construction (`"2002 was a milestone..."`) | Out of 6.2 | Rhetorical summary; requires year-to-entity inversion. |
| 12 | `dev_doc_11#p0_par1_s14` | **Coordinated Role Conjunction** (`is co-founder and Executive Chairman of EG Property Group`) | **In Scope (6.2.3/6.2.6)** | Unarticled coordinated titles sharing prepositional org `"of EG Property Group"`. |
| 13 | `dev_doc_12#p0_par1_s3` | **Clause-Boundary + Passive Voice** (`is secured in ... / forming is done by...`) | **In Scope (6.2.3/6.2.4)** | Passive voice clause caused `embedded_finite_verb_in_subject` rejection. |
| 14 | `dev_doc_12#p0_par1_s6` | **Passive Modal Relation** (`A welding shop must be equipped with ...`) | **In Scope (6.2.3/6.2.6)** | Passive auxiliary + coordinated equipment objects (`equipped_with`). |
| 15 | `dev_doc_12#p0_par1_s7` | Unsupported Modal Quantitative Locative (`rating of 20B must be in ...`) | Out of 6.2 | Complex nested prepositional quantitative requirement. |
| 16 | `dev_doc_12#p0_par1_s8` | **Negated Existential Modal** (`No aircraft are to be within 35 feet of ...`) | **In Scope (6.2.5)** | Explicit universal prohibition negation scope (`prohibits` / negative boundary). |
| 17 | `dev_doc_12#p0_par1_s10` | Unsupported Modal Fraction Ratio (`should be one-third the diameter`) | Out of 6.2 | Fractional ratio specification (`Phase 6.3+/Quant`). |

**Summary:** `7` of `17` cases fall genuinely within Phase 6.2 (`#3, #4, #6, #12, #13, #14, #16`); `10` belong to anaphora, section entity stacks, temporal narratives, or word-number quantifiers and are explicitly retained without force-fitting.
