# Phase 6 Technical Implementation Specification (`Parts 7 & 8`)

**Project:** AI-Based Document Question Answering System  
**Baseline Anchor:** `e3c844c5128cfc44be189aeddab5cfd0515d818d` (`phase-5.1-corrective-accepted`)  
**Status:** Specification Ready for Review (**No Phase 6.1+ Code Modified**)

---

## Mandatory Non-NLP / Non-RAG Guardrails (`Part 8`)

All stages `6.1–6.7` are strictly restricted to Python standard library (`re`, `unicodedata`, `dataclasses`, `json`), existing NumPy/OpenCV/PyTorch (`ResNet-18` vision layout only), RapidOCR, PyMuPDF/python-docx, and explicit deterministic rules/registries/graph algorithms. **Zero NLP libraries (`spacy`, `nltk`, `transformers`), zero RAG, zero embeddings, zero vector DBs, and zero LLM APIs are permitted.** Every threshold/bin must be fitted strictly on `DEV` (`dev_doc_01..15`, `dev_questions.json`) — never on `frozen_test_questions.json`. Baseline QA expectation before tuning: **`297 / 360 (82.50%)` DEV Scoped**, **`173 / 212 (81.60%)` strict gold triple recall**, **`193 / 204 (94.61%)` strict defect-free precision**, **`0 / 360` unsupported answers**. Expected future gains are stated as testable hypotheses (`ablations`), never invented target scores.

---

### Stage 6.1 — Sentence, Clause & Framing Understanding

1. **Exact Technical Problem:** `_SUBORD_OPENER_RE` drops subordinate-framed sentences via `return []`; `_COORD_VERB_CLAUSE_RE` fails coordinated copula NPs (`"was Partner ... and Chairman of"`) and `"is <Role> of"`; `EXT_COVERS_1`/`EXT_USED_FOR_1` bundle long lists into unsplit strings (`o_words > 15` rejects `Lot 3`).
2. **Supporting Evidence:** [PHASE6_0_SILENT_DROP_ANALYSIS.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_SILENT_DROP_ANALYSIS.md) (`dev_doc_10` S5/S10, `dev_doc_11` S9/S12/S14, `dev_doc_15` S7 `rejected_boundary`, `dev_doc_13` S12 `"which is shared..."`).
3. **Files to Modify:** `app/ingestion.py`, `app/extractor.py`, `tests/test_symbolic_qa.py`.
4. **Proposed Algorithm:** Multi-pass deterministic `ClauseNormalizer`: (a) extract leading temporal/source framing (`Prior to YYYY`, `Following X`, `During X`, `According to X`) into structured clause metadata without discarding the main clause; (b) strip trailing relative tails (`", which ..."`, `"which is ..."`) *before* word-count checks; (c) split coordinated VPs/NPs while shielding protected multi-word proper-noun conjunctions (`Stockland Trust Group`, `Audit and Risk Committee`).
5. **Pseudocode:**
   ```python
   def prepare_clauses_v2(sentence: str) -> list[ClauseCandidate]:
       norm = normalize_text_for_extraction(sentence)
       frame, core = strip_leading_framing_to_meta(norm)
       if not core:
           return []
       sub_clauses = split_coordinated_main_and_copula_clauses(core)
       return [ClauseCandidate(text=trim_relative_tail(c), framing=frame) for c in sub_clauses]
   ```
6. **Complexity Analysis:** $O(n)$ character length per sentence with compiled anchored regex automata and fixed conjunction scan ($< 0.1$ ms/sentence).
7. **Test Cases:** `test_framing_clause_preserves_temporal_meta`, `test_lot3_long_list_splits_without_15_word_drop`, `test_copula_coordinated_roles_split`, `test_protected_proper_noun_not_split`.
8. **Ablation Design:** `Ablation B` = `Baseline A` + Stage `6.1` only (`measure DEV Triple R/P/F1, QA accuracy, unsupported=0`).
9. **Acceptance Criteria:** `0` unsupported answers on DEV/regression; all `58` existing + new Stage `6.1` tests pass; `Lot 3`, `dev_doc_13`, and `dev_doc_11` S12/S14 extract cleanly without dropping precision below baseline `94.61%`.
10. **Regression Risks:** Over-splitting entity names containing `"and"` (e.g., `Director and Chairman`, `Accounting, Statistics, ...`); mitigated by requiring clause verb markers or capitalized entity guards.
11. **Rollback Strategy:** Tag `phase-6.0-audit` -> feature-flag `_prepare_candidate_clauses` v2 or revert Stage `6.1` commit.

---

### Stage 6.2 — Entity, Relation, Passive Voice & Negation Scope

1. **Exact Technical Problem:** Bare roles (`"is Global Head of..."`), passive constructions (`"Chamber pressure verified at..."`, `"X is manufactured by Y"` vs `created_by`, `"must be equipped with"`), quantitative counts swallowed into `EXT_USES_1` (`"6 dual-arm rigs"`), universal negative distance (`"No aircraft are to be within 35 feet"`), and reversed `EXT_NEG_PERMITTED` (`welding operations, permits [NEG]`) fail extraction or invert role direction.
2. **Supporting Evidence:** [PHASE6_0_FALSE_POSITIVE_ANALYSIS.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_FALSE_POSITIVE_ANALYSIS.md) (`F0004/5` `dev_doc_12`, `F0013` `dev_doc_14`, `V2-DEV-0020`, `0136`, `0137`, `0143`, `0144`, `0145`, `0232`, `0233`; plus `IV-NG-03` & `IV-NG-10`).
3. **Files to Modify:** `app/extractor.py`, `app/predicate_registry.py`, `app/question_processor.py`, `app/reasoning.py`, `tests/`.
4. **Proposed Algorithm:** (a) Priority quantitative-count extractor (`\d+` or word-number `one..twenty` + noun plural) runs *before* `EXT_USES_1`; (b) general copula-role matcher for unarticled capitalized leadership/title nouns; (c) deterministic passive-to-active voice normalizer `[NP1] (is|are|was|were|must be) [V_pp] (by|with|in|at) [NP2]`; (d) `NegEx`-style windowed scope detector emitting unified `polarity="negative"` + explicit `prohibits` alignment for operational bans (`During X, Y are not permitted` -> `(X, prohibits, Y)` + `(Y, permitted_during, X)[neg]`).
5. **Pseudocode:**
   ```python
   def extract_passive_and_negation(clause: ClauseCandidate) -> list[Fact]:
       polarity, scope_span, triggers = detect_negex_scope(clause.text)
       if is_operational_prohibition(clause):
           return emit_prohibition_and_scoped_negation(clause.framing, scope_span)
       if m := match_canonical_passive(clause.text):
           return emit_normalized_passive_triple(m, polarity)
       return []
   ```
6. **Complexity Analysis:** $O(|T|)$ token window per clause (`|T| <= 40`); constant lexicon size ($< 200$ triggers/participles).
7. **Test Cases:** `test_passive_negation_and_prohibits_alignment` (`V2-DEV-0233`, `IV-NG-03/10`), `test_word_number_and_quant_count_priority` (`3 modalities`, `6 dual-arm rigs`), `test_pseudo_negation_not_only`, `test_modal_distance_and_rating`.
8. **Ablation Design:** `Ablation C` = `Stage 6.1` + `Stage 6.2` on DEV (`360`) and `122`-suite.
9. **Acceptance Criteria:** `0` positive inference leakage from negative facts; `0` unsupported answers; passive & negation extraction recall increases strictly without false-positive rate increase.
10. **Regression Risks:** Past-participle adjectives (`"insulated wire is ..."`, `"accredited medical unit"`) misclassified as agentive passives; mitigated by explicit finite auxiliary + closed participle + preposition trigger table.
11. **Rollback Strategy:** Revert to `phase-6.1-clauses` tag.

---

### Stage 6.3 — Layout-Aware Extraction & Table Understanding

1. **Exact Technical Problem:** `RuleBasedExtractor` ignores `DocumentSegment.visual_region_class`; noisy scans (`dev_doc_09` `reg1`) risk ResNet `Figure / Image` false positives (`0.6675`); `extract_from_tables()` fails on transposed `Metric | Value` K-V tables, multi-level headers, and drops column units (`kW`, `kN`, `sec`, `Weeks`) on non-`_days` cells; `has_heading` document titles are never extracted.
2. **Supporting Evidence:** [PHASE6_0_LAYOUT_INTEGRATION_AUDIT.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_LAYOUT_INTEGRATION_AUDIT.md) (`15` audited DEV visual regions, `dev_doc_03 reg2`, `dev_doc_09 reg1`, `V2-DEV-0297/298`).
3. **Files to Modify:** `app/pipeline.py`, `app/extractor.py`, `app/ingestion.py`, `tests/`.
4. **Proposed Algorithm:** (a) Additive layout dispatcher: emit `(doc_id, has_heading, title)` for verified top heading; treat `Table` regions as table candidates without suppressing `List`/`Heading` false positives on period-terminated prose; require confidence `>= 0.70` + syntactic heading confirmation for section pushes; retain OCR prose override for `Figure / Image`; (b) generalize `extract_from_tables()` to detect 2-col K-V cards (`Field | Value`), preserve header unit tokens into structured cell normalization, and check negative cell strings (`No`, `Not Permitted`).
5. **Pseudocode:**
   ```python
   def route_segment(seg: DocumentSegment) -> str:
       if seg.is_table_row: return "TABLE"
       if seg.visual_region_class == "Heading / Title" and (seg.visual_confidence or 0) >= 0.70 and is_syntactic_heading(seg.text):
           return "HEADING_STACK_AND_META"
       return "PROSE_DEFAULT"  # Never suppress List / low-conf / text-dense Figure
   ```
6. **Complexity Analysis:** $O(1)$ per segment routing + $O(R \cdot C)$ per table grid.
7. **Test Cases:** `test_layout_misclassification_does_not_suppress_dev_doc_09_prose`, `test_two_column_kv_table_extraction`, `test_table_unit_suffix_preservation`, `test_heading_metadata_fact_emission`.
8. **Ablation Design:** `Ablation D` = `Stage 6.2` + `Stage 6.3` (testing with `ResNet` enabled vs disabled to confirm zero degradation under misclassifications).
9. **Acceptance Criteria:** All `52/52` DEV table gold triples retained; transposed K-V & unit-in-header unit tests pass; noisy scan (`dev_doc_09`) prose recall `>=` baseline.
10. **Regression Risks:** Misclassified visual headings suppressing true facts — eliminated by strictly additive `"HEADING_STACK_AND_META"` vs `"PROSE_DEFAULT"` policy.
11. **Rollback Strategy:** Revert to `phase-6.2-relations` tag.

---

### Stage 6.4 — Section Context & Temporal Understanding

1. **Exact Technical Problem:** `section_title` is consumed by only `EXT_QUANT_AUDIT` (which mangles `'MEDCORE'` to `'Medcore'`); agentless measurement prose (`"Chamber pressure verified at 0.00012 Torr on 14 March 2024"` in `dev_doc_09`) cannot bind to `Hall Thruster Chamber`; `EXT_DECEASED_DATE` duplicates bare `"20 July"` into `valid_from` & `valid_to` without document year; footers (`Document ID:...`) overwrite `current_section`; `run_forward_chaining()` propagates conflicted premises (`INF0018`).
2. **Supporting Evidence:** [PHASE6_0_FORENSIC_EXTRACTION_AUDIT.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_FORENSIC_EXTRACTION_AUDIT.md), [PHASE6_0_FALSE_POSITIVE_ANALYSIS.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_FALSE_POSITIVE_ANALYSIS.md) (`INF0018`).
3. **Files to Modify:** `app/ingestion.py`, `app/extractor.py`, `app/reasoning.py`, `tests/`.
4. **Proposed Algorithm:** (a) Maintain active document & section entity stack (ignoring footer metadata markers like `"Document ID:"` / `"Verification Status:"`); (b) resolve bare/agentless subjects (`"It"`, `"Chamber pressure"`) **strictly when a unique candidate entity exists (`len(cands) == 1`)** in current section or immediately prior sentence — otherwise log `uncertain_pronoun` and abstain; (c) preserve exact source casing for ALL-CAPS headings when matching already-known KB entities; (d) fix `valid_to` for point events (`None` vs `valid_from`) and attach document-level fiscal year metadata; (e) prevent `run_forward_chaining()` from firing across `kb.conflicts` edges (`INF0018` fix).
5. **Pseudocode:**
   ```python
   def resolve_unique_context_entity(anchor_cue: str, stack: EntityStack) -> Optional[str]:
       cands = stack.matching_active_entities(anchor_cue)
       return cands[0] if len(cands) == 1 else None  # Strict uniqueness: abstain on ambiguity
   ```
6. **Complexity Analysis:** $O(|E_{\text{section}}|)$ per unresolved NP (`|E| < 20`), $O(1)$ per conflict edge lookup in `kb.conflicts`.
7. **Test Cases:** `test_unique_section_entity_binding_no_hallucination`, `test_ambiguous_two_entity_pronoun_abstains`, `test_point_event_temporal_bounds`, `test_forward_chaining_skips_conflicted_premise`.
8. **Ablation Design:** `Ablation E` = `Stage 6.3` + `Stage 6.4`.
9. **Acceptance Criteria:** `0` false conflict merges; `0` wrong-entity bindings on ambiguous 2-entity paragraphs; `INF0018` conflict leak eliminated.
10. **Regression Risks:** Pronoun misbinding chaining into wrong 2-hop answers (`V2-DEV` regressions); mitigated by `len(cands) == 1` uniqueness invariant.
11. **Rollback Strategy:** Revert to `phase-6.3-tables` tag.

---

### Stage 6.5 — Fact Validation & Confidence Calibration

1. **Exact Technical Problem:** `30` unmatched prose segments exit silently with zero telemetry; candidate confidence multiplies heuristic `rule.reliability * ocr_mult`; inferred facts receive `1.0`; `PredicateSpec.value_type` is never checked at extraction time.
2. **Supporting Evidence:** [PHASE6_0_SILENT_DROP_ANALYSIS.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_SILENT_DROP_ANALYSIS.md), [PHASE6_0_CONFIDENCE_AUDIT.md](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_0_CONFIDENCE_AUDIT.md).
3. **Files to Modify:** `app/models.py`, `app/extractor.py`, `app/reasoning.py`, `app/pipeline.py`, `scripts/calibrate_phase6_confidence.py`, `tests/`.
4. **Proposed Algorithm:** (a) Log EVERY unmatched non-heading clause (`status="unmatched_no_rule"`, `structural_signals`) in `audit_log`; (b) add deterministic `FactValidator` checking `PredicateSpec.value_type` (`year` -> 4-digit year, `quantity` -> digit/number word) emitting `PASS | WARN | FAIL`; (c) compute DEV leave-one-doc-out Laplace-smoothed rule-family priors (`copula`, `passive`, `quant`, `temporal`, `table_cell`, `negation`); (d) enforce **strict `UNCERTAIN` quarantine policy** (`UNCERTAIN` kept out of positive KB assertions & forward chaining, surfaced in audit diagnostics only); (e) bound inferred confidence to `min(p1.confidence, p2.confidence)`.
5. **Pseudocode:**
   ```python
   def validate_and_calibrate(fact: Fact, priors: dict[str, float]) -> ValidationOutcome:
       v_status = check_value_type_schema(fact)  # PASS | WARN | FAIL
       c_rule = priors[rule_family(fact.rule_id)]
       if v_status == "FAIL" or (fact.ocr_confidence is not None and fact.ocr_confidence < 0.45):
           return ValidationOutcome("REJECT", c_rule)
       if v_status == "WARN" or (fact.ocr_confidence is not None and fact.ocr_confidence < 0.55):
           return ValidationOutcome("UNCERTAIN", c_rule)
       return ValidationOutcome("ACCEPT", round(min(c_rule, fact.ocr_confidence or 1.0), 4))
   ```
6. **Complexity Analysis:** $O(1)$ per candidate fact (`dict` lookup + regex schema check).
7. **Test Cases:** `test_silent_drop_logs_every_unmatched_clause`, `test_schema_validator_rejects_malformed_year`, `test_uncertain_fact_quarantined_from_positive_qa`, `test_inferred_confidence_bounded_by_premises`.
8. **Ablation Design:** `System F` = `Stage 6.4` + `Stage 6.5` (report Expected Calibration Error ECE on DEV gold vs heuristic baseline).
9. **Acceptance Criteria:** `0` silent unlogged propositional drops; `0` schema-invalid triples in KB; `0` `UNCERTAIN` facts participating in positive QA assertions; DEV ECE reduced vs baseline multiplication.
10. **Regression Risks:** Strict `FactValidator` dropping unexpected surface formats in valid historical facts; mitigated by emitting `WARN` (`UNCERTAIN`) only on impossible types (e.g., year predicate lacking digits) and testing against `DEV` + `Phase 1 (20)`.
11. **Rollback Strategy:** Revert to `phase-6.4-temporal` tag.

---

### Stage 6.6 — Integrated Ablation & Evaluation + Stage 6.7 — Final Verification & Acceptance

- **Stage 6.6:** Lock `app/`, compute SHA-256 manifest, run exact two-run determinism check + full **Ablations `A–F`** on DEV (`360`), `Phase 1 (20)`, `122`-suite, and `Phase 5 (23)`; execute ONE locked longitudinal pass on historical frozen `240` (zero post-hoc edits); execute ONE blind pass on `200` external protocol questions (`docs/INDEPENDENT_EXTERNAL_VALIDATION_PROTOCOL.md`) if available.
- **Stage 6.7:** Re-run full `unittest` suite, confirm `git` cleanliness and prohibited-import scan (`rg` zero hits for `spacy|nltk|transformers|langchain|faiss|chromadb|openai|anthropic|gemini`), author `docs/PHASE6_FINAL_REPORT.md` + IEEE paper update, and create annotated tag `phase-6-extraction-v2`.
