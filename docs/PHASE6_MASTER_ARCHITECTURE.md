# Phase 6 Master Architecture — Upstream Document Understanding & Deterministic Fact Extraction (`Part D`)

**Project:** AI-Based Document Question Answering System  
**Anchor Baseline:** `phase-5.1-corrective-accepted` (`e3c844c5128cfc44be189aeddab5cfd0515d818d`)  
**Status:** Design Specification Only (**No Phase 6 implementation authorized yet**)

---

## 1. Empirical Audit of the Upstream Extraction Bottleneck (`Part D1`)

Inspection of [extractor.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/extractor.py), [ingestion.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ingestion.py), [ocr_extractor.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/ocr_extractor.py), [pipeline.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/pipeline.py), and telemetry across all `15` DEV documents (`dev_doc_01`..`dev_doc_15`, total `182` segments -> `204` facts: `149` prose + `55` table, `0` quarantined at default `0.55` threshold) isolates why DEV QA stops at `297/360 (82.50%)` and historical frozen QA stops at `152/240 (63.33%)`:

### Observed Pipeline Defects from End-to-End Trace (`Stage 1 -> Stage 9`)

| Pipeline Stage | Observed Behavior in Current Code (`e3c844c`) | Concrete Failure Trace on DEV (`dev_doc_*`) |
|---|---|---|
| **1. Layout Segmentation** | `DocumentIngestor` populates `segment.visual_region_class` & `visual_confidence`, **but `RuleBasedExtractor` never reads them**. | Titles/headers, bulleted lists, and captions are pushed through identical full-sentence regexes (`extractor.py:1049`); heading context is inferred only from typography heuristics rather than verified layout tags. |
| **2. OCR Output** | RapidOCR outputs line boxes; `dev_doc_08` (`conf=0.9229`) yielded `7` facts/`9` segs; `dev_doc_09` (`conf=0.9192`) yielded only `4` facts/`8` segs (`0` quarantined). | Line merges or hyphenated numeric breaks (e.g., `"0.00012 Torr"` and `"14 March 2024"` in `dev_doc_09` / `V2-DEV-0092`, `0093`) fail whole-sentence regexes without line-level OCR score inspection or token repair. |
| **3. Text Normalization** | `normalize_text_for_extraction` handles Unicode/dashes & trailing commas (`extractor.py:39-64`). | Does not strip parenthetical appositives before rule matching or normalize word-number tokens (`"three"` modalities -> `V2-DEV-0020`, `"one-third"` fraction -> `V2-DEV-0145`) safely. |
| **4. Sentence & Section Segmentation** | `_ABBREVIATIONS` + `<DOT>` sentinel (`ingestion.py:29-84`) handles `Dr.`, `Mr.`, `3.14`; `section_title` set once per block. | `section_title` is consumed by **only one** special rule (`EXT_QUANT_AUDIT` at `extractor.py:962`). All other prose ignores parent section entity headers (`dev_doc_08`, `09`, `15`). |
| **5. Clause Identification** | `_prepare_candidate_clauses` splits only 1 hardcoded coordinated verb pattern (`_COORD_VERB_CLAUSE_RE`) and skips `_SUBORD_OPENER_RE` (`although/because/while...`) completely (`extractor.py:842`). | Complex dense prose (`dev_doc_10`, `dev_doc_12`, `dev_doc_15`) frequently starts with subordinate/prepositional framing or spans two clauses, causing entire sentences to drop (`dev_doc_12`: `10` segs -> `5` facts; `dev_doc_10`: `10` segs -> `6` matched segs). |
| **6. Passive Voice & Negation Scope** | Passive handling exists only in narrow templates (`located_in`, `created_by`, `founded_in`, `EXT_NEG_PERMITTED`). | Passive prose (`"X was acquired by Y"`, `"X is prohibited by Y"`, `"X is required in Y"`) fails extraction cleanly (`V2-DEV-0129`, `V2-DEV-0144`) or lacks scope termination (`NegEx` style). |
| **7. Entity Identification & Boundary Guards** | `_is_boundary_safe` rejects `len(o_words) > 15` and `len(s_words) > 10` (`extractor.py:873`), and rejects finite verbs anywhere inside subjects. | Valid multi-word industrial specs or legal/OSHA requirements (`dev_doc_12`: `2` boundary rejections, `dev_doc_15`: `1`) are discarded outright (`rejected_boundary`) instead of trimming trailing relative/adverbial clauses cleanly. |
| **8. Silent Unmatched Clauses** | `extract_from_segment` loops `self._rules` (`extractor.py:1077-1169`) and exits silently if nothing matches. | Unmatched clauses leave zero audit trail (`audit_log` misses non-matching prose lines), hiding coverage blind spots during development. |
| **9. Table & Cell Alignment** | `extract_from_tables` assumes `headers[0]` is ALWAYS the primary entity key and `len(headers) >= 2` (`extractor.py:1187-1208`). | Multi-level headers, transposed key-value 2-column tables, or unit suffixes embedded inside cell captions vs column headers are mis-normalized or lost on unseen documents. |
| **10. Confidence Multiplication** | `confidence = round(rule.reliability * ocr_mult, 4)` (`extractor.py:1128`). | Uncalibrated scalar multiplication (`0.96 * 0.92 = 0.8832`) mixes ordinal rule reliability with OCR character probability; cannot distinguish partial evidence or explain why a triple was down-weighted. |

---

## 2. Evaluation of 15 Candidate Deterministic Extraction Improvements (`Part D2`)

All candidates use **strictly Python stdlib + OpenCV/RapidOCR/existing ResNet-18 layout outputs** — zero LLMs, embeddings, or NLP frameworks:

| # | Candidate Technique | Technical Principle | Expected Gain | Complexity | Compute Cost | Primary Failure Mode | Deterministic / No Prohibited Deps? |
|---|---|---|---|---|---|---|---|
| 1 | **Prepositional/subordinate framing trimmer + clause segmenter** | Strip leading framing (`"According to ...,"`, `"Prior to 2002,"`, `"In the immediate area,"`) into metadata instead of aborting or polluting `subj`. | High (`dev_doc_10/12/15`) | Medium | $O(L)$ regex | Incorrectly stripping a condition that negates/qualifies truth value | **Yes / Yes** |
| 2 | **Rule-based shallow phrase chunker** (`FASTUS` Stages 1–3) | Deterministic finite-state tagging via closed-class English determiners/prepositions/auxiliaries + typographic cues (capitalization/units) to bracket `NP` and `VG`. | High | Medium-High | $O(n)$ tokens | Common-noun capitalization ambiguity in title case | **Yes / Yes** |
| 3 | **Canonical passive-to-active voice normalizer** | Transform `[NP1] [be] [V_pp] [by/near/in/with] [NP2]` cleanly before relation matching (preserving passive semantics explicitly). | High (`V2-DEV-0144`, `IV-NG-10`) | Medium | $O(n)$ | Adjectival past participles (`"is equipped"`) misread as agentive passive | **Yes / Yes** |
| 4 | **`NegEx`-style windowed negation & scope terminators** | Explicit negation trigger list + pseudo-negation blacklist (`"not only"`, `"no longer"`) + termination tokens (`"but"`, `"except"`, `","`, `";"`) bounding negative scope. | Medium-High | Low-Medium | $O(n)$ | Multi-clause sentences crossing semicolons | **Yes / Yes** |
| 5 | **Finite-verb + semantic role boundary guard** | Trim trailing non-essential relative clauses (`", which ..."`, `"where ..."`) BEFORE counting length limits, replacing arbitrary `o_words > 15` cliff rejection. | Medium (`dev_doc_12`) | Low | $O(L)$ | Truncating genuinely multi-part object compound names | **Yes / Yes** |
| 6 | **2D/key-value & unit-header table parser** | Support horizontal multi-column tables (`headers[0]` = subj), vertical 2-col `Metric | Value` cards, unit parsing from parentheses `(Torr)`, `(kW)`, `(L/s)`, and merged section rows. | High (Frozen `table: 47.5%`) | Medium | $O(R \cdot C)$ | Ambiguous 2-column non-key-value layout tables | **Yes / Yes** |
| 7 | **Layout-gated & section-aware dispatcher** | Route `DocumentSegment` handlers by `visual_region_class`: `Section-header` updates entity context stack; `List-item` binds bullet items to introductory noun phrase; `Caption` binds figure IDs. | High (`dev_doc_08/09/15`) | Medium | $O(1)$ per seg | Low-confidence ResNet layout misclassification propagating wrong anchor | **Yes / Yes** |
| 8 | **Bounded paragraph/section entity carry-over** | Resolve bare pronouns (`It`, `They`, `The system`, `The facility`) ONLY when a unique antecedent subject appeared in the immediately preceding sentence or active section header. | Medium-High | Medium | $O(k)$ history | Wrong antecedent when two entities appear equally recently (must abstain!) | **Yes / Yes** |
| 9 | **Registry-linked predicate disambiguation** | Map normalized extracted surface verbs/headers through `app.predicate_registry` canonical IDs at extraction time while preserving surface labels. | Medium | Low | $O(1)$ dict | Collapsing distinct senses (`has` vs `owns`) if mapping too permissive | **Yes / Yes** |
| 10 | **Unified extraction-time numeric & unit parser** | Reuse `_UNIT_TABLE` at extraction time so text spans like `"18 weeks"`, `"4.2 km"`, `"0.00012 Torr"`, `"98.6 percent"` extract structured `{val, unit, dim}` cleanly without corrupting surface text. | High (DEV `quant: 72.7%`, Frozen `quant: 36.8%`) | Low-Medium | $O(1)$ regex | Ambiguous bare numbers without unit or metric context | **Yes / Yes** |
| 11 | **Temporal phrase & interval normalizer** | Bind explicit date/year modifiers (`"prior to 2002"`, `"from 2020 to 2024"`, `"as at 30 June 2011"`) directly to `(valid_from, valid_to, modifier)` on extracted triples. | Medium-High | Medium | $O(1)$ | Mistaking IDs/standards (`ISO 13485`) for years if not boundary-guarded | **Yes / Yes** |
| 12 | **Extraction-time semantic validation** | Verify `(subj, pred, obj)` consistency against expected `PredicateSpec.value_type` (e.g. `power_kw` must contain numeric/wattage; `founded_in` must be 4-digit year). | High (reduces FP triples) | Low | $O(1)$ | Dropping valid non-standard representations if type rule is too narrow | **Yes / Yes** |
| 13 | **Exact character/token span provenance** | Store `char_start`, `char_end`, `page_number`, `region_id` on every `Fact` (`PROV-DM` alignment). | Medium (explainability) | Low | $O(1)$ | Offsets drift if text normalized destructively before alignment -> align on normalized seg | **Yes / Yes** |
| 14 | **Empirical histogram/isotonic confidence calibration** | Replace `rule.reliability * ocr_mult` with calibrated sub-scores mapped on DEV extraction triples (Zadrozny & Elkan, 2002). | Medium | Medium | $O(1)$ lookup | Overfitting small calibration bins if DEV sample size per rule is sparse | **Yes / Yes** |
| 15 | **Explicit extraction abstention & unmatched-clause telemetry** | Log every `unmatched_clause` / `uncertain_pronoun` / `low_ocr` decision explicitly into `audit_log` + surface document extraction coverage %. | High (diagnostics) | Low | $O(1)$ | Audit log growth on huge documents -> summarize counters per doc | **Yes / Yes** |

---

## 3. Evaluation of Proposed 12-Stage Extraction Architecture (`Part D3`)

Mapping the conceptual 12-stage pipeline against our actual codebase reveals which stages exist, which are weak, and which are missing:

```text
Document
  -> [1. Layout & Reading Order]        (EXISTS: visual_document_classifier + ocr_extractor blocks)
  -> [2. OCR / Text Normalization]      (EXISTS, WEAK on numeric hyphen/spacing noise & line conf usage)
  -> [3. Section & Sentence Seg]        (EXISTS, WEAK: section headers unused outside 1 audit rule; bullet lists unstructured)
  -> [4. Clause Identification]         (WEAK: single coordination regex; drops subordinate openers)
  -> [5. Entity & Attribute ID]         (PARTIAL: regex group + pronoun reject; MISSING section/list binding & shallow chunking)
  -> [6. Predicate & Relation Extract]  (PARTIAL: 46+ regexes + table headers; MISSING general passive voice & K-V tables)
  -> [7. Polarity & Temporal Analysis]  (PARTIAL: fixed negation prefix rules + board tenure; MISSING NegEx window & prepositional temporal attach)
  -> [8. Numeric / Unit Normalization]  (EXISTS ONLY AT QA TIME in reasoning.py; MISSING inside extractor.py)
  -> [9. Evidence Validation]           (WEAK: word-count limits only; MISSING PredicateSpec value-type & span checks)
  -> [10. Confidence Calibration]       (UNVALIDATED: heuristic rule.reliability * ocr_confidence product)
  -> [11. Explicit Reject / Audit Log]  (PARTIAL: logs skipped/rejected, SILENT on unmatched sentences)
  -> [12. Knowledge Graph Insertion]    (SOLID: canonical IDs, polarity/value conflict detection, PROV provenance)
```

**Design Decision:** Rather than rewriting `extractor.py` from scratch, Phase 6 should refactor `RuleBasedExtractor` **incrementally** around modular pre-extract (`ClauseNormalizer`, `PassiveNegationAnalyzer`, `LayoutSectionTracker`, `TableStructExtractor`) and post-extract (`FactValidator`, `ConfidenceCalibrator`) components feeding the existing `KnowledgeBase`.

---

## 4. Calibrated Confidence & Evidence Reliability Framework (`Part D4`)

Multiplying arbitrary numbers (`0.95 * 0.88 = 0.836`) does **not** yield calibrated probabilities or diagnose failure causes. Phase 6 separates **6 orthogonal reliability signals** per candidate fact:

1. **$c_{\text{ocr}} \in [0, 1]$:** Native digital text $= 1.0$; scanned text $=$ minimum RapidOCR line confidence across aligned source tokens (`< 0.55` quarantined).
2. **$c_{\text{layout}} \in [0, 1]$:** Visual classifier confidence (ResNet-18 softmax probability; `< 0.55` falls back to `Unknown / Fallback` layout neutral routing).
3. **$c_{\text{entity}} \in [0, 1]$:** Direct named-entity literal ($1.0$) vs. explicit acronym/honorific alias ($0.95$) vs. bounded section/list carry-over (graded strictly lower, e.g., capped $< 0.85$, or rejected if `> 1` candidate antecedent exists).
4. **$c_{\text{rule}}$:** Empirical pattern precision estimated via **leave-one-document-out cross-validation on DEV gold triples** (binned/smoothed using Laplace smoothing or isotonic calibration, Zadrozny & Elkan 2002).
5. **$v_{\text{type}} \in \{\text{PASS}, \text{WARN}, \text{FAIL}\}$:** Deterministic schema validator (`PredicateSpec.value_type` match, span containment inside original segment, non-empty units where required).
6. **Vector Output & Decision Policy:** Instead of one opaque scalar, store `{ocr_confidence, layout_confidence, entity_resolution_mode, calibrated_confidence, validation_status, acceptance_reason}`:
   - **ACCEPT:** `v_type == PASS` AND `c_ocr >= 0.55` AND `c_entity > 0` (unique) AND `calibrated_confidence >= τ_accept`.
   - **UNCERTAIN (QUARANTINED — Not Inserted into Positive KG Reasoning):** `v_type == WARN` OR `c_ocr` in borderline band `[0.45, 0.55)` OR ambiguous pronoun antecedent.
   - **REJECT (Logged Only):** `v_type == FAIL` OR `c_ocr < 0.45` OR empty/circular triple.

---

## 5. Knowledge Graph Integrity Preservation (`Part D5`)

Across all Phase 6 upgrades, `app/knowledge_base.py` stays as our deterministic symbolic graph core (`NetworkX`/adjacency dicts + `sqlite`/JSON serializable):
- Never collapse competing numeric/date/location/polarity assertions (`ConflictRecord` triggers automatically across documents at matching periods).
- Maintain `entity_ids` (`ENT0001...`), `supporting_sources`, `valid_from`/`valid_to`, and explicit `polarity="negative"` isolation (negative triples never trigger positive transitive chaining).
- Preserve incremental `delete_document(doc_id)` provenance recalculation and full `W3C PROV-DM` style lineage (`Document -> Region -> Segment -> Clause -> Triple -> Rule -> ReasoningStep -> Answer`).
