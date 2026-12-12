# Independent External Validation Protocol (`Part C`)

**Project:** AI-Based Document Question Answering System  
**Target Checkpoint Under Test:** `phase-5.1-corrective-accepted` (`e3c844c5128cfc44be189aeddab5cfd0515d818d`) — or locked future Phase 6 checkpoint  
**Prepared By:** Engineering Handover Team (`Part C`, Zero Fabricated Results)

---

## 1. Objective & Independence Mandate

Because prior internal benchmarks (`122`-case regression suite, `360` DEV, `240` prior frozen set, and `100`-case single-agent post-lock set) cannot establish third-party blind generalization, **next validation must be prepared and administered by an independent human evaluator or research collaborator** who did **not** author the parser, extractor, or symbolic reasoning rules.

---

## 2. Unseen Multi-Format Corpus Construction (`Part C1`)

The external evaluator must assemble an **entirely unseen corpus** from heterogeneous non-overlapping domains (e.g., clinical engineering SOPs, civil structural audits, aviation maintenance bulletins, financial regulatory filings, municipal utility manuals) spanning all **11** structural characteristics:

1. **Native digital PDFs** (multi-page manuals, structured specifications).
2. **DOCX documents** (sectioned reports, embedded formatted tables).
3. **Clean scanned PDFs / raster images** (300 DPI simulated/printed pages).
4. **Noisy and degraded scans** (mild skew `2°–4°`, salt-and-pepper speckle, uneven illumination, JPEG artifacts).
5. **Complex tables** (multi-column numerical grids, units in column headers, merged/headerless rows, `"0"` / `"N/A"` cells).
6. **Multi-column layouts** (two-column academic/technical sheets testing reading-order reconstruction).
7. **Structural regions** (explicit headings/titles, bullet lists, figure captions, and footnotes separated from prose).
8. **Cross-document & intra-document contradictions** (explicit conflicting numeric limits, dates, or polarities across revised addenda).
9. **Temporal state changes** (appointment/retirement bounds, historical multi-year time series `valid_from`).
10. **Quantitative & unit-based facts** (`MW/kW`, `km/m`, `weeks/days`, `kg/tonnes`, percentages, incompatible physical quantities).
11. **Incomplete or ambiguous entities** (overlapping prefixes `Facility Alpha` vs `Facility Beta`, missing metrics, disconnected subgraphs).

---

## 3. Target Question Distribution (`200` External Questions, `Part C2`)

| Question Category | Target Count | Primary Reasoning / Abstention Focus |
|---|---:|---|
| Single-hop factual | `35` | Direct SPO retrieval, alias resolution, exact provenance |
| Multi-hop reasoning | `25` | 2–4 hop BFS/backward chaining (`is_part_of`, `is_a`, supply-chain) |
| Table-based | `25` | Header-cell binding, bare numeric unit preservation |
| Quantitative & unit-based | `20` | Unit conversions, sums, differences, ratios, percentage changes, incompatible-unit guards |
| Temporal reasoning | `20` | Year filters, date ordering (`before`/`after`), earliest/latest, incomplete-tenure cutoff guards |
| Negation & polarity | `15` | Active/passive/object-anchored negation (`not permitted`, `prohibits`, negative `is_a`) |
| Conflict detection | `15` | Value conflicts, polarity conflicts, same-metric consistency confirmation |
| Ambiguous questions | `15` | Partial prefix ambiguity across multiple entities |
| Unanswerable questions | `15` | Absent entity, absent relation, invalid arithmetic (`div-by-zero`), missing year |
| Cross-document reasoning | `15` | Multi-document chains & distributed entity profiles |
| **Total** | **`200`** | **100% independently authored; adjustments require written rationale** |

---

## 4. Dual-Reviewer Annotation Schema (`Part C3`)

Every question entry in the external JSON manifest **must** populate:
- `id`: unique question identifier (`EXT-VAL-001` .. `EXT-VAL-200`)
- `doc_ids`: ordered list of source document filenames
- `question`: exact question string
- `expected_answer`: canonical gold answer text
- `expected_answer_type`: `entity | location | number | boolean | date | year | list | path | comparison | conflict_report | abstention`
- `supporting_evidence`: verbatim supporting sentence(s) or table row(s)
- `expected_location`: exact page, paragraph, table row, or section label
- `expected_reasoning_category`: category from Section 3
- `abstention_required`: `true | false`
- `expected_abstention_reason`: target taxonomy code if `abstention_required=true`
- `acceptable_variants`: list of deterministically equivalent surface forms (e.g., `"4200 m"` vs `"4.2 km"`)
- `annotation_confidence`: reviewer rating (`high | medium`) + `annotation_notes`

**Dual-Review Adjudication:** Annotator B independently verifies gold answers and evidence locations for all `200` items without viewing Annotator A's notes (`Cohen's kappa` / agreement rate recorded). All disagreements must be adjudicated and logged *before* unblinding or execution.

---

## 5. Blinding & Single-Shot Lock Protocol (`Part C4`)

1. External evaluator prepares documents and `200` annotated questions **without inspecting `app/question_processor.py`, `app/extractor.py`, or `app/predicate_registry.py`**.
2. Gold answers remain **strictly withheld** from the system developer before execution.
3. Lock the external dataset: compute and archive SHA-256 checksums of all external document files and question JSONs.
4. Lock the codebase: record `git rev-parse HEAD`, annotated tag hash, and SHA-256 checksums of all `app/*.py` files.
5. Run an automated blind runner **exactly once** against the locked system, saving raw JSON outputs (`direct_answer`, `status`, `abstention_reason`, `answer_state`, `supporting_facts`, `reasoning_steps`, `latency_ms`), ingestion logs, and stdout.
6. **Strict Anti-Contamination Rule:** If any external test question is disclosed to the implementation team or used to guide a bug fix, that question set is permanently retired as contaminated and **cannot** be re-claimed as blind external validation.

---

## 6. Disaggregated Evaluation Metrics (`Part C5`)

Report **all 17 metrics separately with exact `numerator / denominator` counts** (never collapsing extraction F1, QA accuracy, and evidence accuracy into one composite headline score):

1. **Extraction Precision / Recall / F1:** Evaluated against human gold triples on a stratified document sample (`TP / (TP + FP)`, `TP / (TP + FN)`).
2. **Entity Resolution Accuracy:** Fraction of resolvable gold entities linked cleanly without false aliasing (`resolved_ok / total_entity_mentions`).
3. **Predicate Classification Accuracy:** Fraction of parsed questions matching gold predicate family (`pred_ok / total_predicate_questions`).
4. **QA Exact Match Accuracy:** Strict string equality (lowercased, punctuation-normalized) over all `N` questions (`em_count / N`).
5. **QA Normalized Match Accuracy:** Match against `expected_answer` or `acceptable_variants` with verified supporting provenance (`ok_count / N`).
6. **Evidence Correctness:** Fraction of non-abstained answers whose cited `supporting_facts` / `document_locations` cover the annotated `supporting_evidence` (`ev_ok / answered_count`).
7. **Multi-hop Path Correctness:** `mh_ok / 25` (`multi_hop` subset).
8. **Quantitative Answer Accuracy:** `quant_ok / 20` (`quantitative` subset).
9. **Temporal Answer Accuracy:** `temp_ok / 20` (`temporal` subset).
10. **Conflict Detection Accuracy:** `conf_ok / 15` (`conflict` subset).
11. **Abstention Precision, Recall, Specificity, and F1:** Positive class = `abstention_required == True` (`TP, FP, FN, TN` reported verbatim).
12. **Answer Coverage:** `answered_count / N`.
13. **Accuracy Among Answered Questions:** `correct_answered / answered_count`.
14. **Unsupported Answer Rate:** `(wrong_unanswerable_answered + zero_evidence_answered) / N` (strictly targeted `0.00%`).
15. **End-to-End QA Latency:** Mean, median, P95, and P99 (`ms`) per question.
16. **Document Ingestion Latency:** Mean & P95 (`ms`) per file type (`TXT`, `DOCX`, `native PDF`, `scanned PDF/PNG`).
17. **OCR Character Error Rate (CER) & Word Error Rate (WER):** Evaluated on scanned & degraded scan subsets against human ground-truth transcripts.

---

## 7. Statistical & Qualitative Reporting Requirements (`Part C6`)

- Report **exact 95% Wilson score confidence intervals** for headline QA accuracy, abstention precision/recall, and extraction F1 (`N=200` gives tight binomial bounds without normality assumptions).
- Break down results separately by **question category**, **domain**, **document format** (`TXT` vs `DOCX` vs `digital PDF` vs `clean scan` vs `degraded scan`), and **error trace stage** (ingestion/OCR vs extraction vs KB vs parser vs reasoning).
- Explicitly avoid generalized claims outside tested domains or formats, and preserve raw failure transcripts in the external audit archive.
