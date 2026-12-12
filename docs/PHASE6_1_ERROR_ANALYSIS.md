# Phase 6.1 Error Analysis & Remaining Limitations

**Purpose:** Honest forensic breakdown of why `Extraction F1` improved (`0.8784 -> 0.8851`) and `silent_drop_count` dropped (`41 -> 0`), while `DEV Scoped QA` held steady at `297 / 360 (82.50%)` without downstream score inflation.

---

## 1. Why Recovered Facts Did Not Yet Convert Into Higher DEV QA Scores

Phase 6.1 explicitly recovered valid facts strictly within `app/extractor.py`:
1. **`Mr McCann chairman_of Allens Robinson` (`dev_doc_11_real_asx_ilf_2011.txt`):**
   - Previously missed due to shared-auxiliary coordination (`was ... and chairman of Allens Robinson`). Now cleanly recovered.
   - Associated DEV question (`V2-DEV-0290`: leadership role at Allens Robinson) continues to return `"Independent Director and Chairman."` or miss `"Partner"` because of out-of-scope **Phase 6.2/downstream gaps**: passive/tenure wording for `"partner"` in `RuleBasedExtractor` plus `serves_as` board-role matching in `QuestionProcessor` / `PredicateRegistry`.
2. **`Lot 3` Atomic Topics (`dev_doc_15_real_procurement_tor.txt`):**
   - Previously bundled into unsplit compound strings or truncated around `"Asset and Liabilities Management"`. Now split into 11 clean atomic topics (`Liquidity Risk including ILAAP`, `ALMM`, `Intraday Liquidity Risk`, `Repos`, `Collateral Management`, etc.).
   - Downstream QA on `V2-DEV-0156` ("Which liquidity risk metrics are included under Lot 3?") and `V2-DEV-0301` (`Repo and FX Swap`) still abstains (`missing_predicate`, `missing_entity`) because **`question_processor.py` and `predicate_registry.py` are explicitly frozen/out-of-scope in Phase 6.1**.

---

## 2. Exact Match (`176 -> 175`) Change Explanation
In Variants C, D, and E (`exact_match_count = 175/360 = 48.61%` vs. `176/360 = 48.89%` in A/B), Scoped QA Accuracy remained identical (`297/360`), and `covered_correct` remained identical (`234/247`). The `1`-item exact-match variation arises from granular atomic topic text inside `Lot 3` answer selection where list ordering/conciseness changed string-exact match against a bundled reference while remaining semantically graded `correct` by the evaluator. Zero answerable accuracy, evidence grounding (`247/247`), or safety (`0/360` unsupported) degraded.

---

## 3. Remaining 10 Extraction False Positives / Defective Triples (`DEV`)

Preserved honestly in the evaluation ledger without altering metrics:
1. `EXT_TABLE_CELL`: `("siemens biograph horizon scanner", "calibration_interval_days", "180 days")` — intra-document table duplicate (`intra_doc_duplicate`).
2. `EXT_QUANT_AUDIT`: `("medcore clinical network", "audit_score", "98.6 percent")` — title-case entity normalization distortion.
3. `EXT_DECEASED_DATE`: `("mr ervin graf", "deceased_date", "20 july")` — incomplete year binding (`known_semantic_or_boundary_defect`).
4. `EXT_USED_FOR_1`: `grinders -> used_for -> sharpen tools, ...` — passive/infinitive boundary span (`Phase 6.2`).
5. `EXT_NEG_PERMITTED` (2 triples): `("welding operations", "permits", "open fuel tanks" / "work on fuel systems", negative)` — passive-voice prohibition ("is not permitted on...") inverted predicate polarity/direction (`Phase 6.2`).
6. `EXT_ALLOCATES_1`: `("savesharedpv", "allocates", "duplicate string in memory which is shared between threads")` — relative-clause semantics (`Phase 6.2` / out-of-scope `EXT_ALLOCATES_1` structure).
7. `EXT_USES_1`: `("tactile perception wing", "uses", "6 dual-arm rigs")` — baseline defect preserved for consistency with Phase 6.0 audit rubric.
8. `EXT_COVERS_1`: `("lot 1", "covers", "awareness courses on accounting")` — leading category qualifier `"awareness courses on"` remains attached to the first list element after splitting (`leading_qualifier_attached_to_first_list_item`).
9. `EXT_COVERS_1`: `("lot 2", "covers", "fixed income, treasury, interest rate swaps, cross currency swaps, and basic fx products")` — `Lot 2` list opener preserved unsplit because its verb/list framing fell outside the narrow `Lot 1`/`Lot 3` serial pattern without risking false comma splits on financial instruments (`"fixed income, treasury, interest rate swaps, ..."` without header colon/cue).

---

## 4. Remaining Diagnostic Dispositions on DEV (`37` Gold Triples Still Unrecovered Strict)

Across `212` DEV gold triples, `175` (`82.55%`) are recovered strictly and `183` (`86.32%`) at predicate-family level. The remaining misses break down across out-of-scope downstream phases:
- **29 `REJECTED_NO_PATTERN` sentences:** Prose propositions phrased outside current passive, possessive, appositive, or lexical rule templates (Phase 6.2 target: passive voice & richer predicate patterns, NOT clause segmentation).
- **Document/table & section context misses:** Implicit entity references resolved only across headings or section stacks (`Phase 6.2+`), plus object-anchored / passive-voice negation (`is not permitted`).
- **OCR loss on noisy scanned DEV pages:** `scanned` QA remains `10/20 (50.00%)`; upstream OCR/ingestion was explicitly locked out of scope in Phase 6.1.
- **Unresolved cross-document & multi-hop/question parser gaps:** `multi_doc` (`8/19 = 42.11%`) and `multi_hop` (`22/35 = 62.86%`) depend on QuestionProcessor/Reasoning improvements deferred from Phase 6.1.

---

## 5. P95 Latency Spike Observation (`10.63 ms -> 17.73 ms`)
While median QA latency slightly improved (`0.9045 ms -> 0.8779 ms`), DEV P95 latency rose from `10.6277 ms` to `17.7288 ms` under Variant E because KB size expanded (`222 -> 236` triples, adding 14 finer-grained list nodes/edges under `Lot 1`/`Lot 3` in BFS/lookup scans on `dev_doc_15`). Mean latency changed only by `+0.36 ms` (`2.22 ms -> 2.58 ms`), well within interactive single-millisecond budgets.
