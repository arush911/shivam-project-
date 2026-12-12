# Phase 6.1 Evaluation Methodology Audit Report

**Project:** AI-Based Document Question Answering System  
**Audited Target:** [`scripts/evaluate_phase6_1.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/evaluate_phase6_1.py) & [`docs/PHASE6_1_RESULTS.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_RESULTS.json)  
**Production Code Anchor:** `phase-6.1-clause-understanding` (`188a3be952fd8eea97ffdf9e34caecd4de65b665`, UNMODIFIED)  
**Corrected Output Telemetry:** [`docs/PHASE6_1_CORRECTED_RESULTS.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_CORRECTED_RESULTS.json)

---

## 1. Summary of Methodological Defects Found and Repaired

Four substantive methodological defects were identified in the original Phase 6.1 evaluation script without modifying `app/` production files or rewriting `docs/PHASE6_1_RESULTS.json`:

| Area | Original Flaw (`PHASE6_1_RESULTS.json`) | Corrected Methodology (`PHASE6_1_CORRECTED_RESULTS.json`) |
|---|---|---|
| **1. Silent-Drop Measurement** | Hardcoded `silent_drops = 0` for Variants B–E and lumped `REJECTED_NO_PATTERN + OTHER_EXPLICIT_REASON = 41` as silent drops in Variant A. | Constructed exact per-segment reconciliation over all `182` DEV segments (`168` eligible prose + `14` table rows) via evaluation-only wrapper `AuditedRuleBasedExtractor`, separating unaccounted segments (`0/168`), rejected propositional segments (`19 -> 17`), correctly rejected non-propositional headings/footers (`25/25`), extracted valid propositional segments (`117 -> 121`), and defective extractions (`7 -> 5`), plus 1-to-1 reconciliation of all `20` Phase 6.0 propositional drop cases ([`PHASE6_1_SEGMENT_RECONCILIATION.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_SEGMENT_RECONCILIATION.json)). |
| **2. Extraction Precision** | Computed `(raw_facts - known_defect_signatures) / raw_facts` (`95.10% -> 95.41%`) and presented it as general precision, implicitly assuming any triple outside `_KNOWN_DEFECT_TRIPLES` was correct. | Reclassified the known-defect formula strictly as a **`HEURISTIC_PROXY_NOT_GENERAL_PRECISION`** (`unlisted semantic errors undetected`), and added a reproducible blinded stratified evidence audit (`seed=20261212`, `N=100` across union `A-E`) with exact Wilson 95% CIs ([`PHASE6_1_FACT_PRECISION_AUDIT.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_FACT_PRECISION_AUDIT.json)). Disclosed honestly that independent third-party human precision is **`NOT INDEPENDENTLY MEASURED`**. |
| **3. Gold-Triple Matching** | Allowed bidirectional arbitrary substring checks (`gs_l in f.subject.lower()`, `f.object.lower() in go_l`), inflating Variant E strict recall from `173 -> 175` by counting split atomic topics inside bundled gold strings (`"Derivatives"` inside `"Derivatives, Treasury..."`) and ignoring calibration unit diffs (`"180"` vs `"180 days"`). | Replaced substring checks with strict whitespace/punctuation normalization (`_norm_tok`) plus unambiguous KB alias mapping (`alias_to_canonical`), and separated **Direct Extracted Strict (`167/212`)**, **Direct Extracted Predicate-Family (`170/212`)**, **Inferred-Only Additional (`0/212`)**, and **Reasoning-Supported QA Recovery (`181/212`)** ([`PHASE6_1_GOLD_RECOVERY_AUDIT.md`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_GOLD_RECOVERY_AUDIT.md)). |
| **4. Diagnostic Lifecycle & Redundant Extraction** | Called `ext.extract_from_ingestion(ing)` **three times per document** per variant because `extract_from_ingestion()` calls `self.candidate_diagnostics.clear()` and `self.audit_log.clear()` at each document boundary. | Validated lifecycle empirically on isolated extractors (`resets_candidate_diagnostics_between_docs=True`, `resets_audit_log_between_docs=True`, `repeated_extraction_is_idempotent=True`, `observer_wrapper_identical_to_vanilla_extractor=True`) and reduced primary evaluation to **1 extraction pass per document per variant** with immediate per-segment/per-doc snapshotting. |

---

## 2. Diagnostic Lifecycle Validation Details

Verified on isolated `RuleBasedExtractor` instances across DEV (`doc1 = dev_doc_01`, `doc2 = dev_doc_02`):
- **Cross-document reset confirmed:** Extracting `doc1` produces `21` candidate diagnostics; subsequently calling `extract_from_ingestion(doc2)` on the same instance yields `6` diagnostics (matching a fresh extractor on `doc2`: `6`, not `21 + 6`). Both `candidate_diagnostics` and `audit_log` reset per document.
- **Idempotency confirmed:** Two consecutive passes across all 15 DEV docs yield identical facts, rules, polarities, and `get_candidate_diagnostics_summary()` counts (`repeated_extraction_is_idempotent = True`).
- **Observer wrapper equivalence confirmed:** `AuditedRuleBasedExtractor` inside `scripts/evaluate_phase6_1.py` yields 100% identical `Fact` and `CandidateClause` sequences compared to unmodified `app.extractor.RuleBasedExtractor`.
- **Two-run DEV determinism (Variant E):** Verified exact equality across two complete evaluation runs for facts (`True`), QA traces (`True`), candidate diagnostics (`True`), segment reconciliation (`True`), and 122-suite regression outputs (`True`).

---

## 3. Original vs. Corrected Numbers Summary (`A` vs `E`)

| Metric | Old Reported `A` | Corrected `A` | Old Reported `E` | Corrected `E` |
|---|---:|---:|---:|---:|
| Unaccounted Segments (`/168` prose) | *(reported `41` silent drops)* | **`0 / 168`** | *(hardcoded `0` silent drops)* | **`0 / 168`** |
| Rejected Propositional Segments | *(not separated)* | `19 / 143` | *(not separated)* | **`17 / 143`** (`-2` recovered) |
| Valid Propositional Segments Extracted | *(not separated)* | `117 / 143` | *(not separated)* | **`121 / 143`** (`+4`) |
| Precision Heuristic Proxy (Raw facts) | `95.10%` (`194/204`) | `95.10%` (`194/204` proxy) | `95.41%` (`208/218`) | `95.41%` (`208/218` proxy) |
| **Audited Sample Precision (`[Wilson 95% CI]`)** | *(not measured)* | **`92.77%` (`77/83`, `[0.8511, 0.9664]`)** | *(not measured)* | **`94.85%` (`92/97`, `[0.8850, 0.9778]`)** |
| New Phase 6.1 Delta Facts Precision | *(N/A)* | *(N/A)* | *(not isolated)* | **`93.75%` (`15/16`, `[0.7167, 0.9889]`)** |
| Direct Gold Strict Recovery (`/212`) | `173` *(substring)* | **`167 / 212 (78.77%)`** | `175` *(substring)* | **`167 / 212 (78.77%)`** |
| Direct Gold Family Recovery (`/212`) | `181` *(substring)* | **`170 / 212 (80.19%)`** | `183` *(substring)* | **`170 / 212 (80.19%)`** |
| Reasoning-Supported QA Gold Coverage (`/212`) | *(not reported)* | `181 / 212 (85.38%)` | *(not reported)* | `181 / 212 (85.38%)` |
| DEV Scoped QA Accuracy (`/360`) | `82.50%` (`297/360`) | **`82.50%` (`297/360`)** | `82.50%` (`297/360`) | **`82.50%` (`297/360`)** |

---

## 4. Non-Propositional Classification Limitation Note

All `25` non-propositional headings, document banners, and OCR verification footers in the `168` prose segments were cleanly rejected (`0` false facts emitted from headings). However, the heuristic inside `app/extractor.py` only tags `OTHER_EXPLICIT_REASON` (`structural_heading_non_propositional`) on short lines without terminal `.`/`!`/`;`/`?`, so **`13` non-propositional titles/footers ending in `.` or >10 words** (`e.g., "CHAIRMAN'S REPORT."`, `"CHAPTER 72."`, `"Verification Status: ..."`) received **`REJECTED_NO_PATTERN`** instead. Because those outcomes explicitly document why no fact was extracted without dropping anything silently, they remain accounted (`unaccounted_segments = 0`), while the `13`-segment taxonomy mismatch is documented transparently in [`docs/PHASE6_1_SEGMENT_RECONCILIATION.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/docs/PHASE6_1_SEGMENT_RECONCILIATION.json).
