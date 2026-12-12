# Phase R3 Report: Dual-Path Hybrid Answering & Deterministic Answer Arbitration

**Previous Checkpoint:** `phase-r2-question-search` (`26d45b217b2d5478f4d54395f160eb8d391b5bf7`)  
**Scope Completed:** Phase R3 Path B Extractive Answering, 5-tier Answer Arbitration, Cross-Path Discrepancy Detection, Dual-Path UI/Provenance integration.

---

## 1. Summary of Changes

1. **Path B Evidence-Based Extractive QA (`app/extractive_qa.py`):**
   - Implemented `ExtractiveEvidenceAnswerer` operating strictly on `EvidenceRepository` and `SearchCandidate` results with same-unit entity+topic coherence guards (so entity-only hits or unrelated key-value prefixes never emit false answers).
   - Added deterministic span extractors preserving original wording across definitions/acronyms, key-value labels (with required key-stem overlap), table headers/rows, consolidated sibling lists & coordinated lists, quantitative expressions with units/qualifiers, temporal dates/qualifiers, boolean polarity, targeted institutional/person spans, and sentence-level extractive answers.
   - Added Priority 4 `relevant_passage` fallback with explicit `Relevant passage (Tentative)` status and `tentative_passage` uncertainty marker when no concise span can be isolated safely.
2. **Deterministic 5-Tier Answer Arbitration (`app/answer_arbitrator.py`):**
   - Implemented `AnswerArbitrator` strictly enforcing Priority 1 (Direct KG Fact) -> Priority 2 (Verified KG Inference) -> Priority 3 (Direct Extractive Evidence) -> Priority 4 (Relevant Passage Tentative) -> Priority 5 (Safe Abstention).
   - Preserved explicit KG conflicts, ambiguities, unit incompatibilities, and missing-year constraint refusals without overwriting them.
   - Implemented cross-path discrepancy detection (`discrepancy_report`) flagging substantive numeric/entity disagreements between Path A and Path B.
3. **Pipeline, Follow-Up Provenance & Frontend (`app/pipeline.py`, `app/models.py`, `frontend/index.html`, `frontend/app.js`, `tests/test_frontend_repair.py`):**
   - Unified Path A + Path B execution in `SymbolicQAPipeline.ask()` while preserving `Inspect Evidence` provenance across both Path A triples (single-doc & multi-doc scoped) and Path B original passages.
   - Updated Ask Questions UI (`?v=2.4`) to display `answer_source`, `answer_type`, `uncertainty_status`, `conflicts` / `discrepancy_report`, both KG triples and Original Passages with page/section/retrieval score, and tentative status badges.

---

## 2. Verification Results

- **R3 & Full Regression Suite:** `python -m unittest discover -s tests -p "test_*.py" -v`  
  **Result:** `Ran 129 tests in 65.563s — OK` (`125` prior + `4` new R3 tests in `tests/test_r3_hybrid_arbitration.py`: `0` failures, `0` errors, `0` skipped).
- **JavaScript Syntax:** `node -c frontend\app.js` passed cleanly (`exit code 0`).
- **Assignment Compliance:** Zero NLP libraries, zero transformers, zero LLMs, zero RAG, zero embeddings, zero vector databases.
