# Phase R2 Report: Deterministic Question Understanding & Lexical Evidence Search

**Previous Checkpoint:** `phase-r1-evidence-foundation` (`0d3a0d5f5955490260aa3ad3f2bd48d2faf28b63`)  
**Scope Completed:** Phase R2 generalized deterministic question analysis, inspectable inverted lexical indexing, and removal of false question-to-predicate mappings.

---

## 1. Summary of Changes

1. **Deterministic Question Analysis & Lexical Indexing (`app/lexical_search.py`):**
   - Implemented `tokenize_for_search()`, `stem_token()`, `fold_spelling()`, and `CONTROLLED_SYNONYM_GROUPS` (explicit UK/US normalization, rule-based suffix stemming, controlled dictionary cues — zero NLP libraries or embeddings).
   - Implemented `DeterministicQuestionAnalyzer` covering `what`, `who`, `which`, `where`, `when`, `why`, `how`, `how many`, `how much`, auxiliary boolean queries (`does/do/is/are/can`), and imperatives (`describe/explain/list/compare`), extracting intent, expected answer type, main subject, named entities, requested attribute, quantitative/temporal/relationship cues, negation, comparison, focus stems, and bigrams.
   - Implemented `LexicalEvidenceIndex` with inverted postings (`term -> unit_id -> tf`), scoped BM25 (`k1=1.4, b=0.65`), coverage ratio, exact phrase and bigram proximity bonuses, named-entity word-boundary bonus, section heading & table-header bonuses, OCR factor, and scale-invariant `role_factor` (`0.30` on bare headings/table headers so structural headings boost child content units instead of outranking propositional answers).
2. **Predicate Misfire Correction (`app/predicate_registry.py`):**
   - Removed overly broad bare cue `"university"` from `visiting_lecturer_at` (`cues=("visiting lecturer", "lecturer at")`) so general university association questions no longer falsely coerce onto `visiting_lecturer_at`.
3. **Pipeline & API Integration (`app/pipeline.py`, `app/main.py`):**
   - Synchronized `self.search_index` cleanly on ingestion, replacement, deletion, and reset.
   - Added `SymbolicQAPipeline.search_evidence()` and `GET /api/search`.

---

## 2. Verification Results

- **R2 & Full Regression Suite:** `python -m unittest discover -s tests -p "test_*.py" -v`  
  **Result:** `Ran 125 tests in 65.889s — OK` (`120` prior + `5` new R2 tests in `tests/test_r2_question_search.py`: `0` failures, `0` errors, `0` skipped).
- **Assignment Compliance:** Zero NLP libraries, zero transformers, zero LLMs, zero RAG, zero embeddings, zero vector databases.
