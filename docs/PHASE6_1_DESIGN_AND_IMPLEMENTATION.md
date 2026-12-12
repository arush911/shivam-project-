# Phase 6.1 Design and Implementation Report
## Deterministic Sentence and Clause Understanding

**Project:** AI-Based Document Question Answering System  
**Phase:** 6.1 (Extension of `phase-6.0-audit` / `phase-5.1-corrective-accepted`)  
**Modified Source Modules:** [`app/models.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/models.py), [`app/extractor.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/extractor.py)  
**Unmodified Modules Verified:** `ingestion.py`, `ocr_extractor.py`, `visual_document_classifier.py`, `knowledge_base.py`, `predicate_registry.py`, `question_processor.py`, `reasoning.py`, `answer_generator.py`, `pipeline.py`, `evaluation.py`, `main.py`, `cli.py`

---

## 1. Architectural Scope and Constraints Compliance

Phase 6.1 targets strictly deterministic sentence- and clause-level understanding inside the rule-based extraction stage without altering ingestion, OCR, ResNet-18 classification, Knowledge Graph schema, question processing, symbolic reasoning, or answer generation.

### Strictly Preserved Non-NLP / Non-RAG Boundaries
- **Zero NLP libraries or pretrained language models** (`spacy`, `nltk`, `transformers`, Hugging Face, OpenAI, Anthropic, Gemini, FAISS, ChromaDB).
- **Deterministic algorithms only:** Python standard library (`re`, `dataclasses`, `typing`, `collections`), explicit delimiter scanning, regular-expression clause segmentation, and controlled lexical guards.
- **Explicit Out-of-Scope Boundaries Respected:** No passive-voice redesign, negation-scope redesign, table extraction redesign, section entity stacks, temporal redesign, confidence calibration, ResNet-18 retraining, KG schema redesign, question template additions, or OCR/ingestion edits.

---

## 2. Explicit Data Model Extensions (`app/models.py`)

### 2.1 Candidate Outcome Taxonomy
`CandidateOutcome` ([`app/models.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/models.py)) defines an inspectable closed set of outcomes so no non-trivial candidate clause exits without an explicit disposition:
- `ACCEPTED`
- `REJECTED_NO_PATTERN`
- `REJECTED_BOUNDARY`
- `REJECTED_AMBIGUOUS`
- `REJECTED_LOW_CONFIDENCE`
- `REJECTED_INVALID_STRUCTURE`
- `OTHER_EXPLICIT_REASON`

### 2.2 Structured `CandidateClause` Dataclass
`CandidateClause` ([`app/models.py#L196`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/models.py#L196)) captures full deterministic provenance for each clause candidate:
- `clause_id`, `original_sentence`, `normalized_sentence`, `candidate_clause`
- `start_offset`, `end_offset` (character offsets mapped into the normalized/source sentence)
- `clause_type` (`primary`, `subordinate`, `coordinated`, `coordinated_predicate`, `role_split`, `unsplit_compound`)
- `parent_clause_id`, `coordination_relationship`
- `candidate_subject`, `candidate_predicate`, `candidate_object`
- `normalization_operations` (ordered list of applied transforms)
- `framing_qualifiers` (preserved temporal, conditional, location, or framing qualifiers detached from the clause head)
- `outcome`, `rejection_reason`, `rule_id`

---

## 3. Extraction Pipeline & Clause Understanding Architecture (`app/extractor.py`)

`RuleBasedExtractor.__init__` accepts independent ablation toggles while maintaining full backward compatibility with zero-argument instantiation:
- `enable_clause_normalization: bool = True`
- `enable_coordination_handling: bool = True`
- `enable_relative_boundary_handling: bool = True`
- `diagnostic_mode: bool = False`

### 3.1 Clause Preprocessing and Normalization Algorithm

```text
ALGORITHM BuildClauseCandidates(sentence, flags)
INPUT: normalized_sentence S, toggles (norm, coord, rel_bound)
OUTPUT: ordered list of CandidateClause records

1. IF norm:
     a. Record unicode/whitespace/punctuation repair ops.
     b. IF S matches conditional opener (If / Unless / Provided that):
          - Check protected-conditional safety: hold full condition/context.
     c. Strip non-propositional introductory framing ("In accordance with ...",
        "Under Section ...", "According to ...") ONLY into framing_qualifiers[],
        recording character offsets in normalized_sentence.
     d. Rescue trailing or initial subordinate clauses (Although / Because / While /
        Whereas / Since) using top-level comma scanning (_split_top_level_commas)
        that respects parenthetical / nested relative clauses (", which ...").
     e. Detach bracketed/comma appositives only when delimiter depth is balanced.
2. IF coord:
     a. Split semicolon-delimited independent clauses into independent CandidateClauses
        with distinct start_offset / end_offset spans.
     b. Split distinct-subject ", and <CapitalizedEntity> <FiniteVerb>" boundaries.
     c. Split shared-subject coordinated finite-verb predicates while keeping the
        shared canonical subject bound to each finite predicate clause.
     d. Split shared-auxiliary copula role clauses (e.g., "serves as X and chairman
        of Y") into atomic predicate clauses while preserving shared temporal tags.
3. IF NOT candidates:
     Emit original sentence as single CandidateClause (clause_type="primary").
4. RETURN candidates with full offset spans and normalization_operations log.
```

### 3.2 Protected Qualifier Guard & Boundary Validation (`_validate_boundary_with_reason`, `_has_protected_qualifier`, `_has_balanced_delimiters`)

Rather than rejecting long objects at an arbitrary 15-word cutoff or blindly trimming trailing phrases:
1. `_has_protected_qualifier(text)` protects dates/years, quantitative counts/units (`days`, `MW`, `beds`, `%`, `percent`), locations (`in/at/located`), explicit restriction keywords (`not permitted`, `only`, `prohibited`, `under`, `until`), and formal identifiers (`Lot`, `ISO`, `ASX`, `Section`). Protected trailing qualifiers are retained unless safely preserved in `framing_qualifiers`.
2. `_validate_boundary_with_reason(subject, obj, has_protected_qualifier)` enforces:
   - Unbalanced brackets/parentheses/quotes check via `_has_balanced_delimiters`.
   - Subject-side embedded-finite-verb guard (`REJECTED_BOUNDARY`), preventing sentence-runon subjects.
   - Structural clause-splice check on long objects (rejecting multi-sentence splices containing period-then-capitalized sentence starters while safely ignoring honorific/corporate abbreviations such as `Dr.`, `Mr.`, `Mrs.`, `Ms.`, `Prof.`, `St.`, `Ltd.`, `Inc.`, `Co.`, `No.`, `Fig.`).
   - Structured length bound up to `32` words (`18` words baseline if relative/boundary handling is disabled, `<= 32` when enabled with valid boundary checks).

### 3.3 Smart Coordinated Object Splitting (`_split_object_list`)
- `_split_object_list(obj_text)` distinguishes genuine serial lists from intact multi-word compound entity titles.
- **Preserved compound entities:** Phrases without serial structure such as `Asset and Liabilities Management` or `General economic, banking and finance courses` remain atomic when pre-head/post-head modifiers bind across the conjunction.
- **Split serial enumerations:** Genuine itemized lists (such as `Lot 3` risk topics or `Lot 1` course topics) split into individual atomic propositions while retaining exact source-sentence provenance.

### 3.4 Silent-Drop Observability (`_record_candidate_outcome`, `get_candidate_diagnostics_summary`)
- Every segment processed in `extract_from_segment` logs an explicit `CandidateClause` disposition into `self.candidate_diagnostics`:
  - Structural/short headings (< 2 words or pure section labels) -> `OTHER_EXPLICIT_REASON` (`structural_heading_non_propositional`).
  - Pronoun/demonstrative/ambiguous subjects (`it`, `they`, `this`, `that`, `these`, `those`, `such`) -> `REJECTED_AMBIGUOUS`.
  - Low-confidence OCR segments below `min_line_confidence` -> `REJECTED_LOW_CONFIDENCE`.
  - Boundary/delimiter/splice violations -> `REJECTED_BOUNDARY`.
  - Valid sentences matching no extraction rule -> `REJECTED_NO_PATTERN` (`no_matching_extraction_rule`).
- `get_candidate_diagnostics_summary()` reports total candidates, outcome distribution histogram, normalization operation counts, rejection reason histogram, and derived `silent_drop_count` (`0` in Phase 6.1).

---

## 4. Computational Complexity Analysis

Let $L$ be the character length of a sentence and $k$ be the number of top-level comma/conjunction segments ($k \ll L$):
- **Normalization & delimiter scan** (`normalize_text_for_extraction`, `_has_balanced_delimiters`, `_split_top_level_commas`): Single left-to-right linear pass $O(L)$.
- **Candidate clause decomposition** (`_build_clause_candidates`): Bounded constant set of anchored regex/scan passes over top-level segments, $O(L + k)$.
- **Rule matching per candidate**: Fixed finite table of $R$ compiled regex rules, $O(R \cdot L)$ worst case per clause, where $R$ is small and constant.
- **Overall per-document time complexity**: $O(N_{\text{sent}} \cdot R \cdot L_{\max})$, remaining strictly linear in document size without graph blow-up or quadratic backtracking.

---

## 5. Adaptation vs. Novel Contribution

| Aspect | Prior / Standard Symbolic Pattern (Adapted) | Novel Phase 6.1 Project Contribution |
|---|---|---|
| Delimiter-safe scanning | Standard stack/depth counting for parentheses and quotes | Coupled directly to top-level subordinate/coordinate comma splitting so nested `, which ...` phrases do not split prematurely |
| Clause diagnostics | Standard parser outcome enums | Zero-silent-drop `CandidateClause` audit trail tracking original/normalized offsets, normalization ops, framing qualifiers, and rejection taxonomy across DEV |
| Long-object handling | Fixed word-count cutoffs (15 words in Phase 5.1) | `_validate_boundary_with_reason` coupling honorific-safe splice detection, delimiter balance, and `_has_protected_qualifier` domain-agnostic guards |
| Coordinated lists | Naive `split(', ')` / `split(' and ')` | Heuristic `_split_object_list` distinguishing enumerable lists from unified compound noun phrases without NLP POS taggers |
| Experimental rigor | Monolithic rule flags | Independent per-mechanism boolean toggles (`enable_clause_normalization`, `enable_coordination_handling`, `enable_relative_boundary_handling`) enabling clean ablations A–E |
