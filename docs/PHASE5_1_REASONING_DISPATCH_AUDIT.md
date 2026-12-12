# Phase 5.1 Answer-Generator Execution-Path & Reasoning Dispatch Audit

**Project:** AI-Based Document Question Answering System  
**Audited Tag:** `phase-5.1-validation` (`3ff55d2`)  
**Files Audited:** [answer_generator.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/answer_generator.py), [reasoning.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/reasoning.py)

---

## 1. Investigation of Duplicate Invocation Claim

An independent review raised a concern regarding a code fragment containing consecutive assignments:

```python
elif parsed.reasoning_type in {"comparison", "quantitative"}:
    outcome = self.engine.reason_comparison_or_quantitative(parsed)
    outcome = self.engine.reason_quantitative_and_comparison(parsed)
```

Direct inspection of the committed `phase-5.1-validation` (`3ff55d2`) repository via `rg -n "reason_comparison_or_quantitative|reason_quantitative_and_comparison" app/ scripts/ tests/` establishes:

1. **Runtime Dispatch in `AnswerGenerator` ([answer_generator.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/answer_generator.py#L133-L134)):**
   - Only **one** call exists on lines `133–134`:
     ```python
     elif parsed.reasoning_type in {"comparison", "quantitative"}:
         outcome = self.engine.reason_quantitative_and_comparison(parsed)
     ```
   - Therefore, in the committed `3ff55d2` checkpoint, the two methods are **not** both invoked at runtime, no first outcome is overwritten or discarded in `answer_generator.py`, and there is no double-call latency overhead during QA requests.

2. **Remaining Defect Discovered in `SymbolicReasoningEngine` ([reasoning.py](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/app/reasoning.py#L1134)):**
   - The obsolete Phase 5 method `reason_comparison_or_quantitative(self, parsed)` (line `1134`) still resides uncalled right above the Phase 5.1 method `reason_quantitative_and_comparison(self, parsed)` (line `1402`).
   - Inspection shows `reason_comparison_or_quantitative` still retains Phase 5 defects removed in Phase 5.1 (notably the hardcoded `"30 June 2011"` tenure cutoff, no `_UNIT_TABLE` physical-dimension checks, and missing inequality/ratio/percentage handlers).
   - **Risk:** Any external script, test, or future caller invoking `engine.reason_comparison_or_quantitative(parsed)` directly receives divergent, unguarded legacy results instead of the canonical Phase 5.1 dispatcher.

---

## 2. Execution-Path Map Across All `ParsedQuestion` Branches

| Branch Condition in `AnswerGenerator.answer()` | Dispatched Method on `SymbolicReasoningEngine` | Single-Call? | Side Effects |
|---|---|---|---|
| `not parsed.is_valid` | Early return (`Abstained (Insufficient Evidence)`) | N/A | Updates `self._last_answer` |
| `parsed.question_type == "ambiguous"` | Early return (`Ambiguous query`) | N/A | Updates `self._last_answer` |
| `parsed.question_type == "evidence_query"` | Uses `self._last_answer` | N/A | Read-only reuse |
| `parsed.question_type == "connection"` | `self.engine.find_connection_paths(src, tgt)` | Yes | None |
| `parsed.question_type == "related_entities"` | `self.engine.get_related_entities(...)` | Yes | None |
| `parsed.question_type == "multihop_chain"` | `self.engine.traverse_multihop_chain(...)` | Yes | None |
| `parsed.question_type == "compositional_multihop"` | `self.engine.reason_compositional_multihop(parsed)` | Yes | None |
| `parsed.reasoning_type == "conflict_check"` | `self.engine.check_conflicts(parsed)` | Yes | None |
| `parsed.reasoning_type == "negation_check"` | `self.engine.verify_negation(parsed)` | Yes | None |
| `parsed.reasoning_type in {"comparison", "quantitative"}` | `self.engine.reason_quantitative_and_comparison(parsed)` | Yes | None |
| `parsed.reasoning_type == "temporal"` | `self.engine.reason_temporal(parsed)` | Yes | None |
| `parsed.question_type == "type_check"` or fallback | `self.engine.backward_chain(...)` | Yes | Memoizes proved derived facts into KB if absent |

---

## 3. Corrective Design Planned for Step 6

1. **Unify Entry Points:** Replace the obsolete duplicate body of `reason_comparison_or_quantitative(self, parsed)` with a clean delegation (`return self.reason_quantitative_and_comparison(parsed)`) so both method names route to the exact same canonical quantitative/comparison dispatcher with zero duplicated code and 100% backward compatibility.
2. **Add Dispatch Regression Tests (`Step 7`):** Test with `unittest.mock` (`patch.object`) that `AnswerGenerator.answer()` invokes `reason_quantitative_and_comparison` **exactly once** per quantitative/comparison query, does not execute duplicate passes, and returns identically when called directly via legacy `reason_comparison_or_quantitative`.
3. **Latency Impact (`Step 8`):** Re-measure median and P95 QA latency before and after cleanup on DEV (`360`) and regression suites.

---

## 4. Post-Correction Verification Results (`Step 6–8`)

- **Code Change Applied:** `SymbolicReasoningEngine.reason_comparison_or_quantitative` (`app/reasoning.py`) was replaced with a single-line delegation (`return self.reason_quantitative_and_comparison(parsed)`), removing ~160 lines of duplicate legacy logic while retaining full backward API compatibility.
- **Dispatch Unit Verification (`test_answer_generator_single_dispatch_no_overwrite`):** Verified via `unittest.mock.patch.object` that `AnswerGenerator.answer()` invokes `reason_quantitative_and_comparison` **exactly once** (`call_count == 1`), and direct calls to `engine.reason_comparison_or_quantitative(parsed)` yield identical answers.
- **Post-Cleanup Latency (`docs/PHASE5_1_CORRECTIVE_RESULTS.json`):**
  - `122`-case regression suite: Run 1 median `0.9685 ms` (P95 `1.9583 ms`); Run 2 median `1.0140 ms` (P95 `2.0400 ms`), with `100%` identical outputs.
  - DEV (`360`) scoped: Run 1 median `1.0644 ms` (P95 `14.2603 ms`); Run 2 median `0.9358 ms` (P95 `10.7809 ms`), with `100%` identical predictions and traces.

