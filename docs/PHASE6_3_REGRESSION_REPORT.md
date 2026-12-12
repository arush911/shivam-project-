# Phase 6.3 Regression, Determinism & Longitudinal Benchmark Report

**Project:** AI-Based Document Question Answering System  
**Data Source:** [`docs/PHASE6_3_RESULTS.json`](PHASE6_3_RESULTS.json)

---

## 1. Automated Unit, Adversarial & Integration Tests (`93 / 93` Pass)

Executed via `python -m unittest discover -s tests -v`:
- **78 / 78** preserved Phase 1–6.1 tests (`test_symbolic_qa.py`, `test_phase5_question_reasoning.py`, `test_phase6_1_clause_understanding.py`).
- **10 / 10** preserved Phase 6.2 entity/relation/conflict-safe tests (`tests/test_phase6_2_entities_relations.py`).
- **5 / 5** new Phase 6.3 end-to-end integration tests (`tests/test_phase6_3_integration.py`) verifying Modules A–D and FastAPI/UI integration.
- **Total:** **`93 / 93` OK (`42.448s`)**.

---

## 2. Benchmark Comparison (Phase 6.2 vs Phase 6.3)

| Benchmark | Phase 6.2 Accepted | Phase 6.3 Integrated | Delta | Disclosure |
|---|---:|---:|---:|---|
| **Phase 1 Fixed Suite (20)** | `20 / 20` (`100%`) | **`20 / 20`** (`100%`) | `0` | Historical smoke baseline |
| **Capability Suite (122)** | `122 / 122` (`100%`) | **`122 / 122`** (`100%`) | `0` | Non-independent development regression suite; `0/122` unsupported |
| **DEV Scoped QA (360)** | `298 / 360` (`82.78%`) | **`298 / 360`** (`82.78%`) | `0` | Covered accuracy `236/250` (`94.40%`), unsupported `1/360`* |
| **DEV Global QA (360)** | `294 / 360` (`81.67%`) | **`294 / 360`** (`81.67%`) | `0` | Global cross-document evaluation |
| **DEV Strict Gold Direct / Family (212)** | `169` / `173` | **`169` / `173`** | `0` | `79.72%` / `81.60%` strict normalized; `182` QA-supported (`85.85%`) |
| **DEV KB Population** | `231` raw / `227` KB / `20` inf (`2` supp.) | **`231` raw / `227` KB / `20` inf (`2` supp.)** | `0` | Identical extraction & conflict-safe inference footprint |
| **Frozen Scoped QA (240)** | `152 / 240` (`63.33%`) | **`152 / 240`** (`63.33%`) | `0` | **Single post-lock run; aggregate only; `0/240` unsupported**; Covered Acc `119/130` (`91.54%`) |
| **Frozen Global QA (240)** | `147 / 240` (`61.25%`) | **`147 / 240`** (`61.25%`) | `0` | **`0/240` unsupported** |

\* `DEV Unsupported = 1/360` remains **`V2-DEV-0253`** (*"What audit record identifies discrepancies in MedCore legacy documentation?"*): `dev_questions.json` preserves `expected_answer: "AUD-2025-MC09"` (`expected_answerable: false` annotation conflict). The system recovers `"Audit Record Reference AUD-2025-MC09."` directly from `dev_doc_06`; genuine ungrounded answers across DEV = `0/360`.

---

## 3. Two-Run Strict Determinism Verification (`All Exact = True`)

Comparing two full end-to-end executions on DEV (`360` questions) and Capability (`122` cases) inside `evaluate_phase6_3.py`:
- `extracted_facts_exact`: **`True`**
- `kb_entities_exact`: **`True`**
- `entity_ids_exact`: **`True`**
- `aliases_exact`: **`True`**
- `inferred_facts_exact`: **`True`**
- `conflicts_exact`: **`True`**
- `dev_360_scoped_answers_exact`: **`True`**
- `dev_360_global_answers_exact`: **`True`**
- `dev_360_evidence_state_confidence_exact`: **`True`** (verbatim equality of `direct_answer`, `status`, `answerable`, `answer_state`, `abstention_reason`, `confidence`, `supporting_facts` IDs, `source_sentences`, and `conflicts` across all 360 questions)
- `capability_122_exact`: **`True`**

---

## 4. Constraint & Historical Preservation Check

- Zero NLP/RAG/LLM dependencies (`spacy`, `nltk`, `transformers`, `openai`, `anthropic`, `langchain`, `faiss`, `chromadb`, `sentence_transformers`) anywhere in `app/`.
- Zero changes to `data/`, historical `PHASE6_1_*` / `PHASE6_2_*` result artifacts, or historical tags (`phase-1-baseline` through `phase-6.2-accepted`).
