# Phase 6.2 Regression, Determinism & Constraint Verification Report

**Project:** AI-Based Document Question Answering System  
**Baseline Checkpoints Preserved:** `phase-1-baseline` through `phase-6.1-clause-understanding`

---

## 1. Automated Unit, Integration & Adversarial Test Suite

Running `python -m unittest discover -s tests -v` on the completed Phase 6.2 implementation verifies:
- **78 / 78** preserved Phase 1–6.1 tests (`test_symbolic_qa.py`, `test_phase5_question_reasoning.py`, `test_phase6_1_clause_understanding.py`) — zero tests deleted, skipped, weakened, or relaxed.
- **10 / 10** new Phase 6.2 test suites (`tests/test_phase6_2_entities_relations.py`):
  - Entity boundaries (`'A'`, alphanumeric IDs, `MedCore` casing, `Lot 1` prefix stripping, `6 dual-arm rigs`, `Ervin Graf` point-event interval).
  - Order-independent surname resolution, collision demotion (`John Smith` + `Mary Smith` + `Mr Smith`), reverse arrival consolidation (`Mr Scully` before `Paul Scully`), doc-scoped alias collision quarantine & deletion cleanup.
  - Active/passive direction inversion, dual-`by` disambiguation, speculative uncertainty rejection, modal prohibition vs permission polarity, role conjunctions, and sequential clauses.
  - All 8 Section 6 Conflict-Safe Inference requirements (direct/indirect suppression, dynamic conflict introduction & deletion recomputation, multi-source preservation).
- **Total Passing Tests:** **`88 / 88` (`OK`)**.

---

## 2. Benchmark & Longitudinal Regression Summary

| Benchmark | Phase 6.1 Corrected Baseline | Phase 6.2 (`Stage_3`) | Delta | Notes |
|---|---:|---:|---:|---|
| **Phase 1 Fixed Suite (20)** | `20 / 20` (`100%`) | **`20 / 20`** (`100%`) | `0` | Historical smoke check preserved |
| **Capability Suite (122)** | `122 / 122` (`100%`) | **`122 / 122`** (`100%`) | `0` | Non-independent regression suite; `0/122` unsupported |
| **DEV Scoped QA (360)** | `297 / 360` (`82.50%`) | **`298 / 360`** (`82.78%`) | **`+1`** | `single_hop` `+2`; `conflict` `-1` (`V2-DEV-0253` annotation conflict) |
| **DEV Global QA (360)** | `292 / 360` (`81.11%`) | **`294 / 360`** (`81.67%`) | **`+2`** | Improved global cross-doc recall |
| **DEV Conflicted Inferred Facts** | `2 / 22` | **`0 / 20`** | **`-2`** | Both conflicted inferences suppressed (`Oncology Imaging Lab -> Bengaluru.`) |
| **DEV Strict Gold Direct (212)** | `167` (`78.77%`) | **`169`** (`79.72%`) | **`+2`** | Family: `170 -> 173`; QA-supported: `181 -> 182` |
| **DEV Internal Audited Precision** | `91/94` (`96.81%`) | **`106/107`** (`99.07%`) | **`+2.26 pp`** | Wilson 95% CI: `[0.9490, 0.9983]` (internal session audit) |
| **Frozen Scoped QA (240)** | `152 / 240` (`63.33%`) | **`152 / 240`** (`63.33%`) | `0` | Run once post-lock; `0/240` unsupported; `0` conflicted inferred |
| **Frozen Global QA (240)** | `—` | **`147 / 240`** (`61.25%`) | `—` | `0/240` unsupported |

---

## 3. Determinism & Reproducibility Checks (`PHASE6_2_RESULTS.json`)

All seven two-run equality checks returned `True`:
- `dev_360_raw_facts_two_run_exact`: `True`
- `dev_360_entities_two_run_exact`: `True`
- `dev_360_aliases_two_run_exact`: `True`
- `dev_360_inferred_two_run_exact`: `True`
- `dev_360_suppressed_conflicts_two_run_exact`: `True`
- `dev_360_qa_scoped_two_run_exact`: `True`
- `capability_122_two_run_exact`: `True`

Note on KB snapshot methodology: KB & inferred snapshots are recorded immediately after ingestion before global QA evaluation runs, preventing QA-time backward-chaining goal caching from asymmetrically adding derived entries across comparison runs.

---

## 4. Non-NLP / Non-RAG Compliance

`app/` contains strictly Python standard library, regular expressions, deterministic normalisers, controlled predicate registries, graph traversal/chaining, OpenCV/RapidOCR ingestion, and the existing ResNet-18 layout classifier. Zero prohibited libraries (`spacy`, `nltk`, `transformers`, `openai`, `anthropic`, `google.generativeai`, `langchain`, `faiss`, `chromadb`, `sentence_transformers`) exist in `app/`.
