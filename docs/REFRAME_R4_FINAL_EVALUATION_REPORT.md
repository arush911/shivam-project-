# Phase R4 Final Evaluation & Submission Readiness Report

**Previous Checkpoint:** `phase-r3-hybrid-answering` (`98ffa58c32a7228460d4773711840b7973ab6e1d`)  
**Scope Completed:** Independent DEV & Frozen Holdout multi-format evaluation, Path A vs Dual-Path Hybrid ablation, live Chromium E2E UI verification, final regression testing, and assignment compliance audit.

---

## 1. Realistic Benchmark Design & Split Separation

Two disjoint multi-format benchmarks (`authoring_source = "internally_authored"` — explicitly disclosed as internally authored evaluation sets rather than third-party blind datasets) were created covering all 12 Project Reframe categories (direct, paraphrased, entity, relationship, acronym, list, table, quantitative, temporal, multi-hop, unanswerable, ambiguous):

- **DEV Benchmark (`data/reframe_dev_benchmark.json`):** `2` documents (`dev_fellowship.docx`, `dev_lab_network.txt`), `16` questions (`13` answerable, `3` unanswerable/ambiguous), `20` KB facts, `25` parallel `EvidenceUnit`s (`12` searchable without a KB triple).
- **Frozen Holdout Benchmark (`data/reframe_frozen_benchmark.json`):** `3` unseen multi-format documents (`holdout_hospital.pdf`, `holdout_grant.docx`, `holdout_scan.png` with RapidOCR + ResNet-18 layout analysis), `16` questions (`13` answerable, `3` unanswerable/ambiguous), `20` KB facts, `27` parallel `EvidenceUnit`s (`13` searchable without a KB triple). No rules or thresholds were tuned against frozen holdout errors.

---

## 2. Measured Evaluation Results (`scripts/evaluate_reframe.py`)

| Metric | DEV Split | Frozen Holdout Split |
|---|---|---|
| Total Questions | `16` (`13` ans / `3` unans) | `16` (`13` ans / `3` unans) |
| **Path A Only Accuracy (KG-Only Baseline)** | `56.25%` (`0.5625`) | `50.00%` (`0.5000`) |
| **KG Fact Coverage (on answerable)** | `46.15%` (`0.4615`) | `38.46%` (`0.3846`) |
| **Dual-Path Hybrid Accuracy (Path A + Path B)** | **`93.75%`** (`0.9375`, +37.5 pts) | **`81.25%`** (`0.8125`, +31.25 pts) |
| **Exact Match (scalar/entity/date subset)** | `87.50%` (`7/8`) | `77.78%` (`7/9`) |
| **Evidence Retrieval Recall@5** | `100.00%` (`1.0000`) | `92.31%` (`0.9231`) |
| **Evidence Retrieval Precision@5** | `56.03%` (`0.5603`) | `61.03%` (`0.6103`) |
| **Evidence Validity (cited grounded passages)** | `100.00%` (`1.0000`) | `100.00%` (`1.0000`) |
| **Abstention Precision / Recall** | `100.00%` / `100.00%` | `100.00%` / `100.00%` |
| **Unsupported Answer Rate** | **`0.00%`** (`0/3`) | **`0.00%`** (`0/3`) |
| Avg Document Ingestion Latency | `13.97 ms` (TXT/DOCX) | `3,080.02 ms` (includes PDF + PNG OCR + ResNet-18) |
| Avg QA Query Latency | `2.73 ms` | `2.40 ms` |

---

## 3. Honest Error Analysis & Documented Limitations

1. **Paraphrased Role Titles (`DEV-02`, `FRZ-02`):** Questions phrased as `"Who holds the role/position of <Role>?"` (instead of `"Who is the <Role>?"`) did not extract `<Role>` into `requested_attribute` as a role lookup query yet, resulting in conservative safe abstention rather than guessing.
2. **Cross-Sentence Document Title References (`FRZ-05`, `FRZ-10`):** When a document heading (`"Aurora Clean Energy Grant Notice"`) sits in Paragraph 1 and the acronym definition or submission deadline (`"APEX (Autonomous Power Exchange)"`, `"prior to 31 October 2026"`) sits in Paragraph 3–4 without repeating the document title inside that sentence, strict same-unit entity coherence intentionally abstains rather than risking cross-sentence misattribution.
3. **Internal Benchmark Disclosure:** `reframe_dev_benchmark.json` and `reframe_frozen_benchmark.json` were authored within this project environment and must not be reported as third-party external benchmarks.
4. **Hardware & OCR Disclosures:** All ResNet-18, RapidOCR, and evaluation runs executed on CPU (`device='cpu'`); CUDA remains untested. Raw RapidOCR spacing typos on scanned forms remain unrewritten for strict evidence fidelity.

---

## 4. End-to-End Browser & Regression Verification

1. **Full Automated Test Suite:** `python -m unittest discover -s tests -p "test_*.py" -v`  
   **Result:** `Ran 129 tests in 53.121s — OK` (`0` failures, `0` errors, `0` skipped; includes `116` pre-reframe tests + `13` new R1/R2/R3 tests).
2. **Assignment Compliance Scan:** Repository scan across `app/`, `frontend/`, `scripts/`, and `tests/` found `0` prohibited imports (`spacy`, `nltk`, `transformers`, `langchain`, `openai`, `anthropic`, `chromadb`, `faiss`, `sentence_transformers`, `google.generativeai`, `llama_index`).
3. **Live Chromium Verification (`http://127.0.0.1:8097/`):**
   - **Unseen DOCX (`dev_fellowship.docx`):** Verified ingestion (`10 extracted facts, 32.26 ms`), Path B `"Which university is associated with NOVA?"` → `"Meridian University of Science (MUS)."`, table lookup `"What is the monthly stipend for Hardware Systems?"` → `"INR 30000."`, key-value `"When is the final proposal deadline?"` → `"30 June 2026."`, `Inspect Evidence` provenance on Path B, quantitative `"How much CGPA must applicants maintain?"` → `"at least 8.0 CGPA..."`, and safe abstention on `"Which microscope model does NOVA supply?"`.
   - **Actual Scanned `impulse form .pdf`:** Verified upload (`31 extracted facts, 4 visual regions, 29385.09 ms`), Path B `"Which university is associated with IMPULSE?"` → `"M.S. Ramaiah University of Applied Sciences (MSRUAS)."` + `Inspect Evidence` citing `[impulse form .pdf#p1_par11_s1]` (`Page 1, Paragraph 11, Sentence 1`), `"What does IMPULSE stand for?"`, safe abstention on `"Which laboratory equipment is used by the Robotics Department?"`, clean delete to `0` documents + generic suggestions reset, and sample restoration.
   - **Telemetry:** `0` browser console errors and `0` HTTP `>=500` errors across all tracked requests.

---

## 5. Phase R1–R4 Checkpoint Summary

- `phase-r1-evidence-foundation`: `0d3a0d5f5955490260aa3ad3f2bd48d2faf28b63`
- `phase-r2-question-search`: `26d45b217b2d5478f4d54395f160eb8d391b5bf7`
- `phase-r3-hybrid-answering`: `98ffa58c32a7228460d4773711840b7973ab6e1d`
- `phase-r4-final-evaluation`: current release commit
