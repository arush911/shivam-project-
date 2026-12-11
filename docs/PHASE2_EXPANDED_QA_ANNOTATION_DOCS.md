# Phase 2 Deliverable 4: Expanded QA Benchmark & Annotation Documentation

## 1. Design Principles & Non-Negotiable Constraints
1. **Strict Separation of Provenance Labels**:
   - `real_source` (`106` questions): Grounded verbatim in `8` authentic multi-domain excerpts extracted from IBM `DocLayNet-small` (`CDLA-Permissive-1.0`), preserving original PDF filename and page number metadata (`OTC_STKAF_2002.pdf p.3`, `ASX_ILF_2011.pdf p.5`, `amt_general_handbook.pdf p.27`, `perl-all-en-5.8.5.pdf p.1145`, `EN-Procurement Document 1 - Terms of Reference.pdf p.27`, `NASDAQ_FFIN_2002.pdf p.10`, `1001.0266.pdf p.0`, `20130815-RA-10607-BSA.pdf p.19`).
   - `manually_authored` (`404` questions): Hand-authored and manually verified across `18` domain-structured multi-format documents (`.txt`, `.docx` with tables, `.pdf` with tables, and `.png` clean/degraded scans) covering Healthcare (`MedCore Clinical Network`), Aerospace (`AeroVanguard Propulsion Systems`), Finance/Clearing (`Veritas Clearing House`), Robotics (`Meridian Robotics Institute`), Energy/Smart Grid (`Helios Smart Grid Authority`), Biomedical Photonics (`Lumina Biophotonics Institute`), and Maritime Logistics (`Neptune Port Authority`).
   - `structured_synthetic` (`90` questions): Deterministically derived surface-form paraphrase variants (`paraphrase_of` pointing to parent curated IDs) produced strictly by rule-based syntactic patterns in [`scripts/build_expanded_qa_benchmark.py`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/scripts/build_expanded_qa_benchmark.py) — **zero LLMs, embeddings, or generative APIs used** — isolated under their own provenance tag so evaluators can inspect metrics with and without synthetic paraphrases.
2. **Non-Synthetic Core Count**: `106 real_source + 404 manually_authored = 510` manually verified non-synthetic questions (`600` total with `90` structured synthetic variants).
3. **Frozen Held-Out Test Discipline**: `frozen_test_questions.json` (`240` questions across `11` completely disjoint documents and `53` unique triple subjects) must NEVER be inspected or tuned against during Phase 4–6 rule, grammar, or OCR development.

## 2. Corpus Documents & Formats (`26` Total Files)

| Format | Count | Dev Documents | Frozen Test Documents | QA Count (`dev` / `test`) |
|---|---:|---|---|---:|
| `.txt` (Prose & Real-Source) | 18 | `dev_doc_01`, `05`, `06`, `07`, `10..15` | `test_doc_01`, `05`, `06`, `09`, `10`, `11` | 212 / 115 |
| `.docx` (Headings + Tables) | 4 | `dev_doc_02`, `dev_doc_04` | `test_doc_02`, `test_doc_04` | 50 / 43 |
| `.pdf` (Sections + Drawn Tables) | 2 | `dev_doc_03` | `test_doc_03` | 54 / 45 |
| `.png` (Clean & Degraded Scans) | 4 | `dev_doc_08` (clean), `dev_doc_09` (2.4° skew + noise) | `test_doc_07` (clean), `test_doc_08` (-2.0° skew + noise) | 21 / 18 |
| `multi_format` *(cross-doc QA)* | — | Combinations across TXT/DOCX/PDF/PNG | Combinations across TXT/DOCX/PDF/PNG | 23 / 19 |

Exact ground-truth transcripts for the 4 `.png` scanned pages are archived separately in [`data/expanded_qa_benchmark_v2/scanned_ground_truth.json`](file:///d:/projects%20using%20antigravity/Symbolic_Document_QA_Project/data/expanded_qa_benchmark_v2/scanned_ground_truth.json) to support Character Error Rate (CER) and Word Error Rate (WER) evaluation in Phase 6–7.

## 3. Question Categories & Schema Breakdown

| Category | `dev` | `frozen_test` | Total | Abstention Status Expected |
|---|---:|---:|---:|---|
| `single_hop` | 113 | 76 | 189 | `supported` |
| `table` | 41 | 40 | 81 | `supported` |
| `multi_hop` | 35 | 21 | 56 | `supported` |
| `quantitative` | 33 | 19 | 52 | `supported` |
| `temporal` | 36 | 14 | 50 | `supported` |
| `multi_doc` | 19 | 19 | 38 | `supported` |
| `scanned` | 20 | 18 | 38 | `supported` |
| `missing_info` | 18 | 10 | 28 | `abstained_insufficient_evidence` |
| `ambiguity` | 17 | 9 | 26 | `ambiguous_entity` |
| `unanswerable` | 17 | 8 | 25 | `abstained_insufficient_evidence` |
| `conflict` | 11 | 6 | 17 | `conflict_detected` |
| **Total** | **360** | **240** | **600** | — |

## 4. Schema Fields & Automated Verbatim Validation

Every record in `dev_questions.json` and `frozen_test_questions.json` contains:
`id`, `split`, `domain`, `domains`, `doc_ids`, `doc_format`, `doc_formats`, `category`, `difficulty` (`easy` | `medium` | `hard`), `provenance_label` (`real_source` | `manually_authored` | `structured_synthetic`), `paraphrase_of`, `manually_verified`, `question`, `expected_answer`, `expected_answer_contains`, `supporting_sentences`, `expected_triples`, `expected_reasoning_path`, `expected_answerable`, `expected_abstention_status`.

Running `python scripts/validate_expanded_qa_benchmark.py` verifies:
- `600` questions (`510` non-synthetic) loaded without duplicate IDs or duplicate question strings.
- `100%` of `supporting_sentences` appear **verbatim** inside the referenced disk document(s) (re-extracted directly from `.txt`, `python-docx` paragraphs/tables, `PyMuPDF` `.pdf` text, and `scanned_ground_truth.json`).
- `0` document overlap and `0` subject entity overlap between `dev` and `frozen_test`.
