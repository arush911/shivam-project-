# Professor Explanation & Viva Defense Guide
**Project:** AI-Based Document Question Answering System (Hybrid Symbolic Reasoning, Visual Layout Analysis & Evidence Retrieval)  
**Author:** Shivam Gupta (`Roll No. 25ETAI410138`, Faculty of Engineering & Technology, B.Tech., Ramaiah University of Applied Sciences, Bengaluru, India)

---

## 1. Elevator Pitch (30-Second Summary for Faculty)
> "Sir/Ma'am, this project is a fully deterministic, explainable Document Question Answering system built strictly **without** LLMs, RAG, embeddings, vector databases, or pretrained NLP pipelines. Instead of relying solely on brittle extraction rules—or risking neural hallucination—we pair a **ResNet-18 visual layout classifier** and **preprocessed RapidOCR** with a **dual-path QA architecture**: **Path A** performs structured Knowledge Graph symbolic chaining (`R1`–`R5` forward chaining, backward chaining, and BFS multi-hop reasoning), while **Path B** preserves 100% of raw sentences, lists, key-values, and tables in a lossless **Parallel Evidence Repository** searched via deterministic **BM25 lexical scoring** and **coherence-gated extractive span selectors**. A **5-tier Evidence Arbitrator** combines both paths, catches contradictions, cites exact page/table locations, and safely abstains at 0% confidence whenever evidence is insufficient."

---

## 2. Why Did We Redesign Into the Dual-Path Architecture?
- **The Original Limitation (Pre-Reframe Phase 1–6.4):** Earlier versions followed a strictly linear funnel:  
  `Document -> Regex Extraction Rules -> Knowledge Graph -> Question Templates -> Answer`.  
  If a valid statement in a document (such as university affiliation, eligibility criteria, project deadlines, or an unusual phrasing in a real form like `impulse form.pdf`) did not match one of our finite `46` regex extraction patterns or `20` symbolic templates, the system threw away that text before QA time and falsely abstained—even though the answer sat plainly in the document.
- **The Architectural Breakthrough (Project Reframe R1–R4):**  
  1. **R1 (`app/evidence_repository.py`):** Every document populates **two synchronized stores** simultaneously: the structured `KnowledgeBase` AND a lossless `EvidenceRepository` storing every sentence, paragraph, heading, key-value pair, list group, and table row linked by `doc_id` and `linked_fact_ids`.
  2. **R2 (`app/lexical_search.py`):** A rule-based `DeterministicQuestionAnalyzer` + inverted `LexicalEvidenceIndex` (using scoped BM25 `k1=1.4, b=0.65`, UK/US spelling normalization, deterministic suffix stemming, controlled synonyms, entity boundary checks, and heading/table signals) ranks relevant passages cleanly (`100%` Recall@5 on DEV, `92.31%` on Frozen Holdout).
  3. **R3 (`app/extractive_qa.py`, `app/answer_arbitrator.py`):** `ExtractiveEvidenceAnswerer` pulls crisp exact spans (acronyms, mentors/roles, organizations, quantities, dates, list items, table cells) gated by same-unit entity/topic coherence. `AnswerArbitrator` unifies Path A and Path B cleanly.
  4. **Result:** Unseen DEV accuracy jumped **`56.25% -> 93.75%`** (`+37.50 pp`); locked Frozen Holdout accuracy jumped **`50.00% -> 81.25%`** (`+31.25 pp`)—while keeping **`0.00%` unsupported answers** and **`100%` abstention recall**.

---

## 3. Assignment Compliance Proof (Zero NLP / Zero RAG / Zero LLM)
If an examiner asks whether BM25 or ResNet-18 violates the assignment rule:
- **Zero NLP Libraries / Models:** No `spacy`, `nltk`, `transformers`, `sentence-transformers`, `langchain`, or `llama-index` anywhere in `app/` (`19` Python files), `frontend/`, `scripts/`, or `tests/`.
- **Zero Vector Databases / Embeddings / RAG / LLMs:** No `faiss`, `chromadb`, `pinecone`, OpenAI, Anthropic, Gemini, or generative text synthesis. Every answer word is either a symbolic triple relation/template or an exact substring extracted directly from the original document.
- **Why BM25 + Dictionaries Are Valid Classical AI / IR:** Tokenization uses deterministic regexes, explicit manually coded suffix/spelling rules, and inspectable keyword weighting (`robertson2009bm25` classical term-frequency scoring), explicitly categorized under deterministic search, indexing, and heuristic ranking.
- **Why ResNet-18 Is Valid:** ResNet-18 (`app/visual_document_classifier.py`) inspects **pixels only** (`Paragraph`, `Heading`, `Table`, `List`, `Figure`) to decide geometric region types and ordering. It never reads words, embeds sentences, or generates answers.

---

## 4. Path A vs. Path B vs. 5-Tier Answer Arbitration (`app/answer_arbitrator.py`)
Show Fig. 1 and Fig. 2 when explaining the five strict tiers:

1. **Symbolic Refusal Preservation (Highest Safety Guard):**  
   If Path A finds an explicit KG conflict (`Conflicting evidence`), entity ambiguity (`Ambiguous query`), incompatible physical units, or unresolved temporal constraints, `AnswerArbitrator` refuses to let Path B override the refusal.
2. **Priority 1 & 2 — Direct Extracted / Inferred / Multi-Hop KG Answer (Path A):**  
   If Path A answers via `KnowledgeBase` or `SymbolicReasoningEngine` (`R1`–`R5` forward chaining, backward chaining, or BFS multi-hop), Priority 1/2 is kept—AND cross-checked against Path B's top evidence (`CROSS_PATH_DISCREPANCY` alert raised if numbers or named entities clash).
3. **Priority 3 — Direct Extractive Span (`evidence_repository`, Path B):**  
   If Path A abstained due to missing rule/triple coverage, Path B's concise verified span (`Directly supported`, `answer_source="evidence_repository"`) supplies the exact answer and provenance location.
4. **Priority 4 — Tentative Relevant Passage (Path B):**  
   If strong document evidence exists (`>= threshold`, entity+topic coherent) without an isolated short phrase, the system returns `Relevant passage (Tentative)` quoting the verbatim source sentence cleanly rather than guessing.
5. **Priority 5 — Fail-Safe Abstention:**  
   If neither path meets verification criteria, the response abstains explicitly at `0%` confidence with a full audit trace.

---

## 5. Concrete Walkthrough Examples for Live Explanation
- **Example 1 — Real Scanned Form (`impulse form.pdf`, Multi-Table PDF Scan):**
  - *"What does IMPULSE stand for?"* $\rightarrow$ Path A recovers exact expansion (`Industry-Mapped Platform for Undergraduate Learning, Projects, Skills & Employment`).
  - *"Who is the Chief Faculty Mentor?"* $\rightarrow$ Column-aware OCR reconstruction extracts `Dr. M.C. Murugesh` with exact cell coordinate `Page 1, Table ...#table_2, Col 3, Row 2`.
  - *"Which university is associated with IMPULSE?"* $\rightarrow$ No KG affiliation rule existed in Path A, so **Path B** seamlessly retrieves `M.S. Ramaiah University of Applied Sciences (MSRUAS).` from Paragraph 11 (`answer_source="evidence_repository"`).
  - *"Which laboratory equipment is used by the Robotics Department?"* $\rightarrow$ Absent from the PDF $\rightarrow$ safe abstention (`0%` confidence, zero hallucination).
- **Example 2 — Conflict & Multi-Hop Symbolic Reasoning (`sample_university_profile.txt` + `sample_conflict_doc.txt`):**
  - Multi-hop question (*"Which equipment is used by the laboratory belonging to Aster University?"*) traverses inferred `is_part_of` + `uses` edges (`<= 0.90 * min premise`).
  - Uploading `sample_conflict_doc.txt` creates a contradiction (`ConflictRecord`), halts child inferences on disputed premises, displays both competing values in the UI conflict card, and restores clean inference once deleted.

---

## 6. Frontend UI & Light/Dark Theme Architecture
The web workspace (`frontend/index.html`, `styles.css`, `app.js`) exposes 8 interactive pages—**Overview**, **Documents**, **Knowledge Base** (interactive SVG graph), **Ask Questions**, **Reasoning Explorer**, **Visual Analysis**, **Evaluation**, and **System Information**—backed by FastAPI (`app/main.py`). Users can toggle **Light Mode / Dark Mode** anytime from the top header pill (`localStorage` key `dqa_theme`), styling SVG graphs, confidence gauges, evidence panels, tables, and notifications cohesively without altering QA logic.

---

## 7. Tough Examiner Viva Q&A Bank

1. **Q: Why use a dual-path system instead of adding 200 more regex rules to Path A?**  
   *A:* Unbounded regex accumulation overfits specific sample documents, increases false-positive rule collisions, and still fails whenever a new user uploads a different institutional layout. Separating clean symbolic rules (`46` high-precision grammars) from lossless BM25 evidence indexing + extractive selectors solves rule brittleness structurally without losing symbolic rigor.
2. **Q: Does BM25 count as RAG?**  
   *A:* No. RAG (*Retrieval-Augmented Generation*) feeds retrieved text chunks into a generative Large Language Model to synthesize novel prose. Our system has **no generative model**, synthesizes **zero tokens**, and only performs deterministic symbolic templates or direct verbatim span selection with exact source offsets.
3. **Q: What happens when Knowledge Graph says X and extracted prose says Y?**  
   *A:* Both intra-KG conflicts (`ConflictRecord`) and inter-path mismatches (`CROSS_PATH_DISCREPANCY` in `app/answer_arbitrator.py`) are detected explicitly, surfaced visually, and flagged in provenance instead of being silently masked.
4. **Q: Why did ResNet-18 achieve 1.000 F1 on Tables and Figures but ~0.76–0.81 on Headings, Paragraphs, and Lists?**  
   *A:* Tables (grid lines/uniform spacing) and Figures (high-contrast diagrams/charts) have strong visual textures, whereas Headings, short Paragraphs, and un-bulleted Lists share overlapping aspect ratios visually. That is why ResNet-18 uses a `< 0.45` fallback gate plus OCR text-density evidence overrides, keeping text interpretation deterministic.
5. **Q: Why does a 95% confidence score appear in Ask Questions? Is that a calibrated statistical probability?**  
   *A:* No—and we explicitly label `(heuristic)` in the UI and Disclosed Limitations in our IEEE paper. It represents a rule/OCR-bounded reliability score (`c_inf = 0.90 * min premise`) or heuristic lexical ranking score, never a statistically calibrated posterior probability.
6. **Q: Why weren't all experiments run on GPU / CUDA?**  
   *A:* Our verified evaluation environment runs Python 3.14 on Windows CPU (`PyTorch 2.15.0+cpu`); ResNet-18 inference averages `43.60 ms/crop` and QA averages `~2.4–2.7 ms` cleanly on CPU. Device selection automatically supports `cuda` if present, but live CUDA hardware remains untested and is disclosed honestly.
7. **Q: What if RapidOCR misreads or drops faint text on a noisy scan?**  
   *A:* Geometric preprocessing (skew deskewing, quiet padding, resolution capping, and CRNN single-line ink-band recovery) cut Phase 3 CER from `0.2643` to `0.0755`, and segments below `0.55` OCR confidence are quarantined rather than turned into false facts.
8. **Q: How is multi-hop reasoning prevented from infinite loops?**  
   *A:* Forward chaining (`R1`–`R5`) deduplicates canonical triples until fixpoint convergence, and BFS graph traversal tracks visited canonical entity-relation pairs within bounded hop depth (`app/reasoning.py`).
9. **Q: How does deleting one uploaded document update everything?**  
   *A:* `KnowledgeBase.remove_document()` deletes that document's triples, wipes and recomputes derived forward-chaining inferences cleanly, and `EvidenceRepository` + `LexicalEvidenceIndex` purge all associated units and rebuild postings immediately.
10. **Q: What are the honest next improvements if scaled beyond a B.Tech. capstone?**  
    *A:* Third-party blind multi-page dataset evaluation (beyond `N=16` Reframe sets), post-hoc probability calibration (Platt/isotonic scaling on held-out dev predictions), multi-page cross-table header stitching, and live CUDA timing benchmarks.
