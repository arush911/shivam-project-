# Hybrid Dual-Path Deterministic Document Question Answering System

**Author:** Shivam Gupta (`25ETAI410138`)  
**Programme:** B.Tech., Faculty of Engineering & Technology, Ramaiah University of Applied Sciences, Bengaluru, India  
**Architecture:** Dual-Path Deterministic Hybrid (Reframe R1–R4 + Unified Cross-Doc KG + Three.js 3D Explorer + ResNet-18 + Light/Dark Web UI)  
**Compliance:** Strictly **Zero NLP Libraries / Zero RAG / Zero Embeddings / Zero Vector DBs / Zero LLMs**

---

## 1. Project Overview & Architectural Innovation

Early rule-only Knowledge Graph (KG) DQA systems fail whenever valid user-uploaded documents phrase facts outside predefined extraction rules. This system solves rule brittleness structurally via a **Dual-Path Deterministic Architecture**:

1. **Decoupled Visual & OCR Ingestion (`app/visual_document_classifier.py`, `app/ocr_extractor.py`, `app/ingestion.py`):**
   - Two-stage transfer-learned **ResNet-18** CNN classifies document page layout regions across 5 DocLayNet classes (`Paragraph / Text`, `Heading / Title`, `Table`, `Figure / Image`, `List / Structured Block`, `< 0.45` fallback), strictly separated from semantic reasoning.
   - **RapidOCR** ONNX engine paired with OpenCV projection skew deskewing, conditional denoising/CLAHE, 20 px quiet borders, CRNN single-line ink-band recovery, column-aware tabular/list sorting, and `0.55` OCR confidence gating.
2. **Path A — Symbolic Knowledge Graph Reasoning (`app/extractor.py`, `app/predicate_registry.py`, `app/knowledge_base.py`, `app/question_processor.py`, `app/reasoning.py`):**
   - `52` deterministic grammar rules mapped across `80` canonical predicates build unified cross-document entity graphs (`ENT0001..`) with order-independent surname handling, `possible_matches` uncertain-pair quarantine, and explicit conflict quarantine.
   - `20` symbolic question templates and `GraphAnalytics` drive conflict-safe forward chaining (`R1`–`R5`, $c_{\text{inf}} = 0.90 \cdot \min c_{\text{premise}}$), side-effect-free backward chaining, cross-document BFS path discovery, and 12-invariant integrity validation.
3. **Path B — Parallel Evidence Repository & Extractive QA (`app/evidence_repository.py`, `app/lexical_search.py`, `app/extractive_qa.py`):**
   - Mirrors 100% of raw sentences, multi-sentence paragraphs, headings, `key_value` pairs, consolidated lists, and table rows with bidirectional `linked_fact_ids`—ensuring unmatched facts stay searchable.
   - `DeterministicQuestionAnalyzer` + `LexicalEvidenceIndex` (scoped BM25 $k_1=1.4, b=0.65$, deterministic suffix stemming, UK/US normalization, phrase/heading/table/entity weighting) feed `ExtractiveEvidenceAnswerer` with same-unit entity/topic coherence gating.
4. **5-Tier Evidence Arbitrator, 3D Explorer & Persistent UI (`app/answer_arbitrator.py`, `app/workspace_manager.py`, `app/main.py`, `frontend/`):**
   - Strict precedence (`Symbolic Refusal Guard -> Direct KG -> Inferred/Multi-Hop KG -> Direct Extractive -> Tentative Passage -> Safe Abstention`) with `CROSS_PATH_DISCREPANCY` detection.
   - FastAPI backend + `WorkspaceManager` persistent per-device storage (`/app/storage`) + **9-workspace web interface** featuring SVG KG inspection, vendored **Three.js r149 `09 3D Explorer`** (`mobile 2D / Card Mode`), coordinate-accurate **Click-to-Source Document Navigation**, and persistent **Light Mode / Dark Mode** theming.

---

## 2. Repository Structure

```text
Symbolic_Document_QA_Project/
├── app/                     # 21 files (20 core Python modules: Path A, Path B, GraphAnalytics, WorkspaceManager, Visual, OCR, FastAPI)
├── frontend/                # 9-workspace responsive UI + Light/Dark theme + Three.js r149 3D Explorer (explorer3d.js)
├── models/                  # Trained 5-class ResNet-18 weights + config JSON
├── data/                    # Samples, manifests, Phase 1–2 & Reframe DEV/Frozen benchmarks
├── scripts/                 # Dataset, training, evaluation, packaging & diagram generation scripts
├── tests/                   # 12 unittest suites (142 passing tests total)
├── docs/                    # Architecture, Phase 1–6.4 & Reframe reports, IEEE LaTeX/BibTeX, Viva Guide & 4 PNG figures
├── submission/              # Overleaf bundle (IEEE_PAPER_OVERLEAF.zip) & README (run scripts/package_reframe_submission.py for full ZIP)
├── UNIFIED_*.md, *_DESIGN.md, 3D_*.md, GRAPH_*.md, CROSS_DOCUMENT_*.md # Cross-doc KG, Entity Resolution, Provenance, 3D Guide & Reports
├── Dockerfile               # Cloud container specification (Railway production deployment)
├── requirements.txt         # Pinned minimum dependency versions
└── README.md
```

*Note on Dataset Artifacts:* Bulk training image crop folders (`data/doclaynet_regions/{train,val,test}`, `data/visual_layout_v2/`) were omitted to keep the repository lightweight while retaining `data/doclaynet_regions/manifest.json`, dataset preparation scripts (`scripts/prepare_doclaynet_dataset.py`), and `CDLA-Permissive-1.0` documentation in [`docs/DATASET_AND_CUDA_GUIDE.md`](../docs/DATASET_AND_CUDA_GUIDE.md).

---

## 3. Installation, Execution & Verification

### Install Dependencies (Python 3.10+, Verified on Python 3.14 CPU)
```bash
cd Symbolic_Document_QA_Project
pip install -r requirements.txt
```
*(CUDA GPU hardware remains untested; CPU execution works out-of-the-box.)*

### Run Web Interface
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8097
```
Visit **`http://127.0.0.1:8097`** (or live Railway URL `https://symbolic-dqa-production.up.railway.app/`). Follow [`docs/FINAL_DEMONSTRATION_GUIDE.md`](../docs/FINAL_DEMONSTRATION_GUIDE.md), [`3D_KNOWLEDGE_GRAPH_USER_GUIDE.md`](../3D_KNOWLEDGE_GRAPH_USER_GUIDE.md), and [`docs/PROFESSOR_EXPLANATION_GUIDE.md`](../docs/PROFESSOR_EXPLANATION_GUIDE.md).

### Run Complete Automated Test Suite (142 Tests)
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### Run Reframe R4 Evaluation
```bash
python scripts/evaluate_reframe.py
```

---

## 4. Authoritative Results Summary

- **Automated Regression Suite:** **`142 / 142` passing (`OK`)** across `12` test files (`0` failures, `0` skipped).
- **Reframe DEV Benchmark (`N=16`, unseen `dev_fellowship.docx` & `dev_lab_network.txt`):**
  - Path A KG Only: **`56.25%`** -> **Dual-Path Hybrid: `93.75%`** (`+37.50 pp`), Exact Match **`87.50%`** (`7/8`), Retrieval Recall@5 **`100.00%`**, Evidence Validity **`100%`**, Abstention P/R **`100% / 100%`**, Unsupported **`0.00%`**, Mean QA Latency **`2.73 ms`**.
- **Reframe Frozen Holdout (`N=16`, unseen `holdout_hospital.pdf`, `holdout_grant.docx`, `holdout_scan.png`):**
  - Path A KG Only: **`50.00%`** -> **Dual-Path Hybrid: `81.25%`** (`+31.25 pp`), Exact Match **`77.78%`** (`7/9`), Retrieval Recall@5 **`92.31%`**, Evidence Validity **`100%`**, Abstention P/R **`100% / 100%`**, Unsupported **`0.00%`**, Mean QA Latency **`2.40 ms`**.
- **Visual Layout ResNet-18 (`154` DocLayNet crops, CPU):** **`85.71%`** accuracy, **`0.8697`** macro-F1 (`Table = 1.000`, `Figure = 1.000`, `43.60 ms/crop`).
- **Key Disclosed Limitations:** Heuristic confidences are uncalibrated rankings; CUDA hardware is untested; Reframe `DEV`/`Frozen` ($N=16$ each) are internally authored compact suites requiring larger external validation for narrow confidence intervals; local TeX is absent so `submission/IEEE_PAPER_OVERLEAF.zip` must be compiled via Overleaf.

---

## 5. Academic Citation

> Shivam Gupta (25ETAI410138), *"A Hybrid Dual-Path Deterministic Document Question Answering System Integrating Visual Layout Analysis, Symbolic Reasoning, and Structured Lexical Evidence Retrieval,"* B.Tech. AI Project Report, Faculty of Engineering & Technology, Ramaiah University of Applied Sciences, Bengaluru, India, 2026. ([`docs/FINAL_IEEE_PAPER.tex`](../docs/FINAL_IEEE_PAPER.tex))
