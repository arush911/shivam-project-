# Hybrid Symbolic Document Question Answering System Using Visual Layout Analysis & Reasoning

**Author:** Shivam Gupta (`25ETAI410138`)  
**Programme:** B.Tech., Faculty of Engineering & Technology, Ramaiah University of Applied Sciences, Bengaluru, India  
**Checkpoint:** `phase-6.4-final` (`Zero NLP / Zero RAG / Zero LLM`)

---

## 1. Project Overview & Compliance

This system implements an explainable, deterministic **Document Question Answering (DQA)** framework built strictly without Natural Language Processing pipelines (`spaCy`, `NLTK`, Hugging Face `Transformers`), dense vector databases (`FAISS`, `ChromaDB`), embeddings, Retrieval-Augmented Generation (`RAG`), or Large Language Model APIs.

- **Visual Layout Understanding:** Two-stage transfer-learned **ResNet-18** CNN classifies document page layout regions across 5 DocLayNet classes (`Paragraph / Text`, `Heading / Title`, `Table`, `Figure / Image`, `List / Structured Block`, plus `< 0.45` fallback), strictly separated from semantic reasoning.
- **Deterministic Symbolic Reasoning Core:** Rule-based sentence/clause extraction, order-independent entity/surname resolution, provenance-tracked Knowledge Graph construction, conflict detection, conflict-safe forward chaining (`R1`–`R6`), side-effect-free backward chaining, BFS multi-hop path discovery, heuristic certainty bounds, and safe abstention.

---

## 2. System Architecture & Key Features

- **Formats Supported:** `.txt`, `.docx` (paragraphs + structured tables with repeated header deduplication), `.pdf` (digital PyMuPDF reading order + scanned page fallback), and scanned images (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`).
- **OCR & Preprocessing (`app/ocr_extractor.py`, `app/ingestion.py`):** RapidOCR ONNX engine paired with projection skew estimation/deskewing, conditional denoising & CLAHE contrast enhancement, 20 px white quiet borders, evidence-aware Figure overrides, multi-column OCR table recovery, and `0.55` minimum OCR confidence gating.
- **Knowledge Representation & Inference (`app/knowledge_base.py`, `app/reasoning.py`):** Canonical entity IDs (`E0001..`), ambiguity quarantine, contradiction indices, conflict-safe inference blocking derived chains from conflicted premises, heuristic certainty bounds ($c_{\text{inf}} = 0.90 \cdot \min c_{\text{premise}}$), and incremental document deletion recomputation.
- **Web Platform & REST API (`app/main.py`, `frontend/`):** FastAPI backend serving an 8-screen web workspace (**Overview**, **Documents**, **Knowledge Base**, **Ask Questions**, **Reasoning Explorer**, **Visual Analysis**, **Evaluation**, **System Information**).

---

## 3. Repository Layout

```text
Symbolic_Document_QA_Project/
├── app/                     # Core Python backend modules (15 .py files, zero NLP/RAG)
├── frontend/                # HTML / CSS / Vanilla JS 8-screen web workspace
├── models/                  # Trained 5-class ResNet-18 weights + config JSON
├── data/                    # Samples, Phase 1 dataset, & Phase 2 600-QA DEV/Frozen benchmark + manifests
├── scripts/                 # Dataset, training, inference, audit & Phase 6.1–6.4 evaluation scripts
├── tests/                   # Automated unittest suite (93 tests total)
├── docs/                    # Architecture, Phase 1–6.4 reports, IEEE LaTeX/BibTeX & PNG figures
├── requirements.txt         # Pinned minimum dependency versions
└── README.md
```

*Note on Large Dataset Artifacts:* Annotated visual training/evaluation crop directories under `data/doclaynet_regions/` and `data/expanded_visual_dataset/` (derived from IBM DocLayNet & PubLayNet under `CDLA-Permissive-1.0`) contain manifests in the submission archive while bulk redundant training image crop folders are excluded from `FINAL_PROJECT_SUBMISSION.zip` to keep the package lightweight; all scripts (`scripts/prepare_doclaynet_dataset.py`, etc.) and dataset licenses remain documented in `docs/PHASE2_DATASET_INVENTORY_AND_LICENCES.md`.

---

## 4. Installation, Execution & Testing

### Installation (Python 3.10+, Verified on Python 3.14 CPU)
```bash
cd Symbolic_Document_QA_Project
pip install -r requirements.txt
```
*(Optional CUDA GPU support: install CUDA-enabled `torch` & `torchvision` matching your local NVIDIA driver; see `docs/DATASET_AND_CUDA_GUIDE.md`. Note: CUDA execution remains untested on live GPU hardware.)*

### Run Web Interface
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8097
```
Navigate to `http://127.0.0.1:8097`. See [`docs/FINAL_DEMONSTRATION_GUIDE.md`](../docs/FINAL_DEMONSTRATION_GUIDE.md) for the step-by-step live walkthrough.

### Run CLI
```bash
python -m app.cli --file data/sample_university_profile.txt --question "Where is Aster University located?"
```

### Run Complete Automated Test Suite (93 Tests)
```bash
python -m unittest discover -s tests -v
```

### Run Evaluation & Smoke Scripts
```bash
python scripts/evaluate_phase6_3.py       # Full Phase 6.3 evaluation, determinism & integration traces
python scripts/verify_phase6_4_smoke.py   # Live Uvicorn HTTP startup & 9-point API/workflow smoke tests
```

---

## 5. Summary of Verified Results & Limitations

- **Automated Tests:** **`93 / 93` passing (`OK`)** (`78` Phase 1–6.1 + `10` Phase 6.2 + `5` Phase 6.3 end-to-end integration tests).
- **Live Server Smoke Verification:** **`9 / 9` passing** over HTTP on live Uvicorn (`TXT`, `DOCX` repeated-header table, `PDF`, scanned 3-column OCR `PNG`, multi-hop, unanswerable abstention, multi-doc conflict, deletion cleanup, HTTP 400/404 errors).
- **Phase 1 Fixed Suite (`20`):** **`20 / 20`** (`100%`) digital; **`16 / 20` (`80.0%`)** scanned OCR (`CER 0.2643 -> 0.0755`, `WER 0.2817 -> 0.0753`, `F1 0.7368 -> 0.8780` after Phase 3).
- **ResNet-18 Held-Out Visual Test (`154` DocLayNet crops):** **`85.71%`** accuracy, **`0.8697`** macro-F1 (`Table = 1.000`, `Figure = 1.000`), `43.60 ms/crop` on CPU.
- **DEV Corpus (`360` questions):** Scoped **`298 / 360` (`82.78%`)**, Global **`294 / 360` (`81.67%`)**, Strict Normalized Gold Direct **`169 / 212` (`79.72%`)**, Predicate-Family **`173 / 212` (`81.60%`)**, Conflicted Inferred **`2 -> 0`**, Internal Stratified Audited Precision **`106 / 107` (`99.07%`, Wilson 95% CI `[0.9490, 0.9983]`)**, Two-Run Determinism **`10/10 Exact`**.
- **Historical Frozen Holdout (`240` questions, locked single run):** Scoped **`152 / 240` (`63.33%`)**, Global **`147 / 240` (`61.25%`)**, **`0 / 240` unsupported answers**.
- **Key Disclosed Limitations:** Confidence scores are uncalibrated heuristics; active ResNet-18 checkpoint is 5-class; CUDA is untested (`CPU` only); third-party blind evaluation is `NOT INDEPENDENTLY MEASURED`; `V2-DEV-0253` benchmark annotation conflict is preserved untouched; live interactive browser JS clicking was not automated via Playwright in Phase 6.4 (FastAPI + static asset HTTP checks verified via Uvicorn).

---

## 6. Academic Citation

> Shivam Gupta (25ETAI410138), *"A Deterministic Knowledge Graph-Based Framework for Document Question Answering Using Visual Layout Analysis and Symbolic Reasoning,"* B.Tech. AI Project Report, Faculty of Engineering & Technology, Ramaiah University of Applied Sciences, Bengaluru, India, 2026. (`docs/FINAL_IEEE_PAPER.tex`)
