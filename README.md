# AI-Based Document Question Answering System Using Hybrid Symbolic Reasoning, Visual Layout Understanding & Evidence Retrieval

An explainable, deterministic Document Intelligence platform combining **ResNet-18 visual document layout classification** (with automatic CUDA/CPU detection), **RapidOCR** for scanned pages, **deterministic Knowledge Graph reasoning (`Path A`)**, and a **Parallel Original Evidence Repository with Scoped BM25 & Extractive QA (`Path B`)**, arbitrated through a **5-tier provenance-preserving Evidence Arbitrator** and presented through an **8-workspace Light/Dark Mode web UI**.

> **Assignment Compliance:** Strictly **no NLP pipelines (`spaCy`, `NLTK`, `Transformers`)**, **no word/sentence embeddings**, **no vector databases (`FAISS`, `ChromaDB`)**, **no RAG**, and **no external generative AI / LLM APIs** are used anywhere in the system. ResNet-18 performs visual document region classification only.

---

## Project Structure

```text
Symbolic_Document_QA_Project/
├── app/
│   ├── __init__.py
│   ├── models.py                       # Typed dataclasses for Segments, Facts, EvidenceUnits, Rules, Conflicts, Answers
│   ├── visual_document_classifier.py   # ResNet-18 transfer learning model, OpenCV region segmentation, CUDA/CPU
│   ├── ocr_extractor.py                # RapidOCR ONNX + skew deskewing, quiet padding, ink-band CRNN recovery
│   ├── ingestion.py                    # TXT, DOCX, PDF, and PNG/JPG/BMP/TIFF ingestion + provenance
│   ├── evidence_repository.py          # Parallel lossless EvidenceRepository (sentences, KVs, lists, table rows)
│   ├── lexical_search.py               # DeterministicQuestionAnalyzer + Scoped BM25 LexicalEvidenceIndex
│   ├── extractive_qa.py                # Same-unit coherence-gated ExtractiveEvidenceAnswerer (Path B)
│   ├── answer_arbitrator.py            # 5-tier AnswerArbitrator & cross-path discrepancy detection
│   ├── extractor.py                    # 46 deterministic extraction grammar rules across 73 predicates
│   ├── predicate_registry.py           # Canonical predicate normalizer & asymmetry partitioner
│   ├── knowledge_base.py               # Canonical entity KG, conflict quarantine, incremental deletion
│   ├── reasoning.py                    # Forward chaining (R1-R5), backward chaining, BFS multi-hop traversal
│   ├── question_processor.py           # 20 deterministic symbolic question templates & ambiguity detector
│   ├── answer_generator.py             # Grounded template answers, trace formatting & safe abstention
│   ├── pipeline.py                     # Dual-path document & QA coordinator, evidence inspection & deletion
│   ├── evaluation.py                   # Systematic benchmark & diagnostic evaluation helpers
│   ├── main.py                         # FastAPI backend (/api/upload, /api/ask, /api/evidence, /api/search, /api/kb, ...)
│   └── cli.py                          # Command-line interface
├── frontend/                           # 8-workspace web interface + persistent Light / Dark Mode theme switcher
├── models/
│   ├── resnet18_doclaynet.pt           # Trained 5-class ResNet-18 checkpoint
│   └── resnet18_config.json            # Reproducible training & test evaluation config
├── data/                               # Samples, manifests, Phase 1–2 & Reframe R4 DEV/Frozen benchmarks
├── scripts/                            # Dataset prep, training, evaluation, smoke & IEEE figure generators
├── tests/                              # 10 unittest suites (133 passing tests total)
├── docs/                               # Architecture, Phase 1–6.4 & Reframe reports, IEEE LaTeX/BibTeX, Viva Guide, 4 PNG figures
├── submission/                         # IEEE_PAPER_OVERLEAF.zip, FINAL_PROJECT_SUBMISSION.zip & README.md
├── requirements.txt
└── README.md
```

---

## Installation & Environment Setup (CPU / CUDA)

1. Install Python 3.10+ dependencies:
   ```bash
   cd Symbolic_Document_QA_Project
   pip install -r requirements.txt
   ```
2. **CUDA Support (Optional NVIDIA GPU):** `app/visual_document_classifier.py` selects `cuda:0` if available and a runtime probe succeeds, falling back cleanly to `cpu`. *(Note: Verified benchmarks ran on Windows Python 3.14 CPU; CUDA execution remains untested on live GPU hardware.)*

---

## Running the Platform, CLI, and Automated Tests

### Web Interface (8 Workspaces, Light / Dark Mode)
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8097
```
Open `http://127.0.0.1:8097` to access **Overview**, **Documents**, **Knowledge Base** (Table + Interactive SVG Graph), **Ask Questions**, **Reasoning Explorer**, **Visual Analysis**, **Evaluation**, and **System Information**. Switch Light / Dark Mode anytime via the top-right header pill. See [`docs/FINAL_DEMONSTRATION_GUIDE.md`](docs/FINAL_DEMONSTRATION_GUIDE.md) and [`docs/PROFESSOR_EXPLANATION_GUIDE.md`](docs/PROFESSOR_EXPLANATION_GUIDE.md).

### CLI, Automated Tests & Reframe Evaluation
```bash
# Ask a question via CLI
python -m app.cli --file data/sample_university_profile.txt --question "Which equipment is used by the laboratory belonging to Aster University?"

# Run complete 133-test automated regression suite across 10 test suites
python -m unittest discover -s tests -p "test_*.py" -v

# Run Reframe R4 dual-path DEV vs. Frozen Holdout evaluation
python scripts/evaluate_reframe.py
```

---

## Authoritative Verification & Empirical Results

- **Automated Tests:** **`133 / 133` passing (`OK`)** across `10` `tests/test_*.py` modules (`0` failures, `0` skipped).
- **Reframe DEV (`N=16`, unseen `dev_fellowship.docx` & `dev_lab_network.txt`):** Dual-Path Hybrid accuracy **`93.75%`** (vs.\ `56.25%` Path A KG-only, **`+37.50 pp`**), Retrieval Recall@5 **`100.00%`**, Evidence Validity **`100%`**, Unsupported Answer Rate **`0.00%`**, Mean QA Latency **`2.73 ms`**.
- **Reframe Frozen Holdout (`N=16`, unseen `holdout_hospital.pdf`, `holdout_grant.docx`, `holdout_scan.png`):** Dual-Path Hybrid accuracy **`81.25%`** (vs.\ `50.00%` Path A KG-only, **`+31.25 pp`**), Retrieval Recall@5 **`92.31%`**, Evidence Validity **`100%`**, Abstention Recall **`100%`**, Unsupported Answer Rate **`0.00%`**, Mean QA Latency **`2.40 ms`**.
- **ResNet-18 Visual Layout Held-Out Test (`154` DocLayNet crops, CPU):** **`85.71%`** accuracy, **`0.8697`** macro-F1 (`Figure / Image = 1.000`, `Table = 1.000`, `43.60 ms/crop`).
- **IEEE Manuscript & Submission Bundles:** Updated `IEEEtran` LaTeX source ([`docs/FINAL_IEEE_PAPER.tex`](docs/FINAL_IEEE_PAPER.tex)), BibTeX ([`docs/FINAL_IEEE_REFERENCES.bib`](docs/FINAL_IEEE_REFERENCES.bib)), and 4 inspected 300 DPI PNG figures are packaged in `submission/IEEE_PAPER_OVERLEAF.zip` for Overleaf compilation (local TeX not installed) and `submission/FINAL_PROJECT_SUBMISSION.zip`.
