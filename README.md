# AI-Based Document Question Answering System Using Hybrid Symbolic Reasoning and Visual Document Understanding

An explainable, research-oriented Document Intelligence platform combining **ResNet-18 visual document layout classification** (with automatic CUDA/CPU detection), **RapidOCR** for scanned pages, **deterministic rule-based triple extraction**, **Knowledge Graph construction**, **forward and backward chaining**, and **BFS multi-hop graph traversal**.

> **Assignment Compliance:** Strictly **no NLP pipelines**, **no transformer language models for QA**, **no word/sentence embeddings**, **no vector databases**, **no RAG**, and **no external generative AI APIs** are used anywhere in the system. ResNet-18 performs visual document region classification only.

---

## Project Structure

```text
Symbolic_Document_QA_Project/
├── app/
│   ├── __init__.py
│   ├── models.py                       # Typed dataclasses for Segments, Facts, Rules, Conflicts, Answers
│   ├── visual_document_classifier.py   # ResNet-18 transfer learning model, OpenCV region segmentation, CUDA/CPU
│   ├── ocr_extractor.py                # Modular RapidOCR ONNX wrapper for scanned PDFs and images
│   ├── ingestion.py                    # TXT, DOCX, PDF, and PNG/JPG/BMP/TIFF ingestion + provenance
│   ├── extractor.py                    # 11 priority-ordered regex rules covering 9 semantic predicates
│   ├── knowledge_base.py               # Labeled multigraph KB, deduplication, conflict guard, JSON export
│   ├── reasoning.py                    # Forward chaining (R1-R5), backward chaining, BFS traversal
│   ├── question_processor.py           # 15 deterministic question templates & ambiguity detector
│   ├── answer_generator.py             # Grounded template answers, trace formatting & safe abstention
│   ├── pipeline.py                     # Multi-document coordinator, deletion, and Reasoning Explorer
│   ├── evaluation.py                   # Experiments A (Baseline), B (ResNet-18), and C (Integrated)
│   ├── main.py                         # FastAPI backend (existing + visual/device/multi-doc APIs)
│   └── cli.py                          # Command-line interface
├── scripts/
│   ├── prepare_doclaynet_dataset.py    # Leak-free DocLayNet region crop builder (CDLA-Permissive-1.0)
│   ├── train_resnet18.py               # Two-stage ResNet-18 transfer learning & held-out evaluation
│   └── infer_visual.py                 # Standalone CLI visual region classifier
├── models/
│   ├── resnet18_doclaynet.pt           # Trained ResNet-18 checkpoint (5 classes)
│   └── resnet18_config.json            # Reproducible training & test evaluation config
├── data/
│   ├── sample_university_profile.txt
│   ├── sample_conflict_doc.txt
│   ├── evaluation_dataset.json
│   └── doclaynet_regions/              # Leak-free train (900), val (161), test (154) region crops + manifest.json
├── frontend/
│   ├── index.html                      # Redesigned 8-page Document Intelligence workspace
│   ├── styles.css
│   └── app.js
├── tests/
│   └── test_symbolic_qa.py             # 23 automated regression, visual, OCR, and API tests
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ALGORITHMS.md
│   ├── DATASET_AND_CUDA_GUIDE.md
│   ├── EXPERIMENT_B_RESNET18.json
│   ├── EVALUATION_RESULTS.json
│   ├── SAMPLE_KNOWLEDGE_BASE.json
│   ├── Symbolic_Document_QA_IEEE_Report.pdf
│   ├── diagrams/
│   └── screenshots/                    # Verified screenshots of all 8 UI workspaces
├── Symbolic_Document_QA_IEEE_Report.docx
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
2. **CUDA Support (Optional NVIDIA GPU):** `app/visual_document_classifier.py` automatically selects `cuda:0` if `torch.cuda.is_available()` and a runtime probe succeeds, falling back cleanly to `cpu`. On systems with an NVIDIA GPU, install CUDA-enabled PyTorch (see [DATASET_AND_CUDA_GUIDE.md](docs/DATASET_AND_CUDA_GUIDE.md)):
   ```bash
   pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```

---

## ResNet-18 Dataset, Training & Visual Inference

- **Dataset:** Real annotated layout blocks cropped from IBM DocLayNet (`pierreguillou/DocLayNet-small`, License: `CDLA-Permissive-1.0`), mapped to 5 visual layout classes (`Paragraph / Text`, `Heading / Title`, `Table`, `Figure / Image`, `List / Structured Block`) with `Other / Unknown` fallback when confidence `< 0.45`.
- **Leak-Free Splits:** `train = 900`, `val = 161`, `test = 154` (zero `original_filename` or `page_hash` overlap across splits; verified in `data/doclaynet_regions/manifest.json`).

```bash
# Prepare dataset crops from DocLayNet-small
python scripts/prepare_doclaynet_dataset.py

# Train ResNet-18 (Stage 1: frozen backbone; Stage 2: layer4 + fc fine-tuning)
python -u scripts/train_resnet18.py

# Standalone visual classification inference
python scripts/infer_visual.py --image docs/sample_university_scanned.png --segment-regions
```

---

## Running the Platform, CLI, and Automated Tests

### Web Interface (8 Workspaces)
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8091
```
Open `http://127.0.0.1:8091` to access **Overview**, **Documents**, **Knowledge Base** (Table + Graph), **Ask Questions**, **Reasoning Explorer**, **Visual Analysis**, **Evaluation**, and **System Information**.

### CLI & Automated Tests
```bash
# Ask a question via CLI
python -m app.cli --file data/sample_university_profile.txt --question "Which equipment is used by the laboratory belonging to Aster University?"

# Run full regression + visual/OCR/API test suite (23 tests)
python -m unittest discover -s tests -v
```

---

## Executed Experimental Results (No Fabricated Metrics)

- **Experiment A (Baseline Symbolic QA, Digital Text):** `22/22` extracted triples (`F1 = 1.000`), `20/20` QA accuracy (`100.0%`), `3/3` multi-hop (`100.0%`), `5/5` abstention (`100.0%`).
- **Experiment B (ResNet-18 Held-Out Test Split, 154 unseen DocLayNet crops):** `85.71%` accuracy, `0.8707` macro precision, `0.8859` macro recall, `0.8697` macro F1 (`Figure/Image F1 = 1.000`, `Table F1 = 1.000`), `43.601 ms` single-image latency on `cpu`.
- **Experiment C (Integrated Visual + OCR + Symbolic QA on Scanned Page PNG):** Baseline without OCR/Visual fails (`0` facts extracted). Integrated pipeline classifies `6` layout regions via ResNet-18 (`362.45 ms` total), excludes the `Figure / Image` region, extracts OCR text via RapidOCR, achieves `0.7368` extraction F1 (`TP=14, FP=2, FN=8`) and `55.0%` (`11/20`) overall QA accuracy with `100.0%` (`5/5`) safe abstention and `100.0%` QA precision.
