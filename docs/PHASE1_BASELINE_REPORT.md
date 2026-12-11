# Phase 1 Baseline Report (Frozen Reference Checkpoint)

**Git Checkpoint Tag:** `phase-1-baseline` (`d2f91f8`)  
**Date:** 2026-12-11  
**Compute Environment:** Python 3.14.3, PyTorch `2.15.0+cpu`, CPU execution (`CUDA unavailable` on local Intel Iris Xe workstation)

---

## 1. Preserved Baseline Artifacts
- Source modules: `app/*.py`, `scripts/*.py`, `frontend/*`, `tests/test_symbolic_qa.py`
- Baseline ResNet-18 checkpoint: `models/resnet18_doclaynet.pt` (`44,793,099` bytes) + `models/resnet18_config.json`
- Baseline visual layout dataset: `data/doclaynet_regions/` (`1,215` crops: `900` train / `161` val / `154` test; 5 classes)
- Baseline symbolic QA dataset: `data/evaluation_dataset.json` (`20` questions, `22` gold triples, `data/sample_university_profile.txt`)
- Baseline reports: `docs/EVALUATION_RESULTS.json`, `docs/EXPERIMENT_B_RESNET18.json`, `docs/SAMPLE_KNOWLEDGE_BASE.json`, `Symbolic_Document_QA_IEEE_Report.docx`, `docs/Symbolic_Document_QA_IEEE_Report.pdf`

## 2. Recorded Phase 1 Baseline Metrics

| Benchmark / Component | Metric | Baseline Value | Notes |
|---|---|---|---|
| **Automated Suite** (`unittest`) | Tests Passed | `23 / 23` (`44.83 s`) | Zero prohibited NLP/RAG imports |
| **Experiment A** (Digital `.txt`, 20-Q) | Extraction P / R / F1 | `1.000 / 1.000 / 1.000` (`22/22`) | Controlled declarative syntax only |
| **Experiment A** (Digital `.txt`, 20-Q) | QA Accuracy / Multi-Hop / Abstention | `100.0%` (`20/20`) / `100.0%` (`3/3`) / `100.0%` (`5/5`) | `100.0%` evidence validity |
| **Experiment B** (ResNet-18, `n=154` test) | Accuracy / Macro-P / Macro-R / Macro-F1 | `0.8571` / `0.8707` / `0.8859` / `0.8697` | `43.601 ms/img` CPU latency |
| **Experiment B** (Per-Class F1) | Fig / Table / List / Para / Heading | `1.000` / `1.000` / `0.8056` / `0.7792` / `0.7636` | Major confusion between Heading, List, and Paragraph |
| **Experiment C** (Scanned `.png`, No OCR) | Extracted Facts / QA Accuracy | `0` / `0.0%` | Fails without OCR/Vision |
| **Experiment C** (Scanned `.png`, ResNet+OCR) | OCR CER / WER | `0.2643` / `0.2817` | Tight `4px` crop padding clipped lines |
| **Experiment C** (Scanned `.png`, ResNet+OCR) | Extraction P / R / F1 | `0.8750` / `0.6364` / `0.7368` (`TP=14, FP=2, FN=8`) | `31.4 s` standalone / `26.8 s` eval ingest |
| **Experiment C** (Scanned `.png`, ResNet+OCR) | QA Accuracy / Abstention / QA Prec | `55.0%` (`11/20`) / `100.0%` (`5/5`) / `1.000` | Zero hallucination under OCR loss |
