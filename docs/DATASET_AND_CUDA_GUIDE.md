# Dataset Preparation & CUDA / CPU Setup Guide

## 1. Visual Document Layout Dataset (`DocLayNet-small`)

- **Source:** IBM DocLayNet (Pfitzmann et al., KDD 2022), mirrored on Hugging Face as [`pierreguillou/DocLayNet-small`](https://huggingface.co/datasets/pierreguillou/DocLayNet-small) (`refs/convert/parquet`).
- **License:** `CDLA-Permissive-1.0` (Community Data License Agreement – Permissive, Version 1.0).
- **Selected Visual Classes (5 Target Layout Classes + 1 Low-Confidence Fallback):**
  1. `Paragraph / Text` ← DocLayNet class `9` (`Text`)
  2. `Heading / Title` ← DocLayNet classes `7` (`Section-header`) and `10` (`Title`)
  3. `Table` ← DocLayNet class `8` (`Table`)
  4. `Figure / Image` ← DocLayNet class `6` (`Picture`)
  5. `List / Structured Block` ← DocLayNet class `3` (`List-item`)
  6. `Other / Unknown` ← Deterministic runtime fallback whenever ResNet-18 softmax confidence `< 0.45`

### Zero-Leakage Split Preparation
`scripts/prepare_doclaynet_dataset.py` uses DocLayNet's official document-disjoint `test`, `validation`, and `train` splits and tracks both `page_hash` and `original_filename` globally across splits, plus deduplicates cropped region PNGs by MD5 hash:

```bash
python scripts/prepare_doclaynet_dataset.py
```

Outputs `data/doclaynet_regions/{train,val,test}/<ClassName>/*.png` and `data/doclaynet_regions/manifest.json` (`leak_free: true`, 0 document overlap between splits: `train=900`, `val=161`, `test=154`).

---

## 2. PyTorch Environment: CUDA vs. CPU Setup

### Automatic Runtime Selection
`app/visual_document_classifier.py` calls `detect_compute_device()` on startup:
1. Checks `torch.cuda.is_available()`.
2. If `True`, probes `cuda:<idx>` with a small tensor operation and records `torch.cuda.get_device_name(idx)`.
3. If `False` (or if the CUDA runtime probe fails), falls back cleanly to `cpu` and logs the active device.

### Installing CPU-Only PyTorch (Default / No NVIDIA GPU)
```bash
pip install -r requirements.txt
```

### Installing CUDA-Enabled PyTorch (NVIDIA GPU Workstations)
If running on a machine with a compatible NVIDIA GPU and NVIDIA driver (`nvidia-smi` succeeds):

```bash
# Example for CUDA 12.4
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Verify CUDA availability before training:
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 3. Reproducible Training & Inference Commands

```bash
# 1. Prepare leak-free DocLayNet layout crops
python scripts/prepare_doclaynet_dataset.py

# 2. Two-stage ResNet-18 transfer learning (Stage 1: frozen backbone; Stage 2: layer4 + fc)
python -u scripts/train_resnet18.py

# 3. Standalone visual classification inference on a page or region image
python scripts/infer_visual.py --image docs/sample_university_scanned.png --segment-regions
```

---

## 4. Phase 2 Expanded Datasets & Verification Commands (Project Omega)

No Phase 3 model retraining is included below (Phase 2 covers datasets and validation only).

### A. Visual Layout Dataset v2 (`6,851` crops, `9` DocLayNet classes + `5`-class PubLayNet cross-domain)
Requires Hugging Face dataset parquet shards (automatically cached under `~/.cache/huggingface/hub/`).
```bash
python -u scripts/prepare_visual_layout_v2.py
```
Generates `data/visual_layout_v2/{train,val,test}/<Class>/`, `data/visual_layout_v2/publaynet_cross_domain/<Class>/`, and `data/visual_layout_v2/manifest.json` (`leak_free: true`).

### B. Expanded QA Benchmark v2 (`26` documents, `600` questions: `510` non-synthetic + `90` structured synthetic)
```bash
# 1. Generate TXT/DOCX/PDF/PNG corpus + dev_questions.json (360) + frozen_test_questions.json (240)
python scripts/build_expanded_qa_benchmark.py

# 2. Verify verbatim supporting_sentences, format checks, zero cross-split leakage, and category quotas
python scripts/validate_expanded_qa_benchmark.py
```

### C. Existing Regression Suite (Preserved v1 Compatibility)
```bash
python -m unittest discover -s tests -v
```
