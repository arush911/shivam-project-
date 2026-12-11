"""Reproducible ResNet-18 Transfer Learning Training & Held-Out Evaluation Script.

Trains a document region classifier on `data/doclaynet_regions` (IBM DocLayNet-small,
CDLA-Permissive-1.0) using a two-stage transfer learning protocol:
  Stage 1: Freeze pretrained ResNet-18 backbone; train custom classification head.
  Stage 2: Unfreeze final residual block (`layer4`) + head for low-LR fine-tuning.

Evaluates the best validation checkpoint on the strictly held-out `test` split and
saves weights (`models/resnet18_doclaynet.pt`), config (`models/resnet18_config.json`),
and Experiment B metrics (`docs/EXPERIMENT_B_RESNET18.json`).
"""

from __future__ import annotations

import os
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.visual_document_classifier import (
    CLASS_DISPLAY_MAP,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CONFIG_PATH,
    build_resnet18_model,
    detect_compute_device,
    get_eval_transform,
)

DATASET_DIR = PROJECT_ROOT / "data" / "doclaynet_regions"
EVAL_OUTPUT_PATH = PROJECT_ROOT / "docs" / "EXPERIMENT_B_RESNET18.json"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
) -> Dict[str, object]:
    """Compute confusion matrix, accuracy, and per-class/macro Precision, Recall, F1."""
    k = len(class_names)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class: Dict[str, Dict[str, float]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    for idx, cname in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        "macro_recall": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_labels": class_names,
        "total_samples": total,
    }


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
) -> Tuple[Dict[str, object], float]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    total_infer_s = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize()
            logits = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_infer_s += time.perf_counter() - t0
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    metrics = compute_classification_metrics(y_true, y_pred, class_names)
    avg_ms = (total_infer_s * 1000.0 / len(y_true)) if y_true else 0.0
    return metrics, round(avg_ms, 3)


def main() -> None:
    set_seed(42)
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    if not (DATASET_DIR / "train").exists() or not (DATASET_DIR / "test").exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {DATASET_DIR}. Run scripts/prepare_doclaynet_dataset.py first."
        )

    device_info = detect_compute_device()
    device = torch.device(device_info["device"])
    print("Selected compute device:", device_info)

    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = get_eval_transform()

    train_ds = datasets.ImageFolder(DATASET_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATASET_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATASET_DIR / "test", transform=eval_tf)

    class_keys = train_ds.classes
    class_names = [CLASS_DISPLAY_MAP.get(k, k) for k in class_keys]
    print("Classes:", class_keys)
    print(f"Split sizes -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    # Compute inverse-frequency class weights for balanced training
    counts = Counter(train_ds.targets)
    total_train = len(train_ds)
    weights = torch.tensor(
        [total_train / (len(class_keys) * max(1, counts[i])) for i in range(len(class_keys))],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)

    batch_size = 32
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model, weights_desc = build_resnet18_model(len(class_keys), use_imagenet_weights=True)
    model.to(device)

    history: List[Dict[str, object]] = []
    best_val_f1 = -1.0
    best_state: Dict[str, torch.Tensor] | None = None
    best_epoch = 0

    t_train_start = time.perf_counter()

    # --- Stage 1: Freeze entire backbone, train classification head ---
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    stage1_epochs = 3
    for epoch in range(1, stage1_epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * images.size(0)

        train_loss = running_loss / max(1, len(train_ds))
        val_metrics, _ = evaluate_loader(model, val_loader, device, class_names)
        history.append(
            {
                "epoch": epoch,
                "stage": "1_head_only",
                "train_loss": round(train_loss, 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        print(
            f"[Stage 1][Epoch {epoch}/{stage1_epochs}] loss={train_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )
        if float(val_metrics["macro_f1"]) > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    # --- Stage 2: Unfreeze layer4 + head for fine-tuning ---
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("layer4.") or name.startswith("fc.")

    stage2_epochs = 3
    optimizer2 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=1.5e-4, weight_decay=1e-4
    )
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=stage2_epochs)

    for s2_ep in range(1, stage2_epochs + 1):
        epoch = stage1_epochs + s2_ep
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer2.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer2.step()
            running_loss += float(loss.item()) * images.size(0)
        scheduler2.step()

        train_loss = running_loss / max(1, len(train_ds))
        val_metrics, _ = evaluate_loader(model, val_loader, device, class_names)
        history.append(
            {
                "epoch": epoch,
                "stage": "2_layer4_and_head",
                "train_loss": round(train_loss, 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        print(
            f"[Stage 2][Epoch {epoch}/{stage1_epochs + stage2_epochs}] loss={train_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )
        if float(val_metrics["macro_f1"]) >= best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    train_duration_s = round(time.perf_counter() - t_train_start, 2)

    # Restore best checkpoint & evaluate on held-out test set
    assert best_state is not None
    model.load_state_dict(best_state)
    test_metrics, avg_infer_ms = evaluate_loader(model, test_loader, device, class_names)

    # Measure single-image cold-warmed latency (batch=1) on active device
    dummy_sample, _ = test_ds[0]
    batch1 = dummy_sample.unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(3):
            _ = model(batch1)
        latencies: List[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize()
            _ = model(batch1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
    single_image_ms = round(float(np.mean(latencies)), 3)

    DEFAULT_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "class_keys": class_keys,
            "class_names": class_names,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_f1,
        },
        DEFAULT_CHECKPOINT_PATH,
    )

    config_payload = {
        "architecture": "ResNet-18",
        "pretrained_source": weights_desc,
        "dataset": "IBM DocLayNet (pierreguillou/DocLayNet-small, CDLA-Permissive-1.0)",
        "class_keys": class_keys,
        "class_names": class_names,
        "seed": 42,
        "stage1_frozen_epochs": stage1_epochs,
        "stage2_finetune_epochs": stage2_epochs,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "training_duration_s": train_duration_s,
        "device_trained": device_info,
        "test_metrics": test_metrics,
        "batch_avg_inference_ms": avg_infer_ms,
        "single_image_inference_ms": single_image_ms,
    }
    DEFAULT_CONFIG_PATH.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    exp_b_report = {
        "experiment": "Experiment B — ResNet-18 Document Layout Classification (Held-Out Test Split)",
        "config": config_payload,
        "training_history": history,
        "test_metrics": test_metrics,
        "single_image_inference_ms": single_image_ms,
        "batch_avg_inference_ms": avg_infer_ms,
    }
    EVAL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_OUTPUT_PATH.write_text(json.dumps(exp_b_report, indent=2), encoding="utf-8")

    print("\n--- HELD-OUT TEST RESULTS ---")
    print(json.dumps(test_metrics, indent=2))
    print(f"Single-image inference latency ({device_info['device']}): {single_image_ms} ms")
    print(f"Saved checkpoint to: {DEFAULT_CHECKPOINT_PATH}")
    print(f"Saved Experiment B results to: {EVAL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
