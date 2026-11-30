"""
Training and Evaluation Pipeline for the Four Canonical Architectures.

Four Experiments:
1. one_head_baseline (1 learned head)
2. one_head_masked   (1 learned + 1 EXTRA mask-guided head)
3. two_head_baseline (2 learned heads)
4. two_head_masked   (2 learned + 1 EXTRA mask-guided head)

Strict Experimental Control:
- Same dataset split: 70% train (5,173), 15% val (1,108), 15% test (1,109), seed=42
- Same CNN classifier: Conv(128,64)->BN->ReLU -> Conv(64,32)->BN->ReLU -> AvgPool -> Linear(32,2)
- Same optimizer: AdamW(lr=1e-4, weight_decay=1e-4) with CosineAnnealingLR
- Same batch size: 64, epochs: 10
- Protocol:
    * Masked models: GT trimap during training
    * Primary test: uniform mask (real deployment inference)
    * Diagnostic test: GT trimap oracle (upper-bound diagnostic)
    * Baseline models: no mask
"""
from __future__ import annotations

import csv
import functools
import json
import os
import sys
import time
from typing import Dict, List, Tuple

print = functools.partial(print, flush=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from . import dataset as ds
from .explainability import generate_integrated_gradients
from .gradcam import generate_gradcam
from .model import (
    ViTWithCNNClassifier,
    build_vit_model,
    get_architecture_summary,
    one_head_baseline,
    one_head_masked,
    two_head_baseline,
    two_head_masked,
)


def train_single_model(
    model: ViTWithCNNClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    log_fn=print,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    is_masked = model.num_mask_heads > 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for imgs, _, masks, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            if is_masked:
                logits = model(imgs, mask=masks.to(device))
            else:
                logits = model(imgs)

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            bs = imgs.size(0)
            running_loss += loss.item() * bs
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += bs

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, _, masks, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                if is_masked:
                    # Validate under primary deployment condition: uniform mask
                    uniform_mask = torch.ones_like(masks) / masks.size(1)
                    logits = model(imgs, mask=uniform_mask.to(device))
                else:
                    logits = model(imgs)

                v_loss += criterion(logits, labels).item() * imgs.size(0)
                v_correct += (logits.argmax(dim=1) == labels).sum().item()
                v_total += imgs.size(0)

        val_loss = v_loss / v_total
        val_acc = v_correct / v_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        log_fn(
            f"  [{model.arch_name}] Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}",
            flush=True,
        )

    return history


def compute_heatmap_metrics(
    heatmap: np.ndarray, gt_binary_mask: np.ndarray
) -> Tuple[float, float]:
    """
    Computes foreground ratio and IoU between an explanation heatmap and GT binary mask.
    heatmap: (H, W) in [0, 1]
    gt_binary_mask: (H, W) in {0, 1}
    """
    fg_area = (gt_binary_mask > 0.5)
    fg_sum = float(heatmap[fg_area].sum())
    total_sum = float(heatmap.sum())
    fg_ratio = (fg_sum / total_sum) if total_sum > 1e-8 else 0.0

    # Binarize heatmap at mean/otsu-like threshold
    thresh = float(heatmap.mean())
    bin_cam = (heatmap >= thresh)

    intersection = float((bin_cam & fg_area).sum())
    union = float((bin_cam | fg_area).sum())
    iou = (intersection / union) if union > 0 else 0.0

    return fg_ratio, iou


@torch.no_grad()
def evaluate_model_classification(
    model: ViTWithCNNClassifier,
    test_loader: DataLoader,
    device: torch.device,
    mask_mode: str = "none",  # "none", "uniform", "gt_trimap"
) -> dict:
    model.eval()
    all_preds = []
    all_targets = []

    for imgs, _, masks, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        if mask_mode == "none":
            logits = model(imgs)
        elif mask_mode == "uniform":
            uniform_mask = torch.ones_like(masks) / masks.size(1)
            logits = model(imgs, mask=uniform_mask.to(device))
        elif mask_mode == "gt_trimap":
            logits = model(imgs, mask=masks.to(device))
        else:
            raise ValueError(f"Unknown mask_mode: {mask_mode}")

        preds = logits.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(labels.cpu().tolist())

    acc = float(accuracy_score(all_targets, all_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    prec_c, rec_c, f1_c, support = precision_recall_fscore_support(
        all_targets, all_preds, average=None, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1])
    return {
        "accuracy": acc,
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
        "precision_cat": float(prec_c[0]),
        "recall_cat": float(rec_c[0]),
        "f1_cat": float(f1_c[0]),
        "precision_dog": float(prec_c[1]),
        "recall_dog": float(rec_c[1]),
        "f1_dog": float(f1_c[1]),
        "support_cat": int(support[0]),
        "support_dog": int(support[1]),
        "confusion_matrix": cm.tolist(),
        "n_samples": len(all_targets),
    }


def evaluate_explanation_metrics(
    model: ViTWithCNNClassifier,
    test_triplets: List[Tuple[str, int, str]],
    device: torch.device,
    mask_mode: str = "none",
    max_samples: int = 100,
    img_size: int = 96,
    patch_size: int = 16,
) -> dict:
    """
    Evaluates Attention, POST-GradCAM, PRE-GradCAM, and Integrated Gradients
    over a representative subset of test images.
    """
    model.eval()
    transform = ds.JointTransform(img_size, patch_size, train=False)

    post_cam_fg, post_cam_iou = [], []
    pre_cam_fg, pre_cam_iou = [], []
    ig_fg, ig_iou = [], []
    attn_fg_list, attn_iou_list, attn_cos_list = [], [], []

    subset = test_triplets[:max_samples]

    for img_path, label, trimap_path in subset:
        from PIL import Image
        try:
            img = Image.open(img_path).convert("RGB")
            trimap = Image.open(trimap_path) if trimap_path and os.path.isfile(trimap_path) else None
        except Exception:
            continue

        img_t, _, mask_t = transform(img, trimap)
        img_b = img_t.unsqueeze(0).to(device)
        gt_mask_b = mask_t.unsqueeze(0).to(device)

        if trimap is not None:
            raw_trimap = np.array(trimap.resize((img_size, img_size), Image.NEAREST))
            gt_binary = (raw_trimap == 1).astype(float)
        else:
            gt_binary = np.zeros((img_size, img_size), dtype=float)

        if mask_mode == "uniform":
            eval_mask = torch.ones_like(gt_mask_b) / gt_mask_b.size(1)
        elif mask_mode == "gt_trimap":
            eval_mask = gt_mask_b
        else:
            eval_mask = None

        # 1. Forward pass to get predictions and attention
        model.zero_grad()
        with torch.no_grad():
            if eval_mask is not None:
                logits, attn = model(img_b, mask=eval_mask, return_attn=True)
            else:
                logits, attn = model(img_b, return_attn=True)

        pred_class = logits.argmax(dim=1).item()

        # Attention metrics (last encoder layer)
        if attn is not None:
            # Query-averaged attention across all queries
            attn_mean = attn[0].detach().mean(dim=0).mean(dim=0).reshape(6, 6) # (6, 6)
            attn_upsampled = F.interpolate(
                attn_mean.unsqueeze(0).unsqueeze(0), size=(img_size, img_size), mode="bilinear", align_corners=False
            )[0, 0].detach().cpu().numpy()
            a_fg, a_iou = compute_heatmap_metrics(attn_upsampled, gt_binary)
            attn_fg_list.append(a_fg)
            attn_iou_list.append(a_iou)

            cos_sim = F.cosine_similarity(
                attn_mean.flatten().unsqueeze(0), gt_mask_b, dim=1
            ).item()
            attn_cos_list.append(cos_sim)

        # 2. POST_ATTENTION_GRADCAM
        post_res = generate_gradcam(
            model, img_b, pred_class, device, condition=mask_mode,
            mask=eval_mask, method="post_attention"
        )
        p_fg, p_iou = compute_heatmap_metrics(post_res.heatmap, gt_binary)
        post_cam_fg.append(p_fg)
        post_cam_iou.append(p_iou)

        # 3. PRE_ATTENTION_GRADCAM
        pre_res = generate_gradcam(
            model, img_b, pred_class, device, condition=mask_mode,
            mask=eval_mask, method="pre_attention"
        )
        pr_fg, pr_iou = compute_heatmap_metrics(pre_res.heatmap, gt_binary)
        pre_cam_fg.append(pr_fg)
        pre_cam_iou.append(pr_iou)

        # 4. Integrated Gradients
        ig_res = generate_integrated_gradients(
            model, img_b, pred_class, device, condition=mask_mode,
            mask=eval_mask, steps=15, patch_size=patch_size
        )
        ig_f, ig_i = compute_heatmap_metrics(ig_res.heatmap, gt_binary)
        ig_fg.append(ig_f)
        ig_iou.append(ig_i)

    return {
        "n_explained": len(subset),
        "attention": {
            "foreground_ratio_mean": float(np.mean(attn_fg_list)) if attn_fg_list else 0.0,
            "iou_mean": float(np.mean(attn_iou_list)) if attn_iou_list else 0.0,
            "cosine_similarity_mean": float(np.mean(attn_cos_list)) if attn_cos_list else 0.0,
        },
        "post_attention_gradcam": {
            "foreground_ratio_mean": float(np.mean(post_cam_fg)),
            "iou_mean": float(np.mean(post_cam_iou)),
        },
        "pre_attention_gradcam": {
            "foreground_ratio_mean": float(np.mean(pre_cam_fg)),
            "iou_mean": float(np.mean(pre_cam_iou)),
        },
        "integrated_gradients": {
            "foreground_ratio_mean": float(np.mean(ig_fg)),
            "iou_mean": float(np.mean(ig_iou)),
        },
    }


def run_all_four_experiments(
    images_dir: str = "data/raw/images",
    trimaps_dir: str = "data/annotations/trimaps",
    epochs: int = 10,
    batch_size: int = 64,
    device: str = "cpu",
):
    dev = torch.device(device)
    print(f"\nStarting 4-Model Experiment Pipeline on {dev}...")

    # Data loading
    samples, report = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    print(report.summary())
    train_s, val_s, test_s = ds.stratified_split(samples, 0.70, 0.15, 0.15, seed=42)
    print(f"Dataset split: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}")

    print("Pre-caching dataset into RAM for high-speed training...")
    train_ds = ds.CachedPetsMaskDataset(train_s, 96, 16, train=True)
    val_ds = ds.CachedPetsMaskDataset(val_s, 96, 16, train=False)
    test_ds = ds.CachedPetsMaskDataset(test_s, 96, 16, train=False)
    print("Dataset successfully cached in RAM!")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model_configs = [
        ("one_head_baseline", one_head_baseline, False, "experiments/one_head_baseline", "results/one_head/baseline"),
        ("one_head_masked",   one_head_masked,   True,  "experiments/one_head_masked",   "results/one_head/masked"),
        ("two_head_baseline", two_head_baseline, False, "experiments/two_head_baseline", "results/two_head/baseline"),
        ("two_head_masked",   two_head_masked,   True,  "experiments/two_head_masked",   "results/two_head/masked"),
    ]

    master_results = []
    trained_models = {}

    for name, constructor, is_masked, exp_dir, res_dir in model_configs:
        print(f"\n{'='*70}\nEXPERIMENT: {name}\n{'='*70}")
        os.makedirs(f"{exp_dir}/checkpoints", exist_ok=True)
        os.makedirs(res_dir, exist_ok=True)
        ckpt_path = f"{exp_dir}/checkpoints/{name}.pt"

        model = constructor().to(dev)

        # Train model (or load if already trained)
        if os.path.isfile(ckpt_path):
            print(f"Loading existing trained checkpoint from {ckpt_path}...")
            model.load_state_dict(torch.load(ckpt_path, map_location=dev))
        else:
            t0 = time.time()
            print(f"Training {name} for {epochs} epochs...")
            history = train_single_model(model, train_loader, val_loader, dev, epochs=epochs)
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved checkpoint: {ckpt_path} (Training time: {time.time()-t0:.1f}s)")

            with open(f"{res_dir}/history.json", "w") as f:
                json.dump(history, f, indent=2)

        trained_models[name] = model

        # Evaluation conditions
        if not is_masked:
            # Baseline test
            print(f"Evaluating {name} on full test set (no mask)...")
            cls_metrics = evaluate_model_classification(model, test_loader, dev, mask_mode="none")
            print(f"  Classification: Acc={cls_metrics['accuracy']:.4f}, F1={cls_metrics['f1_macro']:.4f}")
            
            print(f"Evaluating explanations on test images...")
            exp_metrics = evaluate_explanation_metrics(model, test_s, dev, mask_mode="none")

            row = {
                "experiment": name,
                "architecture": name,
                "heads_total": model.total_heads,
                "learned_heads": model.num_learned_heads,
                "mask_heads": model.num_mask_heads,
                "condition": "baseline_test",
                "accuracy": cls_metrics["accuracy"],
                "precision_macro": cls_metrics["precision_macro"],
                "recall_macro": cls_metrics["recall_macro"],
                "f1_macro": cls_metrics["f1_macro"],
                "attention_fg_ratio": exp_metrics["attention"]["foreground_ratio_mean"],
                "attention_iou": exp_metrics["attention"]["iou_mean"],
                "attention_cosine": exp_metrics["attention"]["cosine_similarity_mean"],
                "post_gradcam_fg_ratio": exp_metrics["post_attention_gradcam"]["foreground_ratio_mean"],
                "post_gradcam_iou": exp_metrics["post_attention_gradcam"]["iou_mean"],
                "pre_gradcam_fg_ratio": exp_metrics["pre_attention_gradcam"]["foreground_ratio_mean"],
                "pre_gradcam_iou": exp_metrics["pre_attention_gradcam"]["iou_mean"],
                "ig_fg_ratio": exp_metrics["integrated_gradients"]["foreground_ratio_mean"],
                "ig_iou": exp_metrics["integrated_gradients"]["iou_mean"],
            }
            master_results.append(row)
            with open(f"{res_dir}/metrics.json", "w") as f:
                json.dump({"classification": cls_metrics, "explanations": exp_metrics}, f, indent=2)

        else:
            # Masked primary test: uniform mask
            print(f"Evaluating {name} - PRIMARY TEST (uniform mask)...")
            cls_uni = evaluate_model_classification(model, test_loader, dev, mask_mode="uniform")
            print(f"  Primary Test (Uniform): Acc={cls_uni['accuracy']:.4f}, F1={cls_uni['f1_macro']:.4f}")
            exp_uni = evaluate_explanation_metrics(model, test_s, dev, mask_mode="uniform")

            row_uni = {
                "experiment": name,
                "architecture": name,
                "heads_total": model.total_heads,
                "learned_heads": model.num_learned_heads,
                "mask_heads": model.num_mask_heads,
                "condition": "masked_uniform_test (PRIMARY)",
                "accuracy": cls_uni["accuracy"],
                "precision_macro": cls_uni["precision_macro"],
                "recall_macro": cls_uni["recall_macro"],
                "f1_macro": cls_uni["f1_macro"],
                "attention_fg_ratio": exp_uni["attention"]["foreground_ratio_mean"],
                "attention_iou": exp_uni["attention"]["iou_mean"],
                "attention_cosine": exp_uni["attention"]["cosine_similarity_mean"],
                "post_gradcam_fg_ratio": exp_uni["post_attention_gradcam"]["foreground_ratio_mean"],
                "post_gradcam_iou": exp_uni["post_attention_gradcam"]["iou_mean"],
                "pre_gradcam_fg_ratio": exp_uni["pre_attention_gradcam"]["foreground_ratio_mean"],
                "pre_gradcam_iou": exp_uni["pre_attention_gradcam"]["iou_mean"],
                "ig_fg_ratio": exp_uni["integrated_gradients"]["foreground_ratio_mean"],
                "ig_iou": exp_uni["integrated_gradients"]["iou_mean"],
            }
            master_results.append(row_uni)
            with open(f"{res_dir}/metrics_uniform.json", "w") as f:
                json.dump({"classification": cls_uni, "explanations": exp_uni}, f, indent=2)

            # Masked diagnostic test: GT trimap oracle
            print(f"Evaluating {name} - DIAGNOSTIC TEST (GT trimap oracle)...")
            cls_ora = evaluate_model_classification(model, test_loader, dev, mask_mode="gt_trimap")
            print(f"  Diagnostic Test (Oracle): Acc={cls_ora['accuracy']:.4f}, F1={cls_ora['f1_macro']:.4f}")
            exp_ora = evaluate_explanation_metrics(model, test_s, dev, mask_mode="gt_trimap")

            row_ora = {
                "experiment": name,
                "architecture": name,
                "heads_total": model.total_heads,
                "learned_heads": model.num_learned_heads,
                "mask_heads": model.num_mask_heads,
                "condition": "masked_gt_test_oracle (DIAGNOSTIC)",
                "accuracy": cls_ora["accuracy"],
                "precision_macro": cls_ora["precision_macro"],
                "recall_macro": cls_ora["recall_macro"],
                "f1_macro": cls_ora["f1_macro"],
                "attention_fg_ratio": exp_ora["attention"]["foreground_ratio_mean"],
                "attention_iou": exp_ora["attention"]["iou_mean"],
                "attention_cosine": exp_ora["attention"]["cosine_similarity_mean"],
                "post_gradcam_fg_ratio": exp_ora["post_attention_gradcam"]["foreground_ratio_mean"],
                "post_gradcam_iou": exp_ora["post_attention_gradcam"]["iou_mean"],
                "pre_gradcam_fg_ratio": exp_ora["pre_attention_gradcam"]["foreground_ratio_mean"],
                "pre_gradcam_iou": exp_ora["pre_attention_gradcam"]["iou_mean"],
                "ig_fg_ratio": exp_ora["integrated_gradients"]["foreground_ratio_mean"],
                "ig_iou": exp_ora["integrated_gradients"]["iou_mean"],
            }
            master_results.append(row_ora)
            with open(f"{res_dir}/metrics_oracle.json", "w") as f:
                json.dump({"classification": cls_ora, "explanations": exp_ora}, f, indent=2)

    # Save master results CSV table
    os.makedirs("results/tables", exist_ok=True)
    table_path = "results/tables/four_models_master_comparison.csv"
    with open(table_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(master_results[0].keys()))
        writer.writeheader()
        writer.writerows(master_results)
    print(f"\nWrote master comparison table to {table_path}")

    return master_results, trained_models


if __name__ == "__main__":
    run_all_four_experiments(epochs=10, batch_size=64)
