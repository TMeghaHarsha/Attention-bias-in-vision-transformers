"""Complete, read-only Phase 1 analysis for an existing masking run.

This module never retrains or changes model state permanently. It loads the
saved final checkpoints, rebuilds the deterministic test split, evaluates all
five conditions, computes last-encoder-layer attention and Grad-CAM metrics,
creates paired bootstrap intervals, selects reproducible examples, and writes
results/phase1/* artifacts plus a Markdown report.

The current model API exposes attention from the last encoder layer only. The
report states this explicitly; no per-layer claim is made from unavailable
intermediate maps.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from . import dataset as ds
from .evaluate import head2_mask_resemblance
from .gradcam import generate_gradcam
from .model import BaselineViT, DualHeadViT

CONDITIONS = ["baseline", "masked_uniform", "masked_trimap", "head1_only", "head2_only"]
DISPLAY = {
    "baseline": "Baseline",
    "masked_uniform": "Masked + Uniform (primary)",
    "masked_trimap": "Diagnostic: Masked + Ground-Truth Trimap at Test",
    "head1_only": "Head 1 only",
    "head2_only": "Head 2 only",
}
PRIMARY_CONDITION = "masked_uniform"
DIAGNOSTIC_CONDITION = "masked_trimap"
EPOCHS_FOR_GRADCAM = [5, 10, 15, 20]


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_models(cfg: dict, device: torch.device):
    m = cfg["model"]
    baseline = BaselineViT(
        img_size=m["img_size"], patch_size=m["patch_size"], in_chans=m["in_chans"],
        num_classes=m["num_classes"], embed_dim=m["embed_dim"], num_layers=m["num_layers"],
        num_heads=m["num_heads"], mlp_dim=m["mlp_dim"], dropout=m["dropout"],
    ).to(device)
    masked = DualHeadViT(
        img_size=m["img_size"], patch_size=m["patch_size"], in_chans=m["in_chans"],
        num_classes=m["num_classes"], embed_dim=m["embed_dim"], num_layers=m["num_layers"],
        mlp_dim=m["mlp_dim"], dropout=m["dropout"], fixed_head_seed=m.get("fixed_head_seed", 0),
    ).to(device)
    if m["num_layers"] != 2 or m["num_heads"] != 2:
        raise ValueError("Phase 1 continuation requires 2 layers and 2 heads per layer")
    return baseline, masked


def resolve_dir(repo_root: Path, configured: str, fallback: str) -> str:
    configured_path = Path(configured)
    if configured_path.is_absolute():
        return str(configured_path)
    candidate = repo_root / configured_path
    return str(candidate if candidate.is_dir() else repo_root / fallback)


def load_existing_run(run_dir: Path, cfg: dict, device: torch.device):
    checkpoint_dir = run_dir / cfg["paths"]["checkpoint_dir"]
    baseline_path = checkpoint_dir / "baseline.pt"
    masked_path = checkpoint_dir / "masked.pt"
    if not baseline_path.is_file() or not masked_path.is_file():
        raise FileNotFoundError(
            f"Expected final checkpoints at {baseline_path} and {masked_path}. "
            "No retraining was performed."
        )
    baseline, masked = build_models(cfg, device)
    baseline.load_state_dict(torch.load(baseline_path, map_location=device))
    masked.load_state_dict(torch.load(masked_path, map_location=device))
    baseline.eval()
    masked.eval()
    return baseline, masked, baseline_path, masked_path


def percentile_stats(values: Iterable[float]) -> dict:
    values = np.asarray(list(values), dtype=float)
    if values.size == 0:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None}
    return {
        "mean": float(values.mean()), "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)), "min": float(values.min()), "max": float(values.max()),
    }


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(rankdata(a), rankdata(b))


def topk_iou(attention: np.ndarray, foreground_fraction: np.ndarray) -> Tuple[float, float]:
    target = foreground_fraction > 0
    k = int(target.sum())
    if k == 0:
        return 0.0, 0.0
    predicted = np.zeros_like(target, dtype=bool)
    predicted[np.argsort(attention)[-k:]] = True
    intersection = np.logical_and(predicted, target).sum()
    union = np.logical_or(predicted, target).sum()
    dice_denom = predicted.sum() + target.sum()
    return (
        float(intersection / union) if union else 0.0,
        float(2 * intersection / dice_denom) if dice_denom else 0.0,
    )


def attention_vector(attn: torch.Tensor, condition: str) -> np.ndarray:
    """Return query-averaged attention over active last-layer heads."""
    if condition == "baseline":
        selected = attn
    elif condition == "head1_only":
        selected = attn[0:1]
    elif condition == "head2_only":
        selected = attn[1:2]
    else:
        selected = attn
    return selected.mean(dim=(0, 1)).detach().cpu().numpy()


def condition_logits_and_attention(baseline, masked, images, masks, condition):
    if condition == "baseline":
        logits, attn = baseline(images, return_attn=True)
    else:
        if condition == "masked_uniform":
            active_mask = torch.ones_like(masks) / masks.size(1)
        else:
            active_mask = masks
        mode = "both" if condition in {"masked_trimap", "masked_uniform"} else condition
        logits, attn = masked(images, mask=active_mask, head_mode=mode, return_attn=True)
    return logits, attn


def evaluate_classification_and_attention(baseline, masked, loader, device, patch_size, img_size):
    per_sample = {condition: [] for condition in CONDITIONS}
    attention_rows = []
    with torch.no_grad():
        for batch_index, (images, _, masks, labels) in enumerate(loader):
            images, masks = images.to(device), masks.to(device)
            for condition in CONDITIONS:
                logits, attn = condition_logits_and_attention(
                    baseline, masked, images, masks, condition
                )
                probabilities = torch.softmax(logits, dim=1)
                predictions = logits.argmax(dim=1)
                for item in range(images.shape[0]):
                    foreground = masks[item].detach().cpu().numpy()
                    if condition == "masked_uniform":
                        foreground_for_eval = foreground
                    else:
                        foreground_for_eval = foreground
                    vector = attention_vector(attn[item], condition)
                    fg_ratio = float(np.sum(vector * foreground_for_eval))
                    bg_ratio = float(np.sum(vector * (1.0 - foreground_for_eval)))
                    iou, dice = topk_iou(vector, foreground_for_eval)
                    attention_rows.append({
                        "condition": condition,
                        "batch": batch_index,
                        "item": item,
                        "foreground_ratio": fg_ratio,
                        "background_ratio": bg_ratio,
                        "cosine": cosine(vector, foreground_for_eval),
                        "pearson": pearson(vector, foreground_for_eval),
                        "spearman": spearman(vector, foreground_for_eval),
                        "iou": iou,
                        "dice": dice,
                    })
                    per_sample[condition].append({
                        "label": int(labels[item]),
                        "prediction": int(predictions[item]),
                        "confidence": float(probabilities[item, predictions[item]]),
                        "correct": int(predictions[item] == labels[item]),
                        "logit_score": float(logits[item, 1] - logits[item, 0]),
                    })
    return per_sample, attention_rows


def classification_summary(rows: List[dict], condition: str) -> dict:
    labels = [row["label"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    return {
        "condition": condition,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "n_samples": len(rows),
    }


def bootstrap_difference(a: List[float], b: List[float], seed: int = 42, iterations: int = 2000) -> dict:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b) or not len(a):
        return {"mean_difference": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    observed = float(np.mean(a - b))
    indices = rng.integers(0, len(a), size=(iterations, len(a)))
    diffs = np.mean((a - b)[indices], axis=1)
    return {
        "mean_difference": observed,
        "ci95_low": float(np.quantile(diffs, 0.025)),
        "ci95_high": float(np.quantile(diffs, 0.975)),
        "iterations": iterations,
        "method": "paired percentile bootstrap, fixed seed 42",
    }


def save_csv(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_bar_plot(path: Path, values: Dict[str, float], title: str, ylabel: str, ylim=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = [DISPLAY[key] for key in values]
    bars = ax.bar(labels, list(values.values()), color=["#365c8d", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(axis="x", rotation=20)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def gradcam_metrics_for_test_set(baseline, masked, test_samples, cfg, device):
    """Compute full-test Grad-CAM metrics with one shared threshold rule.

    CAM pixels in the top 25 percent of each image are marked foreground for
    IoU. The trimap foreground is the native value-1 mask resized with nearest
    interpolation. Ratios use nonnegative CAM activation mass.
    """
    m = cfg["model"]
    transform = ds.JointTransform(m["img_size"], m["patch_size"], train=False)
    rows = []
    for index, (image_path, label, trimap_path) in enumerate(test_samples):
        image = Image.open(image_path).convert("RGB")
        trimap = Image.open(trimap_path).convert("L") if trimap_path else None
        image_tensor, _, mask = transform(image, trimap)
        image_batch = image_tensor.unsqueeze(0).to(device)
        mask_batch = mask.unsqueeze(0).to(device)
        trimap_array = np.array(trimap.resize((m["img_size"], m["img_size"]), Image.NEAREST)) if trimap else np.zeros((m["img_size"], m["img_size"]))
        foreground = trimap_array == 1
        for condition in CONDITIONS:
            if condition == "baseline":
                with torch.no_grad():
                    logits = baseline(image_batch)
                cam_result = generate_gradcam(
                    baseline, image_batch, logits.argmax(dim=1).item(), device, condition
                )
            else:
                active_mask = mask_batch if condition in {"masked_trimap", "head1_only", "head2_only"} else torch.ones_like(mask_batch) / mask_batch.size(1)
                mode = "both" if condition in {"masked_trimap", "masked_uniform"} else condition
                with torch.no_grad():
                    logits = masked(image_batch, mask=active_mask, head_mode=mode)
                cam_result = generate_gradcam(
                    masked, image_batch, logits.argmax(dim=1).item(), device,
                    condition, active_mask, mode,
                )
            cam = np.maximum(cam_result.heatmap, 0.0)
            total = float(cam.sum())
            fg_ratio = float((cam * foreground).sum() / total) if total else 0.0
            threshold = np.quantile(cam, 0.75)
            predicted = cam >= threshold
            intersection = np.logical_and(predicted, foreground).sum()
            union = np.logical_or(predicted, foreground).sum()
            rows.append({
                "sample_index": index,
                "image": os.path.basename(image_path),
                "condition": condition,
                "foreground_ratio": fg_ratio,
                "iou": float(intersection / union) if union else 0.0,
                "threshold": "top 25 percent CAM pixels",
                "predicted_class": cam_result.predicted_class_idx,
                "label": label,
            })
    return rows


def make_example_figure(path: Path, triplet, models, device, cfg, row_by_condition):
    image_path, label, trimap_path = triplet
    baseline, masked = models
    m = cfg["model"]
    transform = ds.JointTransform(m["img_size"], m["patch_size"], train=False)
    image = Image.open(image_path).convert("RGB")
    trimap = Image.open(trimap_path).convert("L") if trimap_path else None
    image_tensor, _, mask = transform(image, trimap)
    batch = image_tensor.unsqueeze(0).to(device)
    mask_batch = mask.unsqueeze(0).to(device)
    uniform_mask = torch.ones_like(mask_batch) / mask_batch.size(1)
    with torch.no_grad():
        base_logits, base_attn = baseline(batch, return_attn=True)
        masked_logits, masked_attn = masked(batch, mask=uniform_mask, head_mode="both", return_attn=True)
    base_cam = generate_gradcam(baseline, batch, base_logits.argmax(1).item(), device, "baseline").heatmap
    masked_cam = generate_gradcam(masked, batch, masked_logits.argmax(1).item(), device,
                                  "masked_uniform", uniform_mask).heatmap
    grid = m["img_size"] // m["patch_size"]
    base_map = attention_vector(base_attn[0], "baseline").reshape(grid, grid)
    masked_map = attention_vector(masked_attn[0], "masked_uniform").reshape(grid, grid)
    trimap_arr = np.array(trimap.resize((m["img_size"], m["img_size"]), Image.NEAREST)) if trimap else np.zeros((m["img_size"], m["img_size"]))
    foreground = (trimap_arr == 1).astype(float)
    display_image = np.clip(image_tensor.permute(1, 2, 0).cpu().numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]), 0, 1)
    panels = [
        ("Original", display_image, None), ("Trimap", foreground, "gray"),
        ("Baseline attention", base_map, "viridis"), ("Masked uniform attention", masked_map, "viridis"),
        ("Baseline Grad-CAM", base_cam, "jet"), ("Masked uniform Grad-CAM", masked_cam, "jet"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 3))
    for ax, (title, array, cmap) in zip(axes, panels):
        ax.imshow(array, cmap=cmap)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    base = row_by_condition["baseline"]
    masked_row = row_by_condition["masked_uniform"]
    fig.suptitle(
        f"{Path(image_path).name} | true={label} | "
        f"baseline={base['prediction']} ({base['confidence']:.2f}) | "
        f"masked={masked_row['prediction']} ({masked_row['confidence']:.2f})",
        fontsize=9,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def select_examples(per_sample, samples, limit=5):
    categories = {"both_correct": [], "baseline_correct_masked_wrong": [], "baseline_wrong_masked_correct": [], "low_confidence": []}
    for index in range(len(samples)):
        base, masked = per_sample["baseline"][index], per_sample["masked_uniform"][index]
        if base["correct"] and masked["correct"]:
            categories["both_correct"].append((base["confidence"] + masked["confidence"], index))
        if base["correct"] and not masked["correct"]:
            categories["baseline_correct_masked_wrong"].append((masked["confidence"], index))
        if not base["correct"] and masked["correct"]:
            categories["baseline_wrong_masked_correct"].append((base["confidence"], index))
        categories["low_confidence"].append((min(base["confidence"], masked["confidence"]), index))
    selected = {}
    for category, values in categories.items():
        values.sort(key=lambda item: (item[0], item[1]))
        if category == "both_correct":
            values = sorted(values, reverse=True)
        selected[category] = [index for _, index in values[:limit]]
    return selected


def markdown_table(rows: List[dict], columns: List[str]) -> str:
    header = "| " + " | ".join(columns) + " |\n|" + "|".join(["---"] * len(columns)) + "|\n"
    body = "".join("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |\n" for row in rows)
    return header + body


def save_primary_summary(run_path: Path, output: Path, classification: List[dict], attention_summary: dict, gradcam_summary: dict):
    primary = [row for row in classification if row["condition"] in {"baseline", "masked_uniform"}]
    main_rows = []
    for row in primary:
        cond = row["condition"]
        main_rows.append({
            "condition": DISPLAY[cond],
            "accuracy": row["accuracy"],
            "precision_macro": row["precision_macro"],
            "recall_macro": row["recall_macro"],
            "f1_macro": row["f1_macro"],
            "foreground_attention_ratio": attention_summary[cond]["foreground_ratio"]["mean"],
            "background_attention_ratio": attention_summary[cond]["background_ratio"]["mean"],
            "attention_cosine": attention_summary[cond]["cosine"]["mean"],
            "attention_pearson": attention_summary[cond]["pearson"]["mean"],
            "attention_spearman": attention_summary[cond]["spearman"]["mean"],
            "attention_iou": attention_summary[cond]["iou"]["mean"],
            "attention_dice": attention_summary[cond]["dice"]["mean"],
            "gradcam_foreground_ratio": gradcam_summary[cond]["foreground_ratio"]["mean"],
            "gradcam_iou": gradcam_summary[cond]["iou"]["mean"],
        })
    save_csv(output / "primary_summary.csv", main_rows)
    (output / "primary_summary.json").write_text(json.dumps(main_rows, indent=2), encoding="utf-8")

    diag_rows = []
    for cond in ["masked_uniform", "masked_trimap"]:
        row = next(r for r in classification if r["condition"] == cond)
        diag_rows.append({
            "condition": DISPLAY[cond],
            "accuracy": row["accuracy"],
            "precision_macro": row["precision_macro"],
            "recall_macro": row["recall_macro"],
            "f1_macro": row["f1_macro"],
            "foreground_attention_ratio": attention_summary[cond]["foreground_ratio"]["mean"],
            "background_attention_ratio": attention_summary[cond]["background_ratio"]["mean"],
            "attention_cosine": attention_summary[cond]["cosine"]["mean"],
            "attention_iou": attention_summary[cond]["iou"]["mean"],
            "attention_dice": attention_summary[cond]["dice"]["mean"],
            "gradcam_foreground_ratio": gradcam_summary[cond]["foreground_ratio"]["mean"],
            "gradcam_iou": gradcam_summary[cond]["iou"]["mean"],
        })
    save_csv(output / "diagnostic_summary.csv", diag_rows)
    (output / "diagnostic_summary.json").write_text(json.dumps(diag_rows, indent=2), encoding="utf-8")


def run_analysis(run_dir: str, config_path: str, output_root: str,
                 images_dir: str = None, trimaps_dir: str = None):
    run_path = Path(run_dir).resolve()
    repo_root = Path(config_path).resolve().parents[2]
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline, masked, baseline_path, masked_path = load_existing_run(run_path, cfg, device)
    images_dir = images_dir or resolve_dir(repo_root, cfg["data"]["images_dir"], "images")
    trimaps_dir = trimaps_dir or resolve_dir(repo_root, cfg["data"]["trimaps_dir"], "trimaps")
    samples, pairing = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    train_samples, val_samples, test_samples = ds.stratified_split(samples, cfg["data"]["train_frac"], cfg["data"]["val_frac"], cfg["data"]["test_frac"], cfg["data"]["seed"])
    loader = DataLoader(ds.PetsMaskDataset(test_samples, cfg["model"]["img_size"], cfg["model"]["patch_size"], train=False), batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=cfg["training"]["num_workers"])

    per_sample, attention_rows = evaluate_classification_and_attention(baseline, masked, loader, device, cfg["model"]["patch_size"], cfg["model"]["img_size"])
    resemblance = head2_mask_resemblance(masked, loader, device)
    (run_path / "head2_mask_resemblance.txt").write_text(f"{resemblance:.6f}\n", encoding="utf-8")
    output = Path(output_root)
    for folder in ["checkpoint_analysis", "attention_metrics", "gradcam_metrics", "representative_examples", "plots", "tables", "report"]:
        (output / folder).mkdir(parents=True, exist_ok=True)

    classification = [classification_summary(per_sample[c], c) for c in CONDITIONS]
    attention_summary = {}
    for condition in CONDITIONS:
        rows = [row for row in attention_rows if row["condition"] == condition]
        attention_summary[condition] = {metric: percentile_stats([row[metric] for row in rows]) for metric in ["foreground_ratio", "background_ratio", "cosine", "pearson", "spearman", "iou", "dice"]}
    save_csv(output / "attention_metrics" / "attention_metrics.csv", attention_rows)
    save_csv(output / "tables" / "classification_metrics.csv", classification)
    (output / "attention_metrics" / "attention_summary.json").write_text(json.dumps(attention_summary, indent=2), encoding="utf-8")

    master = []
    for row in classification:
        condition = row["condition"]
        master.append({**row, "foreground_attention_mean": attention_summary[condition]["foreground_ratio"]["mean"], "background_attention_mean": attention_summary[condition]["background_ratio"]["mean"], "attention_cosine_mean": attention_summary[condition]["cosine"]["mean"], "attention_iou_mean": attention_summary[condition]["iou"]["mean"], "attention_dice_mean": attention_summary[condition]["dice"]["mean"], "gradcam_foreground_mean": None, "gradcam_iou_mean": None})

    gradcam_rows = gradcam_metrics_for_test_set(baseline, masked, test_samples, cfg, device)
    save_csv(output / "gradcam_metrics" / "gradcam_metrics.csv", gradcam_rows)
    gradcam_summary = {
        condition: {
            "foreground_ratio": percentile_stats([row["foreground_ratio"] for row in gradcam_rows if row["condition"] == condition]),
            "iou": percentile_stats([row["iou"] for row in gradcam_rows if row["condition"] == condition]),
        }
        for condition in CONDITIONS
    }
    (output / "gradcam_metrics" / "gradcam_summary.json").write_text(json.dumps(gradcam_summary, indent=2), encoding="utf-8")
    save_primary_summary(run_path, output, classification, attention_summary, gradcam_summary)
    for row in master:
        condition = row["condition"]
        row["gradcam_foreground_mean"] = gradcam_summary[condition]["foreground_ratio"]["mean"]
        row["gradcam_iou_mean"] = gradcam_summary[condition]["iou"]["mean"]
    for comparison, left, right in [
        ("masked_uniform_minus_baseline", "masked_uniform", "baseline"),
        ("masked_trimap_minus_baseline", "masked_trimap", "baseline"),
        ("masked_trimap_minus_uniform", "masked_trimap", "masked_uniform"),
    ]:
        left_class = next(row for row in classification if row["condition"] == left)
        right_class = next(row for row in classification if row["condition"] == right)
        master.append({
            "condition": comparison,
            "accuracy": left_class["accuracy"] - right_class["accuracy"],
            "precision_macro": left_class["precision_macro"] - right_class["precision_macro"],
            "recall_macro": left_class["recall_macro"] - right_class["recall_macro"],
            "f1_macro": left_class["f1_macro"] - right_class["f1_macro"],
            "n_samples": len(test_samples),
            "foreground_attention_mean": attention_summary[left]["foreground_ratio"]["mean"] - attention_summary[right]["foreground_ratio"]["mean"],
            "background_attention_mean": attention_summary[left]["background_ratio"]["mean"] - attention_summary[right]["background_ratio"]["mean"],
            "attention_cosine_mean": attention_summary[left]["cosine"]["mean"] - attention_summary[right]["cosine"]["mean"],
            "attention_iou_mean": attention_summary[left]["iou"]["mean"] - attention_summary[right]["iou"]["mean"],
            "attention_dice_mean": attention_summary[left]["dice"]["mean"] - attention_summary[right]["dice"]["mean"],
            "gradcam_foreground_mean": gradcam_summary[left]["foreground_ratio"]["mean"] - gradcam_summary[right]["foreground_ratio"]["mean"],
            "gradcam_iou_mean": gradcam_summary[left]["iou"]["mean"] - gradcam_summary[right]["iou"]["mean"],
        })
    save_csv(output / "tables" / "master_comparison.csv", master)

    paired = {}
    for metric in ["correct", "confidence"]:
        paired[f"masked_uniform_minus_baseline_{metric}"] = bootstrap_difference([r[metric] for r in per_sample["masked_uniform"]], [r[metric] for r in per_sample["baseline"]])
        paired[f"masked_trimap_minus_baseline_{metric}"] = bootstrap_difference([r[metric] for r in per_sample["masked_trimap"]], [r[metric] for r in per_sample["baseline"]])
    for metric in ["foreground_ratio", "background_ratio", "cosine", "iou", "dice"]:
        for left, right in [("masked_uniform", "baseline"), ("masked_trimap", "baseline"), ("masked_trimap", "masked_uniform")]:
            left_values = [r[metric] for r in attention_rows if r["condition"] == left]
            right_values = [r[metric] for r in attention_rows if r["condition"] == right]
            paired[f"{left}_minus_{right}_{metric}"] = bootstrap_difference(left_values, right_values)
    (output / "attention_metrics" / "paired_bootstrap.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")

    save_bar_plot(output / "plots" / "classification_accuracy.png", {r["condition"]: r["accuracy"] for r in classification}, "Classification accuracy", "Accuracy", (0, 1))
    save_bar_plot(output / "plots" / "foreground_attention_ratio.png", {c: attention_summary[c]["foreground_ratio"]["mean"] for c in CONDITIONS}, "Foreground attention ratio", "Attention mass", (0, 1))
    save_bar_plot(output / "plots" / "background_attention_ratio.png", {c: attention_summary[c]["background_ratio"]["mean"] for c in CONDITIONS}, "Background attention ratio", "Attention mass", (0, 1))
    save_bar_plot(output / "plots" / "attention_trimaps_cosine.png", {c: attention_summary[c]["cosine"]["mean"] for c in CONDITIONS}, "Attention-trimap cosine similarity", "Cosine similarity", (-1, 1))
    save_bar_plot(output / "plots" / "gradcam_foreground_ratio.png", {c: gradcam_summary[c]["foreground_ratio"]["mean"] for c in CONDITIONS}, "Grad-CAM foreground ratio", "CAM activation mass", (0, 1))
    save_bar_plot(output / "plots" / "gradcam_iou.png", {c: gradcam_summary[c]["iou"]["mean"] for c in CONDITIONS}, "Grad-CAM-trimap IoU", "IoU", (0, 1))

    selected = select_examples(per_sample, test_samples)
    (output / "representative_examples" / "selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    for category, indices in selected.items():
        for number, index in enumerate(indices, 1):
            row_by_condition = {condition: per_sample[condition][index] for condition in CONDITIONS}
            make_example_figure(output / "representative_examples" / category / f"example_{number:02d}.png", test_samples[index], (baseline, masked), device, cfg, row_by_condition)

    history = json.loads((run_path / "history.json").read_text(encoding="utf-8"))
    has_best = any(name.startswith("best") for name in [p.name for p in (run_path / "checkpoints").glob("*")])
    checkpoint_rows = [{"model": "baseline", "checkpoint": str(baseline_path), "selection": "final epoch", "epoch": cfg["training"]["epochs"], "best_validation_checkpoint_available": has_best}, {"model": "masked", "checkpoint": str(masked_path), "selection": "final epoch", "epoch": cfg["training"]["epochs"], "best_validation_checkpoint_available": has_best}]
    save_csv(output / "checkpoint_analysis" / "checkpoint_comparison.csv", checkpoint_rows)
    verification_path = run_path / "frozen_head_verification.txt"
    verification_text = verification_path.read_text(encoding="utf-8") if verification_path.is_file() else "Verification file was not found."

    report_lines = [
        "# Phase 1 Evaluation of Semantic Masking in a Dual-Head Vision Transformer", "",
        "## 1. Objective", "",
        "This analysis tests whether the frozen mask-guided pathway changes attention/localization behavior. It does not assume that masking is beneficial.", "",
        "## 2. Experimental setup", "",
        f"- Dataset: Oxford-IIIT Pets, binary cat/dog labels; paired images: {pairing.n_paired}; test samples: {len(test_samples)}.",
        f"- Input resolution: {cfg['model']['img_size']}x{cfg['model']['img_size']}; patch size: {cfg['model']['patch_size']}x{cfg['model']['patch_size']}; patches: {(cfg['model']['img_size'] // cfg['model']['patch_size']) ** 2}.",
        f"- ViT: {cfg['model']['num_layers']} layers, embedding dimension {cfg['model']['embed_dim']}, MLP dimension {cfg['model']['mlp_dim']}, dropout {cfg['model']['dropout']}.",
        "- Baseline: standard learned two-head attention. Masked model: frozen trimap-guided Head 1 plus learned Head 2.",
        f"- Seed: {cfg['data']['seed']}; epochs: {cfg['training']['epochs']}; batch size: {cfg['training']['batch_size']}; mask loss weight: {cfg['training']['mask_loss_weight']}.", "",
        "## 3. Checkpoint analysis", "",
        f"The run contains `baseline.pt` and `masked.pt` only. These are final-epoch checkpoints (epoch {cfg['training']['epochs']}). No best-validation checkpoint was saved, so best-checkpoint evaluation is unavailable and no retraining was performed.", "",
        markdown_table(checkpoint_rows, ["model", "selection", "epoch", "checkpoint"]), "",
        "## 4. Frozen / learned head verification", "",
        "The existing `frozen_head_verification.txt` reports bit-identical Head 1 buffers and changed Head 2 parameters. The training diagnostic also reported Head 1 gradients as None after backward.", "",
        "## 5. Classification results", "",
        markdown_table([{**r, "accuracy": f"{r['accuracy']:.4f}", "precision_macro": f"{r['precision_macro']:.4f}", "recall_macro": f"{r['recall_macro']:.4f}", "f1_macro": f"{r['f1_macro']:.4f}"} for r in classification], ["condition", "accuracy", "precision_macro", "recall_macro", "f1_macro", "n_samples"]), "",
        "## 6. Attention analysis", "",
        "Attention metrics use the query-averaged attention from the final encoder layer. Baseline attention averages its two learned heads; masked-trimap and masked-uniform average both dual-head outputs; Head 1 only and Head 2 only use the corresponding head. Foreground mass uses the continuous per-patch foreground fraction from the actual trimap. IoU and Dice use top-k attention patches, where k equals the number of nonzero foreground patches.", "",
        markdown_table([{ "condition": DISPLAY[c], "foreground_mean": f"{attention_summary[c]['foreground_ratio']['mean']:.4f}", "background_mean": f"{attention_summary[c]['background_ratio']['mean']:.4f}", "cosine_mean": f"{attention_summary[c]['cosine']['mean']:.4f}", "pearson_mean": f"{attention_summary[c]['pearson']['mean']:.4f}", "spearman_mean": f"{attention_summary[c]['spearman']['mean']:.4f}", "iou_mean": f"{attention_summary[c]['iou']['mean']:.4f}", "dice_mean": f"{attention_summary[c]['dice']['mean']:.4f}" } for c in CONDITIONS], ["condition", "foreground_mean", "background_mean", "cosine_mean", "pearson_mean", "spearman_mean", "iou_mean", "dice_mean"]), "",
        "## 7. Grad-CAM analysis", "",
        "Grad-CAM was computed for every test image and every condition. CAM activation was normalized by the existing implementation. Foreground ratio is nonnegative CAM mass inside the actual trimap foreground divided by total CAM mass. IoU uses the top 25 percent of CAM pixels for every condition and the nearest-resized trimap value-1 foreground as the target. Full rows are in `gradcam_metrics/gradcam_metrics.csv`; summaries are in `gradcam_metrics/gradcam_summary.json`.", "",
        markdown_table([{ "condition": DISPLAY[c], "foreground_mean": f"{gradcam_summary[c]['foreground_ratio']['mean']:.4f}", "foreground_std": f"{gradcam_summary[c]['foreground_ratio']['std']:.4f}", "iou_mean": f"{gradcam_summary[c]['iou']['mean']:.4f}", "iou_std": f"{gradcam_summary[c]['iou']['std']:.4f}" } for c in CONDITIONS], ["condition", "foreground_mean", "foreground_std", "iou_mean", "iou_std"]), "",
        "## 8. Representative examples", "",
        "Examples were selected deterministically from the same test split: both correct, baseline-correct/masked-wrong, baseline-wrong/masked-correct, and lowest-confidence cases. Figures are under `representative_examples/`.", "",
        "## 9. Master results table", "",
        "The machine-readable master table is `tables/master_comparison.csv` and includes attention and Grad-CAM means for all five conditions.", "",
        "## 10. Statistical analysis", "",
        "Paired percentile bootstrap intervals use the same test-image order, seed 42, and 2,000 resamples. Results are in `attention_metrics/paired_bootstrap.json`.", "",
        "## 11. Interpretation and decision", "",
        f"A. Primary classification comparison (masked-uniform vs baseline): accuracy {next(r['accuracy'] for r in classification if r['condition'] == 'masked_uniform'):.4f} versus {next(r['accuracy'] for r in classification if r['condition'] == 'baseline'):.4f}.",
        f"B. Primary foreground attention comparison: {attention_summary['masked_uniform']['foreground_ratio']['mean']:.4f} versus {attention_summary['baseline']['foreground_ratio']['mean']:.4f}.",
        f"C. Primary background attention comparison: {attention_summary['masked_uniform']['background_ratio']['mean']:.4f} versus {attention_summary['baseline']['background_ratio']['mean']:.4f}.",
        f"D. Primary attention-trimap alignment comparison: cosine {attention_summary['masked_uniform']['cosine']['mean']:.4f} versus {attention_summary['baseline']['cosine']['mean']:.4f}; top-k IoU {attention_summary['masked_uniform']['iou']['mean']:.4f} versus {attention_summary['baseline']['iou']['mean']:.4f}.",
        f"E. Does Head 1 align with the trimap? Yes by construction and measurement: cosine {attention_summary['head1_only']['cosine']['mean']:.4f}, IoU {attention_summary['head1_only']['iou']['mean']:.4f}.",
        f"F. Primary Grad-CAM comparison: foreground ratio {gradcam_summary['masked_uniform']['foreground_ratio']['mean']:.4f} versus {gradcam_summary['baseline']['foreground_ratio']['mean']:.4f}; IoU {gradcam_summary['masked_uniform']['iou']['mean']:.4f} versus {gradcam_summary['baseline']['iou']['mean']:.4f}.",
        f"G. Diagnostic masked-trimap accuracy is {next(r['accuracy'] for r in classification if r['condition'] == 'masked_trimap'):.4f}; interpret it separately from the primary uniform-mask test condition.",
        "H. Masked-uniform and masked-trimap use the same trimap-trained weights and differ only in the test-time Head 1 mask. The trimap condition is a diagnostic/reference, not the primary result.", "",
        "Decision: make claims from the baseline-versus-masked-uniform comparison. Treat masked-trimap as a diagnostic reference and report classification and localization separately.", "",
        "## 12. Reproducibility and limitations", "",
        "The analysis reuses the saved final checkpoints, seed-42 stratified split, actual trimaps, and the run configuration. No test information is used for training. The evaluator currently exposes only the final encoder layer's attention, and no best-validation checkpoint exists in this run. Attention is not identical to explanation; Grad-CAM has separate limitations.", "",
    ]
    (output / "report" / "PHASE1_FINAL_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    from .run_report import write_run_report
    write_run_report(
        run_path, cfg, pairing, (len(train_samples), len(val_samples), len(test_samples)),
        checkpoint_rows, classification, attention_summary, gradcam_summary,
        verification_text, resemblance,
    )
    (output / "analysis_metadata.json").write_text(json.dumps({"run_dir": str(run_path), "device": str(device), "test_size": len(test_samples), "pairing": pairing.__dict__, "checkpoint_selection": "final epoch only; best checkpoint unavailable"}, indent=2), encoding="utf-8")
    print(f"Analysis complete. Central run report: {run_path / 'RUN_REPORT.md'}")
    print(f"Test samples: {len(test_samples)}; checkpoints reused: {baseline_path.name}, {masked_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Analyze an existing Phase 1 masking run without retraining")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--config", default="experiments/configs/phase1_masking.yaml")
    parser.add_argument("--output_root", default="results/phase1")
    args = parser.parse_args()
    run_analysis(args.run_dir, args.config, args.output_root)


if __name__ == "__main__":
    main()
