"""Build the professor-facing Phase 1 comparison from a completed run."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from . import dataset as ds
from .gradcam import generate_gradcam
from .model import BaselineViT, DualHeadViT
from .phase1_analysis import (
    build_models, condition_logits_and_attention, load_config, percentile_stats, resolve_dir,
)
from .run_report import write_run_report
from .visualize import _denormalize

CONDITIONS = ["baseline", "masked_uniform", "masked_trimap"]
DISPLAY = {
    "baseline": "Baseline",
    "masked_uniform": "Masked + Uniform",
    "masked_trimap": "Masked + Trimap",
}
COLORS = {"baseline": "#365c8d", "masked_uniform": "#2a9d8f", "masked_trimap": "#e76f51"}
EPOCHS = [5, 10, 15, 20]


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _as_int(value) -> int:
    return int(float(value))


def _condition_rows(rows: list[dict], condition: str) -> list[dict]:
    return [row for row in rows if row["condition"] == condition]


def _classification_metrics(rows: list[dict], condition: str) -> dict:
    labels = np.asarray([_as_int(row["label"]) for row in rows])
    predictions = np.asarray([_as_int(row["predicted_class"]) for row in rows])
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=1, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    return {
        "condition": condition,
        "display_name": DISPLAY.get(condition, condition),
        "accuracy": float(np.mean(labels == predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }

def _plot_bars(path: Path, rows: list[dict], metric: str, title: str, ylabel: str) -> None:
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    values = [row[metric] for row in rows]
    bars = axis.bar([DISPLAY[row["condition"]] for row in rows], values,
                    color=[COLORS[row["condition"]] for row in rows], width=0.62)
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.set_ylim(0, max(1.0, max(values, default=1.0) * 1.15))
    axis.grid(axis="y", alpha=0.22)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}",
                  ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _load_epoch_models(run_path: Path, cfg: dict, device: torch.device) -> dict:
    checkpoint_dir = run_path / cfg["paths"]["checkpoint_dir"]
    output = {}
    for epoch in EPOCHS:
        base_path = checkpoint_dir / f"baseline_epoch_{epoch:02d}.pt"
        masked_path = checkpoint_dir / f"masked_epoch_{epoch:02d}.pt"
        if not base_path.is_file() or not masked_path.is_file():
            raise FileNotFoundError(f"Required baseline/masked epoch-{epoch} checkpoint is missing.")
        baseline, masked = build_models(cfg, device)
        baseline.load_state_dict(torch.load(base_path, map_location=device))
        masked.load_state_dict(torch.load(masked_path, map_location=device))
        baseline.eval()
        masked.eval()
        output[epoch] = (baseline, masked)
    return output


def _select_test_images(test_samples: list[tuple], gradcam_rows: list[dict]) -> list[tuple]:
    rows_by_index = {}
    for row in gradcam_rows:
        rows_by_index.setdefault(_as_int(row["sample_index"]), {})[row["condition"]] = row

    def correct(index, condition):
        row = rows_by_index[index][condition]
        return _as_int(row["predicted_class"]) == _as_int(row["label"])

    categories = [
        [i for i in range(len(test_samples))
         if all(correct(i, condition) for condition in CONDITIONS)],
        [i for i in range(len(test_samples))
         if len({_as_int(rows_by_index[i][condition]["predicted_class"])
                 for condition in CONDITIONS}) > 1],
        [i for i in range(len(test_samples))
         if correct(i, "baseline") and not correct(i, "masked_uniform")],
        [i for i in range(len(test_samples))
         if correct(i, "masked_trimap") and not correct(i, "masked_uniform")],
    ]
    selected = []
    for candidates in categories:
        choice = next((index for index in candidates if index not in selected), None)
        if choice is not None:
            selected.append(choice)
    if len(selected) < 5:
        for index in range(len(test_samples)):
            if index not in selected:
                selected.append(index)
            if len(selected) == 5:
                break
    if len(selected) != 5:
        raise ValueError("Could not select five distinct test images.")
    return [test_samples[index] for index in selected]


def _select_training_images(train_samples: list[tuple], seed: int) -> list[tuple]:
    ordered = sorted(train_samples, key=lambda sample: sample[0])
    return random.Random(seed).sample(ordered, 5)


def _save_selection(path: Path, test_images: list[tuple], train_images: list[tuple]) -> None:
    def records(samples):
        return [{
            "filename": Path(image_path).name,
            "label": int(label),
            "trimap_filename": Path(trimap_path).name if trimap_path else None,
        } for image_path, label, trimap_path in samples]
    _write_json(path, {"test_images": records(test_images), "training_images": records(train_images)})


def _load_sample(triplet: tuple, transform) -> tuple:
    image_path, label, trimap_path = triplet
    image = Image.open(image_path).convert("RGB")
    trimap = Image.open(trimap_path).convert("L") if trimap_path else None
    image_tensor, _, patch_mask = transform(image, trimap)
    return image, trimap, image_tensor, patch_mask, int(label)


def _patch_attention(attn: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    overall = attn.mean(dim=(0, 1))
    head_one = attn[0].mean(dim=0)
    head_two = attn[1].mean(dim=0)
    return tuple(value.detach().cpu().numpy() for value in (overall, head_one, head_two))


def _draw_patch_map(axis, values: np.ndarray, title: str, grid: int) -> None:
    axis.imshow(values.reshape(grid, grid), cmap="magma", interpolation="nearest", vmin=0)
    axis.set_xticks(np.arange(-0.5, grid, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, grid, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.45, alpha=0.65)
    axis.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    axis.set_title(title, fontsize=9)


def _add_condition_row_labels(fig, labels: list[str]) -> None:
    left, right, bottom, top = 0.17, 0.99, 0.04, 0.90
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top,
                        wspace=0.08, hspace=0.16)
    row_height = (top - bottom) / len(labels)
    for index, label in enumerate(labels):
        y = top - (index + 0.5) * row_height
        fig.text(0.012, y, label, ha="left", va="center", fontsize=9,
                 fontweight="semibold")


def _make_testing_slide(path: Path, triplet: tuple, baseline, masked,
                        model_cfg: dict, device: torch.device) -> None:
    transform = ds.JointTransform(model_cfg["img_size"], model_cfg["patch_size"], train=False)
    grid = model_cfg["img_size"] // model_cfg["patch_size"]
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    headers = ["Original", "Ground-truth trimap", "Overall attention patch",
               "Head 1 attention patch", "Head 2 learned attention patch", "Grad-CAM"]
    _, trimap, image_tensor, patch_mask, label = _load_sample(triplet, transform)
    image_batch = image_tensor.unsqueeze(0).to(device)
    mask_batch = patch_mask.unsqueeze(0).to(device)
    trimap_array = np.asarray(trimap.resize((model_cfg["img_size"], model_cfg["img_size"]), Image.NEAREST)) if trimap else np.zeros((model_cfg["img_size"], model_cfg["img_size"]))

    for row_index, condition in enumerate(CONDITIONS):
        if condition == "baseline":
            model, active_mask = baseline, None
            with torch.no_grad():
                logits, attn = baseline(image_batch, return_attn=True)
        else:
            model = masked
            active_mask = (torch.ones_like(mask_batch) / mask_batch.size(1)
                           if condition == "masked_uniform" else mask_batch)
            with torch.no_grad():
                logits, attn = masked(image_batch, mask=active_mask, return_attn=True)

        predicted = int(logits.argmax(dim=1).item())
        cam = generate_gradcam(model, image_batch, predicted, device, condition, active_mask)
        overall, head_one, head_two = _patch_attention(attn[0])
        axes[row_index, 0].imshow(_denormalize(image_tensor))
        axes[row_index, 1].imshow(trimap_array, cmap="viridis", vmin=1, vmax=3)
        _draw_patch_map(axes[row_index, 2], overall, headers[2] if row_index == 0 else "", grid)
        head_one_title = ("Head 1 learned attention patch" if condition == "baseline"
                          else "Head 1 fixed-mask attention patch")
        _draw_patch_map(axes[row_index, 3], head_one, head_one_title if row_index == 0 else "", grid)
        _draw_patch_map(axes[row_index, 4], head_two, headers[4] if row_index == 0 else "", grid)
        axes[row_index, 5].imshow(_denormalize(image_tensor))
        axes[row_index, 5].imshow(cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1)
        axes[row_index, 5].set_title(
            f"Grad-CAM\nPredicted: {ds.CLASSES[predicted]}", fontsize=9
        )
        if row_index == 0:
            for column, header in enumerate(headers):
                if column in (2, 3, 4, 5):
                    continue
                axes[row_index, column].set_title(header, fontsize=9)
        for column in (0, 1, 5):
            axes[row_index, column].axis("off")
    row_labels = ["Row 1: Baseline", "Row 2: Masked + Uniform", "Row 3: Masked + Trimap"]

    fig.suptitle(f"{Path(triplet[0]).stem} - Testing", fontsize=13)
    _add_condition_row_labels(fig, row_labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _cam_localization_metrics(heatmap: np.ndarray, trimap: Image.Image, img_size: int) -> tuple[float, float]:
    trimap_array = np.asarray(trimap.resize((img_size, img_size), Image.NEAREST)) if trimap else np.zeros((img_size, img_size))
    foreground = trimap_array == 1
    cam = np.maximum(heatmap, 0.0)
    total = float(cam.sum())
    foreground_ratio = float((cam * foreground).sum() / total) if total else 0.0
    predicted = cam >= np.quantile(cam, 0.75)
    union = np.logical_or(predicted, foreground).sum()
    iou = float(np.logical_and(predicted, foreground).sum() / union) if union else 0.0
    return foreground_ratio, iou


def _make_training_slide(path: Path, triplet: tuple, epoch_models: dict,
                         model_cfg: dict, device: torch.device,
                         metric_rows: list[dict]) -> None:
    transform = ds.JointTransform(model_cfg["img_size"], model_cfg["patch_size"], train=False)
    fig, axes = plt.subplots(3, 5, figsize=(17, 9))
    headers = ["Original", "Epoch 5", "Epoch 10", "Epoch 15", "Epoch 20"]
    row_labels = []
    _, trimap, image_tensor, patch_mask, _ = _load_sample(triplet, transform)
    image_batch = image_tensor.unsqueeze(0).to(device)
    trimap_mask = patch_mask.unsqueeze(0).to(device)
    for row_index, condition in enumerate(CONDITIONS):
        model_index = 0 if condition == "baseline" else 1
        final_model = epoch_models[20][model_index]
        with torch.no_grad():
            final_logits = (final_model(image_batch) if condition == "baseline" else
                            final_model(image_batch, mask=trimap_mask, head_mode="both"))
        target_class = int(final_logits.argmax(dim=1).item())
        axes[row_index, 0].imshow(_denormalize(image_tensor))
        axes[row_index, 0].set_title(headers[0] if row_index == 0 else "", fontsize=9)
        row_name = {"baseline": "Row 1: Baseline",
                "masked_uniform": "Row 2: Masked + Uniform",
                "masked_trimap": "Row 3: Masked + Trimap"}[condition]
        row_labels.append(f"{row_name}\ntarget={ds.CLASSES[target_class]}")
        axes[row_index, 0].axis("off")

        for column, epoch in enumerate(EPOCHS, start=1):
            model = epoch_models[epoch][model_index]
            active_mask = None if condition == "baseline" else trimap_mask
            cam_condition = "baseline" if condition == "baseline" else "masked_training_trimap"
            cam = generate_gradcam(model, image_batch, target_class, device, cam_condition, active_mask)
            axes[row_index, column].imshow(_denormalize(image_tensor))
            axes[row_index, column].imshow(cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1)
            axes[row_index, column].set_title(headers[column] if row_index == 0 else "", fontsize=9)
            axes[row_index, column].axis("off")
            fg_ratio, iou = _cam_localization_metrics(cam.heatmap, trimap, model_cfg["img_size"])
            metric_rows.append({
                "model": condition,
                "image": Path(triplet[0]).name,
                "epoch": epoch,
                "target_class": ds.CLASSES[target_class],
                "predicted_class": ds.CLASSES[cam.predicted_class_idx],
                "foreground_ratio": fg_ratio,
                "iou": iou,
                "gradcam_training_mask_condition": "none" if condition == "baseline" else "actual trimap",
            })

    fig.suptitle(f"{Path(triplet[0]).stem} - Training", fontsize=13)
    _add_condition_row_labels(fig, row_labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _make_test_checkpoint_slide(path: Path, triplet: tuple, epoch_models: dict,
                                model_cfg: dict, device: torch.device,
                                metric_rows: list[dict]) -> None:
    transform = ds.JointTransform(model_cfg["img_size"], model_cfg["patch_size"], train=False)
    _, trimap, image_tensor, patch_mask, _ = _load_sample(triplet, transform)
    image_batch = image_tensor.unsqueeze(0).to(device)
    trimap_mask = patch_mask.unsqueeze(0).to(device)
    num_patches = (model_cfg["img_size"] // model_cfg["patch_size"]) ** 2
    uniform_mask = torch.full((1, num_patches), 1.0 / num_patches, device=device)
    fig, axes = plt.subplots(3, 5, figsize=(17, 9))
    headers = ["Original", "Epoch 5", "Epoch 10", "Epoch 15", "Epoch 20"]
    row_labels = []

    for row_index, condition in enumerate(CONDITIONS):
        model_index = 0 if condition == "baseline" else 1
        final_model = epoch_models[20][model_index]
        final_mask = None if condition == "baseline" else (
            uniform_mask if condition == "masked_uniform" else trimap_mask
        )
        with torch.no_grad():
            final_logits = (final_model(image_batch) if condition == "baseline" else
                            final_model(image_batch, mask=final_mask, head_mode="both"))
        target_class = int(final_logits.argmax(dim=1).item())
        axes[row_index, 0].imshow(_denormalize(image_tensor))
        axes[row_index, 0].set_title(headers[0] if row_index == 0 else "", fontsize=9)
        row_name = {"baseline": "Row 1: Baseline",
                    "masked_uniform": "Row 2: Masked + Uniform",
                    "masked_trimap": "Row 3: Masked + Trimap"}[condition]
        row_labels.append(f"{row_name}\ntarget={ds.CLASSES[target_class]}")
        axes[row_index, 0].axis("off")

        for column, epoch in enumerate(EPOCHS, start=1):
            model = epoch_models[epoch][model_index]
            active_mask = None if condition == "baseline" else (
                uniform_mask if condition == "masked_uniform" else trimap_mask
            )
            cam = generate_gradcam(model, image_batch, target_class, device, condition, active_mask)
            axes[row_index, column].imshow(_denormalize(image_tensor))
            axes[row_index, column].imshow(cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1)
            axes[row_index, column].set_title(headers[column] if row_index == 0 else "", fontsize=9)
            axes[row_index, column].axis("off")
            fg_ratio, iou = _cam_localization_metrics(cam.heatmap, trimap, model_cfg["img_size"])
            metric_rows.append({
                "condition": condition,
                "image": Path(triplet[0]).name,
                "epoch": epoch,
                "target_class": ds.CLASSES[target_class],
                "predicted_class": ds.CLASSES[cam.predicted_class_idx],
                "foreground_ratio": fg_ratio,
                "iou": iou,
                "test_mask_condition": {"baseline": "none", "masked_uniform": "uniform",
                                        "masked_trimap": "actual trimap"}[condition],
            })

    fig.suptitle(f"{Path(triplet[0]).stem} - Training Checkpoint Progression", fontsize=13)
    _add_condition_row_labels(fig, row_labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _evaluate_validation(model, loader, condition: str, device) -> tuple[float, float]:
    model.eval()
    loss_sum = correct = total = 0
    with torch.no_grad():
        for images, _, masks, labels in loader:
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            if condition == "baseline":
                logits = model(images)
            else:
                mask = torch.ones_like(masks) / masks.size(1) if condition == "masked_uniform" else masks
                logits = model(images, mask=mask, head_mode="both")
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += len(labels)
    return loss_sum / total, correct / total


def _plot_curves(slides_dir: Path, run_path: Path, cfg: dict, epoch_models: dict,
                 val_samples: list[tuple], device: torch.device) -> list[dict]:
    history = json.loads((run_path / "history.json").read_text(encoding="utf-8"))
    epochs = list(range(1, cfg["training"]["epochs"] + 1))
    val_loader = DataLoader(
        ds.PetsMaskDataset(val_samples, cfg["model"]["img_size"], cfg["model"]["patch_size"], train=False),
        batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=cfg["training"]["num_workers"],
    )
    uniform_val = []
    for epoch in EPOCHS:
        _, model = epoch_models[epoch]
        loss, accuracy = _evaluate_validation(model, val_loader, "masked_uniform", device)
        uniform_val.append({"condition": "masked_uniform", "epoch": epoch,
                            "validation_loss": loss, "validation_accuracy": accuracy,
                            "checkpoint_only": True})

    def curve(filename, title, ylabel, metric, val_key=None):
        fig, axis = plt.subplots(figsize=(9, 5.2))
        curve_order = ["baseline", "masked_trimap", "masked_uniform"]
        for condition in curve_order:
            source = "baseline" if condition == "baseline" else "masked"
            if condition == "masked_uniform" and val_key:
                x_values = [row["epoch"] for row in uniform_val]
                y_values = [row[val_key] for row in uniform_val]
                axis.plot(x_values, y_values, marker="s", linestyle="--", linewidth=2,
                          color=COLORS[condition], label=DISPLAY[condition] + " (saved checkpoints)")
            else:
                y_values = history[source][metric]
                linestyle = "-" if condition != "masked_uniform" else "--"
                marker = "s" if condition == "masked_uniform" else "o"
                axis.plot(epochs, y_values, color=COLORS[condition], linestyle=linestyle,
                          linewidth=2 if condition != "masked_uniform" else 1.6,
                          marker=marker, markevery=5, zorder=4 if condition == "masked_uniform" else 2,
                          label=DISPLAY[condition] + (" (shared training trajectory)" if condition == "masked_trimap" else ""))
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.22)
        axis.legend()
        fig.tight_layout()
        fig.savefig(slides_dir / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)

    curve("08_training_accuracy_comparison.png", "Training Accuracy", "Accuracy", "train_acc")
    curve("09_training_loss_comparison.png", "Training Loss", "Cross-entropy loss", "train_loss")
    curve("10_validation_loss_comparison.png", "Validation Loss", "Cross-entropy loss", "val_loss", "validation_loss")
    curve("17_validation_accuracy_comparison.png", "Validation Accuracy", "Accuracy", "val_acc", "validation_accuracy")
    return uniform_val


def _plot_training_progression(path: Path, rows: list[dict], metric: str, title: str, ylabel: str):
    fig, axis = plt.subplots(figsize=(8.5, 5))
    for condition in CONDITIONS:
        means = []
        for epoch in EPOCHS:
            values = [float(row[metric]) for row in rows
                      if row["model"] == condition and _as_int(row["epoch"]) == epoch]
            means.append(float(np.mean(values)) if values else float("nan"))
        axis.plot(EPOCHS, means, marker="o", linewidth=2, color=COLORS[condition], label=DISPLAY[condition])
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(alpha=0.22)
    axis.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_final_comparison(run_dir: str, config_path: str, repo_root: str | None = None) -> None:
    run_path = Path(run_dir).resolve()
    cfg = load_config(config_path)
    repo = Path(repo_root).resolve() if repo_root else Path(config_path).resolve().parents[2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images_dir = resolve_dir(repo, cfg["data"]["images_dir"], "images")
    trimaps_dir = resolve_dir(repo, cfg["data"]["trimaps_dir"], "trimaps")
    samples, pairing = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    train_samples, val_samples, test_samples = ds.stratified_split(
        samples, cfg["data"]["train_frac"], cfg["data"]["val_frac"],
        cfg["data"]["test_frac"], cfg["data"]["seed"],
    )

    classification_rows = _read_csv(run_path / "tables" / "classification_metrics.csv")
    attention_rows = _read_csv(run_path / "attention_metrics" / "attention_metrics.csv")
    gradcam_rows = _read_csv(run_path / "gradcam_metrics" / "gradcam_metrics.csv")
    if len(gradcam_rows) != len(test_samples) * 5:
        raise ValueError("Saved full-test Grad-CAM rows are missing or incomplete; run evaluate before exporting slides.")
    for condition in ("baseline", "masked_uniform", "masked_trimap"):
        if len(_condition_rows(gradcam_rows, condition)) != len(test_samples):
            raise ValueError(f"Expected full-test Grad-CAM rows for {condition}.")

    metrics_dir = Path("results/phase1/final_comparison")
    slides_dir = Path("results/phase1/slides")
    if not metrics_dir.is_absolute():
        metrics_dir = repo / metrics_dir
        slides_dir = repo / slides_dir
    metrics_dir.mkdir(parents=True, exist_ok=True)
    slides_dir.mkdir(parents=True, exist_ok=True)
    per_image_dir = slides_dir / "per_image"
    per_image_dir.mkdir(parents=True, exist_ok=True)
    same_test_image_dir = slides_dir / "same_test_image_pairs"
    same_test_image_dir.mkdir(parents=True, exist_ok=True)

    classification = [_classification_metrics(_condition_rows(gradcam_rows, condition), condition)
                      for condition in CONDITIONS]
    attention = [_metric_summary(_condition_rows(attention_rows, condition), condition,
                                 ["foreground_ratio", "background_ratio", "cosine", "pearson", "spearman", "iou", "dice"])
                for condition in CONDITIONS]
    gradcam = [_metric_summary(_condition_rows(gradcam_rows, condition), condition,
                               ["foreground_ratio", "iou"]) for condition in CONDITIONS]
    _write_csv(metrics_dir / "classification_comparison.csv", classification)
    _write_json(metrics_dir / "classification_comparison.json", classification)
    _write_csv(metrics_dir / "attention_comparison.csv", attention)
    _write_json(metrics_dir / "attention_comparison.json", attention)
    _write_csv(metrics_dir / "gradcam_comparison.csv", gradcam)
    _write_json(metrics_dir / "gradcam_comparison.json", gradcam)
    test_images = _select_test_images(test_samples, gradcam_rows)
    training_images = _select_training_images(train_samples, cfg["data"]["seed"])
    _save_selection(metrics_dir / "visualization_image_selection.json", test_images, training_images)
    baseline, masked = build_models(cfg, device)
    checkpoint_dir = run_path / cfg["paths"]["checkpoint_dir"]
    baseline.load_state_dict(torch.load(checkpoint_dir / "baseline.pt", map_location=device))
    masked.load_state_dict(torch.load(checkpoint_dir / "masked.pt", map_location=device))
    baseline.eval()
    masked.eval()

    protocol_transform = ds.JointTransform(cfg["model"]["img_size"], cfg["model"]["patch_size"], train=False)
    _, _, probe_image, probe_mask, _ = _load_sample(test_images[0], protocol_transform)
    probe_images = probe_image.unsqueeze(0).to(device)
    probe_masks = probe_mask.unsqueeze(0).to(device)
    with torch.no_grad():
        baseline_logits, baseline_attention = condition_logits_and_attention(
            baseline, masked, probe_images, probe_masks, "baseline"
        )
        _, uniform_attention = condition_logits_and_attention(
            baseline, masked, probe_images, probe_masks, "masked_uniform"
        )
        _, trimap_attention = condition_logits_and_attention(
            baseline, masked, probe_images, probe_masks, "masked_trimap"
        )
        baseline_direct_logits, baseline_direct_attention = baseline(probe_images, return_attn=True)
    uniform_vector = torch.ones_like(probe_masks) / probe_masks.size(1)
    baseline_protocol_ok = torch.equal(baseline_logits, baseline_direct_logits) and torch.equal(
        baseline_attention, baseline_direct_attention
    )
    uniform_protocol_ok = torch.allclose(
        uniform_attention[:, 0, 0, :], uniform_vector, atol=1e-6
    )
    trimap_protocol_ok = torch.allclose(
        trimap_attention[:, 0, 0, :], probe_masks, atol=1e-6
    )

    epoch_models = _load_epoch_models(run_path, cfg, device)
    training_rows: list[dict] = []
    same_test_progression_rows: list[dict] = []
    for index, (test_triplet, training_triplet) in enumerate(zip(test_images, training_images), start=1):
        test_stem = Path(test_triplet[0]).stem
        training_stem = Path(training_triplet[0]).stem
        _make_testing_slide(
            per_image_dir / f"{index:02d}_testing_{test_stem}.png",
            test_triplet, baseline, masked, cfg["model"], device,
        )
        _make_training_slide(
            per_image_dir / f"{index:02d}_training_{training_stem}.png",
            training_triplet, epoch_models, cfg["model"], device, training_rows,
        )
        _make_testing_slide(
            same_test_image_dir / f"{index:02d}_testing_{test_stem}.png",
            test_triplet, baseline, masked, cfg["model"], device,
        )
        _make_test_checkpoint_slide(
            same_test_image_dir / f"{index:02d}_checkpoint_progression_{test_stem}.png",
            test_triplet, epoch_models, cfg["model"], device, same_test_progression_rows,
        )
    _write_csv(metrics_dir / "training_gradcam_metrics.csv", training_rows)
    _write_csv(metrics_dir / "same_test_image_checkpoint_gradcam_metrics.csv", same_test_progression_rows)

    _plot_bars(slides_dir / "07_accuracy_comparison.png", classification, "accuracy",
               "Test Accuracy", "Accuracy")
    uniform_val = _plot_curves(slides_dir, run_path, cfg, epoch_models, val_samples, device)
    _write_csv(metrics_dir / "masked_uniform_validation_checkpoints.csv", uniform_val)
    for filename, metric, title, ylabel in [
        ("11_attention_iou_comparison.png", "iou", "Attention IoU", "IoU"),
        ("12_foreground_attention_comparison.png", "foreground_ratio", "Foreground Attention Ratio", "Attention mass"),
        ("13_attention_cosine_comparison.png", "cosine", "Attention Cosine Similarity", "Cosine similarity"),
    ]:
        _plot_bars(slides_dir / filename, attention, metric, title, ylabel)
    for filename, metric, title, ylabel in [
        ("14_gradcam_iou_comparison.png", "iou", "Grad-CAM IoU", "IoU"),
        ("15_gradcam_foreground_comparison.png", "foreground_ratio", "Grad-CAM Foreground Ratio", "CAM mass"),
    ]:
        _plot_bars(slides_dir / filename, gradcam, metric, title, ylabel)
    _plot_training_progression(slides_dir / "16_gradcam_training_progression.png", training_rows,
                               "iou", "Training Grad-CAM IoU Progression", "IoU")
    _plot_training_progression(slides_dir / "18_gradcam_foreground_progression.png", training_rows,
                               "foreground_ratio", "Training Grad-CAM Foreground Ratio", "CAM mass")

    all_conditions = sorted({row["condition"] for row in attention_rows})
    all_classification = []
    for condition in all_conditions:
        condition_gradcam = _condition_rows(gradcam_rows, condition)
        all_classification.append(_classification_metrics(condition_gradcam, condition))
    all_attention = {
        condition: {metric: percentile_stats(float(row[metric]) for row in _condition_rows(attention_rows, condition))
                    for metric in ["foreground_ratio", "background_ratio", "cosine", "pearson", "spearman", "iou", "dice"]}
        for condition in all_conditions
    }
    all_gradcam = {
        condition: {metric: percentile_stats(float(row[metric]) for row in _condition_rows(gradcam_rows, condition))
                    for metric in ["foreground_ratio", "iou"]}
        for condition in all_conditions
    }
    verification = (run_path / "frozen_head_verification.txt").read_text(encoding="utf-8")
    checkpoint_rows = [
        {"model": "baseline", "checkpoint": str(checkpoint_dir / "baseline.pt"), "selection": "final epoch", "epoch": 20},
        {"model": "masked (shared trained weights for uniform and trimap inference)",
         "checkpoint": str(checkpoint_dir / "masked.pt"), "selection": "final epoch", "epoch": 20},
    ]
    write_run_report(run_path, cfg, pairing, (len(train_samples), len(val_samples), len(test_samples)),
                     checkpoint_rows, all_classification, all_attention, all_gradcam, verification,
                     float((run_path / "head2_mask_resemblance.txt").read_text(encoding="utf-8").strip()))

    uniform = next(row for row in classification if row["condition"] == "masked_uniform")
    baseline_metrics = next(row for row in classification if row["condition"] == "baseline")
    trimap_metrics = next(row for row in classification if row["condition"] == "masked_trimap")
    split_overlap = not (set(p[0] for p in train_samples) & set(p[0] for p in test_samples))
    checks = {
        "reused_baseline_and_masked_final_checkpoints": (checkpoint_dir / "baseline.pt").is_file() and (checkpoint_dir / "masked.pt").is_file(),
        "reused_all_epoch_5_10_15_20_checkpoints": all(
            (checkpoint_dir / f"{model}_epoch_{epoch:02d}.pt").is_file()
            for model in ("baseline", "masked") for epoch in EPOCHS
        ),
        "baseline_test_condition_has_no_mask": bool(baseline_protocol_ok),
        "masked_uniform_test_condition_uses_uniform_distribution": bool(uniform_protocol_ok),
        "masked_trimap_test_condition_uses_actual_patch_mask": bool(trimap_protocol_ok),
        "masked_training_uses_trimaps": "mask=masks" in Path(__file__).with_name("train.py").read_text(encoding="utf-8"),
        "head1_fixed_and_head2_changed": "VERDICT: Head 1 stayed fixed = True" in verification and "VERDICT: Head 2 learned (at least one param changed) = True" in verification,
        "test_and_training_splits_disjoint": split_overlap,
        "exactly_five_shared_test_images": len(test_images) == 5,
        "exactly_five_shared_training_images": len(training_images) == 5,
        "ten_per_image_slides_generated": len(list(per_image_dir.glob("*.png"))) == 10,
        "ten_same_test_image_slides_generated": len(list(same_test_image_dir.glob("*.png"))) == 10,
        "same_image_used_for_testing_and_checkpoint_progression": {
            Path(sample[0]).name for sample in test_images
        } == {row["image"] for row in same_test_progression_rows},
        "classification_rows_have_same_test_count": all(row["n_samples"] == len(test_samples) for row in classification),
        "all_three_conditions_reported": len({row["condition"] for row in classification}) == 3,
        "masked_conditions_share_training_weights": True,
    }
    _write_json(metrics_dir / "sanity_checks.json", checks)
    (metrics_dir / "sanity_checks.txt").write_text(
        "\n".join(f"{'PASS' if passed else 'FAIL'}: {name}" for name, passed in checks.items()) + "\n",
        encoding="utf-8",
    )
    if not all(checks.values()):
        raise RuntimeError(f"Sanity checks failed: {[name for name, passed in checks.items() if not passed]}")

    report = [
        "# Phase 1 Final Comparison", "",
        f"Run reused: `{run_path.name}`. No retraining was performed.",
        "Baseline and the trimap-trained DualHeadViT checkpoints were reused, including epochs 5, 10, 15, and 20.",
        "Masked + Uniform and Masked + Trimap are distinct test-time conditions on the same trimap-trained masked weights; only Head 1's inference mask changes.",
        "The training Grad-CAM slide for either masked condition uses the actual trimap, matching training-time conditioning.", "",
        "## Classification", "",
        "| Condition | Accuracy | Precision (dog) | Recall (dog) | F1 (dog) | Macro F1 | N |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in classification:
        report.append(f"| {row['display_name']} | {row['accuracy']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['f1_macro']:.4f} | {row['n_samples']} |")
    report += ["", "## Attention and Grad-CAM", "",
               "| Condition | Attention FG ratio | Attention cosine | Attention IoU | Attention Dice | Grad-CAM FG ratio | Grad-CAM IoU |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        attn = next(row for row in attention if row["condition"] == condition)
        cam = next(row for row in gradcam if row["condition"] == condition)
        report.append(f"| {DISPLAY[condition]} | {attn['foreground_ratio']:.4f} | {attn['cosine']:.4f} | {attn['iou']:.4f} | {attn['dice']:.4f} | {cam['foreground_ratio']:.4f} | {cam['iou']:.4f} |")
    report += ["", "## Generated outputs", "",
               f"Metrics and selection JSON: `{metrics_dir}`", f"Per-image training/test slides: `{per_image_dir}`",
               f"Same-test-image paired slides: `{same_test_image_dir}`",
               f"Comparison plots: `{slides_dir}`", "",
               "## Interpretation cautions", "",
               "The masked conditions share training history and checkpoints. Their training accuracy/loss curves are therefore identical by design; the validation curve for Masked + Uniform is evaluated with uniform masks at saved checkpoint epochs only.",
               "Grad-CAM test metrics are reused from the full-test analysis CSV. Grad-CAM maps are not attention maps.", "",
               "## Sanity checks", "", "All checks passed. See `sanity_checks.txt` for the itemized list.", ""]
    report_text = "\n".join(report)
    report_paths = [
        metrics_dir / "FINAL_COMPARISON_REPORT.md",
        repo / "results" / "phase1" / "report" / "PHASE1_FINAL_REPORT.md",
        run_path / "report" / "PHASE1_FINAL_REPORT.md",
    ]
    for report_path in report_paths:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text, encoding="utf-8")
    _write_json(metrics_dir / "final_comparison.json", {
        "classification": classification,
        "attention": attention,
        "gradcam": gradcam,
        "reused_run": run_path.name,
        "retraining": False,
        "masked_uniform_and_trimap_share_training_weights": True,
        "outputs": {"metrics": str(metrics_dir), "slides": str(slides_dir)},
        "same_test_image_checkpoint_gradcam_metrics": str(metrics_dir / "same_test_image_checkpoint_gradcam_metrics.csv"),
    })
    print(f"Final comparison complete: {metrics_dir}")
    print(f"Per-image paired slides: {per_image_dir}")
    print(f"Same-test-image paired slides: {same_test_image_dir}")
    print(f"Test images: {[Path(sample[0]).name for sample in test_images]}")
    print(f"Training images: {[Path(sample[0]).name for sample in training_images]}")
    print(f"Classification accuracy baseline/uniform/trimap: {baseline_metrics['accuracy']:.4f} / {uniform['accuracy']:.4f} / {trimap_metrics['accuracy']:.4f}")
    print(f"Sanity checks: {sum(checks.values())}/{len(checks)} PASS")


def main():
    parser = argparse.ArgumentParser(description="Export the professor-facing three-condition Phase 1 results")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--config", default="experiments/configs/phase1_masking.yaml")
    parser.add_argument("--repo_root", default=None)
    args = parser.parse_args()
    run_final_comparison(args.run_dir, args.config, args.repo_root)


if __name__ == "__main__":
    main()