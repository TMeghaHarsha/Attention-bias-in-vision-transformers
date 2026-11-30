"""Export the run's visual comparison and result figures."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import dataset as ds
from .gradcam import GradCamResult, generate_gradcam
from .model import BaselineViT
from .phase1_analysis import (
    build_models,
    gradcam_metrics_for_test_set,
    load_config,
    resolve_dir,
)
from .visualize import _denormalize

CONDITIONS = ["baseline", "masked_uniform", "masked_trimap"]
DISPLAY = {
    "baseline": "Baseline",
    "masked_uniform": "Masked + Uniform",
    "masked_trimap": "Masked + Trimap",
}
COLORS = {
    "baseline": "#365c8d",
    "masked_trimap": "#e76f51",
    "masked_uniform": "#2a9d8f",
}
EPOCHS = [5, 10, 15, 20]
PINNED_TEST_IMAGES = [
    "keeshond_101",
    "British_Shorthair_114",
    "yorkshire_terrier_115",
    "wheaten_terrier_49",
    "boxer_65",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _old_gradcam(model, image, target_class_idx, device, condition, mask=None):
    model.eval()
    model.zero_grad()
    image = image.to(device).clone().requires_grad_(True)
    if isinstance(model, BaselineViT):
        logits = model(image)
    else:
        logits = model(image, mask=mask.to(device), head_mode="both")
    logits[0, target_class_idx].backward()
    activation = model.gradcam_activation
    gradient = activation.grad
    if gradient is None:
        raise RuntimeError("The legacy Grad-CAM comparison produced no activation gradient.")
    cam = F.relu((activation * gradient).sum(dim=2))
    grid_size = math.isqrt(cam.shape[1])
    if grid_size * grid_size != cam.shape[1]:
        raise ValueError(f"Grad-CAM patch count is not square: {cam.shape[1]}")
    cam = cam.reshape(1, 1, grid_size, grid_size)
    cam_min, cam_max = cam.min(), cam.max()
    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
    cam = F.interpolate(
        cam, size=image.shape[2:], mode="bilinear", align_corners=False
    )
    return GradCamResult(
        heatmap=cam[0, 0].detach().cpu().numpy(),
        predicted_class_idx=int(logits.argmax(dim=1).item()),
        condition=condition,
    )


def _open_sample(sample: tuple, transform):
    image_path, label, trimap_path = sample
    image = Image.open(image_path).convert("RGB")
    trimap = Image.open(trimap_path).convert("L") if trimap_path else None
    image_tensor, _, patch_mask = transform(image, trimap)
    return image, trimap, image_tensor, patch_mask, int(label)


def _patch_attention(attention: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    maps = (
        attention.mean(dim=(0, 1)),
        attention[0].mean(dim=0),
        attention[1].mean(dim=0),
    )
    return tuple(value.detach().cpu().numpy() for value in maps)


def _draw_patch_map(axis, values: np.ndarray, title: str, grid: int) -> None:
    axis.imshow(values.reshape(grid, grid), cmap="magma", interpolation="nearest", vmin=0)
    axis.set_xticks(np.arange(-0.5, grid, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, grid, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.45, alpha=0.65)
    axis.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    axis.set_title(title, fontsize=9)


def _add_row_labels(fig, labels: list[str], row_top: float = 0.90, row_bottom: float = 0.035):
    left, right = 0.23, 0.995
    fig.subplots_adjust(
        left=left, right=right, bottom=row_bottom, top=row_top, wspace=0.08, hspace=0.17
    )
    row_height = (row_top - row_bottom) / len(labels)
    for index, label in enumerate(labels):
        y = row_top - (index + 0.5) * row_height
        fig.text(
            0.012, y, label, ha="left", va="center",
            fontsize=8.5, fontweight="semibold",
        )


def _plot_training_image(
    output: Path,
    sample: tuple,
    models_by_epoch: dict,
    image_size: int,
    patch_size: int,
    device: torch.device,
    variant: str,
) -> None:
    transform = ds.JointTransform(image_size, patch_size, train=False)
    _, _, image_tensor, patch_mask, _ = _open_sample(sample, transform)
    image_batch = image_tensor.unsqueeze(0).to(device)
    mask_batch = patch_mask.unsqueeze(0).to(device)
    uniform_mask = torch.full_like(mask_batch, 1.0 / mask_batch.shape[1])
    fig, axes = plt.subplots(3, 5, figsize=(17, 9))
    row_labels = ["Baseline", "Masked + Uniform", "Masked + Trimap"]
    headers = ["Original", "Epoch 5", "Epoch 10", "Epoch 15", "Epoch 20"]
    final_baseline, final_masked = models_by_epoch[20]

    for row, condition in enumerate(CONDITIONS):
        if condition == "baseline":
            final_logits = final_baseline(image_batch)
            active_mask = None
            model_index = 0
        else:
            active_mask = uniform_mask if condition == "masked_uniform" else mask_batch
            final_logits = final_masked(image_batch, mask=active_mask, head_mode="both")
            model_index = 1
        target_class = int(final_logits.argmax(dim=1).item())
        axes[row, 0].imshow(_denormalize(image_tensor))
        axes[row, 0].axis("off")
        if row == 0:
            axes[row, 0].set_title(headers[0], fontsize=9)

        for column, epoch in enumerate(EPOCHS, start=1):
            model = models_by_epoch[epoch][model_index]
            epoch_mask = None if model_index == 0 else active_mask
            if variant == "corrected":
                cam = generate_gradcam(
                    model, image_batch, target_class, device, condition, epoch_mask
                )
            else:
                cam = _old_gradcam(
                    model, image_batch, target_class, device, condition, epoch_mask
                )
            axes[row, column].imshow(_denormalize(image_tensor))
            axes[row, column].imshow(
                cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1
            )
            axes[row, column].axis("off")
            if row == 0:
                axes[row, column].set_title(headers[column], fontsize=9)

    fig.suptitle(f"{Path(sample[0]).stem} - Training Checkpoint Progression", fontsize=13)
    _add_row_labels(fig, row_labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_testing_image(
    output: Path,
    sample: tuple,
    baseline,
    masked,
    image_size: int,
    patch_size: int,
    device: torch.device,
    variant: str,
) -> None:
    transform = ds.JointTransform(image_size, patch_size, train=False)
    _, trimap, image_tensor, patch_mask, _ = _open_sample(sample, transform)
    image_batch = image_tensor.unsqueeze(0).to(device)
    mask_batch = patch_mask.unsqueeze(0).to(device)
    uniform_mask = torch.full_like(mask_batch, 1.0 / mask_batch.shape[1])
    grid = image_size // patch_size
    trimap_array = (
        np.asarray(trimap.resize((image_size, image_size), Image.Resampling.NEAREST))
        if trimap is not None else np.zeros((image_size, image_size))
    )
    fig, axes = plt.subplots(3, 6, figsize=(19, 9))
    headers = [
        "Original", "Ground-truth trimap", "Overall attention patch",
        "Head 1 attention patch", "Head 2 learned attention patch", "Grad-CAM",
    ]
    row_labels = ["Baseline", "Masked + Uniform", "Masked + Trimap"]

    for row, condition in enumerate(CONDITIONS):
        if condition == "baseline":
            model, active_mask = baseline, None
            with torch.no_grad():
                logits, attention = baseline(image_batch, return_attn=True)
        else:
            model = masked
            active_mask = uniform_mask if condition == "masked_uniform" else mask_batch
            with torch.no_grad():
                logits, attention = masked(
                    image_batch, mask=active_mask, head_mode="both", return_attn=True
                )
        predicted = int(logits.argmax(dim=1).item())
        overall, head_one, head_two = _patch_attention(attention[0])
        axes[row, 0].imshow(_denormalize(image_tensor))
        axes[row, 1].imshow(trimap_array, cmap="viridis", vmin=1, vmax=3)
        _draw_patch_map(axes[row, 2], overall, headers[2] if row == 0 else "", grid)
        _draw_patch_map(axes[row, 3], head_one, headers[3] if row == 0 else "", grid)
        _draw_patch_map(axes[row, 4], head_two, headers[4] if row == 0 else "", grid)
        if row == 0:
            axes[row, 0].set_title(headers[0], fontsize=9)
            axes[row, 1].set_title(headers[1], fontsize=9)
        cam = (
            generate_gradcam(model, image_batch, predicted, device, condition, active_mask)
            if variant == "corrected"
            else _old_gradcam(model, image_batch, predicted, device, condition, active_mask)
        )
        axes[row, 5].imshow(_denormalize(image_tensor))
        axes[row, 5].imshow(cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1)
        axes[row, 5].set_title(f"Grad-CAM\nPredicted: {ds.CLASSES[predicted]}", fontsize=9)
        for column in (0, 1, 5):
            axes[row, column].axis("off")

    fig.suptitle(f"{Path(sample[0]).stem} - Testing", fontsize=13)
    _add_row_labels(fig, row_labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_curve(
    output: Path,
    history: dict,
    title: str,
    ylabel: str,
    baseline_key: str,
    trimap_key: str,
    uniform_key: str | None = None,
) -> None:
    epochs = np.arange(1, len(history["baseline"][baseline_key]) + 1)
    fig, axis = plt.subplots(figsize=(9, 5.2))
    axis.plot(
        epochs, history["baseline"][baseline_key], color=COLORS["baseline"],
        marker="o", markevery=2, linewidth=2, label=DISPLAY["baseline"],
    )
    masked_values = history["masked"][trimap_key]
    uniform_values = history["masked"].get(uniform_key, masked_values) if uniform_key else masked_values
    axis.plot(
        epochs, masked_values, color=COLORS["masked_trimap"], linestyle="-",
        marker="s", markevery=2, linewidth=2,
        label=DISPLAY["masked_trimap"] + " (shared training path)"
        if uniform_key is None else DISPLAY["masked_trimap"],
    )
    axis.plot(
        epochs, uniform_values, color=COLORS["masked_uniform"], linestyle="--",
        marker="^", markevery=2, linewidth=1.8, zorder=4,
        label=DISPLAY["masked_uniform"] + " (same trained weights)"
        if uniform_key is None else DISPLAY["masked_uniform"],
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(alpha=0.22)
    axis.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_metric_bars(output: Path, metric_values: dict[str, float], title: str, ylabel: str) -> None:
    labels = [DISPLAY[key] for key in CONDITIONS]
    values = [float(metric_values[key]) for key in CONDITIONS]
    colors = [COLORS[key] for key in CONDITIONS]
    fig, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar(labels, values, color=colors, width=0.62)
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.set_ylim(0, max(1.0, max(values) * 1.14))
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, values):
        axis.annotate(
            f"{value:.3f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=9,
        )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_manifest(output_dir: Path, metric_dir: Path) -> None:
    image_records = []
    for image_path in sorted(output_dir.glob("*.png")):
        mode = "Old" if "_old_" in image_path.name else "Corrected"
        task = "Checkpoint progression" if image_path.stem.endswith("_training") else "Test comparison"
        identity = image_path.stem.split("_", 2)[-1].removesuffix("_training").removesuffix("_testing")
        image_records.append((image_path.name, f"{mode} Grad-CAM", task, identity))
    for metric_path in sorted(metric_dir.glob("*.png")):
        image_records.append((
            metric_path.relative_to(output_dir).as_posix(),
            "Run metric",
            "Result figure",
            metric_path.stem,
        ))

    readme = output_dir / "README.md"
    with readme.open("w", encoding="utf-8") as handle:
        handle.write("# Current-run figure manifest\n\n")
        handle.write("The first 20 entries are the old/corrected Grad-CAM image comparisons; ")
        handle.write("the last 10 are the regenerated run-metric figures (pages 11-20).\n\n")
        handle.write("| No. | File | Type | Figure | Image / Metric |\n")
        handle.write("|---:|---|---|---|---|\n")
        for index, (filename, kind, split, identity) in enumerate(image_records, start=1):
            handle.write(f"| {index} | `{filename}` | {kind} | {split} | {identity} |\n")
        handle.write(
            "\nThe masked model has one shared training trajectory: the Masked + Uniform "
            "and Masked + Trimap training curves overlap because they use the same trained "
            "weights. Their validation curves use the run's separate per-epoch values. "
            "Figures 19-20 use Grad-CAM metrics recalculated from the corrected maps; "
            "the attention implementation and saved attention metrics are unchanged.\n"
        )


def export_figures(run_dir: str, config_path: str, repo_root: str | None = None) -> None:
    run_path = Path(run_dir).resolve()
    config_file = Path(config_path).resolve()
    repo = Path(repo_root).resolve() if repo_root else config_file.parents[2]
    cfg = load_config(str(config_file))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_dir = resolve_dir(repo, cfg["data"]["images_dir"], "images")
    trimap_dir = resolve_dir(repo, cfg["data"]["trimaps_dir"], "trimaps")
    samples, _ = ds.pair_images_and_trimaps(image_dir, trimap_dir)
    train_samples, _, test_samples = ds.stratified_split(
        samples,
        cfg["data"]["train_frac"],
        cfg["data"]["val_frac"],
        cfg["data"]["test_frac"],
        cfg["data"]["seed"],
    )
    test_by_stem = {Path(sample[0]).stem: sample for sample in test_samples}
    missing = [name for name in PINNED_TEST_IMAGES if name not in test_by_stem]
    if missing:
        raise ValueError(f"Pinned test images are missing from the current split: {missing}")
    pinned_samples = [test_by_stem[name] for name in PINNED_TEST_IMAGES]

    checkpoint_dir = run_path / cfg["paths"]["checkpoint_dir"]
    models_by_epoch = {}
    for epoch in EPOCHS:
        baseline, masked = build_models(cfg, device)
        baseline.load_state_dict(torch.load(
            checkpoint_dir / f"baseline_epoch_{epoch:02d}.pt", map_location=device
        ))
        masked.load_state_dict(torch.load(
            checkpoint_dir / f"masked_epoch_{epoch:02d}.pt", map_location=device
        ))
        baseline.eval()
        masked.eval()
        models_by_epoch[epoch] = (baseline, masked)
    baseline, masked = build_models(cfg, device)
    baseline.load_state_dict(torch.load(checkpoint_dir / "baseline.pt", map_location=device))
    masked.load_state_dict(torch.load(checkpoint_dir / "masked.pt", map_location=device))
    baseline.eval()
    masked.eval()
    models_by_epoch[20] = (baseline, masked)

    output_dir = repo / "results" / "gradcam_comparison"
    metric_dir = output_dir / "metrics"
    image_size = cfg["model"]["img_size"]
    patch_size = cfg["model"]["patch_size"]
    for index, sample in enumerate(pinned_samples, start=1):
        identity = Path(sample[0]).stem
        _plot_training_image(
            output_dir / f"{index:02d}_old_{identity}_training.png",
            sample, models_by_epoch, image_size, patch_size, device, "old",
        )
        _plot_testing_image(
            output_dir / f"{index:02d}_old_{identity}_testing.png",
            sample, baseline, masked, image_size, patch_size, device, "old",
        )
        corrected_index = index + 10
        _plot_training_image(
            output_dir / f"{corrected_index:02d}_corrected_{identity}_training.png",
            sample, models_by_epoch, image_size, patch_size, device, "corrected",
        )
        _plot_testing_image(
            output_dir / f"{corrected_index:02d}_corrected_{identity}_testing.png",
            sample, baseline, masked, image_size, patch_size, device, "corrected",
        )

    history = json.loads((run_path / "history.json").read_text(encoding="utf-8"))
    _plot_curve(
        metric_dir / "11_training_accuracy.png", history,
        "Training Accuracy", "Accuracy", "train_acc", "train_acc",
    )
    _plot_curve(
        metric_dir / "12_training_loss.png", history,
        "Training Loss", "Cross-entropy loss", "train_loss", "train_cls_loss",
    )
    _plot_curve(
        metric_dir / "13_validation_accuracy.png", history,
        "Validation Accuracy", "Accuracy", "val_acc", "val_acc", "uniform_val_acc",
    )
    _plot_curve(
        metric_dir / "14_validation_loss.png", history,
        "Validation Loss", "Cross-entropy loss", "val_loss", "val_loss",
        "uniform_val_loss",
    )

    classification_rows = _read_csv(run_path / "tables" / "classification_metrics.csv")
    attention_summary = json.loads(
        (run_path / "attention_metrics" / "attention_summary.json").read_text(encoding="utf-8")
    )
    accuracy_values = {
        row["condition"]: float(row["accuracy"])
        for row in classification_rows if row["condition"] in CONDITIONS
    }
    _plot_metric_bars(
        metric_dir / "15_test_accuracy.png", accuracy_values,
        "Test Accuracy", "Accuracy",
    )
    attention_metrics = {
        "iou": {key: float(attention_summary[key]["iou"]["mean"]) for key in CONDITIONS},
        "foreground_ratio": {
            key: float(attention_summary[key]["foreground_ratio"]["mean"])
            for key in CONDITIONS
        },
        "cosine": {
            key: float(attention_summary[key]["cosine"]["mean"])
            for key in CONDITIONS
        },
    }
    for filename, key, title, ylabel in [
        ("16_attention_iou.png", "iou", "Attention IoU", "IoU"),
        ("17_foreground_attention_ratio.png", "foreground_ratio",
         "Foreground Attention Ratio", "Attention mass"),
        ("18_attention_cosine_similarity.png", "cosine",
         "Attention Cosine Similarity", "Cosine similarity"),
    ]:
        _plot_metric_bars(metric_dir / filename, attention_metrics[key], title, ylabel)

    corrected_rows = gradcam_metrics_for_test_set(baseline, masked, test_samples, cfg, device)
    corrected_rows = [row for row in corrected_rows if row["condition"] in CONDITIONS]
    expected_rows = len(test_samples) * len(CONDITIONS)
    if len(corrected_rows) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} corrected Grad-CAM rows; got {len(corrected_rows)}."
        )
    _write_csv(metric_dir / "corrected_gradcam_metrics.csv", corrected_rows)
    gradcam_metrics = {
        metric: {
            condition: float(np.mean([
                float(row[metric]) for row in corrected_rows
                if row["condition"] == condition
            ]))
            for condition in CONDITIONS
        }
        for metric in ("iou", "foreground_ratio")
    }
    _plot_metric_bars(
        metric_dir / "19_corrected_gradcam_iou.png", gradcam_metrics["iou"],
        "Grad-CAM IoU", "IoU",
    )
    _plot_metric_bars(
        metric_dir / "20_corrected_gradcam_foreground_ratio.png",
        gradcam_metrics["foreground_ratio"],
        "Grad-CAM Foreground Ratio", "CAM mass",
    )
    summary = {
        "run_id": run_path.name,
        "test_sample_count": len(test_samples),
        "training_and_validation_curves": {
            "epochs": list(range(1, len(history["baseline"]["train_acc"]) + 1)),
            "training_accuracy": {
                "baseline": history["baseline"]["train_acc"],
                "masked_trimap": history["masked"]["train_acc"],
                "masked_uniform": history["masked"]["train_acc"],
            },
            "training_loss": {
                "baseline": history["baseline"]["train_loss"],
                "masked_trimap": history["masked"]["train_cls_loss"],
                "masked_uniform": history["masked"]["train_cls_loss"],
            },
            "validation_accuracy": {
                "baseline": history["baseline"]["val_acc"],
                "masked_trimap": history["masked"]["val_acc"],
                "masked_uniform": history["masked"]["uniform_val_acc"],
            },
            "validation_loss": {
                "baseline": history["baseline"]["val_loss"],
                "masked_trimap": history["masked"]["val_loss"],
                "masked_uniform": history["masked"]["uniform_val_loss"],
            },
        },
        "classification_accuracy": accuracy_values,
        "attention_metrics_from_unchanged_run_artifacts": attention_metrics,
        "corrected_gradcam_metrics_recomputed": gradcam_metrics,
        "corrected_gradcam_rows": len(corrected_rows),
    }
    (metric_dir / "metric_figures_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _write_manifest(output_dir, metric_dir)
    print(f"Exported 20 image comparisons and 10 metric figures to {output_dir}")
    print(f"Recalculated corrected Grad-CAM on {len(test_samples)} test samples.")
    print(json.dumps(gradcam_metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--config", default="experiments/configs/phase1_masking.yaml")
    parser.add_argument("--repo_root")
    args = parser.parse_args()
    export_figures(args.run_dir, args.config, args.repo_root)


if __name__ == "__main__":
    main()
