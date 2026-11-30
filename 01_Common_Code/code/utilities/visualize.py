"""
Same-image comparison grid, answering the "ultimate Phase 1 success
criterion": for a pinned test image, lay out original / trimap / patch mask
/ Head 1 attention / Head 2 attention / baseline Grad-CAM / masked Grad-CAM
side by side.

Uses matplotlib's Agg backend so this runs headless (no tkinter dependency,
unlike the legacy GUI-coupled implementation).
"""
from __future__ import annotations

import math
import os
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .dataset import JointTransform
from .gradcam import generate_gradcam
from .model import BaselineViT, DualHeadViT


def _denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    arr = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = np.clip(arr * std + mean, 0, 1)
    return arr


def compare_conditions_for_image(image_path: str, trimap_path: Optional[str],
                                  baseline_model: Optional[BaselineViT],
                                  masked_model: Optional[DualHeadViT],
                                  img_size: int, patch_size: int, device,
                                  class_names=("cat", "dog"), out_path: str = None):
    transform = JointTransform(img_size, patch_size, train=False)
    img = Image.open(image_path).convert("RGB")
    trimap = Image.open(trimap_path) if trimap_path and os.path.isfile(trimap_path) else None
    img_t, _, mask_t = transform(img, trimap)
    img_batch = img_t.unsqueeze(0)
    mask_batch = mask_t.unsqueeze(0)
    grid = img_size // patch_size

    panels = []  # list of (title, array_or_None, cmap)
    panels.append(("original", _denormalize(img_t), None))
    if trimap is not None:
        trimap_resized = np.array(trimap.resize((img_size, img_size), Image.NEAREST))
        panels.append(("trimap (1=fg)", (trimap_resized == 1).astype(float), "gray"))
    else:
        panels.append(("trimap", np.zeros((img_size, img_size)), "gray"))
    panels.append(("patch mask", mask_t.reshape(grid, grid).numpy(), "viridis"))

    if masked_model is not None:
        masked_model.eval()
        uniform_mask = torch.ones_like(mask_batch) / mask_batch.size(1)
        with torch.no_grad():
            _, attn = masked_model(img_batch.to(device), mask=uniform_mask.to(device),
                                    head_mode="both", return_attn=True)
        head1_attn = attn[0, 0].mean(dim=0).reshape(grid, grid).cpu().numpy()  # query-avg
        head2_attn = attn[0, 1].mean(dim=0).reshape(grid, grid).cpu().numpy()
        panels.append(("Head1 attn (uniform test mask)", head1_attn, "viridis"))
        panels.append(("Head2 attn (learned)", head2_attn, "viridis"))

        with torch.no_grad():
            pred_idx = masked_model(img_batch.to(device), mask=uniform_mask.to(device)).argmax(dim=1).item()
        result = generate_gradcam(masked_model, img_batch, pred_idx, device,
                                   condition="masked_uniform", mask=uniform_mask.to(device))
        panels.append((f"Grad-CAM masked_uniform\npred={class_names[result.predicted_class_idx]}",
                        result.heatmap, "jet"))

    if baseline_model is not None:
        baseline_model.eval()
        with torch.no_grad():
            pred_idx = baseline_model(img_batch.to(device)).argmax(dim=1).item()
        result = generate_gradcam(baseline_model, img_batch, pred_idx, device, condition="baseline")
        panels.append((f"Grad-CAM baseline\npred={class_names[result.predicted_class_idx]}",
                        result.heatmap, "jet"))

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.2))
    if n == 1:
        axes = [axes]
    for ax, (title, arr, cmap) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(os.path.basename(image_path), fontsize=10)
    fig.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def compare_pinned_images(pinned_triplets: List[tuple], baseline_model, masked_model,
                           img_size, patch_size, device, out_dir, class_names=("cat", "dog")):
    """pinned_triplets: list of (image_path, label, trimap_path_or_None), the
    same structure produced by dataset.pair_images_and_trimaps / splits, so
    the pinned set is drawn straight from a real split rather than a
    separately curated list."""
    written = []
    for image_path, _, trimap_path in pinned_triplets:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(out_dir, f"{stem}.comparison.png")
        compare_conditions_for_image(
            image_path, trimap_path, baseline_model, masked_model,
            img_size, patch_size, device, class_names, out_path=out_path,
        )
        written.append(out_path)
    return written


def compare_epoch_gradcams(pinned_triplets: List[tuple], epoch_models: List[tuple],
                            img_size, patch_size, device, out_dir,
                            class_names=("cat", "dog")):
    """Save fixed-target Grad-CAM grids from saved epoch checkpoints.

    Each image uses its ground-truth class as the target for every epoch and
    both models. The masked model receives a uniform patch mask at test time.
    """
    os.makedirs(out_dir, exist_ok=True)
    transform = JointTransform(img_size, patch_size, train=False)
    written = []

    for image_path, label, trimap_path in pinned_triplets:
        image = Image.open(image_path).convert("RGB")
        trimap = Image.open(trimap_path).convert("L") if trimap_path and os.path.isfile(trimap_path) else None
        image_tensor, _, _ = transform(image, trimap)
        image_batch = image_tensor.unsqueeze(0).to(device)
        target_class = int(label)
        uniform_mask = torch.full(
            (1, (img_size // patch_size) ** 2),
            1.0 / ((img_size // patch_size) ** 2),
            device=device,
        )
        display_image = _denormalize(image_tensor)

        fig, axes = plt.subplots(2, len(epoch_models), figsize=(4 * len(epoch_models), 6))
        if len(epoch_models) == 1:
            axes = np.asarray(axes).reshape(2, 1)
        for column, (epoch, baseline_model, masked_model) in enumerate(epoch_models):
            for row, (model, condition, mask) in enumerate((
                (baseline_model, "baseline", None),
                (masked_model, "masked_uniform", uniform_mask),
            )):
                result = generate_gradcam(
                    model, image_batch, target_class, device, condition, mask
                )
                axis = axes[row, column]
                axis.imshow(display_image)
                axis.imshow(result.heatmap, cmap="jet", alpha=0.45, vmin=0, vmax=1)
                axis.set_title(f"Epoch {epoch} | pred: {class_names[result.predicted_class_idx]}")
                axis.axis("off")
                if column == 0:
                    axis.set_ylabel(condition, fontsize=9)

        fig.suptitle(f"{os.path.basename(image_path)} | target: {class_names[target_class]}")
        fig.tight_layout()
        out_path = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(image_path))[0]}.epoch_gradcam.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(out_path)

    return written
