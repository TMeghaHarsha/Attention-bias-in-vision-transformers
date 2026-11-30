"""
Comprehensive visualization of Attention vs POST-GradCAM vs PRE-GradCAM vs Integrated Gradients.

Produces comparison figures showing:
- Original Image
- Ground-Truth Trimap & Patch Mask
- Attention Map
- POST-Attention Grad-CAM
- PRE-Attention Grad-CAM
- Integrated Gradients Attribution
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import dataset as ds
from .explainability import generate_integrated_gradients
from .gradcam import generate_gradcam
from .model import ViTWithCNNClassifier, build_vit_model


def _denormalize(img_t: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    arr = img_t.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(arr * std + mean, 0, 1)


def generate_comparison_grid_for_image(
    image_path: str,
    trimap_path: Optional[str],
    model: ViTWithCNNClassifier,
    device: torch.device,
    mask_mode: str,  # "none", "uniform", "gt_trimap"
    out_path: str,
    img_size: int = 96,
    patch_size: int = 16,
    class_names=("cat", "dog"),
) -> str:
    transform = ds.JointTransform(img_size, patch_size, train=False)
    img = Image.open(image_path).convert("RGB")
    trimap = Image.open(trimap_path) if trimap_path and os.path.isfile(trimap_path) else None

    img_t, _, mask_t = transform(img, trimap)
    img_b = img_t.unsqueeze(0).to(device)
    mask_b = mask_t.unsqueeze(0).to(device)

    if mask_mode == "uniform":
        eval_mask = torch.ones_like(mask_b) / mask_b.size(1)
        cond_label = f"{model.arch_name}\n(uniform test mask)"
    elif mask_mode == "gt_trimap":
        eval_mask = mask_b
        cond_label = f"{model.arch_name}\n(oracle GT mask)"
    else:
        eval_mask = None
        cond_label = f"{model.arch_name}\n(no mask)"

    # Forward pass
    model.eval()
    model.zero_grad()
    with torch.no_grad():
        if eval_mask is not None:
            logits, attn = model(img_b, mask=eval_mask, return_attn=True)
        else:
            logits, attn = model(img_b, return_attn=True)

    pred_idx = logits.argmax(dim=1).item()
    pred_name = class_names[pred_idx]

    # Explanations
    post_cam = generate_gradcam(
        model, img_b, pred_idx, device, condition=mask_mode,
        mask=eval_mask, method="post_attention"
    )
    pre_cam = generate_gradcam(
        model, img_b, pred_idx, device, condition=mask_mode,
        mask=eval_mask, method="pre_attention"
    )
    ig_res = generate_integrated_gradients(
        model, img_b, pred_idx, device, condition=mask_mode,
        mask=eval_mask, steps=20, patch_size=patch_size
    )

    # Panels to display
    panels = []
    panels.append(("Original Image", _denormalize(img_t), None))

    if trimap is not None:
        raw_trimap = np.array(trimap.resize((img_size, img_size), Image.NEAREST))
        panels.append(("GT Trimap (1=fg)", (raw_trimap == 1).astype(float), "gray"))
    else:
        panels.append(("GT Trimap", np.zeros((img_size, img_size)), "gray"))

    panels.append(("Patch Mask (6x6)", mask_t.reshape(6, 6).numpy(), "viridis"))

    if attn is not None:
        attn_mean = attn[0].detach().mean(dim=0).mean(dim=0).reshape(6, 6).cpu().numpy()
        panels.append(("Attention Map", attn_mean, "magma"))

    panels.append((f"POST-GradCAM\n(pred={pred_name})", post_cam.heatmap, "jet"))
    panels.append((f"PRE-GradCAM\n(pred={pred_name})", pre_cam.heatmap, "jet"))
    panels.append((f"Integrated Gradients\n(pred={pred_name})", ig_res.heatmap, "inferno"))

    n_cols = len(panels)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.6))
    if n_cols == 1:
        axes = [axes]

    for ax, (title, arr, cmap) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(f"{os.path.basename(image_path)} — {cond_label}", fontsize=11, fontweight="bold")
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_all_pinned_comparisons(
    models: dict,
    test_triplets: List[Tuple[str, int, str]],
    device: torch.device,
    out_dir: str = "results/figures/comparisons",
    num_pinned: int = 6,
):
    """Generates comparison grids for fixed pinned images across all models and conditions."""
    os.makedirs(out_dir, exist_ok=True)
    pinned = sorted(test_triplets, key=lambda t: t[0])[:num_pinned]

    written_paths = []
    for img_path, label, trimap_path in pinned:
        stem = os.path.splitext(os.path.basename(img_path))[0]

        # 1. One-head baseline
        p1 = generate_comparison_grid_for_image(
            img_path, trimap_path, models["one_head_baseline"], device,
            mask_mode="none",
            out_path=f"{out_dir}/{stem}_one_head_baseline.png"
        )
        written_paths.append(p1)

        # 2. One-head masked (uniform test)
        p2 = generate_comparison_grid_for_image(
            img_path, trimap_path, models["one_head_masked"], device,
            mask_mode="uniform",
            out_path=f"{out_dir}/{stem}_one_head_masked_uniform.png"
        )
        written_paths.append(p2)

        # 3. Two-head baseline
        p3 = generate_comparison_grid_for_image(
            img_path, trimap_path, models["two_head_baseline"], device,
            mask_mode="none",
            out_path=f"{out_dir}/{stem}_two_head_baseline.png"
        )
        written_paths.append(p3)

        # 4. Two-head masked (uniform test)
        p4 = generate_comparison_grid_for_image(
            img_path, trimap_path, models["two_head_masked"], device,
            mask_mode="uniform",
            out_path=f"{out_dir}/{stem}_two_head_masked_uniform.png"
        )
        written_paths.append(p4)

        # 5. Two-head masked (oracle GT test)
        p5 = generate_comparison_grid_for_image(
            img_path, trimap_path, models["two_head_masked"], device,
            mask_mode="gt_trimap",
            out_path=f"{out_dir}/{stem}_two_head_masked_oracle.png"
        )
        written_paths.append(p5)

    print(f"Generated {len(written_paths)} comparison figures under {out_dir}")
    return written_paths
