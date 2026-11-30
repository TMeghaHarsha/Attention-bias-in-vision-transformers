"""
Alternative explanation methods for Vision Transformers.

Implements Integrated Gradients (Sundararajan et al., 2017), an axiomatic attribution
method satisfying Completeness and Implementation Invariance. The gradient of the class
score y^c is path-integrated from a neutral baseline (black image, x_0 = 0) to the input x:

    IG_i(x) = (x_i - x'_i) * (1/M) * sum_{m=1}^M [ d y^c / d x_i ( x' + (m/M)*(x - x') ) ]

This propagates gradients through the entire network (CNN classifier, LayerNorm,
residual connections, and attention mechanisms), providing an axiomatic explanation
directly comparable to Grad-CAM.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .gradcam import integrated_gradients, IntegratedGradientsResult
from .model import ViTWithCNNClassifier, BaselineViT, DualHeadViT


@dataclass
class ExplanationResult:
    heatmap: np.ndarray             # (H, W) in [0, 1]
    patch_attribution: np.ndarray   # (grid, grid) patch-level attribution in [0, 1]
    predicted_class_idx: int
    condition: str
    method: str = "integrated_gradients"
    signed_attribution: Optional[np.ndarray] = None
    completeness_error: Optional[float] = None


def generate_integrated_gradients(
    model,
    image: torch.Tensor,
    target_class_idx: int,
    device,
    condition: str,
    mask: Optional[torch.Tensor] = None,
    steps: int = 25,
    patch_size: int = 16,
) -> ExplanationResult:
    """
    Computes Integrated Gradients for an input image using the canonical implementation.
    Preserves signed attribution internally while providing normalized spatial heatmaps.
    """
    model.eval()
    image = image.to(device)
    if mask is not None:
        mask = mask.to(device)

    # Use canonical implementation from gradcam.py
    ig_res = integrated_gradients(
        model=model,
        image=image,
        target_class_idx=target_class_idx,
        mask=mask,
        num_steps=steps,
        positive_only=False,
    )

    signed_map = ig_res.signed_map
    abs_map = np.abs(signed_map)
    a_min, a_max = float(abs_map.min()), float(abs_map.max())
    heatmap = (abs_map - a_min) / (a_max - a_min) if a_max > a_min else abs_map

    # Patch-level attribution: average-pool over patch blocks (16x16)
    grid_size = image.shape[2] // patch_size
    abs_tensor = torch.as_tensor(abs_map, device=device).unsqueeze(0).unsqueeze(0)
    patch_attr = F.adaptive_avg_pool2d(abs_tensor, (grid_size, grid_size))[0, 0].detach().cpu().numpy()
    p_min, p_max = float(patch_attr.min()), float(patch_attr.max())
    patch_attr_norm = (patch_attr - p_min) / (p_max - p_min) if p_max > p_min else patch_attr

    with torch.no_grad():
        if isinstance(model, ViTWithCNNClassifier):
            logits = model(image, mask=mask) if model.num_mask_heads > 0 else model(image)
        elif isinstance(model, DualHeadViT):
            logits = model(image, mask=mask)
        else:
            logits = model(image)
        pred_idx = logits.argmax(dim=1).item()

    return ExplanationResult(
        heatmap=heatmap,
        patch_attribution=patch_attr_norm,
        predicted_class_idx=pred_idx,
        condition=condition,
        method="integrated_gradients",
        signed_attribution=signed_map,
        completeness_error=ig_res.completeness_error,
    )
