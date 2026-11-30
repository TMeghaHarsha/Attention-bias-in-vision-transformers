"""Shared rendering helpers for the combined experiment's diagnostic figures."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def normalize_for_display(heatmap: np.ndarray, *, gamma: float = 0.55) -> np.ndarray:
    """Min-max normalize a nonconstant map and boost lower activations gently."""
    heat = np.nan_to_num(np.asarray(heatmap, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    low, high = float(heat.min()), float(heat.max())
    span = high - low
    if span <= max(1e-12, max(abs(low), abs(high), 1.0) * 1e-7):
        return np.zeros_like(heat)
    heat = np.clip((heat - low) / span, 0.0, 1.0)
    return np.power(heat, gamma, dtype=np.float32)


def overlay_heatmap(axis, image: np.ndarray, heatmap: np.ndarray, title: str = "") -> None:
    """Render a vivid, aligned Grad-CAM overlay while keeping the image legible."""
    heat = normalize_for_display(heatmap, gamma=0.55)
    heat = gaussian_filter(heat, sigma=1.2)
    heat = normalize_for_display(heat, gamma=1.0)
    alpha = 0.6 * np.power(heat, 0.6, dtype=np.float32)
    axis.imshow(image, interpolation="bilinear")
    height, width = image.shape[:2]
    axis.imshow(heat, cmap="jet", vmin=0.0, vmax=1.0, alpha=alpha, interpolation="bicubic",
                extent=(-0.5, width - 0.5, height - 0.5, -0.5), origin="upper")
    if title:
        axis.set_title(title, fontsize=9)
    axis.axis("off")


def attention_matrix(axis, matrix: np.ndarray, *, vmax: float = 1.0, title: str = "") -> None:
    """Render query-averaged key relevance on the 6x6 patch grid."""
    values = np.nan_to_num(np.asarray(matrix, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if values.shape != (36, 36):
        raise ValueError(f"Expected attention matrix with 36 query and 36 key tokens; got {values.shape}")
    key_scores = values.mean(axis=0).reshape(6, 6)
    low, high = float(key_scores.min()), float(key_scores.max())
    if high - low <= max(1e-12, max(abs(low), abs(high), 1.0) * 1e-7):
        patch_map = np.full((6, 6), 0.5, dtype=np.float32)
    else:
        patch_map = np.clip((key_scores - low) / (high - low), 0.0, 1.0)
        patch_map = np.power(patch_map, 0.72, dtype=np.float32)
    image = axis.imshow(patch_map * vmax, cmap="viridis", vmin=0.0, vmax=vmax,
                        interpolation="nearest", origin="upper", aspect="equal")
    boundaries = np.arange(0.5, 6, 1)
    axis.set_xticks(boundaries, minor=True)
    axis.set_yticks(boundaries, minor=True)
    axis.grid(which="minor", color="white", linewidth=0.7, alpha=0.9)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.tick_params(which="both", bottom=False, left=False)
    if title:
        axis.set_title(title, fontsize=8)
    return image
