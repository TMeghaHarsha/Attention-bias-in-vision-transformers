"""
Grad-CAM implementations for the Phase 1 ViT masking experiment.

Supports:
1. POST_ATTENTION_GRADCAM:
   Feature representation captured AFTER the final Transformer layer's attention & MLP:
       A = (B, 36, 128)
       alpha[b, k] = mean_i (d y^c / d A[b, i, k])
       CAM_i = ReLU(sum_k alpha[b, k] * A[b, i, k])
   This is the standard corrected Grad-CAM formulation.

2. PRE_LAYER_ATTENTION_GRADCAM:
   Input patch tokens captured immediately BEFORE the final layer's self-attention:
       X_raw = (B, 36, 128)
       alpha[b, k] = mean_i (d y^c / d X_raw[b, i, k])
       CAM_i = ReLU(sum_k alpha[b, k] * X_raw[b, i, k])
   This is before the final attention block, not immediately before A @ V.

3. PRE_VALUE_GRADCAM:
   Raw per-head feature/value vectors captured immediately BEFORE the
   attention-weighted aggregation A @ V. Each head has V = (B, 36, head_dim);
   head CAMs are independently normalized then averaged. The class-score
   gradient is taken through the downstream A @ V computation, so the
   attention weights participate in the gradient at this raw feature level.

4. OLD_ELEMENTWISE_GRADCAM:
   Historical formulation preserved for comparison:
       CAM_i = ReLU(sum_k A[b, i, k] * grad[b, i, k])
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .model import BaselineViT, DualHeadViT, ViTWithCNNClassifier


@dataclass
class AttentionRolloutResult:
    rollout_matrix: np.ndarray         # (36, 36) token propagation matrix
    patch_map: np.ndarray              # (6, 6) relevance map
    heatmap: np.ndarray                # resized to input image resolution
    layer_rollouts: list[np.ndarray]
    layer_residuals: list[np.ndarray]
    aggregation: str
    source: str


@dataclass
class IntegratedGradientsResult:
    heatmap: np.ndarray                # 2D signed or positive-only attribution map at image size
    attribution_map: np.ndarray        # same as heatmap for the current visualization mode
    target_class_idx: int
    completeness_error: float
    baseline: str
    num_steps: int
    positive_only: bool
    signed_map: Optional[np.ndarray] = None
    positive_map: Optional[np.ndarray] = None
    absolute_map: Optional[np.ndarray] = None
    target_score: Optional[float] = None
    baseline_score: Optional[float] = None


@dataclass
class GradCamResult:
    heatmap: np.ndarray        # (H, W) in [0, 1], upsampled to image resolution
    patch_cam: np.ndarray      # (grid, grid) patch-level CAM in [0, 1]
    predicted_class_idx: int
    condition: str
    method: str
    activation_name: str
    head_heatmaps: Optional[list[np.ndarray]] = None
    activation_shape: Optional[tuple[int, ...]] = None


def _extract_layer_attention_maps(
    model,
    image: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    head_mode: str = "both",
    include_mask_guided: bool = True,
) -> list[torch.Tensor]:
    """Return a per-layer list of attention tensors with shape (B, H, N, N)."""
    model.eval()
    if isinstance(model, ViTWithCNNClassifier):
        if model.num_mask_heads > 0 and mask is None:
            raise ValueError("A mask is required for masked ViTWithCNNClassifier models.")
        with torch.no_grad():
            _ = model(image, mask=mask, return_attn=True) if model.num_mask_heads > 0 else model(image, return_attn=True)
        return model.layer_attention_maps or []

    if isinstance(model, DualHeadViT):
        if mask is None:
            raise ValueError("DualHeadViT requires a per-sample patch mask.")
        with torch.no_grad():
            _ = model(image, mask=mask, head_mode=head_mode, return_attn=True)
        return getattr(model, "layer_attention_maps", None) or []

    if isinstance(model, BaselineViT):
        with torch.no_grad():
            _ = model(image, return_attn=True)
        return getattr(model, "layer_attention_maps", None) or []

    raise TypeError(f"Unsupported model type: {type(model)}")


def residual_aware_rollout(layer_head_attention: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Abnar & Zuidema residual-aware rollout for a list of (H, N, N) maps.

    Heads are averaged, then each layer is adjusted as A' = 0.5 A + 0.5 I.
    Later layers left-multiply earlier ones: rollout = A'_L @ ... @ A'_1.
    """
    if not layer_head_attention:
        raise ValueError("residual_aware_rollout requires at least one layer attention tensor.")
    num_tokens = layer_head_attention[0].shape[-1]
    device = layer_head_attention[0].device
    dtype = layer_head_attention[0].dtype
    identity = torch.eye(num_tokens, device=device, dtype=dtype)
    residuals: list[torch.Tensor] = []
    for attn in layer_head_attention:
        if attn.ndim != 3:
            raise ValueError(f"Expected (H, N, N) attention, got {tuple(attn.shape)}")
        averaged = attn.mean(dim=0)
        if not torch.allclose(averaged.sum(dim=-1), torch.ones_like(averaged.sum(dim=-1)), atol=1e-4, rtol=1e-4):
            averaged = F.softmax(averaged, dim=-1)
        residuals.append(0.5 * averaged + 0.5 * identity)
    rollout = torch.eye(num_tokens, device=device, dtype=dtype)
    for residual in residuals:
        rollout = residual @ rollout
    return rollout, residuals


def attention_rollout(
    model,
    image: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    head_mode: str = "both",
    include_mask_guided: bool = True,
    learned_only: bool = False,
    mask_head_only: bool = False,
) -> AttentionRolloutResult:
    """Residual-aware attention rollout following Abnar & Zuidema (ACL 2020).

    We aggregate attention per layer by first averaging heads, then applying the
    residual-aware adjustment A' = 0.5 A + 0.5 I, and finally multiplying the
    layer-wise propagation matrices in order. For the masked architecture we
    expose three variants:
      - learned_only: ignore the fixed mask-guided head
      - include_mask_guided: use all heads, including the semantic head
      - mask_head_only: keep only the fixed mask-guided head when present

    Because the model has no CLS token, we use the mean of the final-layer rows
    (over the final-layer tokens) as the token relevance vector. This gives a
    36-element input-token importance distribution that is then reshaped to the
    6x6 patch grid and interpolated to the image resolution.
    """
    if image.dim() != 4 or image.shape[0] != 1:
        raise ValueError("attention_rollout expects a single-image batch of shape (1, C, H, W).")

    if not include_mask_guided:
        learned_only = True

    layer_maps = _extract_layer_attention_maps(model, image, mask=mask, head_mode=head_mode)
    if not layer_maps:
        raise RuntimeError("No attention maps were produced by the model forward pass.")

    selected_layers: list[torch.Tensor] = []
    for layer_attn in layer_maps:
        attn = layer_attn[0]
        if hasattr(model, "num_mask_heads") and model.num_mask_heads > 0:
            learned_count = getattr(model, "num_learned_heads", attn.shape[0])
            if mask_head_only:
                sl = slice(learned_count, attn.shape[0])
            elif learned_only:
                sl = slice(0, learned_count)
            else:
                sl = slice(0, attn.shape[0])
            attn = attn[sl]
        elif hasattr(model, "layers") and hasattr(model.layers[0].self_attn, "num_learned"):
            learned_count = model.layers[0].self_attn.num_learned
            if mask_head_only:
                attn = attn[learned_count:]
            elif learned_only:
                attn = attn[:learned_count]
        if attn.ndim != 3:
            raise ValueError(f"Layer attention should be 3D (heads, N, N); got {tuple(attn.shape)}.")
        if attn.shape[0] == 0:
            raise ValueError("Head selection produced an empty attention tensor.")
        selected_layers.append(attn)

    rollout, layer_residuals_t = residual_aware_rollout(selected_layers)
    layer_rollouts = [mat.detach().cpu().numpy() for mat in layer_residuals_t]
    layer_residuals = list(layer_rollouts)
    num_tokens = selected_layers[0].shape[-1]

    relevance = rollout.mean(dim=0)
    patch_map_2d = relevance.reshape(int(np.sqrt(num_tokens)), int(np.sqrt(num_tokens))).detach().cpu().numpy()
    patch_min, patch_max = patch_map_2d.min(), patch_map_2d.max()
    if patch_max > patch_min:
        patch_map_2d = (patch_map_2d - patch_min) / (patch_max - patch_min)
    patch_map_2d = np.nan_to_num(patch_map_2d, nan=0.0, posinf=0.0, neginf=0.0)
    patch_map_4d = torch.from_numpy(patch_map_2d).float().reshape(1, 1, patch_map_2d.shape[0], patch_map_2d.shape[1])
    heatmap = F.interpolate(patch_map_4d, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0].numpy()

    return AttentionRolloutResult(
        rollout_matrix=rollout.detach().cpu().numpy(),
        patch_map=patch_map_2d,
        heatmap=heatmap,
        layer_rollouts=layer_rollouts,
        layer_residuals=layer_residuals,
        aggregation="mean over final-layer query positions after residual-aware rollout",
        source=(
            "mask_head_only" if mask_head_only
            else ("learned_only" if (learned_only or not include_mask_guided) else "all_heads")
        ),
    )


def integrated_gradients(
    model,
    image: torch.Tensor,
    target_class_idx: int,
    mask: Optional[torch.Tensor] = None,
    baseline: Optional[torch.Tensor] = None,
    num_steps: int = 25,
    positive_only: bool = False,
    head_mode: str = "both",
) -> IntegratedGradientsResult:
    """Compute integrated gradients for the selected class score.

    We use a zero-valued baseline in normalized image space, which matches the
    standard dataset mean / zero-centered preprocessing used by the model. The
    target class is chosen explicitly by the caller (not inferred from the model's
    prediction) so that ground-truth-target attribution is well-defined.
    """
    if image.dim() != 4 or image.shape[0] != 1:
        raise ValueError("integrated_gradients expects a single-image batch of shape (1, C, H, W).")

    baseline_img = torch.zeros_like(image) if baseline is None else baseline.to(image.device).clone()
    image_np = image.detach().clone()
    if image_np.shape != baseline_img.shape:
        raise ValueError(f"Baseline shape {tuple(baseline_img.shape)} does not match image shape {tuple(image_np.shape)}")

    model.eval()
    model.zero_grad(set_to_none=True)

    x_hat = image_np.clone().detach().requires_grad_(True)
    original_score = model(x_hat, mask=mask.to(image.device) if mask is not None else None) if isinstance(model, ViTWithCNNClassifier) else model(x_hat, mask=mask.to(image.device) if mask is not None else None, head_mode=head_mode)
    if isinstance(model, BaselineViT):
        original_score = model(x_hat)
    target_score = original_score[0, target_class_idx]
    baseline_score = model(baseline_img.to(image.device), mask=mask.to(image.device) if mask is not None else None) if isinstance(model, ViTWithCNNClassifier) else model(baseline_img.to(image.device), mask=mask.to(image.device) if mask is not None else None, head_mode=head_mode)
    if isinstance(model, BaselineViT):
        baseline_score = model(baseline_img.to(image.device))
    baseline_score = baseline_score[0, target_class_idx]

    grad_total = torch.zeros_like(image)
    for step_idx in range(num_steps):
        alpha = (step_idx + 1) / num_steps
        x_interp = baseline_img + alpha * (image - baseline_img)
        x_interp = x_interp.to(image.device).clone().requires_grad_(True)
        if isinstance(model, ViTWithCNNClassifier):
            logits = model(x_interp, mask=mask.to(image.device) if mask is not None else None)
        elif isinstance(model, BaselineViT):
            logits = model(x_interp)
        else:
            logits = model(x_interp, mask=mask.to(image.device) if mask is not None else None, head_mode=head_mode)
        score = logits[0, target_class_idx]
        grad = torch.autograd.grad(score, x_interp, retain_graph=(step_idx < num_steps - 1), allow_unused=False)[0]
        grad_total = grad_total + grad * (image - baseline_img) / num_steps

    raw_signed = grad_total.sum(dim=1, keepdim=True)[0, 0].detach().cpu().numpy()
    positive_map = np.clip(raw_signed, 0.0, None)
    absolute_map = np.abs(raw_signed)

    if positive_only:
        attribution = torch.clamp(grad_total.sum(dim=1, keepdim=True)[0], min=0.0)
    else:
        attribution = grad_total.sum(dim=1, keepdim=True)[0]
    heatmap = attribution.detach().cpu().numpy()
    if heatmap.shape[0] == 1:
        heatmap = heatmap[0]
    heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=0.0, neginf=0.0)

    completeness = float((target_score - baseline_score).detach().cpu().item())
    approx_total = float(grad_total.sum().detach().cpu().item())
    completeness_error = abs(completeness - approx_total)

    return IntegratedGradientsResult(
        heatmap=heatmap,
        attribution_map=heatmap,
        target_class_idx=target_class_idx,
        completeness_error=completeness_error,
        baseline="zero baseline in normalized image space (ImageNet dataset mean color)",
        num_steps=num_steps,
        positive_only=positive_only,
        signed_map=raw_signed,
        positive_map=positive_map,
        absolute_map=absolute_map,
        target_score=float(target_score.detach().cpu().item()),
        baseline_score=float(baseline_score.detach().cpu().item()),
    )


def generate_gradcam(
    model,
    image: torch.Tensor,
    target_class_idx: int,
    device,
    condition: str,
    mask: Optional[torch.Tensor] = None,
    method: str = "post_attention",
    head_mode: str = "both",
) -> GradCamResult:
    """
    Computes Grad-CAM attribution for a single image sample.

    model:   ViTWithCNNClassifier, BaselineViT, or DualHeadViT
    image:   (1, C, H, W)
    mask:    (1, N) patch importance mask (required for masked models)
    method:  'post_attention', 'pre_layer_attention' (legacy alias: 'pre_attention'),
             'pre_value', or 'old_elementwise'
    """
    model.eval()
    model.zero_grad()
    image = image.to(device).clone()
    image.requires_grad_()

    # Forward pass
    if isinstance(model, ViTWithCNNClassifier):
        if model.num_mask_heads > 0:
            if mask is None:
                raise ValueError(f"Model '{model.arch_name}' requires an explicit mask for condition '{condition}'.")
            logits = model(image, mask=mask.to(device))
        else:
            logits = model(image)
    elif isinstance(model, DualHeadViT):
        if mask is None:
            raise ValueError(f"DualHeadViT requires an explicit mask for condition '{condition}'.")
        logits = model(image, mask=mask.to(device), head_mode=head_mode)
    elif isinstance(model, BaselineViT):
        logits = model(image)
    else:
        raise TypeError(f"Unsupported model type: {type(model)}")

    target_score = logits[0, target_class_idx]
    target_score.backward()

    # Select activation and gradient depending on method
    pre_value_head_cams = None
    if method == "pre_value":
        activations = getattr(model, "pre_value_activations", None)
        if not activations:
            raise RuntimeError("Model exposes no pre-multiplication value activations.")
        pre_value_head_cams = []
        for head_index, activation in enumerate(activations):
            gradient = activation.grad
            if gradient is None:
                raise RuntimeError(
                    f"Pre-multiplication value activation for head {head_index + 1} "
                    "retained no gradient."
                )
            alpha = gradient.mean(dim=1)
            head_cam = F.relu((activation * alpha.unsqueeze(1)).sum(dim=2))
            head_cam_2d = head_cam.reshape(1, -1)
            head_min, head_max = head_cam_2d.min(), head_cam_2d.max()
            if head_max > head_min:
                head_cam_2d = (head_cam_2d - head_min) / (head_max - head_min)
            pre_value_head_cams.append(head_cam_2d)
        cam = torch.stack(pre_value_head_cams, dim=0).mean(dim=0)
        activation_shape = tuple(activations[0].shape)
        activation_name =         "raw per-head feature/value vectors immediately before A @ V; gradients flow through attention-weighted aggregation"
        activation = None
    elif method in ("pre_layer_attention", "pre_attention"):
        if not hasattr(model, "pre_attention_activation") or model.pre_attention_activation is None:
            raise RuntimeError("Model does not expose 'pre_attention_activation'. Use ViTWithCNNClassifier.")
        activation = model.pre_attention_activation  # (1, N, D)
        gradient = activation.grad
        activation_shape = tuple(activation.shape)
        activation_name = "input patch tokens to the final encoder layer's attention block"
    elif method in ("post_attention", "old_elementwise"):
        if hasattr(model, "post_attention_activation") and model.post_attention_activation is not None:
            activation = model.post_attention_activation  # (1, N, D)
        elif hasattr(model, "gradcam_activation") and model.gradcam_activation is not None:
            activation = model.gradcam_activation
        else:
            raise RuntimeError("Model exposes no post-attention Grad-CAM activation.")
        gradient = activation.grad
        activation_shape = tuple(activation.shape)
        activation_name = "final normalized patch tokens after the transformer, before the CNN classifier"
    else:
        raise ValueError(
            f"Unknown Grad-CAM method: '{method}'. Choose 'post_attention', "
            "'pre_layer_attention', 'pre_value', or 'old_elementwise'."
        )

    if method != "pre_value" and gradient is None:
        raise RuntimeError(f"Activation for method '{method}' retained no gradient; check backward pass.")

    # Compute CAM
    if method == "pre_value":
        pass
    elif method == "old_elementwise":
        # Legacy element-wise product formulation
        cam = F.relu((activation * gradient).sum(dim=2))  # (1, N)
    else:
        # Standard formulation: spatially pooled alpha channel weights
        alpha = gradient.mean(dim=1)  # (1, D)
        cam = F.relu((activation * alpha.unsqueeze(1)).sum(dim=2))  # (1, N)

    grid_size = int(math.sqrt(cam.shape[1]))
    patch_cam_2d = cam.reshape(grid_size, grid_size)
    p_min, p_max = patch_cam_2d.min(), patch_cam_2d.max()
    if p_max > p_min:
        patch_cam_norm = (patch_cam_2d - p_min) / (p_max - p_min)
    else:
        patch_cam_norm = patch_cam_2d

    cam_4d = cam.reshape(1, 1, grid_size, grid_size)
    cam_min, cam_max = cam_4d.min(), cam_4d.max()
    if cam_max > cam_min:
        cam_4d = (cam_4d - cam_min) / (cam_max - cam_min)
    head_heatmaps = None
    if pre_value_head_cams is not None:
        head_heatmaps = []
        for head_cam in pre_value_head_cams:
            head_2d = head_cam.reshape(grid_size, grid_size)
            head_4d = head_2d.reshape(1, 1, grid_size, grid_size)
            head_upsampled = F.interpolate(
                head_4d, size=(image.shape[2], image.shape[3]),
                mode="bilinear", align_corners=False,
            )
            head_heatmaps.append(head_upsampled[0, 0].detach().cpu().numpy())

    cam_resized = F.interpolate(
        cam_4d, size=(image.shape[2], image.shape[3]), mode="bilinear", align_corners=False
    )
    heatmap = cam_resized[0, 0].detach().cpu().numpy()
    predicted_class_idx = logits.argmax(dim=1).item()

    return GradCamResult(
        heatmap=heatmap,
        patch_cam=patch_cam_norm.detach().cpu().numpy(),
        predicted_class_idx=predicted_class_idx,
        condition=condition,
        method=method,
        activation_name=activation_name,
        head_heatmaps=head_heatmaps,
        activation_shape=activation_shape,
    )


def generate_gradcam_comparison(
    model: ViTWithCNNClassifier,
    image: torch.Tensor,
    target_class_idx: int,
    device,
    condition: str,
    mask: Optional[torch.Tensor] = None,
) -> tuple[dict[str, GradCamResult], torch.Tensor, torch.Tensor]:
    """Compute pre-V, pre-layer-input, and post-attention maps from one forward."""
    if not isinstance(model, ViTWithCNNClassifier):
        raise TypeError("Multi-method Grad-CAM comparison requires ViTWithCNNClassifier.")
    if model.num_mask_heads > 0 and mask is None:
        raise ValueError(f"Model '{model.arch_name}' requires a mask for condition '{condition}'.")

    model.eval()
    model.zero_grad(set_to_none=True)
    image = image.to(device).clone().requires_grad_(True)
    logits, attention = model(
        image,
        mask=mask.to(device) if mask is not None else None,
        return_attn=True,
    )
    value_activations = model.pre_value_activations
    layer_input = model.pre_attention_activation
    post_activation = model.post_attention_activation
    if not value_activations or layer_input is None or post_activation is None or attention is None:
        raise RuntimeError("The forward pass did not expose all expected Grad-CAM activations.")

    activations = [*value_activations, layer_input, post_activation]
    gradients = torch.autograd.grad(logits[0, target_class_idx], activations)
    num_values = len(value_activations)
    value_gradients = gradients[:num_values]
    layer_gradient = gradients[num_values]
    post_gradient = gradients[num_values + 1]

    head_cams = [
        _gradcam_patch_map(activation, gradient, normalize=True)
        for activation, gradient in zip(value_activations, value_gradients)
    ]
    value_cam = torch.stack(head_cams, dim=0).mean(dim=0)
    methods = {
        "pre_value": _gradcam_result(
            value_cam,
            image,
            target_class_idx,
            logits,
            condition,
            "pre_value",
            "per-head V tensors immediately before A @ V",
            value_activations[0],
            head_cams,
        ),
        "pre_layer_attention": _gradcam_result(
            _gradcam_patch_map(layer_input, layer_gradient),
            image,
            target_class_idx,
            logits,
            condition,
            "pre_layer_attention",
            "tokens input to the final encoder layer's attention block",
            layer_input,
        ),
        "post_attention": _gradcam_result(
            _gradcam_patch_map(post_activation, post_gradient),
            image,
            target_class_idx,
            logits,
            condition,
            "post_attention",
            "final normalized tokens after the Transformer and before the CNN classifier",
            post_activation,
        ),
    }
    return methods, logits.detach(), attention.detach()


def _gradcam_patch_map(
    activation: torch.Tensor,
    gradient: torch.Tensor,
    normalize: bool = False,
) -> torch.Tensor:
    alpha = gradient.mean(dim=1)
    cam = F.relu((activation * alpha.unsqueeze(1)).sum(dim=2))
    if normalize:
        minimum = cam.min(dim=1, keepdim=True).values
        maximum = cam.max(dim=1, keepdim=True).values
        cam = torch.where(maximum > minimum, (cam - minimum) / (maximum - minimum), torch.zeros_like(cam))
    return cam


def _gradcam_result(
    cam: torch.Tensor,
    image: torch.Tensor,
    target_class_idx: int,
    logits: torch.Tensor,
    condition: str,
    method: str,
    activation_name: str,
    activation: torch.Tensor,
    head_cams: Optional[list[torch.Tensor]] = None,
) -> GradCamResult:
    patch_count = cam.shape[1]
    grid_size = math.isqrt(patch_count)
    if grid_size * grid_size != patch_count:
        raise ValueError(f"Grad-CAM patch count is not square: {patch_count}")
    minimum = cam.min(dim=1, keepdim=True).values
    maximum = cam.max(dim=1, keepdim=True).values
    normalized_cam = torch.where(maximum > minimum, (cam - minimum) / (maximum - minimum), torch.zeros_like(cam))
    patch_cam = normalized_cam.reshape(grid_size, grid_size)
    cam_4d = normalized_cam.reshape(1, 1, grid_size, grid_size)
    heatmap = F.interpolate(
        cam_4d,
        size=image.shape[2:],
        mode="bilinear",
        align_corners=False,
    )[0, 0].detach().cpu().numpy()

    head_heatmaps = None
    if head_cams is not None:
        head_heatmaps = [
            F.interpolate(
                head_cam.reshape(1, 1, grid_size, grid_size),
                size=image.shape[2:],
                mode="bilinear",
                align_corners=False,
            )[0, 0].detach().cpu().numpy()
            for head_cam in head_cams
        ]
    return GradCamResult(
        heatmap=heatmap,
        patch_cam=patch_cam.detach().cpu().numpy(),
        predicted_class_idx=int(logits.argmax(dim=1).item()),
        condition=condition,
        method=method,
        activation_name=activation_name,
        head_heatmaps=head_heatmaps,
        activation_shape=tuple(activation.shape),
    )
