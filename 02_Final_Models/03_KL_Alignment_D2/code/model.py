"""
Model architecture for the Phase 1 masking experiment with CNN spatial classifier.

This module provides:
1. Shared CNNClassifier operating on (B, 128, 6, 6) spatial patch representations.
2. Modular MultiHeadAttention supporting both learned heads and mask-guided buffer heads.
3. Pre-attention and post-attention activation capture for Grad-CAM.
4. The four canonical architectures required for Phase 1:
   - Architecture A:
       * one_head_baseline: 1 learned head, 0 mask head
       * one_head_masked:   1 learned head + 1 EXTRA mask-guided head (2 total heads)
   - Architecture B:
       * two_head_baseline: 2 learned heads, 0 mask head
       * two_head_masked:   2 learned heads + 1 EXTRA mask-guided head (3 total heads)
5. Preserved historical classes (DualHeadViT, BaselineViT) for backwards compatibility.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Spatial Patch Embedding & Components
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """
    Extracts non-overlapping patches from (B, C, H, W) images and projects
    them into embedding space (B, N, D).
    Patches are extracted and flattened in standard row-major order:
        patch index i = r * grid + c
    """
    def __init__(self, img_size: int = 96, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 128):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.num_patches = self.grid ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                  # (B, embed_dim, grid, grid)
        x = x.flatten(2).transpose(1, 2)   # (B, num_patches, embed_dim), row-major
        return x


class CNNClassifier(nn.Module):
    """
    Shared lightweight CNN classifier operating on the spatial patch representation:
        Input:  (B, 128, 6, 6)
        Output: (B, num_classes)

    Design rationale:
      - Operates explicitly on the 6x6 2D spatial arrangement of the 36 patches.
      - 2 small Conv2D layers (3x3 kernel, padding=1) with BatchNorm and ReLU.
      - Global Adaptive Average Pooling down to (B, hidden_dim//2, 1, 1).
      - Linear readout to 2 class logits.
      - Used identically across ALL four architecture families.
    """
    def __init__(self, in_channels: int = 128, hidden_dim: int = 64, num_classes: int = 2):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1)  # 32
        self.bn2 = nn.BatchNorm2d(hidden_dim // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_dim // 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 128, 6, 6)
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


# ---------------------------------------------------------------------------
# 2. Attention Heads (Learned & Fixed Mask-Guided)
# ---------------------------------------------------------------------------

class FixedSemanticHead(nn.Module):
    """
    Mask-guided attention head.
    Attention distribution is externally supplied by the trimap mask.
    Value transform is a persistent registered BUFFER with ZERO trainable parameters.
    """
    def __init__(self, embed_dim: int, head_dim: int, seed: int = 0):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = head_dim
        self.value_activation: Optional[torch.Tensor] = None
        g = torch.Generator().manual_seed(seed)
        w = torch.empty(embed_dim, head_dim)
        nn.init.orthogonal_(w, generator=g)
        self.register_buffer("v_proj_weight", w, persistent=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x:    (B, N, embed_dim)
        mask: (B, N) normalized patch distribution
        """
        B, N, _ = x.shape
        v = x @ self.v_proj_weight                # (B, N, head_dim)
        self.value_activation = v                  # captured immediately before A @ V
        if v.requires_grad:
            v.retain_grad()
        attn = mask.unsqueeze(1).expand(B, N, N)  # (B, N, N)
        out = attn @ v                            # (B, N, head_dim)
        return out, attn

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LearnedHead(nn.Module):
    """Standard trainable scaled dot-product attention head."""
    def __init__(self, embed_dim: int, head_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = head_dim
        self.q_proj = nn.Linear(embed_dim, head_dim)
        self.k_proj = nn.Linear(embed_dim, head_dim)
        self.v_proj = nn.Linear(embed_dim, head_dim)
        self.scale = head_dim ** -0.5
        self.value_activation: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        self.value_activation = v                  # captured immediately before A @ V
        if v.requires_grad:
            v.retain_grad()
        logits = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(logits, dim=-1)
        out = attn @ v
        return out, attn

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ModularMultiHeadAttention(nn.Module):
    """
    Flexible Multi-Head Attention module supporting any combination of
    learned attention heads and extra mask-guided buffer heads.
    Output from all heads is concatenated and projected back to embed_dim.
    """
    def __init__(
        self,
        embed_dim: int,
        num_learned: int,
        num_mask: int = 0,
        head_dim: int = 64,
        dropout: float = 0.1,
        fixed_head_seed: int = 0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_learned = num_learned
        self.num_mask = num_mask
        self.total_heads = num_learned + num_mask
        self.head_dim = head_dim
        self.value_activations: Optional[List[torch.Tensor]] = None

        self.learned_heads = nn.ModuleList([
            LearnedHead(embed_dim, head_dim) for _ in range(num_learned)
        ])
        self.mask_heads = nn.ModuleList([
            FixedSemanticHead(embed_dim, head_dim, seed=fixed_head_seed + i)
            for i in range(num_mask)
        ])

        total_concat_dim = self.total_heads * head_dim
        self.out_proj = nn.Linear(total_concat_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        head_outs = []
        attn_maps = []

        # 1. Run learned heads
        for lh in self.learned_heads:
            out_i, attn_i = lh(x)
            head_outs.append(out_i)
            if return_attn:
                attn_maps.append(attn_i)

        # 2. Run mask heads (if present)
        if self.num_mask > 0:
            if mask is None:
                raise ValueError("A patch mask tensor is required for models containing mask-guided heads.")
            for mh in self.mask_heads:
                out_m, attn_m = mh(x, mask)
                head_outs.append(out_m)
                if return_attn:
                    attn_maps.append(attn_m)

        self.value_activations = [
            head.value_activation for head in (*self.learned_heads, *self.mask_heads)
        ]

        # 3. Concatenate along channel dimension and project
        out = torch.cat(head_outs, dim=-1)
        out = self.dropout(self.out_proj(out))

        if return_attn:
            return out, torch.stack(attn_maps, dim=1)  # (B, total_heads, N, N)
        return out, None


# ---------------------------------------------------------------------------
# 3. Transformer Encoder Layer
# ---------------------------------------------------------------------------

class ModularEncoderLayer(nn.Module):
    """Transformer encoder layer with modular self-attention and MLP."""
    def __init__(
        self,
        embed_dim: int,
        attn_module: ModularMultiHeadAttention,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = attn_module
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        src: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        src2, attn = self.self_attn(src, mask=mask, return_attn=return_attn)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout(F.gelu(self.linear1(src))))
        src = self.norm2(src + self.dropout2(src2))
        return src, attn


# ---------------------------------------------------------------------------
# 4. ViT with Shared CNN Classifier
# ---------------------------------------------------------------------------

class ViTWithCNNClassifier(nn.Module):
    """
    Vision Transformer with shared 2D CNN classifier.
    Exposes layer-input, per-head pre-(A @ V), and post-attention Grad-CAM activations.
    """
    def __init__(
        self,
        num_learned_heads: int,
        num_mask_heads: int = 0,
        img_size: int = 96,
        patch_size: int = 16,
        in_chans: int = 3,
        num_classes: int = 2,
        embed_dim: int = 128,
        num_layers: int = 2,
        head_dim: int = 64,
        mlp_dim: int = 256,
        dropout: float = 0.1,
        fixed_head_seed: int = 0,
        cnn_hidden_dim: int = 64,
        arch_name: str = "custom",
    ):
        super().__init__()
        self.arch_name = arch_name
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.num_learned_heads = num_learned_heads
        self.num_mask_heads = num_mask_heads
        self.total_heads = num_learned_heads + num_mask_heads
        self.head_dim = head_dim

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.grid = self.patch_embed.grid

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            ModularEncoderLayer(
                embed_dim=embed_dim,
                attn_module=ModularMultiHeadAttention(
                    embed_dim=embed_dim,
                    num_learned=num_learned_heads,
                    num_mask=num_mask_heads,
                    head_dim=head_dim,
                    dropout=dropout,
                    fixed_head_seed=fixed_head_seed + l * 10,
                ),
                dim_feedforward=mlp_dim,
                dropout=dropout,
            )
            for l in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.cnn_classifier = CNNClassifier(
            in_channels=embed_dim, hidden_dim=cnn_hidden_dim, num_classes=num_classes
        )

        # Explainability activation holders; all retain their computation graphs.
        self.pre_attention_activation: Optional[torch.Tensor] = None
        self.pre_value_activations: Optional[List[torch.Tensor]] = None
        self.post_attention_activation: Optional[torch.Tensor] = None
        self.layer_attention_maps: Optional[List[torch.Tensor]] = None
        # Backwards compatibility alias
        self.gradcam_activation: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = x.shape[0]
        tokens = self.pos_drop(self.patch_embed(x) + self.pos_embed)

        last_attn = None
        layer_attention_maps = []
        self.pre_attention_activation = None
        self.pre_value_activations = None
        for idx, layer in enumerate(self.layers):
            is_last = (idx == len(self.layers) - 1)
            if is_last:
                # This is the input to the last attention block, not its V tensor.
                self.pre_attention_activation = tokens
                if tokens.requires_grad:
                    tokens.retain_grad()

            tokens, last_attn = layer(tokens, mask=mask, return_attn=return_attn)
            if is_last:
                # Per-head tensors are V immediately before attention-weighted aggregation.
                self.pre_value_activations = layer.self_attn.value_activations
            if return_attn and last_attn is not None:
                layer_attention_maps.append(last_attn)

        self.layer_attention_maps = layer_attention_maps if return_attn else None

        # Post-encoder LayerNorm output
        post_tokens = self.norm(tokens)
        self.post_attention_activation = post_tokens
        self.gradcam_activation = post_tokens
        if post_tokens.requires_grad:
            post_tokens.retain_grad()

        # Reshape to spatial patch grid: (B, 36, 128) -> (B, 128, 6, 6)
        x_spatial = post_tokens.transpose(1, 2).reshape(B, self.embed_dim, self.grid, self.grid)
        logits = self.cnn_classifier(x_spatial)

        if return_attn:
            return logits, last_attn
        return logits

    def mask_head_buffers(self) -> Dict[str, torch.Tensor]:
        """All mask-guided head projection buffers across layers (for bit-level verification)."""
        buffers = {}
        for l_idx, layer in enumerate(self.layers):
            for h_idx, head in enumerate(layer.self_attn.mask_heads):
                buffers[f"layer{l_idx}.mask_head{h_idx}.v_proj_weight"] = head.v_proj_weight.clone()
        return buffers

    def learned_head_state(self) -> Dict[str, dict]:
        """Learned attention head state across layers."""
        state = {}
        for l_idx, layer in enumerate(self.layers):
            for h_idx, head in enumerate(layer.self_attn.learned_heads):
                state[f"layer{l_idx}.learned_head{h_idx}"] = {
                    k: v.clone() for k, v in head.state_dict().items()
                }
        return state


# ---------------------------------------------------------------------------
# 5. Canonical Four Architecture Constructors
# ---------------------------------------------------------------------------

def one_head_baseline(**kwargs) -> ViTWithCNNClassifier:
    """Architecture A Baseline: 1 learned attention head, 0 mask head."""
    return ViTWithCNNClassifier(
        num_learned_heads=1,
        num_mask_heads=0,
        arch_name="one_head_baseline",
        **kwargs,
    )


def one_head_masked(**kwargs) -> ViTWithCNNClassifier:
    """Architecture A Masked: 1 learned attention head + 1 EXTRA mask-guided head (2 total heads)."""
    return ViTWithCNNClassifier(
        num_learned_heads=1,
        num_mask_heads=1,
        arch_name="one_head_masked",
        **kwargs,
    )


def two_head_baseline(**kwargs) -> ViTWithCNNClassifier:
    """Architecture B Baseline: 2 learned attention heads, 0 mask head."""
    return ViTWithCNNClassifier(
        num_learned_heads=2,
        num_mask_heads=0,
        arch_name="two_head_baseline",
        **kwargs,
    )


def two_head_masked(**kwargs) -> ViTWithCNNClassifier:
    """Architecture B Masked: 2 learned attention heads + 1 EXTRA mask-guided head (3 total heads)."""
    return ViTWithCNNClassifier(
        num_learned_heads=2,
        num_mask_heads=1,
        arch_name="two_head_masked",
        **kwargs,
    )


def build_vit_model(arch_name: str, **kwargs) -> ViTWithCNNClassifier:
    """Factory creating any of the four models by name."""
    dispatch = {
        "one_head_baseline": one_head_baseline,
        "one_head_masked": one_head_masked,
        "two_head_baseline": two_head_baseline,
        "two_head_masked": two_head_masked,
    }
    if arch_name not in dispatch:
        raise ValueError(f"Unknown architecture '{arch_name}'. Options: {list(dispatch.keys())}")
    return dispatch[arch_name](**kwargs)


def get_architecture_summary(model: ViTWithCNNClassifier) -> dict:
    """Generates the architecture sanity-check statistics dictionary."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mask_buf_elements = sum(
        b.numel() for name, b in model.named_buffers() if "v_proj_weight" in name
    )
    total_buf_elements = sum(b.numel() for b in model.buffers())
    return {
        "architecture": model.arch_name,
        "transformer_layers": model.num_layers,
        "total_attention_heads": model.total_heads,
        "learned_heads": model.num_learned_heads,
        "mask_guided_heads": model.num_mask_heads,
        "embedding_dim": model.embed_dim,
        "transformer_output_shape": f"(B, {model.num_patches}, {model.embed_dim})",
        "cnn_input_shape": f"(B, {model.embed_dim}, {model.grid}, {model.grid})",
        "cnn_architecture": "Conv2d(128,64,3)->BN->ReLU -> Conv2d(64,32,3)->BN->ReLU -> AdaptAvgPool2d((1,1)) -> Linear(32,2)",
        "trainable_parameters": trainable,
        "mask_buffer_parameters": mask_buf_elements,
        "total_buffer_elements": total_buf_elements,
    }


# ---------------------------------------------------------------------------
# 6. Preserved Historical Classes (for Backwards Compatibility)
# ---------------------------------------------------------------------------

class DualHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, dropout: float = 0.1, fixed_head_seed: int = 0):
        super().__init__()
        assert embed_dim % 2 == 0
        head_dim = embed_dim // 2
        self.head1 = FixedSemanticHead(embed_dim, head_dim, seed=fixed_head_seed)
        self.head2 = LearnedHead(embed_dim, head_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, head_mode: str = "both",
                return_attn: bool = False):
        B, N, C = x.shape
        out1, attn1 = self.head1(x, mask)
        out2, attn2 = self.head2(x)

        if head_mode == "both":
            out = torch.cat([out1, out2], dim=-1)
        elif head_mode == "head1_only":
            out = torch.cat([out1, torch.zeros_like(out2)], dim=-1)
        elif head_mode == "head2_only":
            out = torch.cat([torch.zeros_like(out1), out2], dim=-1)
        else:
            raise ValueError(f"Unknown head_mode: {head_mode}")

        out = self.dropout(self.out_proj(out))
        if return_attn:
            return out, torch.stack([attn1, attn2], dim=1)
        return out, None


class EncoderLayer(nn.Module):
    def __init__(self, d_model, attn_module: nn.Module, dim_feedforward=256, dropout=0.1,
                 dual_head: bool = True):
        super().__init__()
        self.self_attn = attn_module
        self.dual_head = dual_head
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, mask=None, head_mode="both", return_attn=False):
        if self.dual_head:
            src2, attn = self.self_attn(src, mask=mask, head_mode=head_mode, return_attn=return_attn)
        else:
            src2, attn = self.self_attn(src, return_attn=return_attn)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout(F.gelu(self.linear1(src))))
        src = self.norm2(src + self.dropout2(src2))
        return src, attn


class StandardMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=2, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, return_attn=False):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(logits, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.dropout(self.out_proj(out))
        return out, (attn if return_attn else None)


class _ViTBackbone(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, embed_dim, num_classes, dropout):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.grid = self.patch_embed.grid
        self.embed_dim = embed_dim

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        self.norm = nn.LayerNorm(embed_dim)
        self.head_dropout = nn.Dropout(0.3)
        self.head = nn.Linear(self.num_patches * embed_dim, num_classes)
        self.gradcam_activation = None
        self.layer_attention_maps: Optional[List[torch.Tensor]] = None

    def _finish_forward(self, x, B, return_attn, all_attn):
        x = self.norm(x)
        self.gradcam_activation = x
        if x.requires_grad:
            x.retain_grad()
        flat = x.reshape(B, self.num_patches * self.embed_dim)
        flat = self.head_dropout(flat)
        logits = self.head(flat)
        if return_attn:
            return logits, all_attn
        return logits


class DualHeadViT(_ViTBackbone):
    def __init__(self, img_size=96, patch_size=16, in_chans=3, num_classes=2,
                 embed_dim=128, num_layers=2, mlp_dim=256, dropout=0.1,
                 fixed_head_seed: int = 0):
        super().__init__(img_size, patch_size, in_chans, embed_dim, num_classes, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(
                embed_dim,
                DualHeadAttention(embed_dim, dropout=dropout, fixed_head_seed=fixed_head_seed),
                dim_feedforward=mlp_dim, dropout=dropout, dual_head=True,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, mask: torch.Tensor, head_mode: str = "both", return_attn: bool = False):
        B = x.shape[0]
        x = self.pos_drop(self.patch_embed(x) + self.pos_embed)
        last_attn = None
        layer_attention_maps = []
        for layer in self.layers:
            x, last_attn = layer(x, mask=mask, head_mode=head_mode, return_attn=return_attn)
            if return_attn and last_attn is not None:
                layer_attention_maps.append(last_attn)
        self.layer_attention_maps = layer_attention_maps if return_attn else None
        return self._finish_forward(x, B, return_attn, last_attn)

    def head1_buffers(self):
        return {f"layer{i}.head1.v_proj_weight": layer.self_attn.head1.v_proj_weight.clone()
                for i, layer in enumerate(self.layers)}

    def head2_state(self):
        return {f"layer{i}.head2": {k: v.clone() for k, v in layer.self_attn.head2.state_dict().items()}
                for i, layer in enumerate(self.layers)}


class BaselineViT(_ViTBackbone):
    def __init__(self, img_size=96, patch_size=16, in_chans=3, num_classes=2,
                 embed_dim=128, num_layers=2, num_heads=2, mlp_dim=256, dropout=0.1):
        super().__init__(img_size, patch_size, in_chans, embed_dim, num_classes, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(
                embed_dim,
                StandardMultiHeadAttention(embed_dim, num_heads=num_heads, dropout=dropout),
                dim_feedforward=mlp_dim, dropout=dropout, dual_head=False,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, return_attn: bool = False):
        B = x.shape[0]
        x = self.pos_drop(self.patch_embed(x) + self.pos_embed)
        last_attn = None
        layer_attention_maps = []
        for layer in self.layers:
            x, last_attn = layer(x, return_attn=return_attn)
            if return_attn and last_attn is not None:
                layer_attention_maps.append(last_attn)
        self.layer_attention_maps = layer_attention_maps if return_attn else None
        return self._finish_forward(x, B, return_attn, last_attn)
