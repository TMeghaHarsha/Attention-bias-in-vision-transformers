"""Isolated next-phase D2 research models.

All variants retain the existing 96px / 16px / 36-token / 128-dim / 2-layer
custom backbone. The saliency_guided mode is explicitly an adaptation because
the source SM-ViT mechanism is CLS-query-only and this backbone has no CLS.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared_models.phase1_model import PatchEmbedding, CNNClassifier, LearnedHead


class BiasedLearnedHead(LearnedHead):
    """Scaled dot-product head with an optional patch-key logit bias."""
    def forward(self, x: torch.Tensor, key_bias: torch.Tensor | None = None):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        self.value_activation = v
        if v.requires_grad:
            v.retain_grad()
        logits = (q @ k.transpose(-2, -1)) * self.scale
        if key_bias is not None:
            logits = logits + (key_bias[:, None, :] if key_bias.ndim == 2 else key_bias)
        attn = F.softmax(logits, dim=-1)
        return attn @ v, attn


class ResearchAttention(nn.Module):
    def __init__(self, embed_dim=128, head_dim=64, heads=2, dropout=0.1):
        super().__init__()
        self.learned_heads = nn.ModuleList([BiasedLearnedHead(embed_dim, head_dim) for _ in range(heads)])
        self.out_proj = nn.Linear(heads * head_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, key_bias=None):
        pieces, maps = [], []
        for head in self.learned_heads:
            out, attn = head(tokens, key_bias)
            pieces.append(out)
            maps.append(attn)
        return self.dropout(self.out_proj(torch.cat(pieces, dim=-1))), torch.stack(maps, dim=1)


class ResearchBlock(nn.Module):
    def __init__(self, embed_dim=128, head_dim=64, mlp_dim=256, dropout=0.1):
        super().__init__()
        self.self_attn = ResearchAttention(embed_dim, head_dim, 2, dropout)
        self.linear1 = nn.Linear(embed_dim, mlp_dim)
        self.linear2 = nn.Linear(mlp_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, tokens, key_bias=None):
        attn_out, attn = self.self_attn(tokens, key_bias)
        tokens = self.norm1(tokens + self.dropout1(attn_out))
        mlp_out = self.linear2(self.dropout(F.gelu(self.linear1(tokens))))
        return self.norm2(tokens + self.dropout2(mlp_out)), attn


class ResearchD2(nn.Module):
    """Shared custom D2 trunk with saliency modes and optional segmentation head.

    mode:
      plain: no saliency modification (used only for architecture diagnostics)
      sm_guided_adaptation: source-inspired non-CLS guidance (not exact SM-ViT)
      additive_bias: preregistered additive key-logit bias
    """
    def __init__(self, mode="plain", segmentation=False, beta=0.5, coeff=0.3,
                 bias_layers=(0, 1), img_size=96, patch_size=16, embed_dim=128, layers=2, dropout=0.1):
        super().__init__()
        if mode not in {"plain", "sm_guided_adaptation", "additive_bias"}:
            raise ValueError(f"unknown mode: {mode}")
        self.mode, self.beta, self.coeff = mode, float(beta), float(coeff)
        self.bias_layers = tuple(int(i) for i in bias_layers)
        self.img_size, self.patch_size, self.embed_dim = img_size, patch_size, embed_dim
        self.grid = img_size // patch_size
        self.num_mask_heads = 0
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid**2, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([ResearchBlock(embed_dim, embed_dim // 2, embed_dim * 2, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(embed_dim)
        self.cnn_classifier = CNNClassifier(embed_dim, 64, 2)
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(embed_dim, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        ) if segmentation else None
        self.post_attention_activation = None
        self.pre_attention_activation = None
        self.layer_attention_maps = None
        self.pre_bias_attention_maps = None
        self.post_bias_attention_maps = None

    def _make_key_bias(self, saliency):
        if saliency is None:
            raise ValueError(f"{self.mode} requires image-derived patch saliency")
        if saliency.ndim == 4:
            saliency = F.adaptive_avg_pool2d(saliency.float(), (self.grid, self.grid)).flatten(1)
        elif saliency.ndim == 3:
            # Dataset saliency arrives as [B,H,W]; reduce spatial maps to the
            # same patch grid as the transformer tokens before biasing logits.
            saliency = F.adaptive_avg_pool2d(saliency[:, None].float(), (self.grid, self.grid)).flatten(1)
        elif saliency.ndim == 2 and saliency.shape[1] != self.grid**2:
            side = int(saliency.shape[1] ** 0.5)
            if side * side != saliency.shape[1]:
                raise ValueError(f"cannot pool flattened saliency with {saliency.shape[1]} values")
            saliency = F.adaptive_avg_pool2d(saliency.reshape(-1, 1, side, side).float(), (self.grid, self.grid)).flatten(1)
        saliency = saliency.to(dtype=self.pos_embed.dtype)
        if saliency.shape[1] != self.grid**2:
            raise ValueError(f"expected {self.grid**2} patch saliency values, got {saliency.shape}")
        saliency = saliency.clamp(0, 1)
        if self.mode == "additive_bias":
            centered = saliency - saliency.mean(dim=-1, keepdim=True)
            return self.beta * centered
        # No-CLS adaptation: apply a row-wise score-relative push to salient keys.
        # This changes the query target compared with official CLS-only SM-ViT.
        return saliency

    def forward(self, image, saliency=None, return_aux=False):
        tokens = self.pos_drop(self.patch_embed(image) + self.pos_embed)
        key_bias = self._make_key_bias(saliency) if self.mode != "plain" else None
        all_attn, pre_bias, post_bias = [], [], []
        self.pre_attention_activation = None
        for layer_index, block in enumerate(self.layers):
            if layer_index == len(self.layers) - 1:
                self.pre_attention_activation = tokens
            block_bias = key_bias if (self.mode != "additive_bias" or layer_index in self.bias_layers) else None
            if key_bias is not None and self.mode == "sm_guided_adaptation":
                # Match the source's score-relative scale but apply across all
                # queries because this D2 has no CLS token; explicit adaptation.
                # The source uses inverted mask semantics in its <0.5 condition.
                raw = []
                for head in block.self_attn.learned_heads:
                    q, k = head.q_proj(tokens), head.k_proj(tokens)
                    score = (q @ k.transpose(-2, -1)) * head.scale
                    raw.append(score.amax(dim=-1, keepdim=True))
                row_max = torch.stack(raw, dim=1).mean(dim=1)
                # Foreground-positive guidance is a custom no-CLS adaptation.
                block_bias = self.coeff * row_max * key_bias[:, None, :]
            if self.mode == "additive_bias":
                # Save attention immediately before and after bias for auditing.
                with torch.no_grad():
                    maps = []
                    for head in block.self_attn.learned_heads:
                        q, k = head.q_proj(tokens), head.k_proj(tokens)
                        maps.append(F.softmax((q @ k.transpose(-2, -1)) * head.scale, dim=-1))
                    pre_bias.append(torch.stack(maps, dim=1))
            tokens, attn = block(tokens, block_bias)
            all_attn.append(attn)
            if self.mode == "additive_bias":
                post_bias.append(attn.detach())
        tokens = self.norm(tokens)
        self.post_attention_activation = tokens
        self.layer_attention_maps = all_attn
        self.pre_bias_attention_maps = pre_bias if pre_bias else None
        self.post_bias_attention_maps = post_bias if post_bias else None
        spatial = tokens.transpose(1, 2).reshape(image.shape[0], self.embed_dim, self.grid, self.grid)
        logits = self.cnn_classifier(spatial)
        if self.segmentation_head is None:
            if return_aux:
                return {"logits": logits, "attention": all_attn}
            return logits
        seg_logits = F.interpolate(self.segmentation_head(spatial), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        if return_aux:
            return {"logits": logits, "segmentation_logits": seg_logits,
                    "attention": all_attn, "features": spatial}
        return logits, seg_logits


def salient_guided_d2(**kwargs):
    return ResearchD2(mode="sm_guided_adaptation", **kwargs)


def multitask_d2(**kwargs):
    return ResearchD2(mode="plain", segmentation=True, **kwargs)


def attention_bias_d2(**kwargs):
    return ResearchD2(mode="additive_bias", **kwargs)


def multitask_loss(logits, segmentation_logits, class_targets, trimap, lambda_seg=0.5,
                   ignore_boundary=False):
    """CE plus BCE+soft-Dice; optionally mask trimap label 3 from both terms.

    The original pilot convention (`ignore_boundary=False`) keeps label 1 as
    foreground and treats labels 2/3 as non-foreground. The boundary ablation
    uses only labels 1 and 2 and excludes label 3 from all segmentation loss.
    """
    ce = F.cross_entropy(logits, class_targets)
    if trimap.ndim == 3:
        trimap = trimap[:, None]
    target = (trimap == 1).to(segmentation_logits.dtype)
    valid = (trimap != 3).to(segmentation_logits.dtype) if ignore_boundary else torch.ones_like(target)
    if target.shape[-2:] != segmentation_logits.shape[-2:]:
        target = F.interpolate(target, size=segmentation_logits.shape[-2:], mode="nearest")
        valid = F.interpolate(valid, size=segmentation_logits.shape[-2:], mode="nearest")
    bce_map = F.binary_cross_entropy_with_logits(segmentation_logits, target, reduction="none")
    bce = (bce_map * valid).sum() / valid.sum().clamp_min(1.0)
    probs = torch.sigmoid(segmentation_logits)
    dims = (1, 2, 3)
    intersection = (probs * target * valid).sum(dims)
    dice = 1 - ((2 * intersection + 1) /
                ((probs * valid).sum(dims) + (target * valid).sum(dims) + 1)).mean()
    seg = bce + dice
    return ce + float(lambda_seg) * seg, {"classification_ce": ce.detach(), "segmentation_bce_dice": seg.detach(),
                                            "ignore_boundary": bool(ignore_boundary)}

