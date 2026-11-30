"""Inverse-entropy-scaled attention for the custom two-head D2 ViT.

The class layout and parameter names match ResearchD2(mode="plain") and the
historical two_head_baseline, permitting strict baseline initialization.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .research_models import ResearchD2


class EntropyLearnedHead(nn.Module):
    def __init__(self, embed_dim=128, head_dim=64, eps=1e-8, g_min=0.25,
                 g_max=4.0, detach_gate=True, strength=1.0):
        super().__init__()
        self.q_proj = nn.Linear(embed_dim, head_dim)
        self.k_proj = nn.Linear(embed_dim, head_dim)
        self.v_proj = nn.Linear(embed_dim, head_dim)
        self.scale = head_dim ** -0.5
        self.eps, self.g_min, self.g_max = float(eps), float(g_min), float(g_max)
        self.detach_gate, self.strength = bool(detach_gate), float(strength)
        self.value_activation = None
        self.last_entropy = self.last_gate = self.last_logits = None
        self.last_original_attention = self.last_attention = None
        self.gate_override = None

    def forward(self, x):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        self.value_activation = v
        if v.requires_grad:
            v.retain_grad()
        scores = (q @ k.transpose(-2, -1)) * self.scale
        p = F.softmax(scores, dim=-1)
        entropy = -(p * torch.log(p + self.eps)).sum(dim=-1, keepdim=True)
        gate = (1.0 / (entropy + self.eps)).clamp(self.g_min, self.g_max)
        if self.detach_gate:
            gate = gate.detach()
        if self.gate_override is not None:
            gate = torch.full_like(gate, float(self.gate_override))
        elif self.strength == 0.0:
            gate = torch.ones_like(gate)
        else:
            # Strength interpolates the scale around 1 for controlled checks.
            gate = 1.0 + self.strength * (gate - 1.0)
            gate = gate.clamp(self.g_min, self.g_max)
        scaled = scores * gate
        attn = F.softmax(scaled, dim=-1)
        self.last_entropy, self.last_gate, self.last_logits = entropy, gate, scaled
        self.last_original_attention, self.last_attention = p, attn
        return attn @ v, attn


class EntropyAttention(nn.Module):
    def __init__(self, embed_dim=128, head_dim=64, heads=2, dropout=0.1,
                 eps=1e-8, g_min=0.25, g_max=4.0, detach_gate=True,
                 strength=1.0):
        super().__init__()
        self.learned_heads = nn.ModuleList([
            EntropyLearnedHead(embed_dim, head_dim, eps, g_min, g_max,
                               detach_gate, strength) for _ in range(heads)
        ])
        self.out_proj = nn.Linear(heads * head_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.last_original_maps = self.last_modified_maps = None
        self.last_entropies = self.last_gates = None

    def forward(self, tokens, key_bias=None):
        if key_bias is not None:
            raise ValueError("IEA-D2 does not accept saliency or external attention bias")
        pieces, original, modified = [], [], []
        for head in self.learned_heads:
            out, attn = head(tokens)
            pieces.append(out)
            original.append(head.last_original_attention)
            modified.append(attn)
        self.last_original_maps = torch.stack(original, dim=1)
        self.last_modified_maps = torch.stack(modified, dim=1)
        self.last_entropies = torch.stack([h.last_entropy for h in self.learned_heads], dim=1)
        self.last_gates = torch.stack([h.last_gate for h in self.learned_heads], dim=1)
        return self.dropout(self.out_proj(torch.cat(pieces, dim=-1))), self.last_modified_maps


class InverseEntropyD2(ResearchD2):
    def __init__(self, g_min=0.25, g_max=4.0, eps=1e-8,
                 detach_gate=True, strength=1.0, **kwargs):
        super().__init__(mode="plain", **kwargs)
        self.g_min, self.g_max, self.eps = float(g_min), float(g_max), float(eps)
        self.detach_gate, self.strength = bool(detach_gate), float(strength)
        for block in self.layers:
            block.self_attn = EntropyAttention(
                self.embed_dim, self.embed_dim // 2, 2, 0.1,
                self.eps, self.g_min, self.g_max, self.detach_gate,
                self.strength)
        self.pre_entropy_attention_maps = None
        self.post_entropy_attention_maps = None

    def forward(self, image, saliency=None, return_aux=False):
        tokens = self.pos_drop(self.patch_embed(image) + self.pos_embed)
        pre, post = [], []
        for block in self.layers:
            tokens, _ = block(tokens)
            pre.append(block.self_attn.last_original_maps)
            post.append(block.self_attn.last_modified_maps)
        tokens = self.norm(tokens)
        self.post_attention_activation = tokens
        self.pre_entropy_attention_maps = pre
        self.post_entropy_attention_maps = post
        spatial = tokens.transpose(1, 2).reshape(image.shape[0], self.embed_dim,
                                                   self.grid, self.grid)
        logits = self.cnn_classifier(spatial)
        if return_aux:
            return {"logits": logits, "attention": post,
                    "pre_entropy_attention": pre, "features": spatial}
        return logits

    def gate_statistics(self):
        rows = []
        for li, block in enumerate(self.layers):
            for hi, head in enumerate(block.self_attn.learned_heads):
                if head.last_gate is None:
                    continue
                g = head.last_gate.detach()
                h = head.last_entropy.detach()
                rows.append({"layer": li + 1, "head": hi + 1,
                             "entropy_mean": float(h.mean()),
                             "gate_mean": float(g.mean()),
                             "gate_min_fraction": float((g <= self.g_min + 1e-7).float().mean()),
                             "gate_max_fraction": float((g >= self.g_max - 1e-7).float().mean()),
                             "attention_max_mean": float(head.last_attention.detach().amax(-1).mean()),
                             "attention_effective_keys_mean": float(torch.exp(h).mean())})
        return rows


def inverse_entropy_d2(**kwargs):
    return InverseEntropyD2(**kwargs)
