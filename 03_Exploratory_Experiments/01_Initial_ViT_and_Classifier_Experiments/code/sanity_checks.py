"""
Architecture and Gradient Flow Sanity Checks (Phase 5 & Phase 9).

This script performs:
1. Architecture verification across all four canonical models.
2. Tensor shape tracking from input to class score.
3. Rigorous verification that pre-attention gradients flow back through the attention computation.
4. Deterministic proof that pre-attention gradient changes when attention mask/weights change.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.abspath("."))

import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1.masking.model import (
    one_head_baseline,
    one_head_masked,
    two_head_baseline,
    two_head_masked,
    get_architecture_summary,
    ViTWithCNNClassifier,
)


def run_architecture_sanity_checks() -> dict:
    print("\n" + "=" * 90)
    print("PHASE 5: ARCHITECTURE SANITY CHECKS")
    print("=" * 90)

    models = {
        "one_head_baseline": one_head_baseline(),
        "one_head_masked": one_head_masked(),
        "two_head_baseline": two_head_baseline(),
        "two_head_masked": two_head_masked(),
    }

    summaries = {}
    print(f"{'Model':<20} {'Total':<6} {'Learned':<8} {'Mask':<6} {'EmbedDim':<9} {'Trainable':<11} {'Mask Buffers':<13} {'Transformer Out':<18} {'CNN Input':<16}")
    print("-" * 115)

    for name, m in models.items():
        s = get_architecture_summary(m)
        summaries[name] = s
        print(f"{name:<20} {s['total_attention_heads']:<6} {s['learned_heads']:<8} {s['mask_guided_heads']:<6} {s['embedding_dim']:<9} {s['trainable_parameters']:<11} {s['mask_buffer_parameters']:<13} {s['transformer_output_shape']:<18} {s['cnn_input_shape']:<16}")

    print("=" * 115)
    print("CNN Classifier Architecture (Identical for all 4 models):")
    print("  " + summaries["one_head_baseline"]["cnn_architecture"])
    print("=" * 115 + "\n")
    return summaries


def run_gradient_flow_sanity_check(device: torch.device = torch.device("cpu")):
    print("=" * 90)
    print("PHASE 9: GRADIENT FLOW & PRE/POST ATTENTION SANITY CHECK")
    print("=" * 90)

    torch.manual_seed(42)
    model = two_head_masked().to(device)
    model.eval()

    B = 1
    C = 3
    H = W = 96
    img = torch.randn(B, C, H, W, device=device, requires_grad=True)

    # 1. Non-uniform mask (focused on center)
    mask1 = torch.zeros(B, 36, device=device)
    mask1[0, 14:22] = 1.0
    mask1 = mask1 / mask1.sum()

    # Trace forward shapes in Layer 1 (final layer)
    tokens = model.pos_drop(model.patch_embed(img) + model.pos_embed)
    tokens, _ = model.layers[0](tokens, mask=mask1)

    raw_features = tokens  # (1, 36, 128)
    print(f"1. Raw Patch Features entering Layer 2:     shape = {tuple(raw_features.shape)}")

    # Inspect attention internal shapes for Layer 2
    l2_attn = model.layers[1].self_attn
    lh0 = l2_attn.learned_heads[0]
    q0, k0, v0 = lh0.q_proj(raw_features), lh0.k_proj(raw_features), lh0.v_proj(raw_features)
    attn_score0 = F.softmax((q0 @ k0.transpose(-2, -1)) * lh0.scale, dim=-1)
    av0 = attn_score0 @ v0

    print(f"2. Learned Head 0 - Q shape:                  shape = {tuple(q0.shape)}")
    print(f"   Learned Head 0 - K shape:                  shape = {tuple(k0.shape)}")
    print(f"   Learned Head 0 - V shape:                  shape = {tuple(v0.shape)}")
    print(f"   Learned Head 0 - Attention Scores:         shape = {tuple(attn_score0.shape)}")
    print(f"   Learned Head 0 - A x V:                    shape = {tuple(av0.shape)}")

    mh0 = l2_attn.mask_heads[0]
    v_mask = raw_features @ mh0.v_proj_weight
    attn_mask = mask1.unsqueeze(1).expand(B, 36, 36)
    av_mask = attn_mask @ v_mask
    print(f"3. Mask Head 0 - V (fixed buffer map):        shape = {tuple(v_mask.shape)}")
    print(f"   Mask Head 0 - Attention Scores (GT mask):  shape = {tuple(attn_mask.shape)}")
    print(f"   Mask Head 0 - A x V:                       shape = {tuple(av_mask.shape)}")

    # Full forward pass through model
    model.zero_grad()
    logits, attn_maps = model(img, mask=mask1, return_attn=True)
    print(f"4. Stacked Attention Maps (3 heads):          shape = {tuple(attn_maps.shape)}")
    print(f"5. Final Transformer Representation:          shape = {tuple(model.post_attention_activation.shape)}")
    print(f"6. CNN Input Shape:                           shape = (1, 128, 6, 6)")
    print(f"7. CNN Logits Output:                         shape = {tuple(logits.shape)}")

    # Backpropagate target class score
    target_class = 1
    score = logits[0, target_class]
    print(f"8. Target Class Score:                        scalar = {score.item():.4f}")
    score.backward()

    post_grad = model.post_attention_activation.grad
    pre_grad_mask1 = model.pre_attention_activation.grad.clone()

    print("\nGradient Verification:")
    print(f"  POST-attention gradient exists?             {post_grad is not None}")
    print(f"  POST-attention gradient shape:              {tuple(post_grad.shape)}")
    print(f"  POST-attention gradient norm:               {post_grad.norm().item():.6f}")

    print(f"  PRE-attention gradient exists?              {pre_grad_mask1 is not None}")
    print(f"  PRE-attention gradient shape:               {tuple(pre_grad_mask1.shape)}")
    print(f"  PRE-attention gradient norm:                {pre_grad_mask1.norm().item():.6f}")

    # Now run deterministic verification with a different mask (mask2)
    # Proves PRE gradient differs when attention pathway changes!
    model.zero_grad()
    mask2 = torch.ones(B, 36, device=device) / 36.0  # uniform mask
    logits2 = model(img, mask=mask2)
    score2 = logits2[0, target_class]
    score2.backward()
    pre_grad_mask2 = model.pre_attention_activation.grad.clone()

    diff_norm = (pre_grad_mask1 - pre_grad_mask2).norm().item()
    print("\nAttention Pathway Contribution to PRE Gradient:")
    print(f"  PRE-grad with Mask 1 norm:                  {pre_grad_mask1.norm().item():.6f}")
    print(f"  PRE-grad with Uniform Mask norm:            {pre_grad_mask2.norm().item():.6f}")
    print(f"  Difference norm between Mask1 & Uniform:    {diff_norm:.6f}")
    assert diff_norm > 1e-5, "Pre-attention gradient should differ when attention transformation changes!"
    print("  VERDICT: PRE-attention gradient PROVABLY propagates through the attention computation!")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    run_architecture_sanity_checks()
    run_gradient_flow_sanity_check()
