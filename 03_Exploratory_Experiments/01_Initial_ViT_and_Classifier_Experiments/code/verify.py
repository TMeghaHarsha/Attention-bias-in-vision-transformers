"""
Programmatic before/after verification (Critical Problem #1).

We check two separate things and report both, because the interesting
result is that they differ:

1. Head 1 (fixed): the buffer bytes must be EXACTLY identical before and
   after training. Not "close" -- identical, since it's a buffer that never
   receives gradients and is never touched by the optimizer. We also assert
   it is structurally absent from optimizer.param_groups as a second,
   independent check (catches the case where someone accidentally wrapped
   it in nn.Parameter again in a future edit).

2. Head 2 (learned): parameters SHOULD change. We report max-abs-diff and
   L2 norm before/after per layer so it's visible that training actually
   moved them, rather than silently reporting nothing.
"""
from __future__ import annotations

from typing import Dict

import torch


def assert_head1_not_trainable(model, optimizer) -> None:
    """Static, pre-training check: Head 1 buffers must not appear in any
    optimizer param group, and must have requires_grad=False."""
    optimizer_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    for i, layer in enumerate(model.layers):
        buf = layer.self_attn.head1.v_proj_weight
        assert not buf.requires_grad, f"layer{i}.head1 buffer unexpectedly has requires_grad=True"
        assert id(buf) not in optimizer_param_ids, (
            f"layer{i}.head1 buffer is in the optimizer's param groups -- it would be trained. "
            "This should be structurally impossible since it's a buffer, not a Parameter."
        )
    n_head1_params = sum(layer.self_attn.head1.trainable_parameter_count() for layer in model.layers)
    assert n_head1_params == 0, f"Head 1 has {n_head1_params} trainable parameters, expected 0."


def compare_head1_state(before: Dict[str, torch.Tensor], after: Dict[str, torch.Tensor]) -> Dict[str, dict]:
    report = {}
    for key in before:
        diff = (after[key] - before[key]).abs()
        report[key] = {
            "shape": tuple(before[key].shape),
            "sample_before": before[key].detach().cpu().flatten()[:10].tolist(),
            "sample_after": after[key].detach().cpu().flatten()[:10].tolist(),
            "max_abs_diff": diff.max().item(),
            "total_abs_diff": diff.sum().item(),
            "norm_before": before[key].norm().item(),
            "norm_after": after[key].norm().item(),
            "bit_identical": torch.equal(before[key], after[key]),
        }
    return report


def compare_head2_state(before: Dict[str, dict], after: Dict[str, dict]) -> Dict[str, dict]:
    report = {}
    for layer_key in before:
        layer_report = {}
        for param_name in before[layer_key]:
            b, a = before[layer_key][param_name], after[layer_key][param_name]
            diff = (a - b).abs()
            layer_report[param_name] = {
                "max_abs_diff": diff.max().item(),
                "norm_before": b.norm().item(),
                "norm_after": a.norm().item(),
                "changed": not torch.equal(a, b),
            }
        report[layer_key] = layer_report
    return report


def format_verification_report(
    head1_report: Dict[str, dict],
    head2_report: Dict[str, dict],
    head1_gradient_none: bool = True,
) -> str:
    lines = ["=" * 60, "HEAD 1 (fixed) -- before vs after training", "=" * 60]
    all_fixed = True
    for key, stats in head1_report.items():
        status = "OK: bit-identical" if stats["bit_identical"] else "FAIL: CHANGED"
        if not stats["bit_identical"]:
            all_fixed = False
        lines.extend([
            "",
            key,
            f"  shape: {stats['shape']}",
            "  BEFORE:",
            f"    {stats['sample_before']}",
            f"  norm: {stats['norm_before']:.6f}",
            "  AFTER:",
            f"    {stats['sample_after']}",
            f"  norm: {stats['norm_after']:.6f}",
            f"  max_abs_diff: {stats['max_abs_diff']:.6e}",
            f"  bit_identical: {stats['bit_identical']}",
            f"  status: {status}",
        ])
    lines.append(f"  Head 1 gradients None after backward = {head1_gradient_none}")
    lines.append(f"  VERDICT: Head 1 stayed fixed = {all_fixed}")

    lines += ["", "=" * 60, "HEAD 2 (learned) -- before vs after training", "=" * 60]
    any_changed = False
    for layer_key, params in head2_report.items():
        for pname, stats in params.items():
            if stats["changed"]:
                any_changed = True
            lines.append(
                f"  {layer_key}.{pname}: changed={stats['changed']}  "
                f"(max_abs_diff={stats['max_abs_diff']:.2e}, "
                f"norm {stats['norm_before']:.4f} -> {stats['norm_after']:.4f})"
            )
    lines.append(f"  VERDICT: Head 2 learned (at least one param changed) = {any_changed}")
    lines.append("=" * 60)
    return "\n".join(lines)
