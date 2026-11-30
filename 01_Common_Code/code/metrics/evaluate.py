"""
Evaluation with EXPLICIT, named test-time conditions (fixes Critical
Problem #2: masking must not silently disappear at eval time).

Conditions:
  baseline        - BaselineViT, no masking pathway exists at all.
  masked_trimap   - DualHeadViT, Head 1 given the REAL semantic trimap mask.
                     This is the actual condition being studied.
  masked_uniform  - DualHeadViT, Head 1 given a uniform mask (1/N everywhere).
                     Ablation: what happens if the semantic content is
                     removed but the architecture (2 heads, concat) is kept?
  head1_only      - DualHeadViT, Head 2's contribution zeroed. Tests whether
                     the classifier can do anything with the mask-guided
                     pathway alone.
  head2_only      - DualHeadViT, Head 1's contribution zeroed. Tests the
                     learned pathway alone, isolated from the mask.

Each condition is evaluated on the exact same test set and (for the
qualitative comparison) the exact same pinned images, so predictions are
directly comparable (Critical Problem #4).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report,
)
from torch.utils.data import DataLoader

from .model import BaselineViT, DualHeadViT

CONDITIONS = ["baseline", "masked_trimap", "masked_uniform", "head1_only", "head2_only"]


@dataclass
class ConditionMetrics:
    condition: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    confusion_matrix: list
    n_samples: int

    def to_dict(self):
        return asdict(self)


def _forward_for_condition(model, imgs, masks, condition: str):
    if condition == "baseline":
        assert isinstance(model, BaselineViT), "condition 'baseline' requires a BaselineViT model"
        return model(imgs)

    assert isinstance(model, DualHeadViT), f"condition '{condition}' requires a DualHeadViT model"
    if condition == "masked_trimap":
        return model(imgs, mask=masks, head_mode="both")
    if condition == "masked_uniform":
        uniform = torch.ones_like(masks) / masks.size(1)
        return model(imgs, mask=uniform, head_mode="both")
    if condition == "head1_only":
        return model(imgs, mask=masks, head_mode="head1_only")
    if condition == "head2_only":
        # Head 1 contributes nothing in this mode, so the mask value passed
        # in is irrelevant to the output -- pass the real mask anyway so the
        # function signature/behavior doesn't depend on a magic placeholder.
        return model(imgs, mask=masks, head_mode="head2_only")
    raise ValueError(f"Unknown condition: {condition}")


@torch.no_grad()
def evaluate_condition(model, loader: DataLoader, device, condition: str,
                        classes=("cat", "dog")) -> ConditionMetrics:
    model.eval()
    all_preds, all_labels = [], []
    for imgs, masked_imgs, masks, labels in loader:
        imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
        logits = _forward_for_condition(model, imgs, masks, condition)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(classes))))
    return ConditionMetrics(
        condition=condition, accuracy=acc, precision_macro=precision,
        recall_macro=recall, f1_macro=f1, confusion_matrix=cm.tolist(),
        n_samples=len(all_labels),
    )


def evaluate_all_conditions(baseline_model, masked_model, loader, device,
                             conditions: List[str] = CONDITIONS,
                             classes=("cat", "dog")) -> Dict[str, ConditionMetrics]:
    results = {}
    for cond in conditions:
        model = baseline_model if cond == "baseline" else masked_model
        if model is None:
            continue
        results[cond] = evaluate_condition(model, loader, device, cond, classes)
    return results


def save_metrics(results: Dict[str, ConditionMetrics], out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({k: v.to_dict() for k, v in results.items()}, f, indent=2)


def print_comparison_table(results: Dict[str, ConditionMetrics]):
    print(f"{'condition':<16} {'accuracy':>9} {'precision':>10} {'recall':>8} {'f1_macro':>9} {'n':>6}")
    for cond, m in results.items():
        print(f"{cond:<16} {m.accuracy:>9.4f} {m.precision_macro:>10.4f} "
              f"{m.recall_macro:>8.4f} {m.f1_macro:>9.4f} {m.n_samples:>6d}")


def head2_mask_resemblance(model: DualHeadViT, loader: DataLoader, device) -> float:
    """Diagnostic for Question 3: does Head 2's learned attention naturally
    resemble the semantic mask, WITHOUT any loss term pushing it there?
    Reports mean cosine similarity between Head 2's query-averaged attention
    row and the ground-truth mask, over the test set, for the LAST encoder
    layer. Purely observational -- never used in the training objective
    unless mask_loss_weight > 0 (see train.py)."""
    model.eval()
    sims = []
    with torch.no_grad():
        for imgs, _, masks, _ in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            _, attn = model(imgs, mask=masks, head_mode="both", return_attn=True)
            head2_attn = attn[:, 1, :, :]  # (B, N, N)
            head2_avg = head2_attn.mean(dim=1)  # (B, N) query-averaged
            cos = torch.nn.functional.cosine_similarity(head2_avg, masks, dim=1)
            sims.extend(cos.cpu().tolist())
    return float(np.mean(sims)) if sims else float("nan")
