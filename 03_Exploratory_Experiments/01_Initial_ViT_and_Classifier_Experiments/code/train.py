"""
Training loop.

Critical Problem #5 (mask loss): the auxiliary MSE loss pushing Head 2's
attention toward the trimap is kept, but OFF by default (mask_loss_weight=0
in the config). Rationale, per the Phase 1 research question:

    The question is whether Head 2 (fully free to learn) naturally ends up
    resembling the externally-fixed semantic pathway, or does something
    different. If we add a loss term that directly forces Head 2's
    attention toward the mask, we are no longer observing "natural"
    learned behavior -- we're training it to imitate Head 1, which answers
    a different (also valid, but different) question: "can Head 2 be made
    to match the mask", not "does it, left alone, choose to."

    The magnitude of this quantity (head2 vs. mask resemblance) is
    therefore computed every epoch as a diagnostic regardless of whether
    it's in the loss (see evaluate.head2_mask_resemblance), so the natural
    trend is visible even with weight 0. If a supervised-imitation ablation
    is wanted, set training.mask_loss_weight > 0 in the config and label
    that run explicitly as an ablation, not as the main Phase 1 result.

Also performs the before/after Head 1 verification described in verify.py
and writes the report to the run directory.
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import verify
from .model import DualHeadViT, BaselineViT


def _save_epoch_checkpoint(model, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(model.state_dict(), out_path)


def train_dual_head(model: DualHeadViT, train_loader: DataLoader, val_loader: DataLoader,
                     device, epochs: int, lr: float, weight_decay: float,
                     mask_loss_weight: float, run_dir: str,
                     log_fn=print) -> dict:
    os.makedirs(run_dir, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()

    verify.assert_head1_not_trainable(model, optimizer)
    head1_before = model.head1_buffers()
    head2_before = model.head2_state()

    history = {"train_loss": [], "train_cls_loss": [], "train_mask_diag": [],
               "train_acc": [], "val_loss": [], "val_acc": [],
               "uniform_val_loss": [], "uniform_val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = running_cls = running_mask_diag = 0.0
        correct = total = 0
        for imgs, _, masks, labels in train_loader:
            imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
            optimizer.zero_grad()

            logits, attn = model(imgs, mask=masks, head_mode="both", return_attn=True)
            cls_loss = criterion(logits, labels)

            # Diagnostic quantity, always computed; only added to the
            # optimized loss if mask_loss_weight > 0.
            head2_attn = attn[:, 1, :, :]
            mask_expanded = masks.unsqueeze(1).expand_as(head2_attn)
            mask_diag = F.mse_loss(head2_attn, mask_expanded)

            loss = cls_loss + mask_loss_weight * mask_diag
            loss.backward()
            head1_gradient_none = all(
                layer.self_attn.head1.v_proj_weight.grad is None
                for layer in model.layers
            )
            optimizer.step()

            bs = imgs.size(0)
            running_loss += loss.item() * bs
            running_cls += cls_loss.item() * bs
            running_mask_diag += mask_diag.item() * bs
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += bs

        scheduler.step()
        train_loss, train_cls = running_loss / total, running_cls / total
        train_mask_diag, train_acc = running_mask_diag / total, correct / total

        val_loss, val_acc = _quick_eval(model, val_loader, device, criterion, mask_loss_weight)
        uniform_val_loss, uniform_val_acc = _quick_eval_uniform(
            model, val_loader, device, criterion
        )

        history["train_loss"].append(train_loss)
        history["train_cls_loss"].append(train_cls)
        history["train_mask_diag"].append(train_mask_diag)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["uniform_val_loss"].append(uniform_val_loss)
        history["uniform_val_acc"].append(uniform_val_acc)

        if epoch in {5, 10, 15, 20}:
            ckpt_path = os.path.join(run_dir, "checkpoints", f"masked_epoch_{epoch:02d}.pt")
            _save_epoch_checkpoint(model, ckpt_path)
            log_fn(f"Saved masked checkpoint at epoch {epoch}: {ckpt_path}")

        log_fn(f"epoch {epoch}/{epochs}  train_loss={train_loss:.4f} "
               f"(cls={train_cls:.4f}, mask_diag={train_mask_diag:.6f}, "
               f"used_in_loss={'yes' if mask_loss_weight > 0 else 'no, diagnostic only'})  "
             f"train_acc={train_acc:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
             f"uniform_val_loss={uniform_val_loss:.4f}  uniform_val_acc={uniform_val_acc:.4f}")

    head1_after = model.head1_buffers()
    head2_after = model.head2_state()
    head1_report = verify.compare_head1_state(head1_before, head1_after)
    head2_report = verify.compare_head2_state(head2_before, head2_after)
    report_text = verify.format_verification_report(
        head1_report, head2_report, head1_gradient_none=head1_gradient_none
    )
    log_fn(report_text)
    with open(os.path.join(run_dir, "frozen_head_verification.txt"), "w") as f:
        f.write(report_text)

    return history


def train_baseline(model: BaselineViT, train_loader: DataLoader, val_loader: DataLoader,
                    device, epochs: int, lr: float, weight_decay: float,
                    run_dir: str, log_fn=print) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for imgs, _, _, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += imgs.size(0)
        scheduler.step()
        train_loss, train_acc = running_loss / total, correct / total

        model.eval()
        v_loss = v_correct = v_total = 0
        with torch.no_grad():
            for imgs, _, _, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                v_loss += criterion(logits, labels).item() * imgs.size(0)
                v_correct += (logits.argmax(dim=1) == labels).sum().item()
                v_total += imgs.size(0)
        val_loss, val_acc = v_loss / v_total, v_correct / v_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if epoch in {5, 10, 15, 20}:
            ckpt_path = os.path.join(run_dir, "checkpoints", f"baseline_epoch_{epoch:02d}.pt")
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
            log_fn(f"Saved baseline checkpoint at epoch {epoch}: {ckpt_path}")
        log_fn(f"[baseline] epoch {epoch}/{epochs}  train_loss={train_loss:.4f} "
               f"train_acc={train_acc:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

    return history


@torch.no_grad()
def _quick_eval(model, loader, device, criterion, mask_loss_weight):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, _, masks, labels in loader:
        imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
        logits, attn = model(imgs, mask=masks, head_mode="both", return_attn=True)
        cls_loss = criterion(logits, labels)
        head2_attn = attn[:, 1, :, :]
        mask_diag = F.mse_loss(head2_attn, masks.unsqueeze(1).expand_as(head2_attn))
        loss = cls_loss + mask_loss_weight * mask_diag
        running_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += imgs.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def _quick_eval_uniform(model, loader, device, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, _, masks, labels in loader:
        imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
        uniform_mask = torch.ones_like(masks) / masks.size(1)
        logits = model(imgs, mask=uniform_mask, head_mode="both")
        loss = criterion(logits, labels)
        running_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += imgs.size(0)
    return running_loss / total, correct / total
