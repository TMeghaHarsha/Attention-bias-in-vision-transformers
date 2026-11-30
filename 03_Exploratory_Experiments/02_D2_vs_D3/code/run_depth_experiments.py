"""Run the controlled 2/3/4-layer, two-learned-head Phase 1 depth sweep."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import random
import statistics
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from . import dataset as ds
from .gradcam import generate_gradcam, generate_gradcam_comparison, integrated_gradients
from .model import (
    ViTWithCNNClassifier,
    get_architecture_summary,
)

IMG_SIZE = 96
PATCH_SIZE = 16
EMBED_DIM = 128
BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-4
WEIGHT_DECAY = 1e-4
SPLIT_SEED = 42
DATALOADER_SEED = 42
FULL_IG_STEPS = 15
CONFIGS = [
    {"name": f"depth{depth}_{family}", "depth": depth, "masked": masked, "seed": seed}
    for depth, family, masked, seed in [
        (2, "baseline", False, 2101),
        (2, "masked", True, 2201),
        (3, "baseline", False, 3101),
        (3, "masked", True, 3201),
        (4, "baseline", False, 4101),
        (4, "masked", True, 4201),
    ]
]
CONDITION_LABELS = {
    "baseline": "Baseline",
    "masked_uniform": "Masked + Uniform",
    "masked_trimap": "Masked + Trimap",
}
DEPTH_COLORS = {2: "#2F6B9A", 3: "#7B61A8", 4: "#D17C35"}
METHOD_LABELS = {
    "pre_value": "Pre-value Grad-CAM",
    "post_attention": "Post-attention Grad-CAM",
    "pre_layer_attention": "Pre-layer-input Grad-CAM",
    "attention_rollout_learned": "Attention Rollout (learned heads)",
    "attention_rollout_all": "Attention Rollout (all heads)",
    "attention_rollout_mask": "Attention Rollout (mask head)",
    "integrated_gradients_positive": "Integrated Gradients (positive)",
}


class CompactPetsDataset(Dataset):
    """Cache only images and masks to stay below the original doubled-image RAM use."""

    def __init__(self, triplets: list[tuple[str, int, str]], train: bool):
        self.triplets = triplets
        self.train = train
        transform = ds.JointTransform(IMG_SIZE, PATCH_SIZE, train=False)
        self.images: list[torch.Tensor] = []
        self.patch_masks: list[torch.Tensor] = []
        self.pixel_masks: list[torch.Tensor] = []
        self.labels: list[int] = []
        for image_path, label, trimap_path in triplets:
            if trimap_path is None:
                raise ValueError(f"Missing trimap for paired sample: {image_path}")
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
                with Image.open(trimap_path) as trimap_file:
                    trimap = trimap_file.copy()
                image_tensor, _, patch_mask = transform(image, trimap)
                binary = ds.trimap_to_binary_mask(trimap)
                resized = Image.fromarray(binary, mode="F").resize(
                    (IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST
                )
                pixel_mask = torch.from_numpy(np.asarray(resized, dtype=np.float32).copy() > 0.5)
            self.images.append(image_tensor.contiguous())
            self.patch_masks.append(patch_mask.contiguous())
            self.pixel_masks.append(pixel_mask)
            self.labels.append(int(label))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = self.images[index]
        patch_mask = self.patch_masks[index]
        pixel_mask = self.pixel_masks[index]
        if self.train and random.random() < 0.5:
            image = torch.flip(image, dims=[-1])
            patch_mask = torch.flip(
                patch_mask.view(IMG_SIZE // PATCH_SIZE, IMG_SIZE // PATCH_SIZE), dims=[1]
            ).contiguous().flatten()
            pixel_mask = torch.flip(pixel_mask, dims=[-1])
        return image, patch_mask, self.labels[index], pixel_mask


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_log(log_path: Path, message: str) -> None:
    print(message, flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def model_for(config: dict[str, Any]) -> ViTWithCNNClassifier:
    return ViTWithCNNClassifier(
        num_learned_heads=2,
        num_mask_heads=1 if config["masked"] else 0,
        img_size=IMG_SIZE,
        patch_size=PATCH_SIZE,
        embed_dim=EMBED_DIM,
        num_layers=config["depth"],
        arch_name=config["name"],
    )


def tensor_digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def source_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _loader(dataset: Dataset, shuffle: bool, seed: int = DATALOADER_SEED) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def _move_batch(batch, device: torch.device):
    images, patch_masks, labels, pixel_masks = batch
    return (
        images.to(device, non_blocking=True),
        patch_masks.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        pixel_masks.to(device, non_blocking=True),
    )


def _mask_for_condition(
    patch_masks: torch.Tensor, config: dict[str, Any], condition: str
) -> torch.Tensor | None:
    if not config["masked"]:
        return None
    if condition == "masked_uniform":
        return torch.full_like(patch_masks, 1.0 / patch_masks.shape[1])
    if condition == "masked_trimap":
        return patch_masks
    raise ValueError(f"Unsupported test condition {condition!r} for masked model")


def train_config(
    config: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    run_dir: Path,
    device: torch.device,
    log_path: Path,
) -> dict[str, Any]:
    seed_everything(config["seed"])
    model = model_for(config).to(device)
    initial_digest = tensor_digest(model.patch_embed.proj.weight)
    frozen_buffers = model.mask_head_buffers()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    config_dir = run_dir / "experiments" / config["name"]
    checkpoint_dir = config_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    start = time.time()
    write_log(
        log_path,
        f"[{config['name']}] seed={config['seed']} fresh_initialization=true "
        f"initial_patch_digest={initial_digest} device={device}",
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        count = 0
        for batch in train_loader:
            images, masks, labels, _ = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images, mask=masks) if config["masked"] else model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.numel()
            correct += int((logits.argmax(1) == labels).sum().item())
            count += labels.numel()
        if count != len(train_loader.dataset):
            raise RuntimeError(f"Training sample accounting mismatch for {config['name']}")
        scheduler.step()
        train_loss = loss_sum / count
        train_accuracy = correct / count

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                images, masks, labels, _ = _move_batch(batch, device)
                if config["masked"]:
                    masks = torch.full_like(masks, 1.0 / masks.shape[1])
                    logits = model(images, mask=masks)
                else:
                    logits = model(images)
                val_loss_sum += criterion(logits, labels).item() * labels.numel()
                val_correct += int((logits.argmax(1) == labels).sum().item())
                val_count += labels.numel()
        if val_count != len(val_loader.dataset):
            raise RuntimeError(f"Validation sample accounting mismatch for {config['name']}")
        val_loss = val_loss_sum / val_count
        val_accuracy = val_correct / val_count
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch in {5, 10, 15, 20}:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "config": config,
                },
                checkpoint_dir / f"epoch_{epoch:02d}.pt",
            )
        write_csv(config_dir / "training_history.csv", history)
        write_log(
            log_path,
            f"[{config['name']}] epoch {epoch:02d}/{EPOCHS} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}",
        )

    if best_state is None:
        raise RuntimeError(f"No best validation state was produced for {config['name']}")
    for key, buffer in model.mask_head_buffers().items():
        if not torch.equal(buffer, frozen_buffers[key]):
            raise RuntimeError(f"Fixed mask-guided buffer changed during training: {key}")
    final_digest = tensor_digest(model.patch_embed.proj.weight)
    final_path = checkpoint_dir / "final_epoch_20.pt"
    torch.save(
        {
            "epoch": EPOCHS,
            "model_state_dict": model.state_dict(),
            "config": config,
        },
        final_path,
    )
    model.load_state_dict(best_state)
    best_path = checkpoint_dir / "best_validation.pt"
    torch.save(
        {
            "epoch": best_epoch,
            "validation_accuracy": best_accuracy,
            "model_state_dict": best_state,
            "config": config,
        },
        best_path,
    )
    metadata = {
        "config": config,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "loaded_pretrained_or_resumed_checkpoint": False,
        "initial_patch_weight_sha256": initial_digest,
        "final_patch_weight_sha256": final_digest,
        "best_patch_weight_sha256": tensor_digest(model.patch_embed.proj.weight),
        "architecture": get_architecture_summary(model),
        "training_seconds": time.time() - start,
        "checkpoints": {
            "epoch_5": str(checkpoint_dir / "epoch_05.pt"),
            "epoch_10": str(checkpoint_dir / "epoch_10.pt"),
            "epoch_15": str(checkpoint_dir / "epoch_15.pt"),
            "epoch_20": str(checkpoint_dir / "epoch_20.pt"),
            "final_epoch_20": str(final_path),
            "best_validation": str(best_path),
        },
    }
    save_json(config_dir / "metadata.json", metadata)
    return metadata


def load_best_model(config: dict[str, Any], run_dir: Path, device: torch.device):
    checkpoint = run_dir / "experiments" / config["name"] / "checkpoints" / "best_validation.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = model_for(config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    return model, int(payload["epoch"])


def _upsample_patch_maps(maps: torch.Tensor) -> torch.Tensor:
    grid = math.isqrt(maps.shape[-1])
    if grid * grid != maps.shape[-1]:
        raise ValueError(f"Expected square patch map, got {maps.shape[-1]} tokens")
    return F.interpolate(
        maps.reshape(-1, 1, grid, grid),
        size=(IMG_SIZE, IMG_SIZE),
        mode="bilinear",
        align_corners=False,
    )[:, 0]


def _localization_metrics(heatmap: np.ndarray, pixel_mask: np.ndarray) -> dict[str, float]:
    heatmap = np.nan_to_num(np.asarray(heatmap, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    foreground = np.asarray(pixel_mask, dtype=bool)
    total = float(heatmap.sum())
    foreground_ratio = float(heatmap[foreground].sum() / total) if total > 1e-12 else 0.0
    predicted = heatmap >= float(heatmap.mean())
    intersection = int(np.logical_and(predicted, foreground).sum())
    union = int(np.logical_or(predicted, foreground).sum())
    return {
        "foreground_ratio": foreground_ratio,
        "iou_at_mean": float(intersection / union) if union else 0.0,
    }


def _rollout_relevance(
    layer_attention: list[torch.Tensor],
    sample_index: int,
    learned_heads: int,
    include_mask: bool,
    mask_only: bool = False,
) -> torch.Tensor:
    token_count = layer_attention[0].shape[-1]
    identity = torch.eye(token_count, device=layer_attention[0].device, dtype=layer_attention[0].dtype)
    rollout = identity
    for attention in layer_attention:
        per_head = attention[sample_index]
        if mask_only:
            selected = per_head[learned_heads:]
        elif include_mask:
            selected = per_head
        else:
            selected = per_head[:learned_heads]
        if selected.shape[0] == 0:
            raise ValueError("Rollout head selection produced an empty tensor")
        averaged = selected.mean(dim=0)
        row_sums = averaged.sum(dim=-1, keepdim=True)
        if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4, rtol=1e-4):
            averaged = F.softmax(averaged, dim=-1)
        residual = 0.5 * averaged + 0.5 * identity
        rollout = residual @ rollout
    return rollout.mean(dim=0)


def _sample_id(path: str) -> str:
    return Path(path).stem


def _classification_metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    precision_cls, recall_cls, f1_cls, support_cls = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], average=None, zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "accuracy": float(np.mean(np.asarray(labels) == np.asarray(predictions))),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "macro_f1": float(f1),
        "cat_precision": float(precision_cls[0]),
        "cat_recall": float(recall_cls[0]),
        "cat_f1": float(f1_cls[0]),
        "dog_precision": float(precision_cls[1]),
        "dog_recall": float(recall_cls[1]),
        "dog_f1": float(f1_cls[1]),
        "cat_support": int(support_cls[0]),
        "dog_support": int(support_cls[1]),
        "n_samples": len(labels),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate_attention_and_classification(
    model: ViTWithCNNClassifier,
    config: dict[str, Any],
    condition: str,
    test_loader: DataLoader,
    test_triplets: list[tuple[str, int, str]],
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    labels: list[int] = []
    predictions: list[int] = []
    classification_rows: list[dict[str, Any]] = []
    attention_rows: list[dict[str, Any]] = []
    rollout_rows: list[dict[str, Any]] = []
    position = 0
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            images, patch_masks, batch_labels, pixel_masks = _move_batch(batch, device)
            model_mask = _mask_for_condition(patch_masks, config, condition)
            logits, _ = (
                model(images, mask=model_mask, return_attn=True)
                if config["masked"]
                else model(images, return_attn=True)
            )
            batch_predictions = logits.argmax(dim=1)
            layer_attention = model.layer_attention_maps
            if layer_attention is None or len(layer_attention) != config["depth"]:
                raise RuntimeError(f"Missing attention maps for {config['name']}")
            labels.extend(batch_labels.cpu().tolist())
            predictions.extend(batch_predictions.cpu().tolist())
            gt_numpy = pixel_masks.cpu().numpy()
            batch_size = images.shape[0]
            upsampled: list[torch.Tensor] = []
            for layer_idx, attention in enumerate(layer_attention):
                token_maps = attention.mean(dim=2)
                patch_maps = _upsample_patch_maps(token_maps.reshape(-1, token_maps.shape[-1]))
                upsampled.append(patch_maps.reshape(batch_size, attention.shape[1], IMG_SIZE, IMG_SIZE))
                for batch_idx in range(batch_size):
                    sample_index = position + batch_idx
                    for head_index in range(attention.shape[1]):
                        kind = "learned" if head_index < 2 else "mask_guided"
                        metric = _localization_metrics(
                            upsampled[-1][batch_idx, head_index].cpu().numpy(), gt_numpy[batch_idx]
                        )
                        attention_rows.append(
                            {
                                "configuration": config["name"],
                                "depth": config["depth"],
                                "condition": condition,
                                "sample_id": _sample_id(test_triplets[sample_index][0]),
                                "true_label": int(batch_labels[batch_idx].item()),
                                "prediction": int(batch_predictions[batch_idx].item()),
                                "correct": int(batch_predictions[batch_idx].item() == batch_labels[batch_idx]),
                                "layer": layer_idx + 1,
                                "head": kind,
                                "head_index": head_index + 1,
                                **metric,
                            }
                        )

            for batch_idx in range(batch_size):
                sample_index = position + batch_idx
                relevance_specs = [("learned", False, False)]
                if config["masked"]:
                    relevance_specs.extend([("all", True, False), ("mask_only", False, True)])
                for rollout_name, include_mask, mask_only in relevance_specs:
                    relevance = _rollout_relevance(
                        layer_attention,
                        batch_idx,
                        learned_heads=2,
                        include_mask=include_mask,
                        mask_only=mask_only,
                    )
                    heatmap = _upsample_patch_maps(relevance.unsqueeze(0))[0].detach().cpu().numpy()
                    metric = _localization_metrics(heatmap, gt_numpy[batch_idx])
                    rollout_rows.append(
                        {
                            "configuration": config["name"],
                            "depth": config["depth"],
                            "condition": condition,
                            "sample_id": _sample_id(test_triplets[sample_index][0]),
                            "true_label": int(batch_labels[batch_idx].item()),
                            "prediction": int(batch_predictions[batch_idx].item()),
                            "rollout_variant": rollout_name,
                            **metric,
                        }
                    )
                classification_rows.append(
                    {
                        "configuration": config["name"],
                        "depth": config["depth"],
                        "condition": condition,
                        "sample_id": _sample_id(test_triplets[sample_index][0]),
                        "true_label": int(batch_labels[batch_idx].item()),
                        "prediction": int(batch_predictions[batch_idx].item()),
                        "correct": int(batch_predictions[batch_idx].item() == batch_labels[batch_idx]),
                        "confidence": float(logits[batch_idx].softmax(dim=-1).max().item()),
                    }
                )
            position += batch_size
    if position != len(test_triplets):
        raise RuntimeError(f"Test sample accounting mismatch: {position} != {len(test_triplets)}")
    summary = _classification_metrics(labels, predictions)
    summary.update(
        {
            "configuration": config["name"],
            "depth": config["depth"],
            "condition": condition,
            "checkpoint": "best_validation",
            "checkpoint_epoch": int(model._selected_epoch),
        }
    )
    return summary, classification_rows, attention_rows, rollout_rows


def evaluate_explanations_full(
    model: ViTWithCNNClassifier,
    config: dict[str, Any],
    condition: str,
    test_loader: DataLoader,
    test_triplets: list[tuple[str, int, str]],
    device: torch.device,
    log_path: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    position = 0
    for batch in test_loader:
        images, patch_masks, labels, pixel_masks = _move_batch(batch, device)
        batch_size = images.shape[0]
        for batch_idx in range(batch_size):
            image = images[batch_idx : batch_idx + 1]
            mask = patch_masks[batch_idx : batch_idx + 1]
            target = int(labels[batch_idx].item())
            pixel_mask = pixel_masks[batch_idx].cpu().numpy()
            sample_id = _sample_id(test_triplets[position][0])
            model_mask = _mask_for_condition(mask, config, condition)
            comparisons, logits, _ = generate_gradcam_comparison(
                model,
                image,
                target_class_idx=target,
                device=device,
                condition=condition,
                mask=model_mask,
            )
            common = {
                "configuration": config["name"],
                "depth": config["depth"],
                "condition": condition,
                "sample_id": sample_id,
                "true_label": target,
                "prediction": int(logits.argmax(dim=1).item()),
                "correct": int(logits.argmax(dim=1).item() == target),
            }
            for name in ("pre_value", "post_attention", "pre_layer_attention"):
                result = comparisons[name]
                rows.append({**common, "method": name, **_localization_metrics(result.heatmap, pixel_mask)})
            ig = integrated_gradients(
                model,
                image,
                target_class_idx=target,
                mask=model_mask,
                num_steps=FULL_IG_STEPS,
                positive_only=False,
            )
            rows.append(
                {
                    **common,
                    "method": "integrated_gradients_positive",
                    **_localization_metrics(ig.positive_map, pixel_mask),
                    "completeness_error": ig.completeness_error,
                    "integration_steps": FULL_IG_STEPS,
                    "signed_attribution_sum": float(np.asarray(ig.signed_map).sum()),
                }
            )
            position += 1
            if position % 50 == 0:
                write_log(
                    log_path,
                    f"[{config['name']}/{condition}] explanation samples {position}/{len(test_triplets)}",
                )
    if position != len(test_triplets):
        raise RuntimeError(f"Explanation sample accounting mismatch: {position} != {len(test_triplets)}")
    return rows


def _capture_layer_outputs(model: ViTWithCNNClassifier):
    captured: list[torch.Tensor | None] = [None] * model.num_layers
    handles = []
    for index, layer in enumerate(model.layers):
        handles.append(
            layer.register_forward_hook(
                lambda *args, i=index: captured.__setitem__(
                    i, args[2][0].detach()
                )
            )
        )
    return captured, handles


def _mask_ablation_handles(model: ViTWithCNNClassifier, affected_layers: set[int]):
    handles = []
    for index in affected_layers:
        projection = model.layers[index].self_attn.out_proj

        def remove_fixed_head(*args):
            joined = args[1][0].clone()
            start = model.num_learned_heads * model.head_dim
            joined[..., start:] = 0
            return (joined,)

        handles.append(projection.register_forward_pre_hook(remove_fixed_head))
    return handles


def run_mask_propagation_diagnostics(
    model: ViTWithCNNClassifier,
    config: dict[str, Any],
    test_loader: DataLoader,
    device: torch.device,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    ablation_specs = [(f"layer_{idx + 1}", {idx}) for idx in range(config["depth"])]
    ablation_specs.append(("all_layers", set(range(config["depth"]))))
    accumulators = {
        name: {
            "count": 0,
            "prediction_changes": 0,
            "logit_squared_error": 0.0,
            "hidden_squared": np.zeros(config["depth"], dtype=np.float64),
            "hidden_reference_squared": np.zeros(config["depth"], dtype=np.float64),
            "attention_squared": np.zeros(config["depth"], dtype=np.float64),
            "attention_reference_squared": np.zeros(config["depth"], dtype=np.float64),
        }
        for name, _ in ablation_specs
    }
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            images, masks, _, _ = _move_batch(batch, device)
            uniform = torch.full_like(masks, 1.0 / masks.shape[1])
            baseline_layers, baseline_hooks = _capture_layer_outputs(model)
            baseline_logits, _ = model(images, mask=uniform, return_attn=True)
            baseline_attention = [value.detach().clone() for value in model.layer_attention_maps]
            baseline_layers_t = [value.detach().clone() for value in baseline_layers]
            for handle in baseline_hooks:
                handle.remove()
            for name, affected in ablation_specs:
                captures, capture_hooks = _capture_layer_outputs(model)
                ablation_hooks = _mask_ablation_handles(model, affected)
                try:
                    altered_logits, _ = model(images, mask=uniform, return_attn=True)
                    altered_attention = [value.detach().clone() for value in model.layer_attention_maps]
                    altered_layers = [value.detach().clone() for value in captures]
                finally:
                    for handle in (*ablation_hooks, *capture_hooks):
                        handle.remove()
                acc = accumulators[name]
                batch_size = images.shape[0]
                acc["count"] += batch_size
                acc["prediction_changes"] += int(
                    (altered_logits.argmax(dim=1) != baseline_logits.argmax(dim=1)).sum().item()
                )
                acc["logit_squared_error"] += float(
                    (altered_logits - baseline_logits).pow(2).sum().item()
                )
                for layer_idx, (reference, changed) in enumerate(zip(baseline_layers_t, altered_layers)):
                    acc["hidden_squared"][layer_idx] += float((changed - reference).pow(2).sum().item())
                    acc["hidden_reference_squared"][layer_idx] += float(reference.pow(2).sum().item())
                    learned_reference = baseline_attention[layer_idx][:, :2]
                    learned_changed = altered_attention[layer_idx][:, :2]
                    acc["attention_squared"][layer_idx] += float(
                        (learned_changed - learned_reference).pow(2).sum().item()
                    )
                    acc["attention_reference_squared"][layer_idx] += float(
                        learned_reference.pow(2).sum().item()
                    )
    for name, _ in ablation_specs:
        acc = accumulators[name]
        count = acc["count"]
        results.append(
            {
                "configuration": config["name"],
                "depth": config["depth"],
                "diagnostic": "zero_mask_head_output_before_output_projection",
                "ablated_layer": name,
                "n_samples": count,
                "prediction_change_rate": acc["prediction_changes"] / count,
                "logit_rmse": math.sqrt(acc["logit_squared_error"] / (count * 2)),
                "relative_hidden_rms_by_layer": [
                    math.sqrt(delta / max(reference, 1e-12))
                    for delta, reference in zip(
                        acc["hidden_squared"], acc["hidden_reference_squared"]
                    )
                ],
                "relative_learned_attention_rms_by_layer": [
                    math.sqrt(delta / max(reference, 1e-12))
                    for delta, reference in zip(
                        acc["attention_squared"], acc["attention_reference_squared"]
                    )
                ],
            }
        )
    return results


def _group_stats(
    rows: list[dict[str, Any]], group_fields: tuple[str, ...], metric: str
) -> dict[tuple[Any, ...], dict[str, float]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(float(row[metric]))
    return {
        key: {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values),
        }
        for key, values in groups.items()
    }


def _write_metric_summary(run_dir: Path, classification, attention, rollout, explanations):
    class_rows = classification
    attention_stats = _group_stats(
        attention, ("configuration", "depth", "condition", "layer", "head", "head_index"), "foreground_ratio"
    )
    iou_stats = _group_stats(
        attention, ("configuration", "depth", "condition", "layer", "head", "head_index"), "iou_at_mean"
    )
    rollout_stats = _group_stats(
        rollout, ("configuration", "depth", "condition", "rollout_variant"), "iou_at_mean"
    )
    explanation_stats = _group_stats(
        explanations, ("configuration", "depth", "condition", "method"), "iou_at_mean"
    )
    summary_rows: list[dict[str, Any]] = []
    for row in class_rows:
        for metric in (
            "accuracy",
            "precision_macro",
            "recall_macro",
            "macro_f1",
            "cat_precision",
            "cat_recall",
            "cat_f1",
            "dog_precision",
            "dog_recall",
            "dog_f1",
        ):
            summary_rows.append(
                {
                    "metric_family": "classification",
                    "configuration": row["configuration"],
                    "depth": row["depth"],
                    "condition": row["condition"],
                    "metric": metric,
                    "mean": row[metric],
                    "std": "",
                    "n": row["n_samples"],
                    "detail": "best_validation_checkpoint",
                }
            )
    for stats, metric, detail in [
        (attention_stats, "attention_foreground_ratio", "per_layer_and_head"),
        (iou_stats, "attention_iou_at_mean", "per_layer_and_head"),
        (rollout_stats, "rollout_iou_at_mean", "per_rollout_variant"),
        (explanation_stats, "explanation_iou_at_mean", "per_explanation_method"),
    ]:
        group_fields = (
            ("configuration", "depth", "condition", "layer", "head", "head_index")
            if detail == "per_layer_and_head"
            else (
                ("configuration", "depth", "condition", "rollout_variant")
                if detail == "per_rollout_variant"
                else (
                    ("configuration", "depth", "condition", "method")
                    if detail == "per_explanation_method"
                    else ()
                )
            )
        )
        for key, value in stats.items():
            details = dict(zip(group_fields, key))
            summary_rows.append(
                {
                    "metric_family": metric.split("_")[0],
                    "configuration": details["configuration"],
                    "depth": details["depth"],
                    "condition": details["condition"],
                    "metric": metric,
                    "mean": value["mean"],
                    "std": value["std"],
                    "n": value["n"],
                    "detail": json.dumps(
                        {k: v for k, v in details.items() if k not in {"configuration", "depth", "condition"}}
                    ),
                }
            )
    write_csv(run_dir / "tables" / "master_metrics.csv", summary_rows)
    save_json(
        run_dir / "analysis" / "metric_summaries.json",
        {
            "attention_foreground_ratio": [
                {"group": dict(zip(("configuration", "depth", "condition", "layer", "head", "head_index"), k)), **v}
                for k, v in attention_stats.items()
            ],
            "attention_iou_at_mean": [
                {"group": dict(zip(("configuration", "depth", "condition", "layer", "head", "head_index"), k)), **v}
                for k, v in iou_stats.items()
            ],
            "rollout_iou_at_mean": [
                {"group": dict(zip(("configuration", "depth", "condition", "rollout_variant"), k)), **v}
                for k, v in rollout_stats.items()
            ],
            "explanation_iou_at_mean": [
                {"group": dict(zip(("configuration", "depth", "condition", "method"), k)), **v}
                for k, v in explanation_stats.items()
            ],
        },
    )


def _compare_attention_and_explanations(
    attention_rows: list[dict[str, Any]],
    rollout_rows: list[dict[str, Any]],
    explanation_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    final_layer = {
        config["name"]: config["depth"] for config in CONFIGS
    }
    learned_final: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in attention_rows:
        if row["head"] == "learned" and row["layer"] == final_layer[row["configuration"]]:
            learned_final[
                (row["configuration"], row["condition"], row["sample_id"])
            ].append(float(row["iou_at_mean"]))
    comparison_rows = []
    for row in explanation_rows:
        if row["method"] not in {
            "pre_value",
            "post_attention",
            "pre_layer_attention",
            "integrated_gradients_positive",
        }:
            continue
        key = (row["configuration"], row["condition"], row["sample_id"])
        head_values = learned_final.get(key, [])
        if not head_values:
            raise RuntimeError(f"Missing final-layer learned attention for {key}")
        attention_iou = statistics.mean(head_values)
        explanation_iou = float(row["iou_at_mean"])
        comparison_rows.append(
            {
                "configuration": row["configuration"],
                "depth": row["depth"],
                "condition": row["condition"],
                "sample_id": row["sample_id"],
                "attention_reference": "final-layer mean of two learned heads",
                "explanation_method": row["method"],
                "attention_iou_at_mean": attention_iou,
                "explanation_iou_at_mean": explanation_iou,
                "absolute_iou_difference": abs(attention_iou - explanation_iou),
                "signed_iou_difference": explanation_iou - attention_iou,
            }
        )
    for row in rollout_rows:
        if row["rollout_variant"] != "learned":
            continue
        key = (row["configuration"], row["condition"], row["sample_id"])
        head_values = learned_final.get(key, [])
        if not head_values:
            raise RuntimeError(f"Missing final-layer learned attention for {key}")
        attention_iou = statistics.mean(head_values)
        explanation_iou = float(row["iou_at_mean"])
        comparison_rows.append(
            {
                "configuration": row["configuration"],
                "depth": row["depth"],
                "condition": row["condition"],
                "sample_id": row["sample_id"],
                "attention_reference": "final-layer mean of two learned heads",
                "explanation_method": "attention_rollout_learned",
                "attention_iou_at_mean": attention_iou,
                "explanation_iou_at_mean": explanation_iou,
                "absolute_iou_difference": abs(attention_iou - explanation_iou),
                "signed_iou_difference": explanation_iou - attention_iou,
            }
        )
    return comparison_rows


def _plot_training_histories(run_dir: Path, histories: dict[str, list[dict[str, Any]]]):
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for config in CONFIGS:
        name = config["name"]
        rows = histories[name]
        x = [row["epoch"] for row in rows]
        color = DEPTH_COLORS[config["depth"]]
        linestyle = "--" if config["masked"] else "-"
        axes[0].plot(x, [row["train_loss"] for row in rows], color=color, linestyle=linestyle, alpha=0.55)
        axes[0].plot(
            x,
            [row["validation_loss"] for row in rows],
            color=color,
            linestyle=linestyle,
            linewidth=2,
            label=f"{name} validation",
        )
        axes[1].plot(x, [row["train_accuracy"] for row in rows], color=color, linestyle=linestyle, alpha=0.55)
        axes[1].plot(
            x,
            [row["validation_accuracy"] for row in rows],
            color=color,
            linestyle=linestyle,
            linewidth=2,
            label=f"{name} validation",
        )
    axes[0].set(title="Training / validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Training / validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figure_dir / "01_training_validation_curves.png", dpi=170)
    plt.close(fig)


def _plot_classification(run_dir: Path, classification: list[dict[str, Any]]):
    figure_dir = run_dir / "figures"
    conditions = ["baseline", "masked_uniform", "masked_trimap"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    x = np.arange(3)
    width = 0.23
    for position, metric in enumerate(("accuracy", "macro_f1")):
        for idx, depth in enumerate((2, 3, 4)):
            vals = []
            for condition in conditions:
                match = next(
                    row
                    for row in classification
                    if row["depth"] == depth and row["condition"] == condition
                )
                vals.append(match[metric])
            axes[position].bar(
                x + (idx - 1) * width,
                vals,
                width,
                color=DEPTH_COLORS[depth],
                label=f"{depth} layers",
            )
        axes[position].set_xticks(x, [CONDITION_LABELS[c] for c in conditions], rotation=15)
        axes[position].set_ylim(0, 1)
        axes[position].set_ylabel(metric.replace("_", " ").title())
        axes[position].grid(axis="y", alpha=0.25)
        axes[position].legend()
    fig.suptitle("Held-out test classification — best validation checkpoints")
    fig.tight_layout()
    fig.savefig(figure_dir / "02_test_accuracy_macro_f1.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    for axis, row in zip(axes.flat, classification):
        matrix = np.asarray(row["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set(
            title=f"{row['configuration']} / {row['condition']}",
            xlabel="Predicted",
            ylabel="True",
            xticks=[0, 1],
            yticks=[0, 1],
        )
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(figure_dir / "03_confusion_matrices.png", dpi=170)
    plt.close(fig)


def _plot_attention_depth_curves(run_dir: Path, attention_rows: list[dict[str, Any]]):
    figure_dir = run_dir / "figures"
    for metric, filename, ylabel in [
        ("foreground_ratio", "04_attention_foreground_ratio_by_layer.png", "Foreground attention ratio"),
        ("iou_at_mean", "05_attention_iou_by_layer.png", "Attention-to-trimap IoU at mean threshold"),
    ]:
        stats = _group_stats(
            attention_rows,
            ("configuration", "depth", "condition", "layer", "head", "head_index"),
            metric,
        )
        fig, axis = plt.subplots(figsize=(11, 7))
        for config in CONFIGS:
            condition = "masked_uniform" if config["masked"] else "baseline"
            for head_index in (1, 2):
                points = []
                for layer in range(1, config["depth"] + 1):
                    key = (
                        config["name"],
                        config["depth"],
                        condition,
                        layer,
                        "learned",
                        head_index,
                    )
                    if key in stats:
                        points.append((layer, stats[key]["mean"], stats[key]["std"]))
                if not points:
                    continue
                axis.plot(
                    [item[0] for item in points],
                    [item[1] for item in points],
                    marker="o",
                    color=DEPTH_COLORS[config["depth"]],
                    linestyle="--" if config["masked"] else "-",
                    label=f"{config['name']} learned head {head_index}",
                )
                axis.fill_between(
                    [item[0] for item in points],
                    [max(0.0, item[1] - item[2]) for item in points],
                    [min(1.0, item[1] + item[2]) for item in points],
                    color=DEPTH_COLORS[config["depth"]],
                    alpha=0.06,
                )
        axis.set(xlabel="Transformer layer", ylabel=ylabel, xticks=[1, 2, 3, 4], ylim=(0, 1))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=170)
        plt.close(fig)


def _plot_explanation_localization(run_dir: Path, explanations: list[dict[str, Any]]):
    summary = _group_stats(
        explanations, ("configuration", "depth", "condition", "method"), "iou_at_mean"
    )
    fig, axis = plt.subplots(figsize=(15, 7))
    methods = [
        "attention_rollout_learned",
        "pre_value",
        "post_attention",
        "integrated_gradients_positive",
    ]
    colors = ["#4E79A7", "#F28E2B", "#59A14F", "#B07AA1"]
    x = np.arange(len(CONFIGS))
    width = 0.18
    for method_idx, method in enumerate(methods):
        vals = []
        for config in CONFIGS:
            condition = (
                "masked_uniform" if config["masked"] else "baseline"
            )
            key = (config["name"], config["depth"], condition, method)
            vals.append(summary[key]["mean"] if key in summary else 0.0)
        axis.bar(x + (method_idx - 1.5) * width, vals, width, label=METHOD_LABELS[method], color=colors[method_idx])
    axis.set_xticks(x, [config["name"] for config in CONFIGS], rotation=25, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Localization IoU at mean threshold")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(run_dir / "figures" / "06_explanation_localization.png", dpi=170)
    plt.close(fig)


def _plot_rollout(run_dir: Path, rollout_rows: list[dict[str, Any]]):
    stats = _group_stats(
        rollout_rows, ("configuration", "depth", "condition", "rollout_variant"), "iou_at_mean"
    )
    fig, axis = plt.subplots(figsize=(13, 6))
    configs = [config for config in CONFIGS]
    width = 0.23
    x = np.arange(len(configs))
    variants = ["learned", "all", "mask_only"]
    colors = ["#4E79A7", "#F28E2B", "#E15759"]
    for variant_index, variant in enumerate(variants):
        vals = []
        for config in configs:
            if not config["masked"] and variant != "learned":
                vals.append(np.nan)
                continue
            condition = "masked_uniform" if config["masked"] else "baseline"
            key = (config["name"], config["depth"], condition, variant)
            vals.append(stats[key]["mean"] if key in stats else np.nan)
        axis.bar(x + (variant_index - 1) * width, vals, width, label=variant, color=colors[variant_index])
    axis.set_xticks(x, [config["name"] for config in configs], rotation=25, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Attention Rollout IoU at mean threshold")
    axis.legend(title="Rollout head selection")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(run_dir / "figures" / "07_rollout_variants.png", dpi=170)
    plt.close(fig)


def _denormalize(image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=image.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=image.device).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()


def _visual_normalize(heatmap: np.ndarray) -> np.ndarray:
    heatmap = np.nan_to_num(np.asarray(heatmap, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    minimum = float(heatmap.min())
    maximum = float(heatmap.max())
    if maximum <= minimum:
        return np.zeros_like(heatmap)
    return (heatmap - minimum) / (maximum - minimum)


def _overlay(axis, image: np.ndarray, heatmap: np.ndarray, title: str, cmap: str = "magma"):
    axis.imshow(image)
    axis.imshow(heatmap, cmap=cmap, alpha=0.50, vmin=0, vmax=1)
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def _trimap_pixel_mask(path: str) -> np.ndarray:
    with Image.open(path) as trimap_file:
        binary = ds.trimap_to_binary_mask(trimap_file)
    resized = Image.fromarray(binary, mode="F").resize(
        (IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST
    )
    return np.asarray(resized, dtype=np.float32)


def _selected_examples(
    run_dir: Path,
    classification_rows: list[dict[str, Any]],
    attention_rows: list[dict[str, Any]],
    explanation_rows: list[dict[str, Any]],
    test_triplets: list[tuple[str, int, str]],
) -> list[dict[str, Any]]:
    predictions = {
        (row["configuration"], row["condition"], row["sample_id"]): row
        for row in classification_rows
    }
    base_names = [config["name"] for config in CONFIGS if not config["masked"]]
    masked_names = [config["name"] for config in CONFIGS if config["masked"]]
    candidates: list[tuple[str, str]] = []
    test_ids = [_sample_id(triplet[0]) for triplet in test_triplets]

    learned_iou: dict[str, float] = defaultdict(float)
    for row in attention_rows:
        if row["head"] == "learned" and row["condition"] == "baseline":
            learned_iou[row["sample_id"]] = max(
                learned_iou[row["sample_id"]], float(row["iou_at_mean"])
            )
    incorrect = [
        sid
        for sid in test_ids
        if any(not predictions[(name, "baseline", sid)]["correct"] for name in base_names)
    ]
    if incorrect:
        candidates.append(
            (
                "highest_attention_iou_among_baseline_errors",
                max(incorrect, key=lambda value: (learned_iou[value], value)),
            )
        )
    for sid in test_ids:
        if any(predictions[(name, "baseline", sid)]["correct"] for name in base_names):
            candidates.append(("baseline_correct", sid))
            break
    for sid in test_ids:
        if any(
            predictions[(base, "baseline", sid)]["correct"]
            and not predictions[(masked, "masked_uniform", sid)]["correct"]
            for base, masked in zip(base_names, masked_names)
        ):
            candidates.append(("masking_harms_prediction", sid))
            break
    for sid in test_ids:
        if any(
            not predictions[(base, "baseline", sid)]["correct"]
            and predictions[(masked, "masked_uniform", sid)]["correct"]
            for base, masked in zip(base_names, masked_names)
        ):
            candidates.append(("masking_improves_prediction", sid))
            break

    attention_iou_by_key: dict[tuple[str, str, str], float] = {}
    for row in attention_rows:
        if row["head"] == "learned" and row["condition"] == "baseline":
            key = (row["configuration"], row["sample_id"], row["condition"])
            attention_iou_by_key[key] = max(
                attention_iou_by_key.get(key, 0.0), float(row["iou_at_mean"])
            )
    post_gradcam_iou = {
        (row["configuration"], row["sample_id"], row["condition"]): float(row["iou_at_mean"])
        for row in explanation_rows
        if row["method"] == "post_attention"
    }
    disagreement = [
        (configuration, sid)
        for configuration in base_names
        for sid in test_ids
        if (configuration, sid, "baseline") in post_gradcam_iou
    ]
    if disagreement:
        configuration, sid = max(
            disagreement,
            key=lambda item: (
                abs(
                    attention_iou_by_key.get((item[0], item[1], "baseline"), 0.0)
                    - post_gradcam_iou[(item[0], item[1], "baseline")]
                ),
                item[1],
            ),
        )
        candidates.append((f"attention_gradient_disagreement_{configuration}", sid))
    chosen: list[dict[str, Any]] = []
    seen = set()
    by_id = {_sample_id(row[0]): row for row in test_triplets}
    for reason, sid in candidates:
        if sid not in seen:
            image_path, label, trimap_path = by_id[sid]
            chosen.append(
                {
                    "sample_id": sid,
                    "image_path": image_path,
                    "trimap_path": trimap_path,
                    "true_label": label,
                    "reason": reason,
                    "predictions": {
                        config["name"]: {
                            condition: predictions[(config["name"], condition, sid)]["prediction"]
                            for condition in (
                                ("masked_uniform", "masked_trimap")
                                if config["masked"]
                                else ("baseline",)
                            )
                        }
                        for config in CONFIGS
                    },
                }
            )
            seen.add(sid)
    for sid in test_ids:
        if len(chosen) >= 5:
            break
        if sid not in seen:
            image_path, label, trimap_path = by_id[sid]
            chosen.append(
                {
                    "sample_id": sid,
                    "image_path": image_path,
                    "trimap_path": trimap_path,
                    "true_label": label,
                    "reason": "deterministic_fill",
                    "predictions": {
                        config["name"]: {
                            condition: predictions[(config["name"], condition, sid)]["prediction"]
                            for condition in (
                                ("masked_uniform", "masked_trimap")
                                if config["masked"]
                                else ("baseline",)
                            )
                        }
                        for config in CONFIGS
                    },
                }
            )
            seen.add(sid)
    if len(chosen) != 5:
        raise RuntimeError(f"Could not select five distinct held-out examples; got {len(chosen)}")
    save_json(run_dir / "configs" / "selected_examples.json", chosen)
    return chosen


def _load_example(image_path: str, label: int, device: torch.device):
    with Image.open(image_path) as image_file:
        image = image_file.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        tensor = ds.JointTransform(IMG_SIZE, PATCH_SIZE, train=False)(image, None)[0].unsqueeze(0)
    return tensor.to(device), label


def _example_condition_mask(
    triplet: tuple[str, int, str], config: dict[str, Any], condition: str, device: torch.device
):
    if not config["masked"]:
        return None
    if condition == "masked_uniform":
        return torch.full((1, (IMG_SIZE // PATCH_SIZE) ** 2), 1.0 / ((IMG_SIZE // PATCH_SIZE) ** 2), device=device)
    _, _, trimap_path = triplet
    if trimap_path is None:
        raise ValueError(f"Missing trimap for example {triplet[0]}")
    with Image.open(trimap_path) as trimap_file:
        patch_mask = ds.binary_mask_to_patch_mask(
            ds.trimap_to_binary_mask(trimap_file), IMG_SIZE, PATCH_SIZE
        )
    patch_tensor = torch.from_numpy(patch_mask).float().to(device)
    total = patch_tensor.sum()
    if total > 0:
        patch_tensor = patch_tensor / total
    else:
        patch_tensor.fill_(1.0 / patch_tensor.numel())
    return patch_tensor.unsqueeze(0)


def _example_maps(
    model: ViTWithCNNClassifier,
    image: torch.Tensor,
    target: int,
    mask: torch.Tensor | None,
    condition: str,
    device: torch.device,
):
    comparisons, logits, _ = generate_gradcam_comparison(
        model,
        image,
        target_class_idx=target,
        device=device,
        condition=condition,
        mask=mask,
    )
    layer_attention = model.layer_attention_maps
    if layer_attention is None:
        raise RuntimeError("Expected layer attention maps for example visualization")
    learned_heads = torch.stack(
        [layer[0, :2] for layer in layer_attention], dim=0
    )
    raw = learned_heads[-1].mean(dim=0).mean(dim=0)
    raw_map = _visual_normalize(_upsample_patch_maps(raw.unsqueeze(0))[0].detach().cpu().numpy())
    rollout = _rollout_relevance(layer_attention, 0, 2, include_mask=False)
    rollout_map = _visual_normalize(
        _upsample_patch_maps(rollout.unsqueeze(0))[0].detach().cpu().numpy()
    )
    ig = integrated_gradients(
        model,
        image,
        target_class_idx=target,
        mask=mask,
        num_steps=FULL_IG_STEPS,
        positive_only=False,
    )
    positive = np.asarray(ig.positive_map, dtype=np.float32)
    maximum = float(positive.max())
    if maximum > 0:
        positive = positive / maximum
    maps = {
        "Raw attention": raw_map,
        "Attention Rollout (learned)": rollout_map,
        "Pre-value Grad-CAM": comparisons["pre_value"].heatmap,
        "Post-attention Grad-CAM": comparisons["post_attention"].heatmap,
        "Integrated Gradients (positive)": positive,
    }
    return maps, ig, int(logits.argmax(dim=1).item())


def _plot_selected_examples(
    run_dir: Path,
    selected: list[dict[str, Any]],
    test_triplets: list[tuple[str, int, str]],
    device: torch.device,
):
    figure_dir = run_dir / "figures"
    triplet_by_id = {_sample_id(value[0]): value for value in test_triplets}
    model_cache: dict[str, ViTWithCNNClassifier] = {}
    for config in CONFIGS:
        model_cache[config["name"]], _ = load_best_model(config, run_dir, device)
    explanations = []
    signed_attributions: dict[str, np.ndarray] = {}
    for example_index, selected_item in enumerate(selected, start=1):
        sid = selected_item["sample_id"]
        triplet = triplet_by_id[sid]
        image, target = _load_example(selected_item["image_path"], selected_item["true_label"], device)
        display_image = _denormalize(image[0])
        ground_truth = _trimap_pixel_mask(selected_item["trimap_path"])
        rows = []
        for config in CONFIGS:
            conditions = ["masked_uniform", "masked_trimap"] if config["masked"] else ["baseline"]
            for condition in conditions:
                model = model_cache[config["name"]]
                mask = _example_condition_mask(triplet, config, condition, device)
                maps, ig, prediction = _example_maps(model, image, target, mask, condition, device)
                rows.append((config, condition, maps, prediction))
                signed_attributions[f"{sid}__{config['name']}__{condition}"] = np.asarray(
                    ig.signed_map, dtype=np.float32
                )
                explanations.append(
                    {
                        "sample_id": sid,
                        "configuration": config["name"],
                        "condition": condition,
                        "true_label": target,
                        "prediction": prediction,
                        "correct": prediction == target,
                        "ig_completeness_error": ig.completeness_error,
                        "ig_target_score": ig.target_score,
                        "ig_baseline_score": ig.baseline_score,
                    }
                )
        fig, axes = plt.subplots(len(rows), 7, figsize=(18, 2.05 * len(rows)))
        if len(rows) == 1:
            axes = np.expand_dims(axes, axis=0)
        method_columns = list(rows[0][2])
        for row_index, (config, condition, maps, prediction) in enumerate(rows):
            axes[row_index, 0].imshow(display_image)
            axes[row_index, 0].set_title("Original" if row_index == 0 else "", fontsize=8)
            axes[row_index, 1].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
            axes[row_index, 1].set_title("GT trimap" if row_index == 0 else "", fontsize=8)
            row_label = f"{config['name']} · {CONDITION_LABELS[condition]} · pred={prediction}"
            axes[row_index, 0].set_ylabel(row_label, fontsize=7)
            for column, method in enumerate(method_columns, start=2):
                _overlay(axes[row_index, column], display_image, maps[method], method)
        for axis in axes.flat:
            axis.axis("off")
        fig.suptitle(
            f"{sid} — true={target} — selection: {selected_item['reason']}", fontsize=12
        )
        fig.tight_layout()
        fig.savefig(figure_dir / f"{20 + example_index:02d}_explanations_{sid}.png", dpi=150)
        plt.close(fig)
    write_csv(run_dir / "analysis" / "selected_example_predictions.csv", explanations)
    np.savez_compressed(
        run_dir / "analysis" / "selected_signed_integrated_gradients.npz",
        **signed_attributions,
    )


def _plot_attention_examples(
    run_dir: Path,
    selected: list[dict[str, Any]],
    test_triplets: list[tuple[str, int, str]],
    device: torch.device,
):
    sid = selected[0]["sample_id"]
    triplet = next(row for row in test_triplets if _sample_id(row[0]) == sid)
    image, _ = _load_example(triplet[0], triplet[1], device)
    display_image = _denormalize(image[0])
    config_by_depth = {config["depth"]: config for config in CONFIGS if not config["masked"]}
    masked_by_depth = {config["depth"]: config for config in CONFIGS if config["masked"]}
    for depth in (2, 3, 4):
        configs = [config_by_depth[depth], masked_by_depth[depth]]
        fig, axes = plt.subplots(depth * 2, 3, figsize=(11, 2.15 * depth * 2))
        for row_idx, config in enumerate(configs):
            condition = "masked_uniform" if config["masked"] else "baseline"
            mask = _example_condition_mask(triplet, config, condition, device)
            model, _ = load_best_model(config, run_dir, device)
            with torch.no_grad():
                _ = model(image, mask=mask, return_attn=True) if config["masked"] else model(image, return_attn=True)
            layer_maps = model.layer_attention_maps
            if layer_maps is None:
                raise RuntimeError("Attention maps missing for layer visualization")
            for layer_idx, attention in enumerate(layer_maps):
                target_row = row_idx * depth + layer_idx
                for head_index in range(3):
                    axis = axes[target_row, head_index]
                    if head_index >= attention.shape[1]:
                        axis.axis("off")
                        continue
                    patch_map = attention[0, head_index].mean(dim=0)
                    resized = _visual_normalize(
                        _upsample_patch_maps(patch_map.unsqueeze(0))[0].cpu().numpy()
                    )
                    kind = "learned" if head_index < 2 else "fixed mask"
                    _overlay(
                        axis,
                        display_image,
                        resized,
                        f"{config['name']} L{layer_idx + 1} H{head_index + 1} ({kind})",
                    )
        fig.suptitle(f"Layer-by-layer, per-head attention — {sid}", fontsize=12)
        fig.tight_layout()
        fig.savefig(
            run_dir / "figures" / f"{11 + depth:02d}_layer_attention_depth{depth}_{sid}.png",
            dpi=150,
        )
        plt.close(fig)


def _plot_checkpoint_progressions(
    run_dir: Path,
    selected: list[dict[str, Any]],
    test_triplets: list[tuple[str, int, str]],
    device: torch.device,
):
    triplet_by_id = {_sample_id(value[0]): value for value in test_triplets}
    epoch_models: dict[tuple[str, int], ViTWithCNNClassifier] = {}
    for config in CONFIGS:
        for epoch in (5, 10, 15, 20):
            checkpoint_path = (
                run_dir
                / "experiments"
                / config["name"]
                / "checkpoints"
                / f"epoch_{epoch:02d}.pt"
            )
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = model_for(config)
            model.load_state_dict(payload["model_state_dict"])
            model.to(device).eval()
            epoch_models[(config["name"], epoch)] = model
    files = []
    for example_index, example in enumerate(selected, start=1):
        sid = example["sample_id"]
        triplet = triplet_by_id[sid]
        image, target = _load_example(triplet[0], triplet[1], device)
        display_image = _denormalize(image[0])
        for depth in (2, 3, 4):
            baseline_config = next(
                config for config in CONFIGS if config["depth"] == depth and not config["masked"]
            )
            masked_config = next(
                config for config in CONFIGS if config["depth"] == depth and config["masked"]
            )
            rows = [
                (baseline_config, "baseline"),
                (masked_config, "masked_uniform"),
                (masked_config, "masked_trimap"),
            ]
            fig, axes = plt.subplots(3, 5, figsize=(17, 8.5))
            for row_index, (config, condition) in enumerate(rows):
                mask = _example_condition_mask(triplet, config, condition, device)
                axes[row_index, 0].imshow(display_image)
                axes[row_index, 0].set_title("Original" if row_index == 0 else "", fontsize=8)
                for column, epoch in enumerate((5, 10, 15, 20), start=1):
                    model = epoch_models[(config["name"], epoch)]
                    result = generate_gradcam(
                        model,
                        image,
                        target_class_idx=target,
                        device=device,
                        condition=condition,
                        mask=mask,
                        method="post_attention",
                    )
                    _overlay(
                        axes[row_index, column],
                        display_image,
                        result.heatmap,
                        f"Epoch {epoch}" if row_index == 0 else "",
                    )
                axes[row_index, 0].set_ylabel(
                    f"{config['name']} / {CONDITION_LABELS[condition]}", fontsize=7
                )
            for axis in axes.flat:
                axis.axis("off")
            fig.suptitle(
                f"{depth}-layer post-attention Grad-CAM checkpoint progression — {sid}",
                fontsize=12,
            )
            fig.tight_layout()
            output = (
                run_dir
                / "figures"
                / f"{30 + example_index:02d}_depth{depth}_checkpoint_progression_{sid}.png"
            )
            fig.savefig(output, dpi=150)
            plt.close(fig)
            files.append(str(output.relative_to(run_dir)))
    save_json(run_dir / "analysis" / "checkpoint_progression_manifest.json", files)


def _ig_convergence(
    run_dir: Path,
    selected: list[dict[str, Any]],
    test_triplets: list[tuple[str, int, str]],
    device: torch.device,
    log_path: Path,
):
    by_id = {_sample_id(value[0]): value for value in test_triplets}
    rows = []
    for example in selected:
        triplet = by_id[example["sample_id"]]
        image, target = _load_example(triplet[0], triplet[1], device)
        for config in CONFIGS:
            conditions = ["masked_uniform", "masked_trimap"] if config["masked"] else ["baseline"]
            model, _ = load_best_model(config, run_dir, device)
            for condition in conditions:
                mask = _example_condition_mask(triplet, config, condition, device)
                for steps in (15, 25, 50):
                    result = integrated_gradients(
                        model,
                        image,
                        target_class_idx=target,
                        mask=mask,
                        num_steps=steps,
                        positive_only=False,
                    )
                    rows.append(
                        {
                            "sample_id": example["sample_id"],
                            "configuration": config["name"],
                            "condition": condition,
                            "steps": steps,
                            "target_score": result.target_score,
                            "baseline_score": result.baseline_score,
                            "completeness_error": result.completeness_error,
                            "signed_attribution_sum": float(np.asarray(result.signed_map).sum()),
                        }
                    )
            write_log(log_path, f"[IG convergence] completed {example['sample_id']} / {config['name']}")
    write_csv(run_dir / "analysis" / "ig_convergence.csv", rows)


def _make_report(
    run_dir: Path,
    metadata: list[dict[str, Any]],
    classification: list[dict[str, Any]],
    propagation: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    paired_count: int,
    train_count: int,
    val_count: int,
    test_count: int,
    device: str,
    explanation_comparisons: list[dict[str, Any]],
):
    lines = [
        "# Transformer Depth Experiment: 2, 3, and 4 Layers",
        "",
        f"- Run ID: `{run_dir.name}`",
        f"- Run directory: `{run_dir.resolve()}`",
        "- Design: two learned attention heads per layer; masked models add one fixed mask-guided head at every layer.",
        f"- Split seed: {SPLIT_SEED}; pair count: {paired_count}; train/validation/test: {train_count}/{val_count}/{test_count}.",
        f"- Training: {EPOCHS} epochs, batch size {BATCH_SIZE}, AdamW lr={LR}, weight decay={WEIGHT_DECAY}.",
        "- Validation and primary masked test selection use uniform masks; trimap test-time use is diagnostic only.",
        "- One random seed per configuration: the depth sweep is exploratory, not a repeatability or significance study.",
        f"- Device: `{device}`; no pretrained weights or historical checkpoints were used.",
        "",
        "## Configurations and training status",
        "",
        "| Configuration | Layers | Learned heads/layer | Mask-guided heads/layer | Parameters | Completed epochs | Best epoch | Best validation accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in metadata:
        arch = item["architecture"]
        lines.append(
            f"| `{item['config']['name']}` | {item['config']['depth']} | 2 | "
            f"{1 if item['config']['masked'] else 0} | {arch['trainable_parameters']:,} | "
            f"{item['epochs_completed']} | {item['best_epoch']} | {item['best_validation_accuracy']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Training and validation trends",
            "",
            "| Configuration | Final train loss | Final validation loss | Final train accuracy | Final validation accuracy | Accuracy gap |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for config in CONFIGS:
        history_path = run_dir / "experiments" / config["name"] / "training_history.csv"
        with history_path.open(newline="", encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        last = history[-1]
        gap = float(last["train_accuracy"]) - float(last["validation_accuracy"])
        lines.append(
            f"| `{config['name']}` | {float(last['train_loss']):.4f} | "
            f"{float(last['validation_loss']):.4f} | {float(last['train_accuracy']):.4f} | "
            f"{float(last['validation_accuracy']):.4f} | {gap:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Full held-out test classification",
            "",
            "| Configuration | Condition | Accuracy | Macro-P | Macro-R | Macro-F1 | Cat F1 | Dog F1 | Samples |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in classification:
        lines.append(
            f"| `{row['configuration']}` | {CONDITION_LABELS[row['condition']]} | "
            f"{row['accuracy']:.4f} | {row['precision_macro']:.4f} | "
            f"{row['recall_macro']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['cat_f1']:.4f} | {row['dog_f1']:.4f} | {row['n_samples']} |"
        )
    lines.extend(
        [
            "",
            "Per-class precision/recall/F1, confusion matrices, and actual sample counts are also recorded in `tables/classification_summary.csv`.",
            "",
            "## Attention localization and explanations",
            "",
            "See `tables/master_metrics.csv` and `analysis/metric_summaries.json` for per-layer, per-head, per-condition means, standard deviations, and sample counts. Attention relevance is the mean over query rows for each key token, reshaped row-major to 6×6, then bilinearly upsampled to 96×96. Foreground ratio is relevance mass over the binary trimap foreground; IoU thresholds the map at its spatial mean. The identical metric is applied to rollout and attribution maps.",
            "",
            "Full-test raw attention, rollout, and attribution rows are saved per configuration and condition in the `analysis/` folder.",
            f"Integrated Gradients: signed attribution sums and completeness errors are recorded for all test samples; signed 96×96 maps for fixed examples are archived in `analysis/selected_signed_integrated_gradients.npz`. Localization uses the explicitly labeled positive attribution map with {FULL_IG_STEPS} steps.",
            f"Attention/gradient localization disagreement is quantified for {len(explanation_comparisons)} paired per-image comparisons in `analysis/attention_explanation_comparison.csv`; the attention reference is the final-layer mean IoU of the two learned heads.",
            "",
            "### Layer/head localization summary (mean ± per-image SD)",
            "",
            "| Configuration | Condition | Layer | Head | Foreground ratio | IoU at mean | N |",
            "|---|---|---:|---|---:|---:|---:|",
        ]
    )
    summary_payload = json.loads((run_dir / "analysis" / "metric_summaries.json").read_text(encoding="utf-8"))
    fg_summary = {
        (
            item["group"]["configuration"],
            item["group"]["condition"],
            item["group"]["layer"],
            item["group"]["head"],
            item["group"]["head_index"],
        ): item
        for item in summary_payload["attention_foreground_ratio"]
    }
    iou_summary = {
        (
            item["group"]["configuration"],
            item["group"]["condition"],
            item["group"]["layer"],
            item["group"]["head"],
            item["group"]["head_index"],
        ): item
        for item in summary_payload["attention_iou_at_mean"]
    }
    for key in sorted(fg_summary, key=lambda value: (value[0], value[1], value[2], value[4])):
        fg = fg_summary[key]
        iou = iou_summary[key]
        lines.append(
            f"| `{key[0]}` | {CONDITION_LABELS[key[1]]} | {key[2]} | "
            f"{key[3]} {key[4]} | {fg['mean']:.4f} ± {fg['std']:.4f} | "
            f"{iou['mean']:.4f} ± {iou['std']:.4f} | {fg['n']} |"
        )
    lines.extend(
        [
            "",
            "### Matched-depth primary-condition differences",
            "",
            "| Depth | Baseline accuracy | Masked-uniform accuracy | Accuracy Δ | Final-layer learned head 1 IoU Δ | Final-layer learned head 2 IoU Δ |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for depth in (2, 3, 4):
        baseline = next(
            row for row in classification
            if row["depth"] == depth and row["condition"] == "baseline"
        )
        masked = next(
            row for row in classification
            if row["depth"] == depth and row["condition"] == "masked_uniform"
        )
        head_deltas = []
        for head_index in (1, 2):
            baseline_key = (
                f"depth{depth}_baseline", "baseline", depth, "learned", head_index
            )
            masked_key = (
                f"depth{depth}_masked", "masked_uniform", depth, "learned", head_index
            )
            head_deltas.append(
                iou_summary[masked_key]["mean"] - iou_summary[baseline_key]["mean"]
            )
        lines.append(
            f"| {depth} | {baseline['accuracy']:.4f} | {masked['accuracy']:.4f} | "
            f"{masked['accuracy'] - baseline['accuracy']:+.4f} | "
            f"{head_deltas[0]:+.4f} | {head_deltas[1]:+.4f} |"
        )
    lines.append(
        "Positive/negative deltas describe this single-seed held-out comparison only; they do not establish a repeatable causal effect without additional seeds."
    )
    lines.extend(
        [
            "",
            "### Explanation localization summary (primary test condition)",
            "",
            "| Configuration | Condition | Method / rollout variant | IoU at mean (mean ± per-image SD) | N |",
            "|---|---|---|---:|---:|",
        ]
    )
    primary_explanation_summaries = summary_payload["explanation_iou_at_mean"]
    for item in sorted(
        primary_explanation_summaries,
        key=lambda value: (
            value["group"]["configuration"],
            value["group"]["condition"],
            value["group"]["method"],
        ),
    ):
        group = item["group"]
        if group["condition"] not in {"baseline", "masked_uniform"}:
            continue
        lines.append(
            f"| `{group['configuration']}` | {CONDITION_LABELS[group['condition']]} | "
            f"{METHOD_LABELS.get(group['method'], group['method'])} | "
            f"{item['mean']:.4f} ± {item['std']:.4f} | {item['n']} |"
        )
    lines.extend(
        [
            "",
            "## Mask-guided information propagation",
            "",
            "Inference-time diagnostic ablations zero the fixed mask-head output immediately before that layer's output projection. They are distribution-shifting diagnostics, not primary conditions. `analysis/mask_propagation_diagnostics.csv` reports logit changes, prediction changes, hidden-state differences by layer, and learned-attention changes by layer for the full test set.",
            "",
        ]
    )
    for row in propagation:
        lines.append(
            f"- `{row['configuration']}`, ablate `{row['ablated_layer']}`: "
            f"prediction-change rate {row['prediction_change_rate']:.4f}; "
            f"relative hidden RMS by layer {np.round(row['relative_hidden_rms_by_layer'], 4).tolist()}; "
            f"relative learned-attention RMS by layer {np.round(row['relative_learned_attention_rms_by_layer'], 4).tolist()}."
        )
    lines.extend(
        [
            "",
            "## Fixed qualitative examples",
            "",
            "| Image ID | True label | Selection reason | Predictions by model and mask condition |",
            "|---|---:|---|---|",
        ]
    )
    for row in selected:
        prediction_text = "; ".join(
            f"{name}: {', '.join(f'{condition}={prediction}' for condition, prediction in conditions.items())}"
            for name, conditions in row["predictions"].items()
        )
        lines.append(
            f"| `{row['sample_id']}` | {row['true_label']} | {row['reason']} | {prediction_text} |"
        )
    lines.extend(
        [
            "",
            "The selected-example figures use the same held-out images across depths and conditions. Checkpoint progression figures use the genuine epoch 5/10/15/20 checkpoints and post-attention Grad-CAM.",
            "",
            "## Overfitting, uncertainty, and limitations",
            "",
            "Training/validation histories include every epoch. Uncertainty bands in the layer plots show per-image standard deviation, not a confidence interval. Only one seed was trained per configuration, so no repeatability claims or statistical-significance claims are made. All metrics shown are based on completed, explicitly counted samples; skipped/corrupt samples are not silently replaced. Mask-head ablations are inference diagnostics and may induce distribution shift.",
            "",
            "## Artifacts",
            "",
            f"- Figures: `{(run_dir / 'figures').resolve()}`",
            f"- Master metrics CSV: `{(run_dir / 'tables' / 'master_metrics.csv').resolve()}`",
            f"- Reproducibility manifest: `{(run_dir / 'manifest.json').resolve()}`",
            f"- Per-sample metrics: `{(run_dir / 'analysis').resolve()}`",
            f"- Report: `{(run_dir / 'DEPTH_EXPERIMENT_REPORT.md').resolve()}`",
            "",
        ]
    )
    convergence_path = run_dir / "analysis" / "ig_convergence.csv"
    if convergence_path.exists():
        convergence_groups: dict[int, list[float]] = defaultdict(list)
        with convergence_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                convergence_groups[int(row["steps"])].append(float(row["completeness_error"]))
        lines.extend(
            [
                "",
                "### Integrated Gradients convergence on the fixed examples",
                "",
                "| Steps | Mean absolute completeness error | N |",
                "|---:|---:|---:|",
            ]
        )
        for steps, values in sorted(convergence_groups.items()):
            lines.append(
                f"| {steps} | {statistics.mean(values):.6f} | {len(values)} |"
            )
    report_path = run_dir / "DEPTH_EXPERIMENT_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_run_outputs(run_dir: Path):
    classification = _read_rows(run_dir / "tables" / "classification_summary.csv")
    for row in classification:
        for field in (
            "depth",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "macro_f1",
            "cat_precision",
            "cat_recall",
            "cat_f1",
            "dog_precision",
            "dog_recall",
            "dog_f1",
            "cat_support",
            "dog_support",
            "n_samples",
        ):
            row[field] = float(row[field]) if field not in {"depth", "cat_support", "dog_support", "n_samples"} else int(row[field])
        row["confusion_matrix"] = json.loads(row["confusion_matrix"])
    attention = _read_rows(run_dir / "analysis" / "attention_per_sample.csv")
    for row in attention:
        for field in ("depth", "layer", "head_index", "true_label", "prediction", "correct"):
            row[field] = int(row[field])
        for field in ("foreground_ratio", "iou_at_mean"):
            row[field] = float(row[field])
    rollout = _read_rows(run_dir / "analysis" / "rollout_per_sample.csv")
    for row in rollout:
        for field in ("depth", "true_label", "prediction"):
            row[field] = int(row[field])
        for field in ("foreground_ratio", "iou_at_mean"):
            row[field] = float(row[field])
    explanations = _read_rows(run_dir / "analysis" / "explanations_per_sample.csv")
    for row in explanations:
        for field in ("depth", "true_label", "prediction", "correct"):
            row[field] = int(row[field])
        for field in ("foreground_ratio", "iou_at_mean"):
            row[field] = float(row[field])
        for field in ("completeness_error", "signed_attribution_sum"):
            if row.get(field):
                row[field] = float(row[field])
        if row.get("integration_steps"):
            row["integration_steps"] = int(row["integration_steps"])
    predictions = _read_rows(run_dir / "analysis" / "classification_per_sample.csv")
    for row in predictions:
        for field in ("depth", "true_label", "prediction", "correct"):
            row[field] = int(row[field])
        row["confidence"] = float(row["confidence"])
    propagation = _read_rows(run_dir / "analysis" / "mask_propagation_diagnostics.csv")
    for row in propagation:
        for field in ("depth", "n_samples"):
            row[field] = int(row[field])
        for field in ("prediction_change_rate", "logit_rmse"):
            row[field] = float(row[field])
        for field in ("relative_hidden_rms_by_layer", "relative_learned_attention_rms_by_layer"):
            row[field] = json.loads(row[field])
    return classification, attention, rollout, explanations, predictions, propagation


def finalize_existing_run(repo_root: Path, run_dir: Path) -> None:
    """Complete analysis and report generation after an interrupted post-training step."""
    if not (run_dir / "analysis" / "explanations_per_sample.csv").exists():
        raise FileNotFoundError(
            f"Full explanation evaluation is not complete in {run_dir}; cannot finalize."
        )
    config_data = json.loads((run_dir / "configs" / "experiment_config.json").read_text(encoding="utf-8"))
    classification, attention, rollout, explanations, predictions, propagation = _read_run_outputs(run_dir)
    translated_rollout = [
        {
            **row,
            "method": f"attention_rollout_{'mask' if row['rollout_variant'] == 'mask_only' else row['rollout_variant']}",
        }
        for row in rollout
    ]
    explanation_comparisons = _compare_attention_and_explanations(
        attention, rollout, explanations
    )
    write_csv(
        run_dir / "analysis" / "attention_explanation_comparison.csv",
        explanation_comparisons,
    )
    _write_metric_summary(
        run_dir,
        classification,
        attention,
        rollout,
        explanations + translated_rollout,
    )
    histories = json.loads(
        (run_dir / "histories" / "all_training_histories.json").read_text(encoding="utf-8")
    )
    histories = {
        name: [
            {key: int(value) if key == "epoch" else float(value) for key, value in row.items()}
            for row in rows
        ]
        for name, rows in histories.items()
    }
    _plot_training_histories(run_dir, histories)
    _plot_classification(run_dir, classification)
    _plot_attention_depth_curves(run_dir, attention)
    _plot_rollout(run_dir, rollout)
    _plot_explanation_localization(run_dir, explanations + translated_rollout)

    images_dir, trimaps_dir = ds.detect_dataset_dirs(str(repo_root))
    triplets, pairing = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    _, _, test_triplets = ds.stratified_split(triplets, seed=SPLIT_SEED)
    if len(test_triplets) != config_data["pairing_report"]["n_paired"] * 0.15:
        if len(test_triplets) != 1109:
            raise RuntimeError(f"Unexpected reconstructed test split size: {len(test_triplets)}")
    selected = _selected_examples(
        run_dir, predictions, attention, explanations, test_triplets
    )
    device = torch.device(config_data["device"])
    _plot_attention_examples(run_dir, selected, test_triplets, device)
    _plot_selected_examples(run_dir, selected, test_triplets, device)
    log_path = run_dir / "logs" / "experiment.log"
    _ig_convergence(run_dir, selected, test_triplets, device, log_path)
    _plot_checkpoint_progressions(run_dir, selected, test_triplets, device)
    metadata = json.loads(
        (run_dir / "analysis" / "training_metadata.json").read_text(encoding="utf-8")
    )
    split_manifest = json.loads(
        (run_dir / "configs" / "split_manifest.json").read_text(encoding="utf-8")
    )
    report_path = _make_report(
        run_dir,
        metadata,
        classification,
        propagation,
        selected,
        pairing.n_paired,
        len(split_manifest["train"]),
        len(split_manifest["validation"]),
        len(split_manifest["test"]),
        str(device),
        explanation_comparisons,
    )
    manifest = {
        "run_id": run_dir.name,
        "created_at": datetime.now().astimezone().isoformat(),
        "workspace_root": str(repo_root.resolve()),
        "run_directory": str(run_dir.resolve()),
        "device": str(device),
        "software": {
            "python": sys.version,
            "pytorch": torch.__version__,
            "platform": platform.platform(),
        },
        "runner_sha256": source_digest(Path(__file__)),
        "paired_samples": pairing.n_paired,
        "split_sizes": {
            "train": len(split_manifest["train"]),
            "validation": len(split_manifest["validation"]),
            "test": len(split_manifest["test"]),
        },
        "configurations": metadata,
        "figures": sorted(path.name for path in (run_dir / "figures").glob("*.png")),
        "figure_directory_has_subdirectories": any(
            path.is_dir() for path in (run_dir / "figures").iterdir()
        ),
        "artifacts": [
            str(path.relative_to(run_dir))
            for path in sorted(run_dir.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        ],
        "report": str(report_path.relative_to(run_dir)),
        "post_training_analysis_completed": True,
    }
    save_json(run_dir / "manifest.json", manifest)
    write_log(
        log_path,
        f"FINALIZED run={run_dir.name} report={report_path.resolve()} figures={len(manifest['figures'])}",
    )


def run_experiment(repo_root: Path, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("experiments", "configs", "histories", "analysis", "tables", "figures", "logs"):
        (run_dir / name).mkdir()
    log_path = run_dir / "logs" / "experiment.log"
    logging.basicConfig(filename=run_dir / "logs" / "python.log", level=logging.INFO)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images_dir, trimaps_dir = ds.detect_dataset_dirs(str(repo_root))
    triplets, pairing = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    if pairing.n_missing_trimap or pairing.n_unparsable_filename:
        raise RuntimeError(f"Dataset pairing is incomplete:\n{pairing.summary()}")
    train_triplets, val_triplets, test_triplets = ds.stratified_split(
        triplets, seed=SPLIT_SEED
    )
    save_json(
        run_dir / "configs" / "experiment_config.json",
        {
            "purpose": "controlled_transformer_depth_sweep",
            "layers": [2, 3, 4],
            "learned_heads_per_layer": 2,
            "mask_guided_heads_per_layer": 1,
            "image_size": IMG_SIZE,
            "patch_size": PATCH_SIZE,
            "patch_grid": [6, 6],
            "embedding_dim": EMBED_DIM,
            "split_seed": SPLIT_SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "weight_decay": WEIGHT_DECAY,
            "checkpoint_selection": "highest validation accuracy under uniform mask for masked models",
            "init_seeds": {config["name"]: config["seed"] for config in CONFIGS},
            "pretrained_weights": False,
            "device": str(device),
            "software": {
                "python": sys.version,
                "pytorch": torch.__version__,
                "platform": platform.platform(),
            },
            "runner_sha256": source_digest(Path(__file__)),
            "pairing_report": pairing.__dict__,
        },
    )
    split_manifest = {
        split_name: [
            {"sample_id": _sample_id(path), "label": label, "trimap": Path(mask).name if mask else None}
            for path, label, mask in subset
        ]
        for split_name, subset in (
            ("train", train_triplets),
            ("validation", val_triplets),
            ("test", test_triplets),
        )
    }
    save_json(run_dir / "configs" / "split_manifest.json", split_manifest)
    write_log(
        log_path,
        f"run={run_dir.name} paired={pairing.n_paired} split={len(train_triplets)}/{len(val_triplets)}/{len(test_triplets)} device={device}",
    )
    write_log(log_path, "Caching compact datasets: image tensors plus patch/pixel masks only.")
    train_dataset = CompactPetsDataset(train_triplets, train=True)
    val_dataset = CompactPetsDataset(val_triplets, train=False)
    test_dataset = CompactPetsDataset(test_triplets, train=False)
    histories: dict[str, list[dict[str, Any]]] = {}
    training_metadata = []
    for config in CONFIGS:
        train_loader = _loader(train_dataset, shuffle=True, seed=DATALOADER_SEED)
        val_loader = _loader(val_dataset, shuffle=False)
        metadata = train_config(
            config, train_loader, val_loader, run_dir, device, log_path
        )
        training_metadata.append(metadata)
        history_path = run_dir / "experiments" / config["name"] / "training_history.csv"
        with history_path.open(newline="", encoding="utf-8") as handle:
            histories[config["name"]] = list(csv.DictReader(handle))
    save_json(run_dir / "histories" / "all_training_histories.json", histories)
    save_json(run_dir / "analysis" / "training_metadata.json", training_metadata)
    _plot_training_histories(
        run_dir,
        {
            key: [
                {name: float(value) if name != "epoch" else int(value) for name, value in row.items()}
                for row in value
            ]
            for key, value in histories.items()
        },
    )

    test_loader = _loader(test_dataset, shuffle=False)
    classification_rows = []
    attention_rows = []
    rollout_rows = []
    explanation_rows = []
    classification_summaries = []
    propagation_rows = []
    for config in CONFIGS:
        model, selected_epoch = load_best_model(config, run_dir, device)
        model._selected_epoch = selected_epoch
        conditions = ["masked_uniform", "masked_trimap"] if config["masked"] else ["baseline"]
        for condition in conditions:
            write_log(log_path, f"[evaluation] {config['name']} / {condition}")
            class_summary, class_samples, attention_samples, rollout_samples = (
                evaluate_attention_and_classification(
                    model,
                    config,
                    condition,
                    test_loader,
                    test_triplets,
                    device,
                )
            )
            classification_summaries.append(class_summary)
            classification_rows.extend(class_samples)
            attention_rows.extend(attention_samples)
            rollout_rows.extend(rollout_samples)
            write_csv(
                run_dir / "analysis" / f"{config['name']}_{condition}_classification_per_sample.csv",
                class_samples,
            )
            write_csv(
                run_dir / "analysis" / f"{config['name']}_{condition}_attention_per_sample.csv",
                attention_samples,
            )
            write_csv(
                run_dir / "analysis" / f"{config['name']}_{condition}_rollout_per_sample.csv",
                rollout_samples,
            )
            exp_rows = evaluate_explanations_full(
                model,
                config,
                condition,
                test_loader,
                test_triplets,
                device,
                log_path,
            )
            explanation_rows.extend(exp_rows)
            write_csv(
                run_dir / "analysis" / f"{config['name']}_{condition}_explanations_per_sample.csv",
                exp_rows,
            )
        if config["masked"]:
            write_log(log_path, f"[propagation] {config['name']} full test set")
            propagation_rows.extend(
                run_mask_propagation_diagnostics(model, config, test_loader, device)
            )
    write_csv(run_dir / "tables" / "classification_summary.csv", classification_summaries)
    write_csv(run_dir / "analysis" / "classification_per_sample.csv", classification_rows)
    write_csv(run_dir / "analysis" / "attention_per_sample.csv", attention_rows)
    write_csv(run_dir / "analysis" / "rollout_per_sample.csv", rollout_rows)
    write_csv(run_dir / "analysis" / "explanations_per_sample.csv", explanation_rows)
    write_csv(run_dir / "analysis" / "mask_propagation_diagnostics.csv", propagation_rows)
    explanation_comparisons = _compare_attention_and_explanations(
        attention_rows, rollout_rows, explanation_rows
    )
    write_csv(
        run_dir / "analysis" / "attention_explanation_comparison.csv",
        explanation_comparisons,
    )
    rollout_explanation_rows = [
        {
            **row,
            "method": f"attention_rollout_{'mask' if row['rollout_variant'] == 'mask_only' else row['rollout_variant']}",
        }
        for row in rollout_rows
    ]
    _write_metric_summary(
        run_dir,
        classification_summaries,
        attention_rows,
        rollout_rows,
        explanation_rows + rollout_explanation_rows,
    )
    _plot_classification(run_dir, classification_summaries)
    _plot_attention_depth_curves(run_dir, attention_rows)
    _plot_explanation_localization(
        run_dir, explanation_rows + rollout_explanation_rows
    )
    _plot_rollout(run_dir, rollout_rows)
    selected = _selected_examples(
        run_dir,
        classification_rows,
        attention_rows,
        explanation_rows,
        test_triplets,
    )
    _plot_attention_examples(run_dir, selected, test_triplets, device)
    _plot_selected_examples(run_dir, selected, test_triplets, device)
    _ig_convergence(run_dir, selected, test_triplets, device, log_path)
    _plot_checkpoint_progressions(run_dir, selected, test_triplets, device)
    report_path = _make_report(
        run_dir,
        training_metadata,
        classification_summaries,
        propagation_rows,
        selected,
        pairing.n_paired,
        len(train_triplets),
        len(val_triplets),
        len(test_triplets),
        str(device),
        explanation_comparisons,
    )
    manifest = {
        "run_id": run_dir.name,
        "created_at": datetime.now().astimezone().isoformat(),
        "workspace_root": str(repo_root.resolve()),
        "run_directory": str(run_dir.resolve()),
        "device": str(device),
        "software": {
            "python": sys.version,
            "pytorch": torch.__version__,
            "platform": platform.platform(),
        },
        "runner_sha256": source_digest(Path(__file__)),
        "paired_samples": pairing.n_paired,
        "split_sizes": {
            "train": len(train_triplets),
            "validation": len(val_triplets),
            "test": len(test_triplets),
        },
        "configurations": training_metadata,
        "figures": sorted(path.name for path in (run_dir / "figures").glob("*.png")),
        "figure_directory_has_subdirectories": any(
            path.is_dir() for path in (run_dir / "figures").iterdir()
        ),
        "artifacts": [
            str(path.relative_to(run_dir))
            for path in sorted(run_dir.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        ],
        "report": str(report_path.relative_to(run_dir)),
    }
    save_json(run_dir / "manifest.json", manifest)
    write_log(
        log_path,
        f"COMPLETE run={run_dir.name} report={report_path.resolve()} figures={len(manifest['figures'])}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate fresh two-learned-head ViTs at depths 2, 3, and 4."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Workspace root containing images/trimaps or data/raw/images and data/annotations/trimaps.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional new output directory. It must not already exist.",
    )
    parser.add_argument(
        "--finalize-existing-run",
        type=Path,
        default=None,
        help="Finish figures/report from a run whose full per-sample evaluations are already saved.",
    )
    args = parser.parse_args()
    if not args.repo_root.is_dir():
        raise FileNotFoundError(f"Workspace root does not exist: {args.repo_root}")
    if args.finalize_existing_run is not None:
        finalize_existing_run(args.repo_root.resolve(), args.finalize_existing_run.resolve())
        return
    if args.run_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = args.repo_root / "results" / "phase1" / "runs" / (
            f"depth_experiment_{timestamp}_{uuid.uuid4().hex[:8]}"
        )
    else:
        run_dir = args.run_dir
    run_experiment(args.repo_root.resolve(), run_dir.resolve())


if __name__ == "__main__":
    main()
