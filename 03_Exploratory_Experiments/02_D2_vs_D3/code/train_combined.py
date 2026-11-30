"""Train the three predeclared arms for the combined masking experiment.

Uniform and trimap are separate fixed-head/KL targets in training and matching
inference conditions. This is the interpretation selected by the project owner.
All outputs are isolated under this experiment folder.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiment_A_lambda_alignment"))
from phase1.masking import dataset as ds
from phase1.masking import experiment_a_matrix_alignment as exp
from phase1.masking import train_experiment_b as paired
from phase1.masking.model import two_head_baseline

EPOCHS, BATCH, LR, WEIGHT_DECAY, SEED, LAMBDA = 20, 64, 1e-4, 1e-4, 42, 0.40
CHECKPOINT_EPOCHS = {5, 10, 15, 20}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def sha_state_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run_dir(name: str) -> Path:
    return ROOT / "training" / name


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, arm: str,
                    train_mask: str, inference_mask: str, best_validation_accuracy=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "architecture": model.arch_name,
        "condition": arm,
        "lambda": 0.0 if arm == "baseline" else LAMBDA,
        "seed": SEED,
        "train_mask": train_mask,
        "inference_mask": inference_mask,
        "best_validation_accuracy": best_validation_accuracy,
    }, path)


def make_loader(dataset, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size=BATCH, shuffle=shuffle, num_workers=0,
                      generator=generator, pin_memory=(DEVICE.type == "cuda"))


def batch_mask(arm: str, trimap_mask: torch.Tensor) -> torch.Tensor | None:
    if arm == "baseline":
        return None
    if arm == "masked_uniform_lambda_0.40":
        return torch.full_like(trimap_mask, 1.0 / trimap_mask.shape[1])
    return trimap_mask


@torch.no_grad()
def evaluate_loss_accuracy(model, loader, arm: str) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = count = 0
    for images, masks, labels, _, _ in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        mask = batch_mask(arm, masks.to(DEVICE))
        logits = model(images) if mask is None else model(images, mask=mask)
        total_loss += criterion(logits, labels).item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.numel()
    return total_loss / count, correct / count


def initialize_model(arm: str):
    if arm == "baseline":
        model, init = paired.make_seeded_model("reference_baseline", SEED)
    else:
        model, init = paired.make_seeded_model("two_head_masked", SEED)
    model = model.to(DEVICE)
    return model, init


def train_arm(arm: str, train_ds, val_ds) -> dict:
    masked = arm != "baseline"
    target_kind = "none" if not masked else ("uniform" if "uniform" in arm else "trimap")
    seed_all(SEED)
    model, init_record = initialize_model(arm)
    init_hash = sha_state_tensor(model.patch_embed.proj.weight)
    fixed_before = {k: v.detach().clone() for k, v in model.mask_head_buffers().items()} if masked else {}
    train_loader, val_loader = make_loader(train_ds, True), make_loader(val_ds, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    ce = nn.CrossEntropyLoss()
    out = run_dir(arm)
    checkpoints, logs = out / "checkpoints", out / "logs"
    checkpoints.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_acc, best_epoch = -1.0, None
    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        sum_ce = sum_kl = sum_total = 0.0
        train_correct = train_count = 0
        for images, masks, labels, _, _ in train_loader:
            images, masks, labels = images.to(DEVICE), masks.to(DEVICE), labels.to(DEVICE)
            mask = batch_mask(arm, masks)
            optimizer.zero_grad(set_to_none=True)
            if not masked:
                logits = model(images)
                kl = logits.new_zeros(())
            else:
                logits, _ = model(images, mask=mask, return_attn=True)
                attention = torch.stack(model.layer_attention_maps, dim=1)
                kl = exp.matrix_alignment_loss(attention)
            ce_loss = ce(logits, labels)
            total_loss = ce_loss if not masked else ce_loss + LAMBDA * kl
            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"Nonfinite loss in {arm}, epoch {epoch}")
            total_loss.backward()
            optimizer.step()
            n = labels.numel()
            sum_ce += ce_loss.item() * n
            sum_kl += kl.item() * n
            sum_total += total_loss.item() * n
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_count += n

        scheduler.step()
        val_loss, val_acc = evaluate_loss_accuracy(model, val_loader, arm)
        row = {
            "epoch": epoch,
            "train_loss": sum_total / train_count,
            "train_ce": sum_ce / train_count,
            "train_kl": sum_kl / train_count,
            "weighted_kl": (LAMBDA * sum_kl / train_count) if masked else 0.0,
            "train_accuracy": train_correct / train_count,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        write_csv(logs / "training_history.csv", history)

        if epoch in CHECKPOINT_EPOCHS:
            save_checkpoint(checkpoints / f"epoch_{epoch:02d}.pt", model, optimizer, scheduler,
                            epoch, arm, target_kind, target_kind)
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            save_checkpoint(checkpoints / "best_validation.pt", model, optimizer, scheduler,
                            epoch, arm, target_kind, target_kind, best_val_acc)
        print(f"{arm} epoch {epoch:02d}/{EPOCHS}: loss={row['train_loss']:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}", flush=True)

    save_checkpoint(checkpoints / "final_epoch.pt", model, optimizer, scheduler,
                    EPOCHS, arm, target_kind, target_kind, best_val_acc)
    if masked:
        fixed_after = model.mask_head_buffers()
        if any(not torch.equal(fixed_before[k], fixed_after[k]) for k in fixed_before):
            raise RuntimeError(f"Fixed-head buffers changed during {arm}")
    meta = {
        "arm": arm, "architecture": model.arch_name, "seed": SEED,
        "epochs_completed": EPOCHS, "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_acc,
        "training_seconds": time.perf_counter() - start,
        "lambda": 0.0 if not masked else LAMBDA,
        "train_fixed_head_target": target_kind,
        "validation_inference_mask": target_kind,
        "initial_patch_embedding_sha256": init_hash,
        "matched_initialization": init_record,
        "mask_head_buffers_unchanged": True if masked else None,
        "checkpoint_epochs": sorted(CHECKPOINT_EPOCHS),
        "optimizer_state_saved": True,
    }
    (logs / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "training_config.json").write_text(json.dumps({
        **meta,
        "image_size": 96, "patch_size": 16, "patch_grid": [6, 6],
        "split_sha256": "97bca0e839aaa5cfc2e20ba7e09718d16eced2722019111bb521df437059dec2",
        "split_counts": {"train": 5164, "validation": 1112, "test": 1114},
        "total_loss": "cross_entropy" if not masked else "cross_entropy + 0.40 * mean_kl(fixed_target || learned_attention)",
        "kl_direction": "KL(T_fixed || A_learned)" if masked else None,
        "train_augmentation": "paired random horizontal flip; existing cached dataset pipeline",
        "class_balancing": "none",
    }, indent=2), encoding="utf-8")
    print(f"Completed {arm} in {meta['training_seconds']:.1f}s; best epoch {best_epoch}", flush=True)
    return meta


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    paired.DEVICE = DEVICE
    exp.DEVICE = DEVICE
    source_root = PROJECT / "experiment_A_lambda_alignment"
    ids = json.loads((source_root / "configs/frozen_experiment_b_split_ids.json").read_text(encoding="utf-8"))
    images_dir, trimaps_dir = ds.detect_dataset_dirs(str(PROJECT))
    samples, pairing = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    by_id = {Path(p).stem: (p, ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)], m) for p, b, m in samples}
    missing = {split: [name for name in ids[split] if name not in by_id] for split in ids}
    if any(missing.values()):
        raise RuntimeError(f"Frozen split has missing images: {missing}")
    splits = {split: [by_id[name] for name in ids[split]] for split in ids}
    if len(ids["train"]) != 5164 or len(ids["validation"]) != 1112 or len(ids["test"]) != 1114:
        raise RuntimeError("Unexpected frozen split counts")
    if pairing.n_missing_trimap:
        raise RuntimeError(f"Incomplete image/trimap pairs: {pairing.summary()}")

    print(f"Device={DEVICE}; caching frozen train/validation/test data", flush=True)
    train_ds = exp.CachedMatrixDataset(splits["train"], True)
    val_ds = exp.CachedMatrixDataset(splits["validation"], False)
    test_ds = exp.CachedMatrixDataset(splits["test"], False)

    meta = []
    arms = ["baseline", "masked_uniform_lambda_0.40", "masked_trimap_lambda_0.40"]
    for arm in arms:
        meta.append(train_arm(arm, train_ds, val_ds))
    hashes = {row["initial_patch_embedding_sha256"] for row in meta}
    if len(hashes) != 1:
        raise RuntimeError("Initial patch embedding was not matched across arms")
    summary = {
        "status": "training_complete",
        "device": str(DEVICE), "torch_version": torch.__version__,
        "split_sha256": "97bca0e839aaa5cfc2e20ba7e09718d16eced2722019111bb521df437059dec2",
        "split_counts": {k: len(v) for k, v in ids.items()},
        "pairing": pairing.__dict__,
        "training": {"epochs": EPOCHS, "batch_size": BATCH, "optimizer": "AdamW",
                     "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
                     "scheduler": "CosineAnnealingLR(T_max=20)", "seed": SEED,
                     "lambda": LAMBDA, "checkpoint_epochs": sorted(CHECKPOINT_EPOCHS)},
        "runs": meta,
    }
    (ROOT / "training" / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("All three training arms completed.", flush=True)


if __name__ == "__main__":
    main()
