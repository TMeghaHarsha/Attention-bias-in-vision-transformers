"""Evaluate trained arms and create comparison artifacts."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiment_A_lambda_alignment"))
sys.path.insert(0, str(PROJECT / "experiment_C_explainability_comparison"))
from phase1.masking import dataset as ds
from phase1.masking import experiment_a_matrix_alignment as exp
from phase1.masking import model as model_module
from phase1.masking.gradcam import generate_gradcam_comparison
from src.explainers import ss_gradcam
from visualization_style import attention_matrix, overlay_heatmap

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARMS = [
    ("baseline", "Baseline"),
    ("masked_uniform_lambda_0.40", "Masked + Uniform + λ=0.40"),
    ("masked_trimap_lambda_0.40", "Masked + Trimap + λ=0.40"),
]
EPOCHS = [5, 10, 15, 20]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def model_for(arm: str):
    kw = dict(img_size=96, patch_size=16, embed_dim=128, num_layers=2,
              head_dim=64, mlp_dim=256, dropout=0.1, cnn_hidden_dim=64)
    constructor = model_module.two_head_baseline if arm == "baseline" else model_module.two_head_masked
    return constructor(**kw).to(DEVICE)


def inference_mask(arm: str, mask: torch.Tensor) -> torch.Tensor | None:
    if arm == "baseline":
        return None
    if arm == "masked_uniform_lambda_0.40":
        return torch.full_like(mask, 1.0 / mask.shape[1])
    return mask


def load_weights(model, path: Path):
    payload = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return payload


def as_spatial_heat(tensor: torch.Tensor, size=96, normalize="minmax") -> np.ndarray:
    tensor = tensor.detach().float().reshape(1, 1, 6, 6)
    up = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    if normalize == "max":
        up = up / up.max().clamp_min(1e-12)
    else:
        span = up.max() - up.min()
        tolerance = max(1e-12, float(up.abs().max()) * 1e-6)
        up = torch.where(span > tolerance, (up - up.min()) / span.clamp_min(1e-12), torch.zeros_like(up))
    return up.cpu().numpy()


def normalize_numpy(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = arr - arr.min()
    return arr / max(float(arr.max()), 1e-12)


def class_rows(y_true, y_pred, arm, checkpoint_epoch):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    rows = [{
        "model": arm, "checkpoint_epoch": checkpoint_epoch,
        "n_test": len(y_true), "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "cat_precision": float(p[0]), "cat_recall": float(r[0]), "cat_f1": float(f[0]),
        "dog_precision": float(p[1]), "dog_recall": float(r[1]), "dog_f1": float(f[1]),
    }]
    cm_rows = [{"model": arm, "true_label": label, "pred_cat": int(cm[i, 0]), "pred_dog": int(cm[i, 1])}
               for i, label in enumerate(("cat", "dog"))]
    return rows, cm_rows, cm


@torch.no_grad()
def collect_plain_maps(model, loader, arm: str):
    outputs = []
    for x, mask, y, pixel_gt, _ in loader:
        x, mask = x.to(DEVICE), mask.to(DEVICE)
        m = inference_mask(arm, mask)
        if m is None:
            logits, attention = model(x, return_attn=True)
        else:
            logits, attention = model(x, mask=m, return_attn=True)
        layer_maps = model.layer_attention_maps
        # Each layer is (B, heads, query, key). Query-average each individual head.
        per_layer = [a.detach().cpu() for a in layer_maps]
        for i in range(len(y)):
            learned = torch.stack([a[i, :2].mean(1) for a in per_layer]).mean((0, 1))
            outputs.append({
                "label": int(y[i]), "prediction": int(logits[i].argmax()),
                "confidence": float(logits[i].softmax(-1).max()),
                "pixel_gt": pixel_gt[i].numpy().astype(bool),
                "learned_map": as_spatial_heat(learned, normalize="max"),
                "attention_layers": [a[i].numpy() for a in per_layer],
            })
    return outputs


def calc_localization(map_array, gt, threshold):
    heat = np.clip(np.nan_to_num(map_array.astype(np.float32)), 0.0, 1.0)
    fg_mass = float(heat[gt].sum() / max(float(heat.sum()), 1e-12))
    pred = heat >= threshold
    union = np.logical_or(pred, gt).sum()
    iou = float(np.logical_and(pred, gt).sum() / union) if union else 0.0
    coverage = float(np.logical_and(pred, gt).sum() / max(gt.sum(), 1))
    peak = np.unravel_index(np.argmax(heat), heat.shape)
    pointing = float(gt[peak])
    return {"foreground_ratio": fg_mass, "background_ratio": 1.0 - fg_mass,
            "iou": iou, "foreground_coverage": coverage, "pointing_accuracy": pointing}


def best_threshold(rows, key):
    best = (-1.0, 0.5)
    for threshold in np.round(np.arange(0.05, 0.951, 0.05), 2):
        vals = [calc_localization(row[key], row["pixel_gt"], float(threshold))["iou"] for row in rows]
        mean = float(np.mean(vals))
        if mean > best[0]:
            best = (mean, float(threshold))
    return best[1]


def explain_test(model, rows, test_ds, ids, arm, target_class=None):
    """Attach SS-Grad-CAM maps for all test samples; target is ground-truth class."""
    cams = []
    for index, row in enumerate(rows):
        x, mask, label, _, _ = test_ds[index]
        m = inference_mask(arm, mask.unsqueeze(0).to(DEVICE))
        target = int(label) if target_class is None else int(target_class)
        result = ss_gradcam(model, x.unsqueeze(0).to(DEVICE), target, mask=m)
        cams.append(result.normalized[0, 0].detach().cpu().numpy())
        if index % 250 == 249:
            print(f"{arm}: SS-Grad-CAM {index+1}/{len(rows)}", flush=True)
    return cams


def draw_training_figures():
    histories = {}
    for arm, label in ARMS:
        p = ROOT / "training" / arm / "logs" / "training_history.csv"
        with p.open(encoding="utf-8", newline="") as f:
            histories[arm] = list(csv.DictReader(f))
    out = ROOT / "comparison_figures"
    out.mkdir(parents=True, exist_ok=True)
    for metric, title, filename, ylab in [
        ("train_accuracy", "Training accuracy", "training_accuracy.png", "Accuracy"),
        ("validation_accuracy", "Validation accuracy", "validation_accuracy.png", "Accuracy"),
        ("train_ce", "Training cross-entropy loss", "training_loss.png", "Cross-entropy"),
        ("validation_loss", "Validation cross-entropy loss", "validation_loss.png", "Cross-entropy"),
        ("train_loss", "Training total objective", "training_total_loss.png", "CE + weighted KL"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.2), dpi=180)
        for (arm, label), color in zip(ARMS, ("#2563EB", "#D97706", "#059669")):
            h = histories[arm]
            ax.plot([int(x["epoch"]) for x in h], [float(x[metric]) for x in h],
                    label=label, color=color, linewidth=2.2)
        ax.set(title=title, xlabel="Epoch", ylabel=ylab, xlim=(1, 20))
        ax.grid(True, alpha=.25); ax.legend(frameon=False); fig.tight_layout()
        fig.savefig(out / filename, bbox_inches="tight"); plt.close(fig)


def overlay(ax, image, heat, title):
    overlay_heatmap(ax, image, heat, title)


def create_visual_families(ids, test_ds, checkpoint_models, final_rows, cam_rows):
    va = ROOT / "visual_analysis"
    va.mkdir(parents=True, exist_ok=True)
    id_to_index = {ident: i for i, ident in enumerate(ids)}
    for family_index, ident in enumerate(ids, start=1):
        sample_dir = va / f"IMAGE_{family_index:02d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        dataset_index = id_to_index[ident]
        x, trimap_mask, label, pixel_gt, _ = test_ds[dataset_index]
        # CachedMatrixDataset stores only tensors; recover original image from the test ID table.
        image_path = _ID_TO_PATH[ident]
        original = Image.open(image_path).convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
        rgb = np.asarray(original)
        gt = pixel_gt.numpy().astype(bool)

        # Figure 1: three models x original + four SS-Grad-CAM checkpoints.
        fig, axes = plt.subplots(3, 6, figsize=(18, 7.4), dpi=180)
        for r, (arm, label_text) in enumerate(ARMS):
            axes[r, 0].text(.03, .5, label_text, ha="left", va="center", fontsize=9, wrap=True)
            axes[r, 0].axis("off")
            axes[r, 1].imshow(rgb); axes[r, 1].set_title("Original", fontsize=9); axes[r, 1].axis("off")
            for c, epoch in enumerate(EPOCHS, start=2):
                model = checkpoint_models[(arm, epoch)]
                m = inference_mask(arm, trimap_mask.unsqueeze(0).to(DEVICE))
                res = ss_gradcam(model, x.unsqueeze(0).to(DEVICE), int(label), mask=m)
                overlay(axes[r, c], rgb, res.normalized[0, 0].detach().cpu().numpy(), f"Epoch {epoch}")
        fig.suptitle(f"SS-Grad-CAM Checkpoint Progression — {ident} (GT: {'cat' if label == 0 else 'dog'})", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(sample_dir / "01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png", bbox_inches="tight"); plt.close(fig)

        # Figure 2: preserve the defined 8-column matrix; baseline has no fixed head.
        fig, axes = plt.subplots(3, 8, figsize=(23, 8.0), dpi=180)
        headers = ["Model", "Original", "L1 H1 learned", "L1 H2 learned", "L1 fixed", "L2 H1 learned", "L2 H2 learned", "L2 fixed"]
        for j, h in enumerate(headers):
            axes[0, j].set_title(h, fontsize=9)
        attention_cache = {}
        for r, (arm, label_text) in enumerate(ARMS):
            axes[r, 0].text(.03, .5, label_text, ha="left", va="center", fontsize=8, wrap=True); axes[r, 0].axis("off")
            axes[r, 1].imshow(rgb); axes[r, 1].axis("off")
            model = checkpoint_models[(arm, 20)]
            m = inference_mask(arm, trimap_mask.unsqueeze(0).to(DEVICE))
            if m is None:
                _, _ = model(x.unsqueeze(0).to(DEVICE), return_attn=True)
            else:
                _, _ = model(x.unsqueeze(0).to(DEVICE), mask=m, return_attn=True)
            att = model.layer_attention_maps
            attention_cache[arm] = att
            for col, layer_idx in ((4, 0), (7, 1)):
                if arm == "baseline":
                    axes[r, col].text(.5, .5, "No fixed head", ha="center", va="center", fontsize=9)
                    axes[r, col].set_facecolor("#eeeeee"); axes[r, col].axis("off")
        # Attention panels show the unmodified query-key matrices at exactly
        # 36x36 with nearest-neighbour rendering. They are not spatial overlays.
        for r, (arm, _) in enumerate(ARMS):
            att = attention_cache[arm]
            columns = ((2, 0, 0), (3, 0, 1), (4, 0, 2), (5, 1, 0), (6, 1, 1), (7, 1, 2))
            for col, layer_idx, head_idx in columns:
                if arm == "baseline" and head_idx == 2:
                    continue
                attention_matrix(axes[r, col], att[layer_idx][0, head_idx].detach().cpu().numpy())
        sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="viridis")
        fig.subplots_adjust(left=.02, right=.90, top=.90, bottom=.06, wspace=.25, hspace=.25)
        cax = fig.add_axes([.925, .20, .014, .60])
        fig.colorbar(sm, cax=cax, label="Within-map relative relevance")
        fig.suptitle(f"Layer-wise Attention Head Analysis — {ident}", fontsize=13)
        fig.savefig(sample_dir / "02_ATTENTION_HEAD_HEATMAPS.png", bbox_inches="tight"); plt.close(fig)

        # Figure 3: established implementation exposes exact final-layer input and post-norm features.
        fig, axes = plt.subplots(3, 4, figsize=(14, 7.2), dpi=180)
        for r, (arm, label_text) in enumerate(ARMS):
            axes[r, 0].text(.03, .5, label_text, ha="left", va="center", fontsize=9, wrap=True); axes[r, 0].axis("off")
            axes[r, 1].imshow(rgb); axes[r, 1].set_title("Original", fontsize=9); axes[r, 1].axis("off")
            model = checkpoint_models[(arm, 20)]
            m = inference_mask(arm, trimap_mask.unsqueeze(0).to(DEVICE))
            methods, _, _ = generate_gradcam_comparison(
                model, x.unsqueeze(0), int(label), DEVICE, arm, mask=m)
            # The named comparison uses final-block input tokens vs post-transformer LayerNorm tokens.
            overlay(axes[r, 2], rgb, methods["pre_layer_attention"].heatmap, "Pre-attention: final block input")
            overlay(axes[r, 3], rgb, methods["post_attention"].heatmap, "Post-attention: final LayerNorm")
        fig.suptitle(f"Pre-attention vs Post-attention Grad-CAM — {ident}", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(sample_dir / "03_PRE_VS_POST_ATTENTION_GRADCAM.png", bbox_inches="tight"); plt.close(fig)
        print(f"Generated visual family {family_index}/5: {ident}", flush=True)


_ID_TO_PATH = {}


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    source_root = PROJECT / "experiment_A_lambda_alignment"
    ids_json = json.loads((source_root / "configs/frozen_experiment_b_split_ids.json").read_text(encoding="utf-8"))
    images_dir, trimaps_dir = ds.detect_dataset_dirs(str(PROJECT))
    samples, pairing = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    by_id = {Path(p).stem: (p, ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)], m) for p, b, m in samples}
    splits = {s: [by_id[k] for k in ids_json[s]] for s in ids_json}
    _ID_TO_PATH.update({ident: by_id[ident][0] for ident in ids_json["test"]})
    val_ds = exp.CachedMatrixDataset(splits["validation"], False)
    test_ds = exp.CachedMatrixDataset(splits["test"], False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    selection = json.loads((PROJECT / "lambda_ssgradcam_results_20261105/test_samples/selection.json").read_text(encoding="utf-8"))
    selected_ids = [row["sample_id"] for row in selection["samples"]]
    if any(ident not in set(ids_json["test"]) for ident in selected_ids):
        raise RuntimeError("A selected visualization image is not in the frozen test split")

    eval_root = ROOT / "evaluation"
    (eval_root / "confusion_matrices").mkdir(parents=True, exist_ok=True)
    model_best = {}
    model_epochs = {}
    val_maps = {}
    test_maps = {}
    all_class, all_cm, all_loc = [], [], []
    thresholds = {}

    # Thresholds are selected on validation only, separately per model and map type.
    for arm, display_name in ARMS:
        ck = ROOT / "training" / arm / "checkpoints" / "best_validation.pt"
        model = model_for(arm)
        payload = load_weights(model, ck)
        for epoch in EPOCHS:
            expected = ROOT / "training" / arm / "checkpoints" / f"epoch_{epoch:02d}.pt"
            ep_payload = torch.load(expected, map_location=DEVICE, weights_only=False)
            if int(ep_payload["epoch"]) != epoch:
                raise RuntimeError(f"Checkpoint metadata mismatch: {expected}")
            check_model = model_for(arm)
            check_model.load_state_dict(ep_payload["model_state_dict"], strict=True)
            del check_model
        history_path = ROOT / "training" / arm / "logs" / "training_history.csv"
        with history_path.open(encoding="utf-8", newline="") as f:
            history = list(csv.DictReader(f))
        if [int(row["epoch"]) for row in history] != list(range(1, 21)):
            raise RuntimeError(f"Unexpected training epochs in {history_path}")
        for row in history:
            for key in ("train_loss", "train_accuracy", "validation_loss", "validation_accuracy"):
                if not np.isfinite(float(row[key])):
                    raise RuntimeError(f"Nonfinite {key} in {history_path}")
        model_best[arm] = model
        model_epochs[arm] = int(payload["epoch"])
        vmaps = collect_plain_maps(model, val_loader, arm)
        thresholds[(arm, "attention")] = best_threshold(vmaps, "learned_map")
        val_maps[arm] = vmaps
        tmaps = collect_plain_maps(model, test_loader, arm)
        test_maps[arm] = tmaps
        crows, cmrows, cm = class_rows([x["label"] for x in tmaps], [x["prediction"] for x in tmaps], arm, payload["epoch"])
        all_class += crows; all_cm += cmrows
        np.savetxt(eval_root / "confusion_matrices" / f"{arm}.csv", cm, fmt="%d", delimiter=",")
        for idx, row in enumerate(tmaps):
            loc = calc_localization(row["learned_map"], row["pixel_gt"], thresholds[(arm, "attention")])
            all_loc.append({"model": arm, "sample_id": ids_json["test"][idx], "map_type": "attention_learned_mean",
                            "threshold": thresholds[(arm, "attention")], **loc})
            all_loc.append({"model": arm, "sample_id": ids_json["test"][idx], "map_type": "attention_trimap_overlap",
                            "threshold": thresholds[(arm, "attention")], **loc})
        print(f"Evaluated {arm}: best epoch {payload['epoch']} test accuracy {crows[0]['accuracy']:.4f}", flush=True)

    # Ground-truth target-class SS-Grad-CAM on validation and test, using verified C implementation.
    for arm, _ in ARMS:
        model = model_best[arm]
        val_cam = explain_test(model, val_maps[arm], val_ds, ids_json["validation"], arm)
        val_maps[arm] = [{**row, "ss_gradcam": cam} for row, cam in zip(val_maps[arm], val_cam)]
        thresholds[(arm, "ss_gradcam")] = best_threshold(val_maps[arm], "ss_gradcam")
        test_cam = explain_test(model, test_maps[arm], test_ds, ids_json["test"], arm)
        test_maps[arm] = [{**row, "ss_gradcam": cam} for row, cam in zip(test_maps[arm], test_cam)]
        for idx, row in enumerate(test_maps[arm]):
            loc = calc_localization(row["ss_gradcam"], row["pixel_gt"], thresholds[(arm, "ss_gradcam")])
            all_loc.append({"model": arm, "sample_id": ids_json["test"][idx], "map_type": "ss_gradcam",
                            "threshold": thresholds[(arm, "ss_gradcam")], **loc})

    write_csv(eval_root / "classification_metrics.csv", all_class)
    write_csv(eval_root / "confusion_matrices.csv", all_cm)
    write_csv(eval_root / "localization_metrics.csv", all_loc)
    (eval_root / "thresholds.json").write_text(json.dumps({f"{a}:{m}": t for (a, m), t in thresholds.items()}, indent=2), encoding="utf-8")
    write_csv(eval_root / "selected_test_images.csv", [
        {"order": i, "sample_id": ident, "ground_truth": int(by_id[ident][1]), "selection_stratum": selection["samples"][i - 1]["selection_stratum"]}
        for i, ident in enumerate(selected_ids, 1)
    ])

    # Save explanation maps and attention maps for reproducibility of the figures/metrics.
    raw_dir = eval_root / "raw_maps"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for arm in [x[0] for x in ARMS]:
        np.savez_compressed(raw_dir / f"{arm}_test_maps.npz",
                            attention=np.stack([r["learned_map"] for r in test_maps[arm]]),
                            ss_gradcam=np.stack([r["ss_gradcam"] for r in test_maps[arm]]),
                            foreground=np.stack([r["pixel_gt"] for r in test_maps[arm]]),
                            labels=np.array([r["label"] for r in test_maps[arm]]),
                            predictions=np.array([r["prediction"] for r in test_maps[arm]]))

    draw_training_figures()
    # Metric comparison plots: attention and SS-Grad-CAM remain distinct.
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), dpi=180)
    for ax, map_type, title, metric in [
        (axs[0], "attention_learned_mean", "Attention foreground ratio", "foreground_ratio"),
        (axs[1], "ss_gradcam", "SS-Grad-CAM foreground ratio", "foreground_ratio"),
    ]:
        means = [np.mean([r[metric] for r in all_loc if r["model"] == arm and r["map_type"] == map_type]) for arm, _ in ARMS]
        ax.bar([x[1] for x in ARMS], means, color=("#2563EB", "#D97706", "#059669"))
        ax.set_title(title); ax.set_ylim(0, 1); ax.tick_params(axis="x", labelrotation=20); ax.grid(axis="y", alpha=.2)
    fig.tight_layout(); fig.savefig(ROOT / "comparison_figures/foreground_ratios.png", bbox_inches="tight"); plt.close(fig)
    for map_type, title, filename in [
        ("attention_learned_mean", "Attention foreground IoU", "attention_iou.png"),
        ("ss_gradcam", "SS-Grad-CAM foreground IoU", "gradcam_iou.png"),
        ("attention_trimap_overlap", "Attention-trimap overlap (IoU)", "attention_overlap.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8.5, 5), dpi=180)
        means = [np.mean([r["iou"] for r in all_loc if r["model"] == arm and r["map_type"] == map_type]) for arm, _ in ARMS]
        ax.bar([x[1] for x in ARMS], means, color=("#2563EB", "#D97706", "#059669"))
        ax.set_title(title); ax.set_ylabel("IoU"); ax.set_ylim(0, 1); ax.tick_params(axis="x", labelrotation=20); ax.grid(axis="y", alpha=.2)
        fig.tight_layout(); fig.savefig(ROOT / f"comparison_figures/{filename}", bbox_inches="tight"); plt.close(fig)

    # Checkpoint models and all three visual families for the five preselected test images.
    checkpoint_models = {}
    for arm, _ in ARMS:
        for epoch in EPOCHS:
            model = model_for(arm)
            load_weights(model, ROOT / "training" / arm / "checkpoints" / f"epoch_{epoch:02d}.pt")
            checkpoint_models[(arm, epoch)] = model
    create_visual_families(selected_ids, test_ds, checkpoint_models, test_maps, test_maps)

    # Confusion matrix comparison graphic.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), dpi=180)
    for ax, (arm, label) in zip(axes, ARMS):
        cm = np.loadtxt(eval_root / "confusion_matrices" / f"{arm}.csv", delimiter=",")
        ax.imshow(cm, cmap="Blues"); ax.set_title(label, fontsize=9)
        ax.set_xticks([0, 1], ["Cat", "Dog"]); ax.set_yticks([0, 1], ["Cat", "Dog"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(2):
            for j in range(2): ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(ROOT / "comparison_figures/confusion_matrix_comparison.png", bbox_inches="tight"); plt.close(fig)
    print("Evaluation and visual analysis complete.", flush=True)


if __name__ == "__main__":
    main()
