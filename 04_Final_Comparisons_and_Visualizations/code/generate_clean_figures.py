"""
generate_clean_figures.py
=========================
Regenerate all publication-quality figures for the 2-layer vs 3-layer
depth experiment.  Reads from existing experiment artifacts (CSVs,
checkpoints, histories); no retraining.

Run from the workspace root:
    python phase1\masking\generate_clean_figures.py \
        --run-dir "results/phase1/runs/depth_experiment_20261018_123005_0db09034"
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

# Add workspace root to path for imports
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import torch
from PIL import Image

# ── constant palette ─────────────────────────────────────────────────────────
COND_COLOR = {
    "baseline":       "#2563EB",
    "masked_uniform": "#EA580C",
    "masked_trimap":  "#DC2626",
}
COND_LABEL = {
    "baseline":       "Baseline",
    "masked_uniform": "Masked + Uniform",
    "masked_trimap":  "Masked + Trimap (diag.)",
}

# Distinct colors for each of the 4 configurations
CONFIG_COLOR = {
    "depth2_baseline": "#2563EB",  # Blue
    "depth2_masked":   "#EA580C",  # Orange
    "depth3_baseline": "#16A34A",  # Teal/Green
    "depth3_masked":   "#7C3AED",  # Purple
}
CONFIG_MARKER = {
    "depth2_baseline": "o",  # Circle
    "depth2_masked":   "o",  # Circle
    "depth3_baseline": "s",  # Square
    "depth3_masked":   "s",  # Square
}
CONFIG_LINESTYLE = {
    "depth2_baseline": "-",   # Solid
    "depth2_masked":   "--",  # Dashed
    "depth3_baseline": "-",   # Solid
    "depth3_masked":   "--",  # Dashed
}
CONFIG_LABEL = {
    "depth2_baseline": "D2 Baseline",
    "depth2_masked":   "D2 Masked + Uniform",
    "depth3_baseline": "D3 Baseline",
    "depth3_masked":   "D3 Masked + Uniform",
}

METHOD_COLOR = {
    "pre_value":                     "#2563EB",
    "post_attention":                "#16A34A",
    "pre_layer_attention":           "#7C3AED",
    "integrated_gradients_positive": "#DC2626",
    "learned":                       "#2563EB",
    "all":                           "#16A34A",
    "mask_only":                     "#DC2626",
}
METHOD_LABEL = {
    "pre_value":                     "Pre-value Grad-CAM",
    "post_attention":                "Post-attention Grad-CAM",
    "pre_layer_attention":           "Pre-layer Grad-CAM",
    "integrated_gradients_positive": "Integrated Gradients (+)",
    "learned":                       "Rollout (learned heads)",
    "all":                           "Rollout (all heads)",
    "mask_only":                     "Rollout (mask-guided head)",
}

ACTIVE_DEPTHS = {2, 3}
ACTIVE_CONFIGS = [
    {"name": "depth2_baseline", "depth": 2, "masked": False},
    {"name": "depth2_masked",   "depth": 2, "masked": True},
    {"name": "depth3_baseline", "depth": 3, "masked": False},
    {"name": "depth3_masked",   "depth": 3, "masked": True},
]

IMG_SIZE   = 96
PATCH_SIZE = 16
EMBED_DIM  = 128

EXAMPLE_IDS = [
    "german_shorthaired_167",
    "keeshond_101",
    "Birman_136",
    "shiba_inu_91",
    "Ragdoll_5",
]
EXAMPLE_START_NUM = {
    "german_shorthaired_167": 20,
    "keeshond_101":           31,
    "Birman_136":             42,
    "shiba_inu_91":           53,
    "Ragdoll_5":              64,
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        120,
    "savefig.dpi":       150,
    "savefig.bbox":      "tight",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


# ── helpers ───────────────────────────────────────────────────────────────────

def savefig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.name}")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def heatmap_cmap():
    """Use matplotlib's turbo colormap for vivid visualization"""
    return "turbo"

HEAT_CMAP = heatmap_cmap()


def upsample_heatmap(heatmap: np.ndarray, target_size: tuple = (IMG_SIZE, IMG_SIZE)) -> np.ndarray:
    """Upsample heatmap to target size using high-quality bicubic interpolation"""
    from PIL import Image
    norm_map = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-9)
    pil_map = Image.fromarray((norm_map * 255).astype(np.uint8), mode='L')
    upsampled = pil_map.resize(target_size, Image.Resampling.BICUBIC)
    return np.array(upsampled, dtype=np.float32) / 255.0


def overlay_heatmap(ax, orig_img: np.ndarray, heatmap: np.ndarray, alpha: float = None) -> None:
    """Overlay heatmap on original image with high-resolution upsampling and proper blending"""
    if alpha is None:
        alpha = 0.45
    upsampled_map = upsample_heatmap(heatmap, (IMG_SIZE, IMG_SIZE))
    ax.imshow(orig_img)
    ax.imshow(upsampled_map, cmap=HEAT_CMAP, alpha=alpha, vmin=0, vmax=1)
    ax.axis("off")


def show_heatmap_only(ax, heatmap: np.ndarray) -> None:
    norm_map = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-9)
    ax.imshow(norm_map, cmap=HEAT_CMAP, interpolation="bilinear", vmin=0, vmax=1)
    ax.axis("off")


def bar_labels(ax, rects, fmt="{:.1%}", offset=0.003) -> None:
    for rect in rects:
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2.0, h + offset,
            fmt.format(h), ha="center", va="bottom", fontsize=9, fontweight="bold",
        )


def load_image(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR))


def load_trimap_semantic(path: str) -> np.ndarray:
    """Load semantic trimap with 3 classes: background(1), boundary(2), foreground(3)"""
    with Image.open(path) as im:
        # Trimap values: 1=background, 2=boundary, 3=foreground
        trimap = np.array(im.convert("L"), dtype=np.float32)
        resized = Image.fromarray(trimap, mode="F").resize(
            (IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST
        )
    return np.asarray(resized, dtype=np.float32)


def patch_attn_to_heatmap(attn_1d: np.ndarray, n_patches: int = 6) -> np.ndarray:
    """Convert 36-element attention vector to 6x6 spatial grid (not resized)"""
    return attn_1d.reshape(n_patches, n_patches)


def patch_attn_to_heatmap_upsampled(attn_1d: np.ndarray, n_patches: int = 6) -> np.ndarray:
    """Convert 36-element attention vector to upsampled IMG_SIZE heatmap for overlays"""
    grid = attn_1d.reshape(n_patches, n_patches)
    pil = Image.fromarray(grid.astype(np.float32), mode="F")
    return np.asarray(pil.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC), dtype=np.float32)


def add_condition_legend(ax, loc="upper right", bbox_to_anchor=None) -> None:
    patches = [mpatches.Patch(color=v, label=COND_LABEL[k]) for k, v in COND_COLOR.items()]
    ax.legend(handles=patches, fontsize=9, framealpha=0.85, loc=loc, bbox_to_anchor=bbox_to_anchor)


# ── load experiment data ──────────────────────────────────────────────────────

def load_history(run_dir: Path) -> dict:
    raw = json.loads((run_dir / "histories" / "all_training_histories.json").read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if any(k == c["name"] for c in ACTIVE_CONFIGS)}


def load_per_sample(run_dir: Path, cfg_name: str, condition: str, kind: str) -> list[dict]:
    path = run_dir / "analysis" / f"{cfg_name}_{condition}_{kind}_per_sample.csv"
    if not path.exists():
        return []
    return read_csv(path)


def load_selected_examples(run_dir: Path) -> list[dict]:
    data = json.loads((run_dir / "configs" / "selected_examples.json").read_text(encoding="utf-8"))
    return [ex for ex in data if ex["sample_id"] in EXAMPLE_IDS]


# ── model loading ─────────────────────────────────────────────────────────────

def load_model_at_epoch(run_dir: Path, cfg: dict, epoch: int, device: torch.device):
    from phase1.masking.run_depth_experiments import model_for
    ckpt = run_dir / "experiments" / cfg["name"] / "checkpoints" / f"epoch_{epoch:02d}.pt"
    model = model_for(cfg)
    state = torch.load(str(ckpt), map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    return model.eval().to(device)


def load_model_best(run_dir: Path, cfg: dict, device: torch.device):
    from phase1.masking.run_depth_experiments import model_for
    ckpt = run_dir / "experiments" / cfg["name"] / "checkpoints" / "best_validation.pt"
    model = model_for(cfg)
    state = torch.load(str(ckpt), map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    return model.eval().to(device)


def preprocess_example(img_path: str, trimap_path: str):
    from phase1.masking.dataset import JointTransform
    transform = JointTransform(IMG_SIZE, PATCH_SIZE, train=False)
    with Image.open(img_path) as im, Image.open(trimap_path) as tm:
        img_t, _, patch_mask = transform(im.convert("RGB"), tm.copy())
    return img_t.unsqueeze(0), patch_mask.unsqueeze(0)


def get_uniform_patch_mask() -> torch.Tensor:
    """Generate a uniform patch mask (all patches equal weight)"""
    num_patches = (IMG_SIZE // PATCH_SIZE) ** 2
    return torch.ones(num_patches) / num_patches


# ── heatmap computation ───────────────────────────────────────────────────────

def post_attn_gradcam_for(model, img_t, patch_mask, condition: str, target_cls: int, device) -> np.ndarray:
    """Generate post-attention Grad-CAM with specified condition: baseline, masked_uniform, or masked_trimap"""
    from phase1.masking.gradcam import generate_gradcam
    if condition == "baseline":
        mask = None
    elif condition == "masked_uniform":
        mask = get_uniform_patch_mask().unsqueeze(0).to(device)
    elif condition == "masked_trimap":
        mask = patch_mask.to(device)
    else:
        raise ValueError(f"Unknown condition: {condition}")
    result = generate_gradcam(model, img_t.to(device), target_class_idx=target_cls,
                            device=device, condition=condition,
                            mask=mask,
                            method="post_attention")
    return result.patch_cam


def pre_value_gradcam_for(model, img_t, patch_mask, condition: str, target_cls: int, device) -> np.ndarray:
    """Generate pre-value Grad-CAM with specified condition: baseline, masked_uniform, or masked_trimap"""
    from phase1.masking.gradcam import generate_gradcam
    if condition == "baseline":
        mask = None
    elif condition == "masked_uniform":
        mask = get_uniform_patch_mask().unsqueeze(0).to(device)
    elif condition == "masked_trimap":
        mask = patch_mask.to(device)
    else:
        raise ValueError(f"Unknown condition: {condition}")
    result = generate_gradcam(model, img_t.to(device), target_class_idx=target_cls,
                            device=device, condition=condition,
                            mask=mask,
                            method="pre_value")
    return result.patch_cam


def pre_layer_gradcam_for(model, img_t, patch_mask, masked: bool, target_cls: int, device) -> np.ndarray:
    from phase1.masking.gradcam import generate_gradcam
    condition = "masked_uniform" if masked else "baseline"
    result = generate_gradcam(model, img_t.to(device), target_class_idx=target_cls,
                            device=device, condition=condition,
                            mask=patch_mask.to(device) if masked else None,
                            method="pre_layer_attention")
    return result.patch_cam


def ig_for(model, img_t, patch_mask, condition: str, target_cls: int, device, steps: int = 20) -> np.ndarray:
    """Generate Integrated Gradients with specified condition: baseline, masked_uniform, or masked_trimap"""
    from phase1.masking.gradcam import integrated_gradients
    if condition == "baseline":
        mask = None
    elif condition == "masked_uniform":
        mask = get_uniform_patch_mask().unsqueeze(0).to(device)
    elif condition == "masked_trimap":
        mask = patch_mask.to(device)
    else:
        raise ValueError(f"Unknown condition: {condition}")
    result = integrated_gradients(model, img_t.to(device), target_class_idx=target_cls,
                                   mask=mask, num_steps=steps)
    return result.positive_map


def get_all_layer_attn(model, img_t, patch_mask, condition: str, device) -> list[list[np.ndarray]]:
    """Extract all layer attention maps with specified condition: baseline, masked_uniform, or masked_trimap"""
    with torch.no_grad():
        if condition == "baseline":
            model(img_t.to(device), return_attn=True)
        elif condition == "masked_uniform":
            uniform_mask = get_uniform_patch_mask().unsqueeze(0).to(device)
            model(img_t.to(device), mask=uniform_mask, return_attn=True)
        elif condition == "masked_trimap":
            model(img_t.to(device), mask=patch_mask.to(device), return_attn=True)
        else:
            raise ValueError(f"Unknown condition: {condition}")
    
    n_mask = 0 if condition == "baseline" else 1
    result = []
    for layer_attn in model.layer_attention_maps:
        raw = layer_attn[0].cpu().numpy().mean(axis=-2)   # (n_heads, 36)
        n_learned = raw.shape[0] - n_mask
        result.append([patch_attn_to_heatmap(raw[h]) for h in range(n_learned)])
        if n_mask == 1:
            # Add mask-guided head (last head)
            result[-1].append(patch_attn_to_heatmap(raw[-1]))
    return result


def attention_rollout_map(model, img_t, patch_mask, condition: str, device,
                           include_mask: bool = False) -> np.ndarray:
    """Compute attention rollout with specified condition: baseline, masked_uniform, or masked_trimap"""
    from phase1.masking.run_depth_experiments import _rollout_relevance
    with torch.no_grad():
        if condition == "baseline":
            model(img_t.to(device), return_attn=True)
        elif condition == "masked_uniform":
            uniform_mask = get_uniform_patch_mask().unsqueeze(0).to(device)
            model(img_t.to(device), mask=uniform_mask, return_attn=True)
        elif condition == "masked_trimap":
            model(img_t.to(device), mask=patch_mask.to(device), return_attn=True)
        else:
            raise ValueError(f"Unknown condition: {condition}")
    total_h = model.layer_attention_maps[0].shape[1]
    n_mask = 0 if condition == "baseline" else 1
    n_learned = total_h - n_mask
    roll = _rollout_relevance(model.layer_attention_maps, 0, n_learned, include_mask=include_mask)
    return patch_attn_to_heatmap(roll.numpy())


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — TRAINING CURVES
# ══════════════════════════════════════════════════════════════════════════════

def _draw_curve(ax, histories, metric, ylabel, title, annotate_final_only=True):
    for cfg in ACTIVE_CONFIGS:
        hist = histories.get(cfg["name"], [])
        xs = [float(h["epoch"]) for h in hist]
        ys = [float(h[metric]) for h in hist]
        col = CONFIG_COLOR[cfg["name"]]
        ls = CONFIG_LINESTYLE[cfg["name"]]
        mk = CONFIG_MARKER[cfg["name"]]
        lbl = CONFIG_LABEL[cfg["name"]]
        ax.plot(xs, ys, color=col, lw=2.0, ls=ls, marker=mk,
                markersize=4.0, label=lbl, markeredgewidth=1.5)
        # Annotate only at final epoch (20)
        if annotate_final_only and hist:
            final_idx = len(hist) - 1
            final_x = xs[final_idx]
            final_y = ys[final_idx]
            # Format based on metric type
            if "accuracy" in metric:
                label = f"{final_y:.1%}"
            else:
                label = f"{final_y:.3f}"
            # Offset based on configuration to avoid overlap
            if cfg["name"] == "depth2_baseline":
                offset_y = 12
            elif cfg["name"] == "depth2_masked":
                offset_y = -12
            elif cfg["name"] == "depth3_baseline":
                offset_y = 8
            else:  # depth3_masked
                offset_y = -16
            ax.annotate(label, xy=(final_x, final_y), fontsize=8, color=col,
                        ha="center", va="bottom" if offset_y > 0 else "top",
                        xytext=(0, offset_y), textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.7))
    ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.set_title(title, fontweight="bold")
    ax.set_xlim(0.5, 20.5); ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.grid(True, ls=":", alpha=0.4)
    # Place legend outside plot area to avoid overlap
    ax.legend(fontsize=9, framealpha=0.85, loc="best", bbox_to_anchor=(1.01, 1))


def plot_training_curves(run_dir: Path, figures_dir: Path, histories: dict) -> None:
    print("  training curves…")

    for num, metric, ylabel, title, fname in [
        ("01", "train_loss",          "Loss",     "Training Loss — D2 vs D3",          "01_training_loss.png"),
        ("02", "validation_loss",     "Loss",     "Validation Loss — D2 vs D3",         "02_validation_loss.png"),
        ("03", "train_accuracy",      "Accuracy", "Training Accuracy — D2 vs D3",       "03_training_accuracy.png"),
        ("04", "validation_accuracy", "Accuracy", "Validation Accuracy — D2 vs D3",     "04_validation_accuracy.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        _draw_curve(ax, histories, metric, ylabel, title, annotate_final_only=True)
        if "accuracy" in metric:
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
        savefig(fig, figures_dir / fname)

    # 05 — combined train vs val loss per depth (2 subplots)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, depth in zip(axes, [2, 3]):
        for cfg in ACTIVE_CONFIGS:
            if cfg["depth"] != depth:
                continue
            hist = histories.get(cfg["name"], [])
            xs = [float(h["epoch"]) for h in hist]
            col = COND_COLOR["baseline"] if not cfg["masked"] else COND_COLOR["masked_uniform"]
            lbl = "Baseline" if not cfg["masked"] else "Masked"
            ax.plot(xs, [float(h["train_loss"]) for h in hist], color=col, lw=1.8, ls="-",  label=f"{lbl} train")
            ax.plot(xs, [float(h["validation_loss"]) for h in hist], color=col, lw=1.8, ls="--", label=f"{lbl} val")
        ax.set_title(f"Depth-{depth}: Train vs Validation Loss", fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss" if depth == 2 else "")
        ax.set_xlim(0.5, 20.5); ax.grid(True, ls=":", alpha=0.4)
        ax.legend(fontsize=9)
    savefig(fig, figures_dir / "05_train_val_loss_combined.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def _load_classification_rows(run_dir: Path) -> list[dict]:
    from sklearn.metrics import precision_recall_fscore_support
    rows = []
    for cfg in ACTIVE_CONFIGS:
        conds = ["masked_uniform", "masked_trimap"] if cfg["masked"] else ["baseline"]
        for cond in conds:
            samples = load_per_sample(run_dir, cfg["name"], cond, "classification")
            if not samples:
                continue
            y_true = [int(r["true_label"]) for r in samples]
            y_pred = [int(r["prediction"]) for r in samples]
            n = len(samples)
            acc = sum(yt == yp for yt, yp in zip(y_true, y_pred)) / n
            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            rows.append({"configuration": cfg["name"], "depth": cfg["depth"],
                         "masked": cfg["masked"], "condition": cond,
                         "accuracy": acc, "macro_f1": f1, "precision": prec, "recall": rec,
                         "n": n, "y_true": y_true, "y_pred": y_pred})
    return rows


def plot_classification(run_dir: Path, figures_dir: Path) -> list[dict]:
    print("  classification plots…")
    rows = _load_classification_rows(run_dir)

    order = []
    for cfg in ACTIVE_CONFIGS:
        conds = ["masked_uniform", "masked_trimap"] if cfg["masked"] else ["baseline"]
        for cond in conds:
            r = next((x for x in rows if x["configuration"] == cfg["name"] and x["condition"] == cond), None)
            if r:
                order.append(r)

    x = np.arange(len(order))
    colors = [COND_COLOR[r["condition"]] for r in order]
    xlbls = [f"D{r['depth']}\n{COND_LABEL[r['condition']][:14]}" for r in order]

    for num, metric, ylabel, ylim, fmt, title, fname in [
        ("06", "accuracy",  "Test Accuracy", 0.85, "{:.1%}", "Test Accuracy by Depth and Condition",  "06_test_accuracy.png"),
        ("07", "macro_f1",  "Macro F1",      0.80, "{:.3f}", "Test Macro-F1 by Depth and Condition",  "07_test_macro_f1.png"),
        ("08", "precision", "Precision",     0.85, "{:.3f}", "Test Macro Precision",                  "08_test_precision.png"),
        ("09", "recall",    "Recall",        0.85, "{:.3f}", "Test Macro Recall",                     "09_test_recall.png"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 5.5))
        rects = ax.bar(x, [r[metric] for r in order], color=colors, width=0.6, edgecolor="white")
        bar_labels(ax, rects, fmt=fmt)
        ax.set_xticks(x); ax.set_xticklabels(xlbls, fontsize=9)
        ax.set_ylabel(ylabel); ax.set_ylim(0, ylim)
        ax.set_title(title, fontweight="bold")
        if metric == "accuracy":
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
        ax.grid(True, ls=":", alpha=0.4, axis="y")
        # Place legend outside to avoid overlap with bar labels
        add_condition_legend(ax, loc="upper right", bbox_to_anchor=(1.02, 1.15))
        # Add more top margin for labels
        plt.subplots_adjust(top=0.85, right=0.85)
        savefig(fig, figures_dir / fname)

    # Confusion matrices
    for depth, num in [(2, "10"), (3, "11")]:
        depth_rows = [r for r in rows if r["depth"] == depth]
        n = len(depth_rows)
        if n == 0:
            continue
        fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4.8))
        if n == 1:
            axes = [axes]
        from sklearn.metrics import confusion_matrix
        for ax, row in zip(axes, depth_rows):
            cm = confusion_matrix(row["y_true"], row["y_pred"], labels=[0, 1])
            ax.imshow(cm, cmap="Blues", vmin=0)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            fontsize=15, fontweight="bold",
                            color="white" if cm[i, j] > cm.max() * 0.55 else "black")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Cat", "Dog"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["Cat", "Dog"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"{row['configuration']}\n{COND_LABEL[row['condition']]}\nAcc={row['accuracy']:.1%}", fontsize=10)
        fig.suptitle(f"Depth-{depth} Confusion Matrices", fontweight="bold", fontsize=13, y=1.02)
        savefig(fig, figures_dir / f"{num}_confusion_matrices_depth{depth}.png")

    return rows


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — ATTENTION LOCALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_attention_localization(run_dir: Path, figures_dir: Path) -> None:
    print("  attention localization…")
    from collections import defaultdict
    fg_data: dict = defaultdict(list)
    iou_data: dict = defaultdict(list)

    for cfg in ACTIVE_CONFIGS:
        conds = ["masked_uniform"] if cfg["masked"] else ["baseline"]
        for cond in conds:
            for r in load_per_sample(run_dir, cfg["name"], cond, "attention"):
                if r["head"] != "learned":
                    continue
                key = (cfg["name"], cond, int(r["layer"]))
                fg_data[key].append(float(r["foreground_ratio"]))
                iou_data[key].append(float(r["iou_at_mean"]))

    def _plot_layer_metric(data_dict, ylabel, title, out_name):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, depth in zip(axes, [2, 3]):
            for cfg in ACTIVE_CONFIGS:
                if cfg["depth"] != depth:
                    continue
                conds = ["masked_uniform"] if cfg["masked"] else ["baseline"]
                for cond in conds:
                    layers = sorted({k[2] for k in data_dict if k[0] == cfg["name"] and k[1] == cond})
                    ys = [np.mean(data_dict[(cfg["name"], cond, l)]) for l in layers]
                    errs = [np.std(data_dict[(cfg["name"], cond, l)]) for l in layers]
                    col = COND_COLOR[cond]
                    ls = "--" if cfg["masked"] else "-"
                    lbl = "Masked+Unif" if cfg["masked"] else "Baseline"
                    ax.errorbar(layers, ys, yerr=errs, fmt=f"o{ls}", color=col,
                                lw=2, capsize=4, label=lbl, markeredgewidth=1.5)
                    for lyr, y in zip(layers, ys):
                        ax.annotate(f"{y:.3f}", (lyr, y), fontsize=8.5, color=col,
                                    xytext=(0, 8), textcoords="offset points", ha="center")
            ax.set_title(f"Depth-{depth}", fontweight="bold")
            ax.set_xlabel("Layer")
            if depth == 2:
                ax.set_ylabel(ylabel)
            ax.set_xticks(list(range(1, depth + 1)))
            ax.grid(True, ls=":", alpha=0.4)
            ax.legend(fontsize=9, framealpha=0.85)
        fig.suptitle(title, fontweight="bold", fontsize=13)
        savefig(fig, figures_dir / out_name)

    _plot_layer_metric(fg_data, "Mean foreground attention ratio",
                       "Layer-wise Attention Foreground Ratio (Learned Heads)",
                       "12_attention_foreground_ratio_by_layer.png")
    _plot_layer_metric(iou_data, "Mean attention-to-trimap IoU",
                       "Layer-wise Attention Localization IoU (Learned Heads)",
                       "13_attention_iou_by_layer.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — EXPLANATION LOCALIZATION BARS
# ══════════════════════════════════════════════════════════════════════════════

def plot_explanation_localization(run_dir: Path, figures_dir: Path) -> None:
    print("  explanation localization bars…")
    from collections import defaultdict
    exp_data: dict = defaultdict(list)
    roll_data: dict = defaultdict(list)

    for cfg in ACTIVE_CONFIGS:
        conds = ["masked_uniform", "masked_trimap"] if cfg["masked"] else ["baseline"]
        for cond in conds:
            for r in load_per_sample(run_dir, cfg["name"], cond, "explanations"):
                exp_data[(cfg["name"], cond, r["method"])].append(float(r["iou_at_mean"]))
            for r in load_per_sample(run_dir, cfg["name"], cond, "rollout"):
                roll_data[(cfg["name"], cond, r["rollout_variant"])].append(float(r["iou_at_mean"]))

    exp_mean = {k: float(np.mean(v)) for k, v in exp_data.items()}
    roll_mean = {k: float(np.mean(v)) for k, v in roll_data.items()}

    def _bar_comparison(mean_dict, methods, m_colors, m_labels, title, fname, ylim=0.65):
        cond_entries = []
        for cfg in ACTIVE_CONFIGS:
            conds = ["masked_uniform"] if cfg["masked"] else ["baseline"]
            for cond in conds:
                cond_entries.append((cfg, cond))
        n_c = len(cond_entries); n_m = len(methods)
        x = np.arange(n_c); width = 0.82 / max(n_m, 1)
        fig, ax = plt.subplots(figsize=(max(10, n_c * 1.6 + 3), 5.5))
        for mi, method in enumerate(methods):
            vals = [mean_dict.get((cfg["name"], cond, method), 0.0) for cfg, cond in cond_entries]
            offset = (mi - (n_m - 1) / 2) * width
            rects = ax.bar(x + offset, vals, width * 0.88,
                           color=m_colors.get(method, "#888"),
                           label=m_labels.get(method, method),
                           edgecolor="white", linewidth=0.8)
            bar_labels(ax, rects, fmt="{:.3f}", offset=0.004)
        xlbls = [f"D{cfg['depth']}\n{'Masked' if cfg['masked'] else 'Baseline'}\n{COND_LABEL[cond][:12]}"
                 for cfg, cond in cond_entries]
        ax.set_xticks(x); ax.set_xticklabels(xlbls, fontsize=8.5)
        ax.set_ylabel("Mean IoU at spatial mean"); ax.set_ylim(0, ylim)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.4, axis="y")
        ax.legend(fontsize=9, framealpha=0.85)
        savefig(fig, figures_dir / fname)

    _bar_comparison(exp_mean, ["pre_value", "post_attention", "pre_layer_attention"],
                    METHOD_COLOR, METHOD_LABEL,
                    "Grad-CAM Localization IoU — D2 vs D3",
                    "14_gradcam_localization_iou.png")

    _bar_comparison(exp_mean, ["integrated_gradients_positive"],
                    METHOD_COLOR, METHOD_LABEL,
                    "Integrated Gradients Localization IoU — D2 vs D3",
                    "15_ig_localization_iou.png")

    # Rollout comparison - only include applicable methods for each config
    # Baseline configs: only "learned" (no mask-guided head)
    # Masked configs: "learned", "all", "mask_only"
    def _rollout_comparison_with_applicability():
        for depth, num_str in [(2, "16"), (3, "17")]:
            fig, ax = plt.subplots(figsize=(11, 5.5))
            x = np.arange(2)  # baseline and masked
            width = 0.25
            
            # Baseline: only learned heads
            cfg_base = next(c for c in ACTIVE_CONFIGS if c["depth"] == depth and not c["masked"])
            val_base_learned = roll_mean.get((cfg_base["name"], "baseline", "learned"), np.nan)
            ax.bar(x[0] - width/2, val_base_learned, width, label="Baseline — Learned Heads",
                   color=METHOD_COLOR["learned"], edgecolor="white", linewidth=0.8)
            
            # Masked: learned, all, mask_only
            cfg_mask = next(c for c in ACTIVE_CONFIGS if c["depth"] == depth and c["masked"])
            val_mask_learned = roll_mean.get((cfg_mask["name"], "masked_uniform", "learned"), np.nan)
            val_mask_all = roll_mean.get((cfg_mask["name"], "masked_uniform", "all"), np.nan)
            val_mask_only = roll_mean.get((cfg_mask["name"], "masked_uniform", "mask_only"), np.nan)
            
            ax.bar(x[1] - width, val_mask_learned, width, label="Masked + Uniform — Learned Heads",
                   color=METHOD_COLOR["learned"], edgecolor="white", linewidth=0.8)
            ax.bar(x[1], val_mask_all, width, label="Masked + Uniform — All Heads",
                   color=METHOD_COLOR["all"], edgecolor="white", linewidth=0.8)
            ax.bar(x[1] + width, val_mask_only, width, label="Masked + Uniform — Mask-Guided Head Only",
                   color=METHOD_COLOR["mask_only"], edgecolor="white", linewidth=0.8)
            
            ax.set_xticks(x)
            ax.set_xticklabels(["Baseline", "Masked + Uniform"], fontsize=10)
            ax.set_ylabel("Mean IoU at spatial mean")
            ax.set_ylim(0, 0.5)
            ax.set_title(f"Attention Rollout Localization IoU — Depth-{depth}", fontweight="bold")
            ax.grid(True, ls=":", alpha=0.4, axis="y")
            ax.legend(fontsize=8, framealpha=0.85, bbox_to_anchor=(1.01, 1), loc="upper left")
            
            # Add value labels - skip NaN values
            for i, rect in enumerate(ax.patches):
                h = rect.get_height()
                if not np.isnan(h):
                    ax.text(rect.get_x() + rect.get_width()/2., h + 0.005,
                            f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
            
            savefig(fig, figures_dir / f"{num_str}_rollout_localization_iou_depth{depth}.png")
    
    _rollout_comparison_with_applicability()

    # Depth-level combined
    for depth, num_str in [(2, "18"), (3, "19")]:
        all_methods = list(dict.fromkeys(
            [k[2] for k in exp_mean] + [k[2] for k in roll_mean]
        ))
        combined = {}
        for k, v in exp_mean.items():
            if any(c["name"] == k[0] and c["depth"] == depth for c in ACTIVE_CONFIGS):
                combined[k] = v
        for k, v in roll_mean.items():
            if any(c["name"] == k[0] and c["depth"] == depth for c in ACTIVE_CONFIGS):
                combined[(k[0], k[1], f"rollout_{k[2]}")] = v
        all_m = list(dict.fromkeys(k[2] for k in combined))
        cond_entries = [(c, cond) for c in ACTIVE_CONFIGS if c["depth"] == depth
                        for cond in (["masked_uniform"] if c["masked"] else ["baseline"])]
        n_c = len(cond_entries); n_m = len(all_m)
        x = np.arange(n_c); width = 0.88 / max(n_m, 1)
        palette = ["#2563EB","#16A34A","#7C3AED","#DC2626","#D97706","#0891B2","#BE185D"]
        fig, ax = plt.subplots(figsize=(max(10, n_c * 2.8 + 3), 5.5))
        for mi, method in enumerate(all_m):
            vals = [combined.get((cfg["name"], cond, method), 0.0) for cfg, cond in cond_entries]
            offset = (mi - (n_m - 1) / 2) * width
            col = palette[mi % len(palette)]
            lbl = METHOD_LABEL.get(method, method.replace("rollout_", "Rollout-"))
            rects = ax.bar(x + offset, vals, width * 0.88, color=col, label=lbl,
                           edgecolor="white", linewidth=0.8)
            bar_labels(ax, rects, fmt="{:.3f}", offset=0.003)
        xlbls = [f"{'Masked' if cfg['masked'] else 'Baseline'}\n{COND_LABEL[cond][:12]}"
                 for cfg, cond in cond_entries]
        ax.set_xticks(x); ax.set_xticklabels(xlbls, fontsize=9)
        ax.set_ylabel("Mean IoU"); ax.set_ylim(0, 0.60)
        ax.set_title(f"Depth-{depth}: All Explanation Methods — IoU", fontweight="bold")
        ax.grid(True, ls=":", alpha=0.4, axis="y")
        ax.legend(fontsize=8, framealpha=0.85, bbox_to_anchor=(1, 1), loc="upper left")
        savefig(fig, figures_dir / f"{num_str}_all_methods_iou_depth{depth}.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — PER-EXAMPLE FIGURES
# ══════════════════════════════════════════════════════════════════════════════

def _ex_title(ex: dict, suffix: str) -> str:
    cls = "Dog" if ex["true_label"] == 1 else "Cat"
    return f"{ex['sample_id']}  [True: {cls}]  — {suffix}"


def plot_example_layer_attention(ex: dict, figs: Path, device, run_dir: Path, start: int) -> None:
    """Generate layer-wise attention figures with proper 6x6 grids, colorbars, and readable layout"""
    orig = load_image(ex["image_path"])
    trimap = load_trimap_semantic(ex["trimap_path"])
    img_t, pm = preprocess_example(ex["image_path"], ex["trimap_path"])
    sid = ex["sample_id"]

    for di, depth in enumerate([2, 3]):
        # Generate three figures per depth: baseline, masked_uniform, masked_trimap
        for condition in ["baseline", "masked_uniform", "masked_trimap"]:
            is_masked = condition != "baseline"
            cfg = next(c for c in ACTIVE_CONFIGS if c["depth"] == depth and c["masked"] == is_masked)
            model = load_model_best(run_dir, cfg, device)
            
            # Get raw attention matrices (before aggregation)
            with torch.no_grad():
                if condition == "baseline":
                    model(img_t.to(device), return_attn=True)
                elif condition == "masked_uniform":
                    uniform_mask = get_uniform_patch_mask().unsqueeze(0).to(device)
                    model(img_t.to(device), mask=uniform_mask, return_attn=True)
                else:  # masked_trimap
                    model(img_t.to(device), mask=pm.to(device), return_attn=True)
            
            n_mask = 0 if condition == "baseline" else 1
            layer_maps = []
            for layer_attn in model.layer_attention_maps:
                raw = layer_attn[0].cpu().numpy()  # (n_heads, 36, 36)
                n_learned = raw.shape[0] - n_mask
                # Aggregate over query dimension to get key relevance: (n_heads, 36)
                key_relevance = raw.mean(axis=-2)
                layer_maps.append(key_relevance)
            del model

            n_layers = len(layer_maps)
            n_learned = layer_maps[0].shape[0] - n_mask
            n_mask_heads = n_mask

            # Create figure with rows for layers, columns for heads
            # Layout: 2 cols (orig + trimap) + n_learned + n_mask_heads
            n_cols = 2 + n_learned + n_mask_heads
            fig, axes = plt.subplots(n_layers, n_cols, figsize=(2.8 * n_cols, 2.8 * n_layers))
            if n_layers == 1:
                axes = axes.reshape(1, -1)

            # Collect all attention values for consistent color scaling
            all_attn_vals = []
            for li in range(n_layers):
                for hi in range(n_learned + n_mask_heads):
                    all_attn_vals.extend(layer_maps[li][hi].flatten())
            vmin, vmax = min(all_attn_vals), max(all_attn_vals)

            for li in range(n_layers):
                # Original image
                axes[li, 0].imshow(orig)
                axes[li, 0].axis("off")
                if li == 0:
                    axes[li, 0].set_title("Original", fontsize=10, fontweight="bold")
                # Semantic trimap
                axes[li, 1].imshow(trimap, cmap="tab10", vmin=1, vmax=3)
                axes[li, 1].axis("off")
                if li == 0:
                    axes[li, 1].set_title("Ground Truth", fontsize=10, fontweight="bold")

                # Learned heads (6x6 grids)
                for hi in range(n_learned):
                    attn_1d = layer_maps[li][hi]
                    grid_6x6 = patch_attn_to_heatmap(attn_1d)
                    im = axes[li, 2 + hi].imshow(grid_6x6, cmap=HEAT_CMAP, interpolation="nearest",
                                                 vmin=vmin, vmax=vmax)
                    axes[li, 2 + hi].set_title(f"Layer {li+1} — Learned Head {hi+1}", fontsize=9)
                    axes[li, 2 + hi].set_xticks([])
                    axes[li, 2 + hi].set_yticks([])
                    # Add subtle grid
                    for i in range(7):
                        axes[li, 2 + hi].axhline(i - 0.5, color="white", linewidth=0.3, alpha=0.5)
                        axes[li, 2 + hi].axvline(i - 0.5, color="white", linewidth=0.3, alpha=0.5)

                # Mask-guided head (if present)
                if n_mask_heads > 0:
                    attn_1d = layer_maps[li][n_learned]
                    grid_6x6 = patch_attn_to_heatmap(attn_1d)
                    im = axes[li, 2 + n_learned].imshow(grid_6x6, cmap=HEAT_CMAP, interpolation="nearest",
                                                         vmin=vmin, vmax=vmax)
                    axes[li, 2 + n_learned].set_title(f"Layer {li+1} — Mask-Guided Head", fontsize=9)
                    axes[li, 2 + n_learned].set_xticks([])
                    axes[li, 2 + n_learned].set_yticks([])
                    for i in range(7):
                        axes[li, 2 + n_learned].axhline(i - 0.5, color="white", linewidth=0.3, alpha=0.5)
                        axes[li, 2 + n_learned].axvline(i - 0.5, color="white", linewidth=0.3, alpha=0.5)

            # Add shared colorbar
            cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            cbar = fig.colorbar(axes[0, 2].images[0], cax=cbar_ax)
            cbar.set_label("Attention Intensity", fontsize=10, rotation=270, labelpad=15)

            # Title based on condition
            if condition == "baseline":
                title = f"Layer Attention (6×6) — D{depth} Baseline"
            elif condition == "masked_uniform":
                title = f"Layer Attention (6×6) — D{depth} Masked + Uniform"
            else:
                title = f"Layer Attention (6×6) — D{depth} Masked + Trimap"
            
            fig.suptitle(_ex_title(ex, title), fontweight="bold", fontsize=11)
            plt.tight_layout(rect=[0, 0, 0.9, 0.95])
            
            # Filename based on condition
            if condition == "baseline":
                tag = "baseline"
            elif condition == "masked_uniform":
                tag = "masked_uniform"
            else:
                tag = "masked_trimap"
            
            # New numbering: D2 layer attn (0-2), D2 progression (3), D3 layer attn (4-6), D3 progression (7)
            if depth == 2:
                num = start + {"baseline": 0, "masked_uniform": 1, "masked_trimap": 2}[condition]
            else:  # depth == 3
                num = start + 4 + {"baseline": 0, "masked_uniform": 1, "masked_trimap": 2}[condition]
            savefig(fig, figs / f"{num:02d}_d{depth}_{tag}_layer_attention_{sid}.png")


def plot_example_progression(ex: dict, figs: Path, device, run_dir: Path, start: int) -> None:
    """Generate checkpoint progression with 3 conditions: baseline, masked_uniform, masked_trimap"""
    print(f"      Generating checkpoint progression for {ex['sample_id']}...")
    orig = load_image(ex["image_path"])
    img_t, pm = preprocess_example(ex["image_path"], ex["trimap_path"])
    sid = ex["sample_id"]
    tc = ex["true_label"]
    
    # Three conditions: baseline, masked_uniform, masked_trimap
    conditions = ["baseline", "masked_uniform", "masked_trimap"]
    checkpoints = [5, 10, 15, 20]

    for di, depth in enumerate([2, 3]):
        try:
            # Get both baseline and masked configs
            cfg_baseline = next(c for c in ACTIVE_CONFIGS if c["depth"] == depth and not c["masked"])
            cfg_masked = next(c for c in ACTIVE_CONFIGS if c["depth"] == depth and c["masked"])
            
            # Create figure with 3 rows (conditions) and 6 columns (model label + original + 4 epochs)
            fig, axes = plt.subplots(3, 6, figsize=(3.3 * 6, 3.3 * 3))
            
            for ri, condition in enumerate(conditions):
                # Row label column
                if condition == "baseline":
                    row_label = f"D{depth} Baseline"
                    cfg = cfg_baseline
                elif condition == "masked_uniform":
                    row_label = f"D{depth} Masked + Uniform"
                    cfg = cfg_masked
                else:
                    row_label = f"D{depth} Masked + Trimap"
                    cfg = cfg_masked
                
                axes[ri, 0].text(0.5, 0.5, row_label, ha="center", va="center",
                              fontsize=10, fontweight="bold", rotation=0, transform=axes[ri, 0].transAxes)
                axes[ri, 0].axis("off")
                
                # Original image column
                axes[ri, 1].imshow(orig)
                axes[ri, 1].axis("off")
                if ri == 0:
                    axes[ri, 1].set_title("Original", fontsize=9, fontweight="bold")
                
                # Epoch columns
                for ci, ep in enumerate(checkpoints):
                    ax = axes[ri, ci + 2]
                    try:
                        model = load_model_at_epoch(run_dir, cfg, ep, device)
                        hm = post_attn_gradcam_for(model, img_t, pm, condition, tc, device)
                        del model
                        overlay_heatmap(ax, orig, hm)
                    except Exception as e:
                        ax.text(0.5, 0.5, str(e)[:40], ha="center", va="center",
                                transform=ax.transAxes, fontsize=6)
                        ax.axis("off")
                    if ri == 0:
                        ax.set_title(f"Epoch {ep}", fontsize=9, fontweight="bold")
            
            fig.suptitle(_ex_title(ex, f"Checkpoint Progression (Post-attn GradCAM) — Depth-{depth}"),
                         fontweight="bold", fontsize=10)
            plt.tight_layout()
            # New numbering: D2 progression (3), D3 progression (7)
            num = start + (3 if depth == 2 else 7)
            savefig(fig, figs / f"{num:02d}_d{depth}_checkpoint_progression_{sid}.png")
            plt.close(fig)
        except Exception as e:
            print(f"    ERROR in progression D{depth}: {e}")
            import traceback
            traceback.print_exc()


def plot_example_gradcam(ex: dict, figs: Path, device, run_dir: Path, start: int) -> None:
    """Generate Grad-CAM comparison with semantic trimap, proper labels, and turbo colormap"""
    orig = load_image(ex["image_path"])
    trimap = load_trimap_semantic(ex["trimap_path"])
    img_t, pm = preprocess_example(ex["image_path"], ex["trimap_path"])
    sid = ex["sample_id"]; tc = ex["true_label"]

    # 6 variants: D2 baseline, D2 masked_uniform, D2 masked_trimap, D3 baseline, D3 masked_uniform, D3 masked_trimap
    variants = [
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 2 and not c["masked"]), "baseline"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 2 and c["masked"]), "masked_uniform"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 2 and c["masked"]), "masked_trimap"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 3 and not c["masked"]), "baseline"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 3 and c["masked"]), "masked_uniform"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 3 and c["masked"]), "masked_trimap"),
    ]

    # Figure A — attention + rollout with semantic trimap (6 rows)
    col_titles_a = ["Model", "Original", "Ground Truth", "Last-L H1 (overlay)", "Last-L H2 (overlay)", "Rollout (overlay)"]
    fig_a, axes_a = plt.subplots(6, 6, figsize=(3.3 * 6, 3.3 * 6))
    for ri, (cfg, condition) in enumerate(variants):
        row_lbl = f"D{cfg['depth']} "
        if condition == "baseline":
            row_lbl += "Baseline"
        elif condition == "masked_uniform":
            row_lbl += "Masked + Uniform"
        else:
            row_lbl += "Masked + Trimap"
        
        model = load_model_best(run_dir, cfg, device)
        heads = get_all_layer_attn(model, img_t, pm, condition, device)[-1]
        roll = attention_rollout_map(model, img_t, pm, condition, device)
        del model
        # Row label column
        axes_a[ri, 0].text(0.5, 0.5, row_lbl, ha="center", va="center", 
                          fontsize=10, fontweight="bold", rotation=0, transform=axes_a[ri, 0].transAxes)
        axes_a[ri, 0].axis("off")
        axes_a[ri, 1].imshow(orig); axes_a[ri, 1].axis("off")
        axes_a[ri, 2].imshow(trimap, cmap="tab10", vmin=1, vmax=3); axes_a[ri, 2].axis("off")
        for hi in range(min(2, len(heads))):
            overlay_heatmap(axes_a[ri, 3 + hi], orig, heads[hi])
        if len(heads) < 2:
            axes_a[ri, 4].axis("off")
        overlay_heatmap(axes_a[ri, 5], orig, roll)
    for ci, ct in enumerate(col_titles_a):
        axes_a[0, ci].set_title(ct, fontsize=9, fontweight="bold")
    fig_a.suptitle(_ex_title(ex, "Attention & Rollout — D2 vs D3"), fontweight="bold", fontsize=10)
    plt.tight_layout()
    savefig(fig_a, figs / f"{start+8:02d}_example_{sid}_attention_rollout.png")

    # Figure B — GradCAM (3 methods: standalone heatmap + overlay) with semantic trimap (6 rows)
    col_titles_b = ["Model", "Original", "Ground Truth", "Pre-value\n(heatmap)", "Pre-value\n(overlay)",
                    "Post-attn\n(heatmap)", "Post-attn\n(overlay)"]
    fig_b, axes_b = plt.subplots(6, 7, figsize=(3.3 * 7, 3.3 * 6))
    for ri, (cfg, condition) in enumerate(variants):
        row_lbl = f"D{cfg['depth']} "
        if condition == "baseline":
            row_lbl += "Baseline"
        elif condition == "masked_uniform":
            row_lbl += "Masked + Uniform"
        else:
            row_lbl += "Masked + Trimap"
        model = load_model_best(run_dir, cfg, device)
        hm_pv = pre_value_gradcam_for(model, img_t, pm, condition, tc, device)
        hm_pa = post_attn_gradcam_for(model, img_t, pm, condition, tc, device)
        del model
        # Row label column
        axes_b[ri, 0].text(0.5, 0.5, row_lbl, ha="center", va="center", 
                          fontsize=10, fontweight="bold", rotation=0, transform=axes_b[ri, 0].transAxes)
        axes_b[ri, 0].axis("off")
        axes_b[ri, 1].imshow(orig); axes_b[ri, 1].axis("off")
        axes_b[ri, 2].imshow(trimap, cmap="tab10", vmin=1, vmax=3); axes_b[ri, 2].axis("off")
        show_heatmap_only(axes_b[ri, 3], hm_pv)
        overlay_heatmap(axes_b[ri, 4], orig, hm_pv)
        show_heatmap_only(axes_b[ri, 5], hm_pa)
        overlay_heatmap(axes_b[ri, 6], orig, hm_pa)
    for ci, ct in enumerate(col_titles_b):
        axes_b[0, ci].set_title(ct, fontsize=9, fontweight="bold")
    fig_b.suptitle(_ex_title(ex, "Grad-CAM Comparison — D2 vs D3"), fontweight="bold", fontsize=10)
    plt.tight_layout()
    savefig(fig_b, figs / f"{start+9:02d}_example_{sid}_gradcam.png")


def plot_example_ig(ex: dict, figs: Path, device, run_dir: Path, start: int) -> None:
    """Generate IG comparison with noise reduction, sparse visualization, and proper labels"""
    orig = load_image(ex["image_path"])
    trimap = load_trimap_semantic(ex["trimap_path"])
    img_t, pm = preprocess_example(ex["image_path"], ex["trimap_path"])
    sid = ex["sample_id"]; tc = ex["true_label"]

    # 6 variants: D2 baseline, D2 masked_uniform, D2 masked_trimap, D3 baseline, D3 masked_uniform, D3 masked_trimap
    variants = [
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 2 and not c["masked"]), "baseline"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 2 and c["masked"]), "masked_uniform"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 2 and c["masked"]), "masked_trimap"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 3 and not c["masked"]), "baseline"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 3 and c["masked"]), "masked_uniform"),
        (next(c for c in ACTIVE_CONFIGS if c["depth"] == 3 and c["masked"]), "masked_trimap"),
    ]

    col_titles = ["Model", "Original", "Ground Truth", "Refined IG\n(Sparse)", "Refined Overlay\n(50% Opacity)", "Post-attn GradCAM\n(overlay)"]
    fig, axes = plt.subplots(6, 6, figsize=(3.3 * 6, 3.3 * 6))
    for ri, (cfg, condition) in enumerate(variants):
        row_lbl = f"D{cfg['depth']} "
        if condition == "baseline":
            row_lbl += "Baseline"
        elif condition == "masked_uniform":
            row_lbl += "Masked + Uniform"
        else:
            row_lbl += "Masked + Trimap"
        
        model = load_model_best(run_dir, cfg, device)
        ig_map = ig_for(model, img_t, pm, condition, tc, device)
        hm_pa = post_attn_gradcam_for(model, img_t, pm, condition, tc, device)
        del model
        
        # Apply thresholding for sparse IG visualization (keep only top 20% values)
        ig_flat = ig_map.flatten()
        threshold = np.percentile(ig_flat, 80)
        ig_sparse = np.where(ig_map < threshold, ig_flat.min(), ig_map)
        
        # Row label column
        axes[ri, 0].text(0.5, 0.5, row_lbl, ha="center", va="center", 
                        fontsize=10, fontweight="bold", rotation=0, transform=axes[ri, 0].transAxes)
        axes[ri, 0].axis("off")
        axes[ri, 1].imshow(orig); axes[ri, 1].axis("off")
        axes[ri, 2].imshow(trimap, cmap="tab10", vmin=1, vmax=3); axes[ri, 2].axis("off")
        show_heatmap_only(axes[ri, 3], ig_sparse)
        overlay_heatmap(axes[ri, 4], orig, ig_sparse, alpha=0.50)
        overlay_heatmap(axes[ri, 5], orig, hm_pa)
    for ci, ct in enumerate(col_titles):
        axes[0, ci].set_title(ct, fontsize=9, fontweight="bold")
    fig.suptitle(_ex_title(ex, "Integrated Gradients vs Post-attn GradCAM — D2 vs D3"),
                 fontweight="bold", fontsize=10)
    plt.tight_layout()
    savefig(fig, figs / f"{start+10:02d}_example_{sid}_integrated_gradients.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — UPDATE CONFIG + WRITE REPORT
# ══════════════════════════════════════════════════════════════════════════════

def update_configs(run_dir: Path) -> None:
    cfg_path = run_dir / "configs" / "experiment_config.json"
    if not cfg_path.exists():
        return
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        data = [c for c in data if c.get("depth", 0) != 4]
        cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  updated experiment_config.json (depth-4 entries removed)")


def write_report(run_dir: Path, figures_dir: Path) -> Path:
    figs = sorted(p.name for p in figures_dir.glob("*.png"))
    out = run_dir / "DEPTH_EXPERIMENT_REPORT_2L3L.md"
    lines = [
        "# Depth Experiment: 2-Layer vs 3-Layer (Revised Presentation)",
        "",
        f"> **Run ID:** `{run_dir.name}`",
        "> **Active configurations:** depth2_baseline, depth2_masked, depth3_baseline, depth3_masked",
        "> Four-layer results archived in analysis CSVs but excluded from this presentation.",
        "",
        "## Setup",
        "",
        "| Parameter | Value |",
        "|---|---|",
        "| Resolution | 96×96 | Patch | 16×16 | Tokens | 36 | Emb-dim | 128 |",
        "| Learned heads/layer | 2 (all) | Mask-guided heads | 0 (baseline) / 1 (masked) |",
        "| Optimizer | AdamW lr=1e-4 wd=1e-4 | Batch | 64 | Epochs | 20 |",
        "| Split seed | 42 | Test samples | 1,109 |",
        "",
        "## Classification Results",
        "",
        "| Config | Condition | Accuracy | Macro-F1 |",
        "|---|---|---:|---:|",
    ]
    from sklearn.metrics import precision_recall_fscore_support
    for cfg in ACTIVE_CONFIGS:
        conds = ["masked_uniform", "masked_trimap"] if cfg["masked"] else ["baseline"]
        for cond in conds:
            samples = load_per_sample(run_dir, cfg["name"], cond, "classification")
            if not samples:
                continue
            y_true = [int(r["true_label"]) for r in samples]
            y_pred = [int(r["prediction"]) for r in samples]
            acc = sum(yt == yp for yt, yp in zip(y_true, y_pred)) / len(samples)
            _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            lines.append(f"| `{cfg['name']}` | {COND_LABEL[cond]} | {acc:.1%} | {f1:.3f} |")

    lines += [
        "",
        "## Generated Figures",
        "",
        "| Filename |",
        "|---|",
    ]
    for f in figs:
        lines.append(f"| `{f}` |")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  report: {out.name}")
    return out


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    figures_dir = run_dir / "figures"
    device = torch.device(args.device)

    if not run_dir.exists():
        sys.exit(f"ERROR: {run_dir}")

    print(f"Run dir : {run_dir}")
    print(f"Figures : {figures_dir}")

    # 1. Clean figures directory
    print("\n[1/7] Cleaning figures directory…")
    if figures_dir.exists():
        for item in list(figures_dir.iterdir()):
            if item.is_file() and item.suffix in (".png", ".jpg"):
                item.unlink(); print(f"  deleted {item.name}")
            elif item.is_dir():
                shutil.rmtree(item); print(f"  removed subdir {item.name}/")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load shared data
    print("\n[2/7] Loading data…")
    histories = load_history(run_dir)
    examples = load_selected_examples(run_dir)
    print(f"  histories: {list(histories.keys())}")
    print(f"  examples : {[e['sample_id'] for e in examples]}")

    # 3. Training curves
    print("\n[3/7] Training curves…")
    plot_training_curves(run_dir, figures_dir, histories)

    # 4. Classification
    print("\n[4/7] Classification…")
    plot_classification(run_dir, figures_dir)

    # 5. Attention localization
    print("\n[5/7] Attention localization…")
    plot_attention_localization(run_dir, figures_dir)

    # 6. Explanation localization
    print("\n[6/7] Explanation localization…")
    plot_explanation_localization(run_dir, figures_dir)

    # 7. Per-example grouped figures
    print("\n[7/7] Per-example figures…")
    for ex in examples:
        sid = ex["sample_id"]
        start = EXAMPLE_START_NUM.get(sid, 90)
        print(f"\n  [{sid}]  (figures {start}–{start+10})")
        # Layer attention: 6 figures (D2 baseline, D2 masked_uniform, D2 masked_trimap, D3 baseline, D3 masked_uniform, D3 masked_trimap)
        # Progression: 2 figures (D2, D3)
        # Attention & Rollout: 1 figure
        # GradCAM: 1 figure
        # IG: 1 figure
        # Total: 11 figures per example
        for fn, label in [
            (plot_example_layer_attention, "layer attention"),
            (plot_example_progression,    "checkpoint progression"),
            (plot_example_gradcam,        "GradCAM"),
            (plot_example_ig,             "IG"),
        ]:
            try:
                fn(ex, figures_dir, device, run_dir, start)
            except Exception as exc:
                print(f"    WARNING {label}: {exc}")

    # Cleanup
    update_configs(run_dir)
    report_path = write_report(run_dir, figures_dir)

    # Final inventory
    final_figs = sorted(p.name for p in figures_dir.glob("*.png"))
    subdirs    = [p.name for p in figures_dir.iterdir() if p.is_dir()]
    print(f"\n{'='*60}")
    print(f"DONE — {len(final_figs)} figures")
    print(f"Subdirs in figures/: {subdirs or 'none'}")
    for f in final_figs:
        print(f"  {f}  ({(figures_dir/f).stat().st_size:,} bytes)")
    print(f"Report: {report_path}")
    print("="*60)


if __name__ == "__main__":
    main()
