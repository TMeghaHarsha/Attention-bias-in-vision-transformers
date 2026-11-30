"""Generate test comparison, patch-attention, and progression figures from a fresh run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import torch
from PIL import Image

from . import dataset as ds
from .gradcam import generate_gradcam
from .model import (
    one_head_baseline,
    one_head_masked,
    two_head_baseline,
    two_head_masked,
)
from .visualize import _denormalize


MODEL_FAMILIES = {
    "one_head": ("one_head_baseline", "one_head_masked", one_head_baseline, one_head_masked),
    "two_head": ("two_head_baseline", "two_head_masked", two_head_baseline, two_head_masked),
}
CONDITIONS = ("baseline", "masked_uniform", "masked_trimap")
CONDITION_LABELS = {
    "baseline": "Baseline",
    "masked_uniform": "Masked + Uniform",
    "masked_trimap": "Masked + Trimap",
}
EPOCHS = (5, 10, 15, 20)
IMG_SIZE = 96
PATCH_SIZE = 16


def _load_state(model, path: Path, device: torch.device) -> None:
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid model checkpoint: {path}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()


def _load_sample(sample: tuple, transform: ds.JointTransform):
    image_path, label, trimap_path = sample
    image = Image.open(image_path).convert("RGB")
    trimap = Image.open(trimap_path).convert("L") if trimap_path else None
    image_tensor, _, patch_mask = transform(image, trimap)
    return image, trimap, image_tensor, patch_mask, int(label)


def _trimap_array(trimap: Image.Image | None) -> np.ndarray:
    if trimap is None:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    resized = trimap.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8)


def _show_trimap(axis, trimap: Image.Image | None) -> None:
    values = _trimap_array(trimap)
    cmap = ListedColormap(["#000000", "#38a169", "#3182ce", "#ed8936"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    axis.imshow(values, cmap=cmap, norm=norm, interpolation="nearest")


def _trimap_legend(fig) -> None:
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#38a169", label="Pet foreground (1)"),
        plt.Rectangle((0, 0), 1, 1, color="#3182ce", label="Background (2)"),
        plt.Rectangle((0, 0), 1, 1, color="#ed8936", label="Boundary (3)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.62, 0.005),
        fontsize=8,
    )


def _condition_inputs(condition: str, patch_mask: torch.Tensor, device: torch.device):
    if condition == "baseline":
        return None
    if condition == "masked_uniform":
        return torch.full_like(patch_mask, 1.0 / patch_mask.numel()).unsqueeze(0).to(device)
    return patch_mask.unsqueeze(0).to(device)


def _get_models(family: str, run_dir: Path, device: torch.device):
    baseline_name, masked_name, baseline_ctor, masked_ctor = MODEL_FAMILIES[family]
    baseline = baseline_ctor().to(device)
    masked = masked_ctor().to(device)
    checkpoint_dir = run_dir / baseline_name / "checkpoints"
    _load_state(baseline, checkpoint_dir / f"{baseline_name}_epoch_20.pt", device)
    checkpoint_dir = run_dir / masked_name / "checkpoints"
    _load_state(masked, checkpoint_dir / f"{masked_name}_epoch_20.pt", device)
    return baseline_name, masked_name, baseline, masked


def _model_for_condition(condition: str, baseline, masked):
    return baseline if condition == "baseline" else masked


def _attention_map(model, image_batch: torch.Tensor, mask, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        if mask is None:
            _, attention = model(image_batch.to(device), return_attn=True)
        else:
            _, attention = model(image_batch.to(device), mask=mask, return_attn=True)
    values = attention[0].mean(dim=(0, 1)).reshape(
        IMG_SIZE // PATCH_SIZE, IMG_SIZE // PATCH_SIZE
    ).cpu().numpy()
    value_range = float(values.max() - values.min())
    return (values - values.min()) / value_range if value_range > 0 else np.zeros_like(values)


def _attention_maps_by_head(model, image_batch: torch.Tensor, mask, device: torch.device):
    with torch.no_grad():
        if mask is None:
            _, attention = model(image_batch.to(device), return_attn=True)
        else:
            _, attention = model(image_batch.to(device), mask=mask, return_attn=True)
    if not model.layer_attention_maps or len(model.layer_attention_maps) != model.num_layers:
        raise RuntimeError(f"{model.arch_name} did not expose attention maps for every encoder layer.")
    layer_maps = []
    for layer_attention in model.layer_attention_maps:
        head_maps = layer_attention[0].mean(dim=1).reshape(
            layer_attention.shape[1], IMG_SIZE // PATCH_SIZE, IMG_SIZE // PATCH_SIZE
        ).cpu().numpy()
        layer_maps.append((head_maps.mean(axis=0), head_maps))
    return layer_maps


def _head_labels(model) -> list[str]:
    labels = [f"Learned head {index + 1}" for index in range(model.num_learned_heads)]
    labels.extend(f"Mask-guided head {index + 1}" for index in range(model.num_mask_heads))
    return labels


def _render_attention_heads(
    output_path: Path,
    sample: tuple,
    family: str,
    baseline_name: str,
    masked_name: str,
    baseline,
    masked,
    device: torch.device,
) -> None:
    transform = ds.JointTransform(IMG_SIZE, PATCH_SIZE, train=False)
    image, trimap, image_tensor, patch_mask, label = _load_sample(sample, transform)
    image_batch = image_tensor.unsqueeze(0).to(device)
    rows = []
    max_value = 0.0
    for condition in CONDITIONS:
        model = _model_for_condition(condition, baseline, masked)
        active_mask = _condition_inputs(condition, patch_mask, device)
        layer_maps = _attention_maps_by_head(model, image_batch, active_mask, device)
        rows.append((condition, model, layer_maps))
        for overall, heads in layer_maps:
            max_value = max(max_value, float(overall.max()), float(heads.max()))

    max_heads = max(row_model.total_heads for _, row_model, _ in rows)
    num_layers = baseline.num_layers
    fig_columns = 2 + num_layers * (max_heads + 1)
    fig, axes = plt.subplots(3, fig_columns, figsize=(3.0 * fig_columns, 9))
    cmap = "magma"
    for row_index, (condition, model, layer_maps) in enumerate(rows):
        axes[row_index, 0].imshow(_denormalize(image_tensor))
        _show_trimap(axes[row_index, 1], trimap)
        column = 2
        for layer_index, (overall, heads) in enumerate(layer_maps):
            axes[row_index, column].imshow(
                overall, cmap=cmap, interpolation="nearest", vmin=0, vmax=max_value
            )
            axes[row_index, column].set_title(f"Layer {layer_index + 1} overall", fontsize=8)
            _format_patch_axis(axes[row_index, column])
            column += 1
            for head_index in range(max_heads):
                axis = axes[row_index, column]
                if head_index < model.total_heads:
                    axis.imshow(
                        heads[head_index],
                        cmap=cmap,
                        interpolation="nearest",
                        vmin=0,
                        vmax=max_value,
                    )
                    axis.set_title(
                        f"Layer {layer_index + 1}\n{_head_labels(model)[head_index]}",
                        fontsize=8,
                    )
                else:
                    axis.text(0.5, 0.5, "Not present", ha="center", va="center", fontsize=8)
                    axis.set_facecolor("#eeeeee")
                _format_patch_axis(axis)
                column += 1

        for axis in axes[row_index, :2]:
            axis.axis("off")
        axes[row_index, 0].set_ylabel(
            f"{baseline_name if condition == 'baseline' else masked_name}\n"
            f"{CONDITION_LABELS[condition]}",
            rotation=0,
            ha="right",
            va="center",
            labelpad=12,
            fontsize=9,
            fontweight="semibold",
        )
        axes[row_index, 0].yaxis.set_label_coords(-0.08, 0.5)

    for axis, title in zip(axes[0, :2], ("Original", "Ground-truth trimap")):
        axis.set_title(title, fontsize=9)
    fig.suptitle(
        f"{Path(sample[0]).stem} | {family.replace('_', ' ').title()} family "
        "6×6 patch attention (each encoder layer; averaged over queries)",
        fontsize=12,
    )
    fig.subplots_adjust(left=0.22, right=0.94, top=0.90, bottom=0.10, wspace=0.24, hspace=0.30)
    color_axis = fig.add_axes([0.955, 0.16, 0.012, 0.66])
    scalar_map = plt.cm.ScalarMappable(cmap=cmap)
    scalar_map.set_clim(0, max_value)
    fig.colorbar(scalar_map, cax=color_axis, label="Attention probability")
    _trimap_legend(fig)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _format_patch_axis(axis) -> None:
    axis.set_xticks(range(IMG_SIZE // PATCH_SIZE))
    axis.set_yticks(range(IMG_SIZE // PATCH_SIZE))
    axis.tick_params(labelsize=6, length=0)
    axis.set_xticks(np.arange(-0.5, IMG_SIZE // PATCH_SIZE, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, IMG_SIZE // PATCH_SIZE, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.45, alpha=0.7)


def _render_test_comparison(
    output_path: Path,
    sample: tuple,
    family: str,
    baseline_name: str,
    masked_name: str,
    baseline,
    masked,
    device: torch.device,
) -> dict[str, np.ndarray]:
    transform = ds.JointTransform(IMG_SIZE, PATCH_SIZE, train=False)
    image, trimap, image_tensor, patch_mask, label = _load_sample(sample, transform)
    image_batch = image_tensor.unsqueeze(0).to(device)
    original = _denormalize(image_tensor)

    fig, axes = plt.subplots(3, 7, figsize=(21, 9))
    column_titles = (
        "Original",
        "Ground-truth trimap",
        "Attention heatmap",
        "Attention overlay",
        "Post-attention Grad-CAM",
        "Pre-layer-input Grad-CAM",
        "Pre-AV value Grad-CAM",
    )
    post_cams = {}
    for row, condition in enumerate(CONDITIONS):
        model = _model_for_condition(condition, baseline, masked)
        active_mask = _condition_inputs(condition, patch_mask, device)
        attention = _attention_map(model, image_batch, active_mask, device)
        attention_up = np.asarray(
            Image.fromarray(attention.astype(np.float32), mode="F").resize(
                (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
            )
        )
        post_cam = generate_gradcam(
            model, image_batch, label, device, condition, active_mask, method="post_attention"
        )
        post_cams[condition] = post_cam.heatmap
        pre_cam = generate_gradcam(
            model, image_batch, label, device, condition, active_mask, method="pre_layer_attention"
        )
        pre_value_cam = generate_gradcam(
            model, image_batch, label, device, condition, active_mask, method="pre_value"
        )

        axes[row, 0].imshow(original)
        _show_trimap(axes[row, 1], trimap)
        axes[row, 2].imshow(attention_up, cmap="magma", vmin=0, vmax=1)
        axes[row, 3].imshow(original)
        axes[row, 3].imshow(attention_up, cmap="magma", alpha=0.48, vmin=0, vmax=1)
        axes[row, 4].imshow(original)
        axes[row, 4].imshow(post_cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1)
        axes[row, 5].imshow(original)
        axes[row, 5].imshow(pre_cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1)
        axes[row, 6].imshow(original)
        axes[row, 6].imshow(pre_value_cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1)
        for axis in axes[row]:
            axis.axis("off")
    for axis, title in zip(axes[0], column_titles):
        axis.set_title(title, fontsize=9)
    _add_row_labels(
        fig,
        [
            f"{baseline_name}\nBaseline",
            f"{masked_name}\nMasked + Uniform",
            f"{masked_name}\nMasked + Trimap",
        ],
    )
    fig.suptitle(
        f"{Path(sample[0]).stem} | {family.replace('_', ' ').title()} family test comparison "
        f"| true label: {ds.CLASSES[label]}",
        fontsize=13,
    )
    fig.subplots_adjust(left=0.24, right=0.99, top=0.90, bottom=0.04, wspace=0.05, hspace=0.12)
    _trimap_legend(fig)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return post_cams


def _render_checkpoint_progression(
    output_path: Path,
    sample: tuple,
    family: str,
    baseline_name: str,
    masked_name: str,
    run_dir: Path,
    device: torch.device,
) -> dict[str, np.ndarray]:
    _, _, baseline_ctor, masked_ctor = MODEL_FAMILIES[family]
    transform = ds.JointTransform(IMG_SIZE, PATCH_SIZE, train=False)
    _, trimap, image_tensor, patch_mask, label = _load_sample(sample, transform)
    image_batch = image_tensor.unsqueeze(0).to(device)
    original = _denormalize(image_tensor)

    epoch_models = {}
    for epoch in EPOCHS:
        baseline = baseline_ctor().to(device)
        masked = masked_ctor().to(device)
        _load_state(
            baseline,
            run_dir / baseline_name / "checkpoints" / f"{baseline_name}_epoch_{epoch:02d}.pt",
            device,
        )
        _load_state(
            masked,
            run_dir / masked_name / "checkpoints" / f"{masked_name}_epoch_{epoch:02d}.pt",
            device,
        )
        epoch_models[epoch] = (baseline, masked)

    fig, axes = plt.subplots(3, 5, figsize=(16, 9))
    epoch20_cams = {}
    for row, condition in enumerate(CONDITIONS):
        axes[row, 0].imshow(original)
        axes[row, 0].axis("off")
        for column, epoch in enumerate(EPOCHS, start=1):
            baseline, masked = epoch_models[epoch]
            model = _model_for_condition(condition, baseline, masked)
            active_mask = _condition_inputs(condition, patch_mask, device)
            cam = generate_gradcam(
                model, image_batch, label, device, condition, active_mask, method="post_attention"
            )
            if epoch == 20:
                epoch20_cams[condition] = cam.heatmap
            axes[row, column].imshow(original)
            axes[row, column].imshow(cam.heatmap, cmap="jet", alpha=0.48, vmin=0, vmax=1)
            axes[row, column].axis("off")

    for axis, title in zip(
        axes[0],
        ("Original", *(f"Epoch {epoch}" + (" (final)" if epoch == 20 else "") for epoch in EPOCHS)),
    ):
        axis.set_title(title, fontsize=9)
    _add_row_labels(
        fig,
        [
            f"{baseline_name}\nBaseline",
            f"{masked_name}\nMasked + Uniform",
            f"{masked_name}\nMasked + Trimap",
        ],
    )
    fig.suptitle(
        f"{Path(sample[0]).stem} | {family.replace('_', ' ').title()} family "
        f"Grad-CAM checkpoint progression | target: {ds.CLASSES[label]}",
        fontsize=13,
    )
    fig.subplots_adjust(left=0.24, right=0.99, top=0.90, bottom=0.04, wspace=0.05, hspace=0.12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return epoch20_cams


def _add_row_labels(fig, labels: list[str]) -> None:
    top, bottom = 0.90, 0.04
    row_height = (top - bottom) / len(labels)
    for index, label in enumerate(labels):
        y = top - (index + 0.5) * row_height
        fig.text(
            0.012,
            y,
            label,
            ha="left",
            va="center",
            fontsize=9,
            fontweight="semibold",
        )


def generate(run_dir: Path, selection_path: Path, output_dir: Path, repo_root: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples, pairing = ds.pair_images_and_trimaps(
        str(repo_root / "data" / "raw" / "images"),
        str(repo_root / "data" / "annotations" / "trimaps"),
    )
    _, _, test_samples = ds.stratified_split(samples, 0.70, 0.15, 0.15, seed=42)
    test_by_name = {Path(sample[0]).name: sample for sample in test_samples}
    selected = json.loads(selection_path.read_text(encoding="utf-8"))["test_images"]
    if len(selected) != 5:
        raise ValueError(f"Expected five fixed test examples; found {len(selected)}.")
    if len(pairing.missing_trimap_examples):
        raise ValueError("The dataset has unpaired trimaps; refusing to generate misleading comparisons.")

    examples = []
    for item in selected:
        filename = item["filename"]
        if filename not in test_by_name:
            raise ValueError(f"Selected example is not in the held-out test split: {filename}")
        examples.append(test_by_name[filename])

    generated = []
    for index, sample in enumerate(examples, start=1):
        stem = Path(sample[0]).stem
        for family in MODEL_FAMILIES:
            baseline_name, masked_name, baseline, masked = _get_models(family, run_dir, device)
            test_path = output_dir / f"{index:02d}_{stem}_{family}_test_comparison.png"
            progression_path = output_dir / f"{index:02d}_{stem}_{family}_gradcam_progression.png"
            test_post_cams = _render_test_comparison(
                test_path, sample, family, baseline_name, masked_name, baseline, masked, device
            )
            attention_path = output_dir / f"{index:02d}_{stem}_{family}_attention_heads_6x6.png"
            _render_attention_heads(
                attention_path, sample, family, baseline_name, masked_name, baseline, masked, device
            )
            progression_post_cams = _render_checkpoint_progression(
                progression_path, sample, family, baseline_name, masked_name, run_dir, device
            )
            for condition in CONDITIONS:
                if not np.allclose(
                    test_post_cams[condition],
                    progression_post_cams[condition],
                    rtol=1e-6,
                    atol=1e-7,
                ):
                    raise RuntimeError(
                        f"Epoch-20 post-attention Grad-CAM mismatch for {Path(sample[0]).name}, "
                        f"{family}, {condition}."
                    )
            generated.extend([test_path, attention_path, progression_path])

    manifest = {
        "source_run": str(run_dir.resolve()),
        "selection_file": str(selection_path.resolve()),
        "held_out_test_examples": [Path(sample[0]).name for sample in examples],
        "images": [path.name for path in generated],
        "count": len(generated),
        "test_comparison_figures": sum("_test_comparison.png" in path.name for path in generated),
        "test_attention_head_figures": sum("_attention_heads_6x6.png" in path.name for path in generated),
        "training_progression_figures": sum("_gradcam_progression.png" in path.name for path in generated),
        "labels_in_figures": True,
        "trimap_visualization": "original categorical labels: 1=foreground, 2=background, 3=boundary",
        "patch_attention_visualization": "6x6 maps per head plus all-head average in every encoder layer; query-averaged",
        "checkpoint_epochs": list(EPOCHS),
        "checkpoint_progression_uses": "actual saved epoch checkpoints; post-attention Grad-CAM",
        "test_comparison_uses": "final epoch-20 checkpoints to match the epoch-20 progression panel",
        "gradcam_target": "ground-truth class for both test comparison and checkpoint progression",
        "gradcam_tensor_definitions": {
            "post_attention": "final normalized tokens after all attention and MLP blocks, before CNN classifier (B,36,128)",
            "pre_layer_attention": "input tokens entering the final layer's attention block (B,36,128)",
            "pre_value": "per-head value vectors immediately before attention weights multiply V (B,36,64); individual head maps are normalized then averaged",
        },
        "epoch20_post_attention_gradcam_consistency_checked": True,
        "device": str(device),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if len(generated) != 30 or any(not path.is_file() or path.stat().st_size == 0 for path in generated):
        raise RuntimeError("Figure generation did not produce all 30 non-empty images.")
    print(f"Generated and verified {len(generated)} figures in {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    generate(args.run_dir, args.selection, args.output_dir, args.repo_root)


if __name__ == "__main__":
    main()
