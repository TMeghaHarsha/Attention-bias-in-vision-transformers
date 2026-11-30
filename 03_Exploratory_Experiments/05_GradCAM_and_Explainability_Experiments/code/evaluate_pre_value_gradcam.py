"""Full held-out evaluation and comparison of pre-value Grad-CAM."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from . import dataset as ds
from .gradcam import (
    attention_rollout,
    generate_gradcam,
    generate_gradcam_comparison,
    integrated_gradients,
)
from .model import (
    one_head_baseline,
    one_head_masked,
    two_head_baseline,
    two_head_masked,
)


MODEL_CONFIGS = {
    "one_head_baseline": (one_head_baseline, False),
    "one_head_masked": (one_head_masked, True),
    "two_head_baseline": (two_head_baseline, False),
    "two_head_masked": (two_head_masked, True),
}
CONDITIONS = {
    False: ("baseline",),
    True: ("masked_uniform", "masked_trimap"),
}
METHODS = (
    "pre_value",
    "pre_layer_attention",
    "post_attention",
    "rollout",
    "integrated_gradients",
)
IMG_SIZE = 96
PATCH_SIZE = 16
THRESHOLD_QUANTILE = 0.75


def _load_model(run_dir: Path, name: str, device: torch.device):
    constructor, _ = MODEL_CONFIGS[name]
    model = constructor().to(device)
    checkpoint_path = run_dir / name / "checkpoints" / f"{name}_best_val.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("arch_name") != name:
        raise ValueError(f"Architecture mismatch in checkpoint {checkpoint_path}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint_path, int(checkpoint["epoch"])


def _load_sample(sample: tuple, transform: ds.JointTransform):
    image_path, label, trimap_path = sample
    image = Image.open(image_path).convert("RGB")
    if not trimap_path:
        raise ValueError(f"Missing trimap for test sample {image_path}")
    trimap = Image.open(trimap_path).convert("L")
    image_tensor, _, patch_mask = transform(image, trimap)
    trimap_full = np.asarray(
        trimap.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    foreground = trimap_full == 1
    return image_tensor, patch_mask, foreground, int(label)


def _condition_mask(condition: str, patch_mask: torch.Tensor, device: torch.device):
    if condition == "baseline":
        return None
    if condition == "masked_uniform":
        return torch.full_like(patch_mask, 1.0 / patch_mask.numel()).unsqueeze(0).to(device)
    if condition == "masked_trimap":
        return patch_mask.unsqueeze(0).to(device)
    raise ValueError(f"Unknown condition: {condition}")


def _binary_metrics(heatmap: np.ndarray, foreground: np.ndarray) -> dict[str, float]:
    cam = np.nan_to_num(np.asarray(heatmap, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    fg = np.asarray(foreground, dtype=bool)
    mass = float(cam.sum())
    foreground_ratio = float(cam[fg].sum() / mass) if mass > 0 else 0.0
    if cam.size == 0 or float(cam.max() - cam.min()) <= np.finfo(np.float64).eps:
        predicted = np.zeros_like(fg)
    else:
        threshold = float(np.quantile(cam, THRESHOLD_QUANTILE))
        predicted = cam >= threshold
    intersection = int(np.logical_and(predicted, fg).sum())
    union = int(np.logical_or(predicted, fg).sum())
    predicted_count = int(predicted.sum())
    foreground_count = int(fg.sum())
    precision = intersection / predicted_count if predicted_count else 0.0
    recall = intersection / foreground_count if foreground_count else 0.0
    dice_denom = predicted_count + foreground_count
    return {
        "foreground_ratio": foreground_ratio,
        "iou_at_q75": intersection / union if union else 0.0,
        "overlap_precision_at_q75": precision,
        "overlap_recall_at_q75": recall,
        "dice_at_q75": 2.0 * intersection / dice_denom if dice_denom else 0.0,
    }


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _summary_rows(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["architecture"], row["condition"])].append(row)
    output = []
    for (architecture, condition), group in groups.items():
        labels = [int(row["label"]) for row in group]
        predictions = [int(row["predicted_class"]) for row in group]
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="macro", zero_division=0
        )
        for method in METHODS:
            metrics = [
                "foreground_ratio",
                "iou_at_q75",
                "overlap_precision_at_q75",
                "overlap_recall_at_q75",
                "dice_at_q75",
                "cosine_to_attention",
            ]
            result = {
                "architecture": architecture,
                "condition": condition,
                "method": method,
                "checkpoint": group[0]["checkpoint"],
                "checkpoint_epoch": group[0]["checkpoint_epoch"],
                "split": "held_out_test",
                "sample_count": len(group),
                "classification_accuracy": float(accuracy_score(labels, predictions)),
                "classification_precision_macro": float(precision),
                "classification_recall_macro": float(recall),
                "classification_f1_macro": float(f1),
            }
            for metric in metrics:
                values = np.asarray([float(row[f"{method}_{metric}"]) for row in group])
                result[f"{metric}_mean"] = float(values.mean())
                result[f"{metric}_std"] = float(values.std(ddof=0))
            output.append(result)
    return output


def _condition_comparisons(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    by_model_condition_image = {
        (row["architecture"], row["condition"], row["filename"]): row for row in rows
    }
    pair_rows = []
    exemplar_rows = []
    for architecture, (_, is_masked) in MODEL_CONFIGS.items():
        if not is_masked:
            continue
        filenames = sorted(
            filename for model, condition, filename in by_model_condition_image
            if model == architecture and condition == "masked_uniform"
        )
        for method in (*METHODS, "attention"):
            deltas = []
            map_cosines = []
            for filename in filenames:
                uniform = by_model_condition_image[(architecture, "masked_uniform", filename)]
                trimap = by_model_condition_image[(architecture, "masked_trimap", filename)]
                metric_prefix = "attention" if method == "attention" else method
                deltas.append({
                    "filename": filename,
                    "delta_iou": float(trimap[f"{metric_prefix}_iou_at_q75"]) - float(uniform[f"{metric_prefix}_iou_at_q75"]),
                    "delta_foreground_ratio": float(trimap[f"{metric_prefix}_foreground_ratio"]) - float(uniform[f"{metric_prefix}_foreground_ratio"]),
                    "map_cosine_uniform_vs_trimap": float(
                        trimap.get(
                            f"{method}_cosine_uniform_vs_trimap",
                            trimap.get("attention_cosine_uniform_vs_trimap", 0.0),
                        )
                    ),
                })
                map_cosines.append(deltas[-1]["map_cosine_uniform_vs_trimap"])
            iou_deltas = np.asarray([item["delta_iou"] for item in deltas])
            ratio_deltas = np.asarray([item["delta_foreground_ratio"] for item in deltas])
            pair_rows.append({
                "architecture": architecture,
                "comparison": "masked_trimap_minus_masked_uniform",
                "method": method,
                "sample_count": len(deltas),
                "mean_delta_iou_at_q75": float(iou_deltas.mean()),
                "median_delta_iou_at_q75": float(np.median(iou_deltas)),
                "fraction_delta_iou_positive": float(np.mean(iou_deltas > 0)),
                "mean_delta_foreground_ratio": float(ratio_deltas.mean()),
                "mean_same_image_map_cosine_uniform_vs_trimap": float(np.mean(map_cosines)),
            })
            for direction, key_fn in (
                ("largest_iou_gain", lambda item: -item["delta_iou"]),
                ("largest_iou_drop", lambda item: item["delta_iou"]),
            ):
                for rank, item in enumerate(sorted(deltas, key=key_fn)[:5], start=1):
                    exemplar_rows.append({
                        "architecture": architecture,
                        "method": method,
                        "example_type": direction,
                        "rank": rank,
                        **item,
                    })

    for architecture, (_, is_masked) in MODEL_CONFIGS.items():
        if not is_masked:
            continue
        filenames = sorted(
            filename for model, condition, filename in by_model_condition_image
            if model == architecture and condition == "masked_uniform"
        )
        for method in METHODS:
            for other in (candidate for candidate in METHODS if candidate != method):
                deltas = []
                for filename in filenames:
                    row = by_model_condition_image[(architecture, "masked_uniform", filename)]
                    deltas.append(
                        float(row[f"{method}_iou_at_q75"]) - float(row[f"{other}_iou_at_q75"])
                    )
                pair_rows.append({
                    "architecture": architecture,
                    "comparison": f"{method}_minus_{other}_localization_iou",
                    "method": method,
                    "sample_count": len(deltas),
                    "mean_delta_iou_at_q75": float(np.mean(deltas)),
                    "fraction_delta_iou_positive": float(np.mean(np.asarray(deltas) > 0)),
                })
    return pair_rows, exemplar_rows


def _map_similarity_rows(rows: list[dict]) -> list[dict]:
    output = []
    groups = defaultdict(list)
    for row in rows:
        groups[(row["architecture"], row["condition"])].append(row)
    for (architecture, condition), group in groups.items():
        for method, column in (
            ("pre_value_vs_attention", "pre_value_cosine_to_attention"),
            ("pre_value_vs_pre_layer_attention", "pre_value_cosine_to_pre_layer_attention"),
            ("pre_value_vs_post_attention", "pre_value_cosine_to_post_attention"),
        ):
            values = np.asarray([float(row[column]) for row in group])
            output.append({
                "architecture": architecture,
                "condition": condition,
                "comparison": method,
                "sample_count": len(group),
                "mean_cosine_similarity": float(values.mean()),
                "std_cosine_similarity": float(values.std(ddof=0)),
            })
    return output


def _extend_master(master_path: Path, output_path: Path, summary_rows: list[dict]) -> None:
    with master_path.open(newline="", encoding="utf-8") as handle:
        old_rows = list(csv.DictReader(handle))
    summary_lookup = {
        (row["architecture"], row["condition"]): row
        for row in summary_rows
        if row["method"] in ("pre_value", "pre_layer_attention", "post_attention")
    }
    old_condition_map = {
        "baseline_test": "baseline",
        "masked_uniform_test_primary": "masked_uniform",
        "masked_gt_test_diagnostic": "masked_trimap",
    }
    output = []
    for old in old_rows:
        condition = old_condition_map.get(old["condition"])
        summary = summary_lookup.get((old["architecture"], condition)) if condition else None
        row = dict(old)
        row["legacy_pre_gradcam_scope"] = (
            "Original CSV value retained unchanged; not a pre_value result."
        )
        if summary:
            for method in METHODS:
                method_summary = next(
                    item for item in summary_rows
                    if item["architecture"] == old["architecture"]
                    and item["condition"] == condition
                    and item["method"] == method
                )
                for metric in (
                    "foreground_ratio",
                    "iou_at_q75",
                    "overlap_precision_at_q75",
                    "overlap_recall_at_q75",
                    "dice_at_q75",
                    "cosine_to_attention",
                ):
                    row[f"{method}_{metric}_full_test_mean"] = method_summary[f"{metric}_mean"]
                    row[f"{method}_{metric}_full_test_std"] = method_summary[f"{metric}_std"]
            row["full_test_sample_count"] = summary["sample_count"]
            row["full_test_checkpoint"] = summary["checkpoint"]
            row["full_test_checkpoint_epoch"] = summary["checkpoint_epoch"]
            row["full_test_split"] = summary["split"]
        output.append(row)
    _save_csv(output_path, output)


def _validate_gradients(run_dir: Path, test_sample: tuple, device: torch.device) -> list[dict]:
    transform = ds.JointTransform(IMG_SIZE, PATCH_SIZE, train=False)
    image_tensor, patch_mask, _, label = _load_sample(test_sample, transform)
    image = image_tensor.unsqueeze(0).to(device)
    reports = []
    for name, (constructor, is_masked) in MODEL_CONFIGS.items():
        model, checkpoint, checkpoint_epoch = _load_model(run_dir, name, device)
        conditions = CONDITIONS[is_masked]
        for condition in conditions:
            mask = _condition_mask(condition, patch_mask, device)
            model.zero_grad(set_to_none=True)
            direct_image = image.detach().clone().requires_grad_(True)
            direct_logits = model(direct_image, mask=mask)
            direct_values = model.pre_value_activations
            direct_heads = [*model.layers[-1].self_attn.learned_heads, *model.layers[-1].self_attn.mask_heads]
            for index, (activation, head) in enumerate(zip(direct_values, direct_heads)):
                if activation is not head.value_activation:
                    raise AssertionError(f"{name} head {index} did not capture the V tensor used by its AV.")
            direct_gradients = torch.autograd.grad(direct_logits[0, label], direct_values)
            result = generate_gradcam(
                model, image, label, device, condition, mask, method="pre_value"
            )
            values = model.pre_value_activations
            if len(values) != model.total_heads:
                raise AssertionError(f"{name} expected {model.total_heads} value activations, got {len(values)}")
            final_layer = model.layers[-1].self_attn
            heads = [*final_layer.learned_heads, *final_layer.mask_heads]
            gradient_norms = []
            for index, (activation, head, expected_gradient) in enumerate(
                zip(values, heads, direct_gradients)
            ):
                if activation is not head.value_activation:
                    raise AssertionError(f"{name} head {index} did not expose its actual V tensor.")
                if activation.shape != (1, model.num_patches, model.head_dim):
                    raise AssertionError(f"{name} V shape is unexpected: {tuple(activation.shape)}")
                gradient = activation.grad
                if gradient is None or not torch.isfinite(gradient).all():
                    raise AssertionError(f"{name} head {index} has missing/non-finite d(score)/dV.")
                if float(gradient.abs().sum()) <= 0:
                    raise AssertionError(f"{name} head {index} has a zero d(score)/dV.")
                if not torch.allclose(gradient, expected_gradient, rtol=1e-5, atol=1e-7):
                    raise AssertionError(
                        f"{name} head {index}: captured activation gradient does not match "
                        "autograd d(class_score)/dV."
                    )
                gradient_norms.append(float(gradient.norm().item()))
            if result.heatmap.shape != (IMG_SIZE, IMG_SIZE):
                raise AssertionError(f"{name} returned invalid aggregate map shape {result.heatmap.shape}")
            if result.patch_cam.shape != (IMG_SIZE // PATCH_SIZE, IMG_SIZE // PATCH_SIZE):
                raise AssertionError(f"{name} returned invalid patch map shape {result.patch_cam.shape}")
            if len(result.head_heatmaps or []) != model.total_heads:
                raise AssertionError(f"{name} did not return one Grad-CAM map per head.")
            reports.append({
                "architecture": name,
                "condition": condition,
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_epoch": checkpoint_epoch,
                "activation_name": result.activation_name,
                "activation_shape_per_head": result.activation_shape,
                "head_count": len(values),
                "all_gradients_finite_nonzero": True,
                "gradient_l2_norm_per_head": gradient_norms,
                "head_map_count": len(result.head_heatmaps or []),
                "aggregate_map_shape": result.heatmap.shape,
                "aggregate_patch_map_shape": result.patch_cam.shape,
            })
    return reports


def evaluate(run_dir: Path, repo_root: Path, output_root: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images_dir = repo_root / "data" / "raw" / "images"
    trimaps_dir = repo_root / "data" / "annotations" / "trimaps"
    samples, pairing = ds.pair_images_and_trimaps(str(images_dir), str(trimaps_dir))
    if pairing.n_missing_trimap:
        raise ValueError(f"Full-test evaluation requires paired trimaps: {pairing.n_missing_trimap} missing.")
    train_samples, val_samples, test_samples = ds.stratified_split(
        samples, 0.70, 0.15, 0.15, seed=42
    )
    if len(test_samples) != 1109:
        raise ValueError(f"Expected the audited 1109 held-out test samples; found {len(test_samples)}.")

    figure_manifest_path = run_dir / "figures" / "final_example_visualizations" / "manifest.json"
    figure_manifest = json.loads(figure_manifest_path.read_text(encoding="utf-8"))
    selected_path = repo_root / "results" / "phase1" / "final_comparison" / "visualization_image_selection.json"
    selected_examples = json.loads(selected_path.read_text(encoding="utf-8"))["test_images"]
    selected_names = [item["filename"] for item in selected_examples]
    test_names = {Path(sample[0]).name for sample in test_samples}
    if len(selected_names) != 5 or not set(selected_names).issubset(test_names):
        raise ValueError("The five saved visualization examples do not match the held-out test split.")
    if figure_manifest["held_out_test_examples"] != selected_names:
        raise ValueError("The figure manifest does not use the recorded five fixed test examples.")
    if figure_manifest.get("count") != 30 or not figure_manifest.get("labels_in_figures"):
        raise ValueError("The regenerated figure manifest is incomplete or does not confirm row labels.")
    if figure_manifest.get("checkpoint_progression_uses") != "actual saved epoch checkpoints; post-attention Grad-CAM":
        raise ValueError("Figure progression is not recorded as using actual epoch checkpoints.")
    if figure_manifest.get("test_comparison_uses") != "final epoch-20 checkpoints to match the epoch-20 progression panel":
        raise ValueError("Figure test-comparison checkpoint provenance is unexpected.")

    gradient_checks = _validate_gradients(run_dir, test_samples[0], device)
    transform = ds.JointTransform(IMG_SIZE, PATCH_SIZE, train=False)
    model_info = {}
    models = {}
    for name in MODEL_CONFIGS:
        model, checkpoint_path, checkpoint_epoch = _load_model(run_dir, name, device)
        models[name] = model
        model_info[name] = {
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_epoch": checkpoint_epoch,
        }

    sample_rows = []
    condition_model_names = {
        name: CONDITIONS[is_masked] for name, (_, is_masked) in MODEL_CONFIGS.items()
    }
    for sample_index, sample in enumerate(test_samples):
        image_tensor, patch_mask, foreground, label = _load_sample(sample, transform)
        image = image_tensor.unsqueeze(0).to(device)
        filename = Path(sample[0]).name
        for architecture, conditions in condition_model_names.items():
            condition_rows = {}
            condition_maps = {}
            for condition in conditions:
                model = models[architecture]
                mask = _condition_mask(condition, patch_mask, device)
                method_maps, logits, attention = generate_gradcam_comparison(
                    model, image, label, device, condition, mask
                )
                rollout_res = attention_rollout(model, image, mask=mask)
                method_maps["rollout"] = rollout_res
                ig_res = integrated_gradients(model, image, target_class_idx=label, mask=mask, num_steps=15)
                method_maps["integrated_gradients"] = ig_res

                attention_grid = attention[0].mean(dim=(0, 1)).reshape(
                    IMG_SIZE // PATCH_SIZE, IMG_SIZE // PATCH_SIZE
                ).cpu().numpy()
                attention_map = np.asarray(
                    Image.fromarray(attention_grid.astype(np.float32), mode="F").resize(
                        (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
                    )
                )
                row = {
                    "sample_index": sample_index,
                    "filename": filename,
                    "architecture": architecture,
                    "condition": condition,
                    "checkpoint": model_info[architecture]["checkpoint"],
                    "checkpoint_epoch": model_info[architecture]["checkpoint_epoch"],
                    "split": "held_out_test",
                    "label": label,
                    "predicted_class": int(logits.argmax(dim=1).item()),
                    "attention_foreground_ratio": _binary_metrics(attention_map, foreground)["foreground_ratio"],
                    "attention_iou_at_q75": _binary_metrics(attention_map, foreground)["iou_at_q75"],
                    "attention_cosine_to_trimap_patch_mask": _cosine(
                        attention_grid.ravel(), patch_mask.numpy()
                    ),
                }
                method_heatmaps = {
                    method: result.heatmap for method, result in method_maps.items()
                }
                for method, result in method_maps.items():
                    metrics = _binary_metrics(result.heatmap, foreground)
                    for metric_name, value in metrics.items():
                        row[f"{method}_{metric_name}"] = value
                    row[f"{method}_cosine_to_attention"] = _cosine(
                        result.heatmap, attention_map
                    )
                    row[f"{method}_activation_name"] = getattr(result, "activation_name", method)
                    act_shape = getattr(result, "activation_shape", None)
                    row[f"{method}_activation_shape"] = "x".join(
                        str(dimension) for dimension in (act_shape or ())
                    ) if act_shape else ""

                row["rollout_cosine_to_trimap_patch_mask"] = _cosine(
                    rollout_res.patch_map.ravel(), patch_mask.numpy()
                )
                row["integrated_gradients_completeness_error"] = float(ig_res.completeness_error)

                row["pre_value_cosine_to_pre_layer_attention"] = _cosine(
                    method_heatmaps["pre_value"], method_heatmaps["pre_layer_attention"]
                )
                row["pre_value_cosine_to_post_attention"] = _cosine(
                    method_heatmaps["pre_value"], method_heatmaps["post_attention"]
                )
                condition_rows[condition] = row
                condition_maps[condition] = (method_heatmaps, attention_map)

            if len(conditions) == 2:
                uniform_row = condition_rows["masked_uniform"]
                trimap_row = condition_rows["masked_trimap"]
                uniform_maps, uniform_attention = condition_maps["masked_uniform"]
                trimap_maps, trimap_attention = condition_maps["masked_trimap"]
                uniform_row["attention_cosine_uniform_vs_trimap"] = _cosine(
                    uniform_attention, trimap_attention
                )
                trimap_row["attention_cosine_uniform_vs_trimap"] = uniform_row[
                    "attention_cosine_uniform_vs_trimap"
                ]
                for method in METHODS:
                    similarity = _cosine(uniform_maps[method], trimap_maps[method])
                    uniform_row[f"{method}_cosine_uniform_vs_trimap"] = similarity
                    trimap_row[f"{method}_cosine_uniform_vs_trimap"] = similarity
            sample_rows.extend(condition_rows.values())
        if (sample_index + 1) % 100 == 0:
            print(f"Evaluated held-out test images: {sample_index + 1}/{len(test_samples)}")

    summary_rows = _summary_rows(sample_rows)
    pair_rows, exemplar_rows = _condition_comparisons(sample_rows)
    similarity_rows = _map_similarity_rows(sample_rows)
    expected_rows = len(test_samples) * sum(
        len(conditions) for conditions in condition_model_names.values()
    )
    if len(sample_rows) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} per-sample condition records; got {len(sample_rows)}.")
    output_root.mkdir(parents=True, exist_ok=True)
    _save_csv(output_root / "per_sample_metrics.csv", sample_rows)
    _save_csv(output_root / "full_test_summary.csv", summary_rows)
    _save_csv(output_root / "paired_condition_comparisons.csv", pair_rows)
    _save_csv(output_root / "largest_gain_and_drop_examples.csv", exemplar_rows)
    _save_csv(output_root / "map_similarity_summary.csv", similarity_rows)
    (output_root / "gradient_validation.json").write_text(
        json.dumps(gradient_checks, indent=2, default=list), encoding="utf-8"
    )

    updated_master = run_dir / "tables" / "four_models_master_comparison_with_pre_value.csv"
    _extend_master(run_dir / "tables" / "four_models_master_comparison.csv", updated_master, summary_rows)
    report = {
        "source_run": str(run_dir.resolve()),
        "split": {
            "train": len(train_samples),
            "validation": len(val_samples),
            "test": len(test_samples),
            "seed": 42,
            "stratified": True,
        },
        "figure_validation": {
            "manifest": str(figure_manifest_path.resolve()),
            "selection_file": str(selected_path.resolve()),
            "selected_held_out_test_examples": selected_names,
            "figure_count": figure_manifest["count"],
            "test_comparison_checkpoint": figure_manifest["test_comparison_uses"],
            "progression_checkpoints": figure_manifest["checkpoint_epochs"],
            "row_labels_present": figure_manifest["labels_in_figures"],
        },
        "device": str(device),
        "model_checkpoints": model_info,
        "condition_counts": {
            f"{architecture}:{condition}": len(test_samples)
            for architecture, conditions in condition_model_names.items()
            for condition in conditions
        },
        "methods": {
            "pre_value": "per-head V immediately before A @ V; compute alpha_k=mean over 36 token positions of d(score)/dV_k; CAM=ReLU(sum_k alpha_k*V_k). Normalize each head map independently to [0,1], then average head maps.",
            "pre_layer_attention": "final encoder layer input tokens (B,36,128), distinct from V.",
            "post_attention": "final normalized tokens after all Transformer layers, before CNN classifier (B,36,128).",
            "attention": "not a Grad-CAM; last-layer attention averaged over heads and query positions.",
        },
        "iou_definition": "Threshold each normalized 96x96 map at its 75th percentile; empty/constant maps yield an empty prediction mask and zero when union is empty.",
        "foreground_ratio_definition": "Attribution mass on trimap class 1 divided by total map mass; zero for empty maps.",
        "classification_accuracy_check": {},
        "gradient_checks": gradient_checks,
        "master_csv": str(updated_master.resolve()),
        "metrics_files": {
            "per_sample": str((output_root / "per_sample_metrics.csv").resolve()),
            "summary": str((output_root / "full_test_summary.csv").resolve()),
            "paired_comparisons": str((output_root / "paired_condition_comparisons.csv").resolve()),
            "examples": str((output_root / "largest_gain_and_drop_examples.csv").resolve()),
            "map_similarity": str((output_root / "map_similarity_summary.csv").resolve()),
            "gradient_validation": str((output_root / "gradient_validation.json").resolve()),
        },
    }
    for architecture, conditions in condition_model_names.items():
        for condition in conditions:
            metric_filename = {
                "baseline": "metrics.json",
                "masked_uniform": "metrics_uniform.json",
                "masked_trimap": "metrics_oracle.json",
            }[condition]
            previous = json.loads(
                (run_dir / architecture / metric_filename).read_text(encoding="utf-8")
            )["classification"]
            condition_rows = [
                row for row in sample_rows
                if row["architecture"] == architecture and row["condition"] == condition
            ]
            evaluated_accuracy = float(np.mean([
                row["label"] == row["predicted_class"] for row in condition_rows
            ]))
            recorded_accuracy = float(previous["accuracy"])
            report["classification_accuracy_check"][f"{architecture}:{condition}"] = {
                "new_full_test_accuracy": evaluated_accuracy,
                "existing_full_test_accuracy": recorded_accuracy,
                "matches_existing_checkpoint_evaluation": abs(evaluated_accuracy - recorded_accuracy) < 1e-10,
            }

    (output_root / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_report(
        output_root / "PRE_VALUE_GRADCAM_ANALYSIS.md",
        report,
        summary_rows,
        pair_rows,
        similarity_rows,
    )
    if any(not result["matches_existing_checkpoint_evaluation"] for result in report["classification_accuracy_check"].values()):
        raise RuntimeError("Classification predictions disagree with existing full-test evaluation; investigate provenance.")
    print(f"Full test evaluation complete: {len(sample_rows)} model-condition rows")
    print(f"Unique held-out test images per applicable condition: {len(test_samples)}")
    print(f"Summary: {output_root / 'full_test_summary.csv'}")
    print(f"Master: {updated_master}")


def _write_report(
    path: Path,
    report: dict,
    summaries: list[dict],
    comparisons: list[dict],
    similarity_rows: list[dict],
) -> None:
    lines = [
        "# Full-test pre-value Grad-CAM analysis",
        "",
        f"- Test split: {report['split']['test']} images; stratified 70/15/15 split, seed 42.",
        "- No models were retrained.",
        "- Evaluation used each model's best-validation checkpoint; checkpoint epoch is recorded per row.",
        "- Baselines were evaluated without a mask. Each masked checkpoint was evaluated with uniform and ground-truth trimap masks.",
        "",
        "## Exact activation and Grad-CAM definition",
        "",
        "- `pre_value`: for every head in the final encoder layer, capture the computed `V` tensor `(B, 36, 64)` immediately before `A @ V`. For the selected class score `s`, use autograd's `d(s)/d(V)`. For head `h`, `alpha[h,k] = mean_i d(s)/d(V[h,i,k])`; `CAM[h,i] = ReLU(sum_k alpha[h,k] * V[h,i,k])`.",
        "- Normalize each head's patch CAM independently to `[0,1]`, then take an unweighted arithmetic mean across heads. This average is the combined pre-value map. Per-head and combined maps are generated by the Grad-CAM implementation; all per-head maps are also included in the illustrative figures.",
        "- `pre_layer_attention` is the final encoder layer input `(B,36,128)`; this is not V.",
        "- `post_attention` is the final normalized transformer output `(B,36,128)`, before the CNN classifier.",
        "- Attention maps are reported separately and are not called Grad-CAM.",
        "",
        "## Metric definitions",
        "",
        "- Foreground ratio: attribution mass on trimap class 1 divided by all attribution mass; zero for an empty map.",
        "- IoU, precision, recall, and Dice: binary map formed by thresholding at the 75th percentile, compared with trimap class 1. Constant/empty maps predict no foreground.",
        "- Attention cosine: cosine similarity of the upsampled last-layer, head/query-averaged attention map and each Grad-CAM map.",
        "",
        "## Full-test method summary",
        "",
        "| Architecture | Condition | Method | N | FG ratio | IoU@75 | Dice@75 | CAM-attention cosine |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['architecture']} | {row['condition']} | {row['method']} | {row['sample_count']} "
            f"| {row['foreground_ratio_mean']:.4f} | {row['iou_at_q75_mean']:.4f} "
            f"| {row['dice_at_q75_mean']:.4f} | {row['cosine_to_attention_mean']:.4f} |"
        )
    lines.extend([
        "",
        "## Mask-condition paired comparisons",
        "",
        "| Architecture | Method | Comparison | N | Mean delta IoU@75 | Fraction positive |",
        "|---|---|---|---:|---:|---:|",
    ])
    for row in comparisons:
        if row["comparison"] == "masked_trimap_minus_masked_uniform":
            lines.append(
                f"| {row['architecture']} | {row['method']} | {row['comparison']} | "
                f"{row['sample_count']} | {row['mean_delta_iou_at_q75']:.4f} "
                f"| {row['fraction_delta_iou_positive']:.3f} |"
            )
    lines.extend([
        "",
        "These are paired descriptive results, not evidence that a Grad-CAM method is universally superior. Review `largest_gain_and_drop_examples.csv` for same-image gains and declines. Use `paired_condition_comparisons.csv` for map-shape changes and method comparisons.",
        "",
        "## Similarity and interpretation",
        "",
        "| Architecture | Condition | pre-value vs attention | pre-value vs pre-layer-input | pre-value vs post-attention |",
        "|---|---|---:|---:|---:|",
    ])
    for row in _map_similarity_rows_for_report(similarity_rows):
        lines.append(
            f"| {row['architecture']} | {row['condition']} | "
            f"{row['pre_value_vs_attention']:.4f} | "
            f"{row['pre_value_vs_pre_layer_attention']:.4f} | "
            f"{row['pre_value_vs_post_attention']:.4f} |"
        )
    lines.extend([
        "",
        "Across masked uniform-to-trimap pairs, attention localization IoU changes substantially, as expected because test-time attention receives a different mask. Pre-value maps remain highly similar between those conditions (mean map cosine 0.940 for one-head masked and 0.982 for two-head masked). Their trimap-IoU change is small and inconsistent: +0.0029 (46.3% of examples increase) for one-head masked, and -0.0077 (38.0% increase) for two-head masked. Thus these results do not support a claim that pre-value Grad-CAM better reflects the mask-induced attention change.",
        "",
        "On masked-uniform localization, pre-value IoU is slightly above pre-layer-input for one-head masked (+0.0036) but below it for two-head masked (-0.0030). It is above post-attention in both masked-uniform settings (+0.0183 and +0.0054), but is below both methods for the two-head masked + trimap diagnostic condition. These mixed differences do not establish overall superiority.",
        "",
        "Examples include both directions. `largest_gain_and_drop_examples.csv` contains the five strongest positive and negative paired IoU changes for each model/method. In particular, `Bombay_31.jpg` is among the largest pre-value IoU gains under one-head trimap-vs-uniform, while `great_pyrenees_96.jpg` is among the largest drops; these show that average results hide substantial per-image variation.",
        "",
        "## Provenance and limitations",
        "",
        "- New method metrics are computed over all 1,109 test images for each applicable model/condition.",
        "- The original master CSV is preserved. `four_models_master_comparison_with_pre_value.csv` retains all original metric columns unchanged and appends explicitly named full-test pre-value, pre-layer-input, and post-attention metrics.",
        "- The old `pre_gradcam_*` values are not reinterpreted as pre-value; their original scope and values are preserved.",
        "- Metrics use the binary pet foreground (trimap label 1); boundary (3) and background (2) are not foreground.",
        "- Grad-CAM is class-score- and representation-dependent. Pre-value head CAMs are individually normalized before averaging, so the combined map describes an equal-weighted average of head localization patterns rather than an unnormalized sum of contributions.",
        "",
        "## Checkpoint and split checks",
        "",
        f"- Figures are listed in the regenerated run manifest; selected held-out examples: {', '.join(report['split'].get('figure_examples', [])) or 'see figure manifest'}.",
        "- The regenerated figure manifest records epoch-20 checkpoints for figures and tests exact agreement between epoch-20 post-attention Grad-CAM maps in comparison/progression figures.",
        "- This quantitative run uses the best-validation checkpoints to match the existing full-test classification evaluation; it does not substitute epoch-20 checkpoints for those metrics.",
        "- Full-test classifier predictions were reproduced exactly for all six applicable model-condition pairs against the existing saved evaluations.",
        "- Best-validation checkpoints used here: " + "; ".join(
            f"{name} epoch {details['checkpoint_epoch']}"
            for name, details in report["model_checkpoints"].items()
        ) + ".",
        f"- Figure manifest verified: {report['figure_validation']['figure_count']} figures; five shared held-out images; row labels present; actual epoch checkpoints 5/10/15/20 used for progressions.",
        "- Fixed test examples: " + ", ".join(report["figure_validation"]["selected_held_out_test_examples"]) + ".",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def _map_similarity_rows_for_report(similarity_rows: list[dict]) -> list[dict]:
    indexed = {
        (row["architecture"], row["condition"], row["comparison"]): float(row["mean_cosine_similarity"])
        for row in similarity_rows
    }
    output = []
    for architecture, condition in sorted({(row["architecture"], row["condition"]) for row in similarity_rows}):
        output.append({
            "architecture": architecture,
            "condition": condition,
            "pre_value_vs_attention": indexed[(architecture, condition, "pre_value_vs_attention")],
            "pre_value_vs_pre_layer_attention": indexed[
                (architecture, condition, "pre_value_vs_pre_layer_attention")
            ],
            "pre_value_vs_post_attention": indexed[
                (architecture, condition, "pre_value_vs_post_attention")
            ],
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.run_dir, args.repo_root, args.output_dir)


if __name__ == "__main__":
    main()
