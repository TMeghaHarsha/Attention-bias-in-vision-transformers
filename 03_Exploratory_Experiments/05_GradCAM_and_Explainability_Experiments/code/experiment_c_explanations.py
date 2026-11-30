"""Experiment C explanation/localization and deletion-insertion evaluator.

Preflight is the default and never creates directories. Actual validation/test
evaluation requires ``--execute`` after Stage 2 has created the approved output
root and remedy checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import dataset as ds
from . import experiment_a_matrix_alignment as exp
from . import train_experiment_b as train
from .gradcam import attention_rollout, generate_gradcam_comparison, integrated_gradients
from .run_experiment_b_remedies import (
    FROZEN_INPUT_ROOT,
    OUTPUT_ROOT,
    PLAN_PATH,
    REPO_ROOT,
    assert_safe_output,
)


METHODS = (
    "learned_attention",
    "attention_rollout",
    "pre_value_gradcam",
    "post_attention_gradcam",
    "integrated_gradients_positive",
    "integrated_gradients_absolute",
)
FAITHFULNESS_METHODS = (
    "learned_attention",
    "attention_rollout",
    "pre_value_gradcam",
    "post_attention_gradcam",
    "integrated_gradients_positive",
    "random_control",
)
DEVICE = torch.device("cpu")
BOOTSTRAP_SEED = 2718
BOOTSTRAP_REPLICATES = 2000
PATCH_SIZE = 16
GRID = 6
IMAGE_SIZE = GRID * PATCH_SIZE


def protocol() -> dict[str, Any]:
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def validate_protocol(plan: dict[str, Any]) -> None:
    if Path(plan["frozen_input_root"]).resolve() != FROZEN_INPUT_ROOT.resolve():
        raise RuntimeError("Protocol frozen input root changed")
    if Path(plan["required_output_root"]).resolve() != OUTPUT_ROOT.resolve():
        raise RuntimeError("Protocol output root changed")
    if len(plan["evaluation_cells"]) != 27:
        raise RuntimeError(f"Expected 27 planned cells, found {len(plan['evaluation_cells'])}")
    if len(plan["explanation_test_ids"]) != 100 or len(set(plan["explanation_test_ids"])) != 100:
        raise RuntimeError("Expected 100 unique fixed explanation test IDs")
    if len(plan["validation_explanation_ids"]) != 40:
        raise RuntimeError("Expected 40 fixed validation IDs")
    for cell in plan["evaluation_cells"]:
        if tuple(cell["localization_methods"]) != METHODS:
            raise RuntimeError(f"Localization method mismatch in {cell['cell_id']}")
        if tuple(cell["faithfulness_methods"]) != FAITHFULNESS_METHODS:
            raise RuntimeError(f"Faithfulness method mismatch in {cell['cell_id']}")
        checkpoint = Path(cell["checkpoint_path"]).resolve()
        if not checkpoint.is_relative_to(FROZEN_INPUT_ROOT.resolve()) and not checkpoint.is_relative_to(OUTPUT_ROOT.resolve()):
            raise RuntimeError(f"Checkpoint path is outside approved roots: {checkpoint}")
    if not plan["threshold_rule"]["validation_only"]:
        raise RuntimeError("Classification threshold selection must be validation-only")
    if "validation" not in plan["localization_threshold_rule"].lower():
        raise RuntimeError("Localization threshold selection must use validation data")
    if "test" not in " ".join(plan["test_leakage_controls"]).lower():
        raise RuntimeError("Test leakage safeguards are missing from the protocol")


def cell_output_paths(cell_id: str) -> dict[str, Path]:
    base = OUTPUT_ROOT
    return {
        "maps": base / "predictions/explanations" / f"{cell_id}.npz",
        "thresholds": base / "predictions/explanations" / f"{cell_id}_thresholds.json",
        "localization": base / "tables/explanations" / f"{cell_id}_localization.csv",
        "completeness": base / "tables/explanations" / f"{cell_id}_completeness.csv",
        "faithfulness": base / "tables/faithfulness" / f"{cell_id}_metrics.csv",
        "curves": base / "tables/faithfulness" / f"{cell_id}_curves.csv",
    }


def aggregate_output_paths() -> list[Path]:
    return [
        OUTPUT_ROOT / "tables/explanations/per_seed_summary.csv",
        OUTPUT_ROOT / "tables/explanations/across_seed_summary.csv",
        OUTPUT_ROOT / "tables/explanations/paired_image_bootstrap.csv",
        OUTPUT_ROOT / "tables/faithfulness/per_image_curves.csv",
        OUTPUT_ROOT / "tables/faithfulness/per_seed_summary.csv",
        OUTPUT_ROOT / "tables/faithfulness/across_seed_summary.csv",
        OUTPUT_ROOT / "tables/faithfulness/paired_image_bootstrap.csv",
    ]


def planned_outputs(plan: dict[str, Any]) -> list[Path]:
    paths = aggregate_output_paths()
    for cell in plan["evaluation_cells"]:
        paths.extend(cell_output_paths(cell["cell_id"]).values())
    return [assert_safe_output(path) for path in paths]


def preflight() -> tuple[dict[str, Any], list[Path]]:
    plan = protocol()
    validate_protocol(plan)
    if not OUTPUT_ROOT.is_dir():
        raise FileNotFoundError(
            "Experiment C output root must already exist from the approved Stage 2 training run; "
            f"this evaluator will not create it: {OUTPUT_ROOT}"
        )
    frozen_split = FROZEN_INPUT_ROOT / "config/experiment_b_split_ids.json"
    output_split = OUTPUT_ROOT / "config/experiment_b_split_ids.json"
    for path in (frozen_split, output_split):
        if not path.is_file():
            raise FileNotFoundError(path)
    if frozen_split.read_bytes() != output_split.read_bytes():
        raise RuntimeError("Experiment C split copy differs from the frozen split")
    split = json.loads(frozen_split.read_text(encoding="utf-8"))
    if not set(plan["explanation_test_ids"]).issubset(set(split["test"])):
        raise RuntimeError("Explanation test IDs are not in the frozen test split")
    if not set(plan["validation_explanation_ids"]).issubset(set(split["validation"])):
        raise RuntimeError("Explanation validation IDs are not in the frozen validation split")
    for cell in plan["evaluation_cells"]:
        checkpoint = Path(cell["checkpoint_path"])
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {cell['cell_id']}: {checkpoint}")
        if checkpoint.resolve().is_relative_to(FROZEN_INPUT_ROOT.resolve()):
            relative = str(checkpoint.resolve().relative_to(FROZEN_INPUT_ROOT.resolve())).replace("/", "\\")
            provenance_path = FROZEN_INPUT_ROOT / "config/checkpoint_provenance.json"
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            entry = next((item for item in provenance["checkpoints"] if item["path"].replace("/", "\\") == relative), None)
            if entry is None:
                raise RuntimeError(f"Frozen checkpoint lacks provenance: {relative}")
            if checkpoint.stat().st_size != int(entry["bytes"]):
                raise RuntimeError(f"Frozen checkpoint size changed: {checkpoint}")
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Frozen checkpoint hash changed: {checkpoint}")
        for output in cell_output_paths(cell["cell_id"]).values():
            safe = assert_safe_output(output)
            if safe.exists():
                raise FileExistsError(f"Refusing to overwrite existing Experiment C artifact: {safe}")
    outputs = planned_outputs(plan)
    for path in aggregate_output_paths():
        safe = assert_safe_output(path)
        if safe.exists():
            raise FileExistsError(f"Refusing to overwrite existing aggregate: {safe}")
    return plan, outputs


def normalize_map(array: np.ndarray) -> np.ndarray:
    value = np.nan_to_num(np.asarray(array, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(value.min())
    hi = float(value.max())
    if hi <= lo:
        return np.zeros_like(value, dtype=np.float32)
    return ((value - lo) / (hi - lo)).astype(np.float32, copy=False)


def ground_truth_target(label: int) -> int:
    """Attribution target is fixed to the known Cat=0/Dog=1 label."""
    if label not in (0, 1):
        raise ValueError(f"Unexpected target label: {label}")
    return int(label)


def validate_preprocessed_sample(image: torch.Tensor, mask: torch.Tensor, foreground: np.ndarray) -> None:
    if tuple(image.shape) != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected 96x96 RGB tensor, got {tuple(image.shape)}")
    if not torch.isfinite(image).all():
        raise ValueError("Preprocessed image contains non-finite values")
    if tuple(mask.shape) != (GRID * GRID,) or not torch.isfinite(mask).all():
        raise ValueError("Expected a finite 36-patch foreground distribution")
    if not torch.isclose(mask.sum(), torch.tensor(1.0, dtype=mask.dtype), atol=1e-5):
        raise ValueError("Foreground occupancy distribution must sum to one")
    if tuple(foreground.shape) != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected 96x96 foreground target, got {tuple(foreground.shape)}")


def condition_mask(condition: str, trimap_distribution: torch.Tensor) -> torch.Tensor | None:
    if condition == "ordinary":
        return None
    if condition == "uniform":
        return torch.full_like(trimap_distribution, 1.0 / (GRID * GRID))
    if condition == "trimap":
        return trimap_distribution.clone()
    raise ValueError(f"Unknown inference condition: {condition}")


def safe_localization_metrics(heat: np.ndarray, foreground: np.ndarray, threshold: float) -> dict[str, float]:
    h = normalize_map(heat)
    gt = np.asarray(foreground, dtype=bool)
    pred = h >= threshold
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    union = tp + fp + fn
    total_positive = float(h.sum())
    return {
        "iou": float(tp / union) if union else 0.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "dice": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "foreground_mass": float(h[gt].sum() / total_positive) if total_positive else 0.0,
        "background_mass": float(h[~gt].sum() / total_positive) if total_positive else 0.0,
    }


def fit_localization_thresholds(
    rows: list[dict[str, Any]], source_split: str, thresholds: np.ndarray | None = None
) -> tuple[dict[str, float], dict[str, float]]:
    """Fit map thresholds from validation rows only; rejects test input explicitly."""
    if source_split != "validation":
        raise ValueError("Localization thresholds may be selected from validation data only")
    if not rows:
        raise ValueError("Cannot fit localization thresholds on an empty validation subset")
    candidates = np.asarray(thresholds if thresholds is not None else np.linspace(0.05, 0.95, 19))
    methods = tuple(rows[0]["maps"].keys())
    selected: dict[str, float] = {}
    scores: dict[str, float] = {}
    for method in methods:
        best_score = -1.0
        best_threshold = float(candidates[0])
        for threshold in candidates:
            score = float(
                np.mean(
                    [safe_localization_metrics(row["maps"][method], row["foreground"], float(threshold))["iou"]
                     for row in rows]
                )
            )
            # Strict greater-than means exact ties choose the lower grid threshold deterministically.
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        selected[method] = best_threshold
        scores[method] = best_score
    return selected, scores


def patch_order(heat: np.ndarray) -> np.ndarray:
    """Rank 6x6 patches by descending mean map attribution, stable on ties."""
    h = torch.as_tensor(normalize_map(heat), dtype=torch.float32).reshape(1, 1, IMAGE_SIZE, IMAGE_SIZE)
    patch_scores = F.adaptive_avg_pool2d(h, (GRID, GRID))[0, 0].cpu().numpy().reshape(-1)
    return np.argsort(-patch_scores, kind="stable")


def random_patch_order(sample_id: str) -> np.ndarray:
    seed = BOOTSTRAP_SEED + sum(ord(char) for char in sample_id)
    return np.random.default_rng(seed).permutation(GRID * GRID)


def patch_counts() -> np.ndarray:
    return np.asarray([round(step * GRID * GRID / 10) for step in range(11)], dtype=np.int64)


def perturbation_batches(image: torch.Tensor, order: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Build deletion and insertion batches; zero is the normalized-input baseline."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if tuple(image.shape) != (1, 3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected normalized image shape (1,3,96,96), got {tuple(image.shape)}")
    if sorted(np.asarray(order).tolist()) != list(range(GRID * GRID)):
        raise ValueError("Patch order must be a permutation of all 36 patch indices")
    counts = patch_counts()
    deleted = image.repeat(len(counts), 1, 1, 1)
    inserted = torch.zeros_like(deleted)
    for row_index, count in enumerate(counts):
        for patch_index in order[:count]:
            patch_y, patch_x = divmod(int(patch_index), GRID)
            ys = slice(patch_y * PATCH_SIZE, (patch_y + 1) * PATCH_SIZE)
            xs = slice(patch_x * PATCH_SIZE, (patch_x + 1) * PATCH_SIZE)
            deleted[row_index, :, ys, xs] = 0.0
            inserted[row_index, :, ys, xs] = image[0, :, ys, xs]
    return deleted, inserted, counts


def fixed_condition_masks(condition: str, trimap_distribution: torch.Tensor, n: int) -> torch.Tensor | None:
    mask = condition_mask(condition, trimap_distribution)
    if mask is None:
        return None
    return mask.repeat(n, 1)


def row_for_cell(run: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    return {
        "cell_id": cell["cell_id"],
        "run_name": run["run_name"],
        "architecture": run["architecture"],
        "remedy": run["remedy"],
        "seed": int(run["seed"]),
        "condition": cell["inference_condition"],
        "checkpoint_path": cell["checkpoint_path"],
    }


def make_attributions(
    model,
    image: torch.Tensor,
    trimap_distribution: torch.Tensor,
    label: int,
    condition: str,
    masked: bool,
) -> tuple[dict[str, np.ndarray], dict[str, Any], int, float]:
    target = ground_truth_target(label)
    used_mask = condition_mask(condition, trimap_distribution)
    with torch.no_grad():
        if masked:
            logits, _ = model(image, mask=used_mask, return_attn=True)
        else:
            logits, _ = model(image, return_attn=True)
        attn = torch.stack(model.layer_attention_maps, dim=1)  # B,L,H,Q,K
        learned = attn[:, :, :2] if masked else attn
        patch_attention = learned.mean(dim=(1, 2, 3))[0].reshape(GRID, GRID)
        patch_attention = F.interpolate(
            patch_attention[None, None], size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()

    rollout = attention_rollout(
        model,
        image,
        mask=used_mask,
        learned_only=masked,
    )
    gradcam, _, _ = generate_gradcam_comparison(
        model, image, target, DEVICE, condition, mask=used_mask
    )
    ig = integrated_gradients(model, image, target, mask=used_mask, num_steps=15)
    maps = {
        "learned_attention": normalize_map(patch_attention),
        "attention_rollout": normalize_map(rollout.heatmap),
        "pre_value_gradcam": normalize_map(gradcam["pre_value"].heatmap),
        "post_attention_gradcam": normalize_map(gradcam["post_attention"].heatmap),
        "integrated_gradients_positive": normalize_map(ig.positive_map),
        "integrated_gradients_absolute": normalize_map(ig.absolute_map),
    }
    diagnostics = {
        "target_class": target,
        "target_score": ig.target_score,
        "baseline_score": ig.baseline_score,
        "completeness_error": ig.completeness_error,
        "ig_steps": 15,
        "ig_baseline": "zero normalized input (ImageNet mean color)",
    }
    return maps, diagnostics, int(logits.argmax(-1).item()), float(logits.softmax(-1)[0, 1].item())


def _forward_probabilities(model, images: torch.Tensor, mask: torch.Tensor | None, masked: bool) -> torch.Tensor:
    with torch.no_grad():
        logits = model(images, mask=mask) if masked else model(images)
        return logits.softmax(-1)


def faithfulness_curves(
    model,
    image: torch.Tensor,
    trimap_distribution: torch.Tensor,
    maps: dict[str, np.ndarray],
    sample_id: str,
    target: int,
    condition: str,
    masked: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    curves: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    fractions: np.ndarray | None = None
    for method in FAITHFULNESS_METHODS:
        order = random_patch_order(sample_id) if method == "random_control" else patch_order(maps[method])
        deletion, insertion, counts = perturbation_batches(image, order)
        fractions = counts.astype(np.float64) / float(GRID * GRID)
        mask_batch = fixed_condition_masks(condition, trimap_distribution, len(counts))
        deletion_prob = _forward_probabilities(model, deletion.to(DEVICE), mask_batch, masked)[:, target].cpu().numpy()
        insertion_prob = _forward_probabilities(model, insertion.to(DEVICE), mask_batch, masked)[:, target].cpu().numpy()
        auc_del = float(np.sum((deletion_prob[:-1] + deletion_prob[1:]) * 0.5 * np.diff(fractions)))
        auc_ins = float(np.sum((insertion_prob[:-1] + insertion_prob[1:]) * 0.5 * np.diff(fractions)))
        common = {"sample_id": sample_id, "target_class": target, "method": method, "patch_order": order.tolist()}
        metrics.append({**common, "deletion_auc": auc_del, "insertion_auc": auc_ins})
        for step, fraction in enumerate(fractions):
            curves.append(
                {
                    **common,
                    "step": step,
                    "patch_count": int(counts[step]),
                    "fraction": float(fraction),
                    "deletion_probability": float(deletion_prob[step]),
                    "insertion_probability": float(insertion_prob[step]),
                }
            )
    return metrics, curves


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path = assert_safe_output(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Any) -> None:
    path = assert_safe_output(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_npz(path: Path, **arrays: np.ndarray) -> None:
    path = assert_safe_output(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def _samples_for_ids(sample_ids: list[str], by_id: dict[str, tuple[str, int, str]]) -> list[tuple[str, int, str]]:
    missing = [sample_id for sample_id in sample_ids if sample_id not in by_id]
    if missing:
        raise KeyError(f"Protocol IDs absent from the paired dataset: {missing[:5]}")
    return [by_id[sample_id] for sample_id in sample_ids]


def evaluate_cell(
    cell: dict[str, Any],
    run: dict[str, Any],
    samples_by_id: dict[str, tuple[str, int, str]],
    validation_ids: list[str],
    test_ids: list[str],
) -> None:
    masked = run["architecture"] == "two_head_masked"
    condition = cell["inference_condition"]
    checkpoint_path = Path(cell["checkpoint_path"])
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model = train.make_model(run["architecture"]).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    validation_ds = exp.CachedMatrixDataset(_samples_for_ids(validation_ids, samples_by_id), False)
    test_ds = exp.CachedMatrixDataset(_samples_for_ids(test_ids, samples_by_id), False)
    validation_maps: list[dict[str, Any]] = []
    for index, (x, mask, label, pixels, _) in enumerate(validation_ds):
        validate_preprocessed_sample(x, mask, pixels.numpy())
        image = x.unsqueeze(0).to(DEVICE)
        trimap_distribution = mask.unsqueeze(0).to(DEVICE)
        maps, _, _, _ = make_attributions(model, image, trimap_distribution, int(label), condition, masked)
        validation_maps.append(
            {"sample_id": validation_ids[index], "label": int(label), "foreground": pixels.numpy(), "maps": maps}
        )
    selected_thresholds, validation_iou = fit_localization_thresholds(validation_maps, "validation")

    test_maps: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}
    labels: list[int] = []
    predictions: list[int] = []
    prob_dog: list[float] = []
    localization_rows: list[dict[str, Any]] = []
    completeness_rows: list[dict[str, Any]] = []
    faith_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    cell_meta = row_for_cell(run, cell)

    for index, (x, mask, label, pixels, _) in enumerate(test_ds):
        validate_preprocessed_sample(x, mask, pixels.numpy())
        sample_id = test_ids[index]
        image = x.unsqueeze(0).to(DEVICE)
        trimap_distribution = mask.unsqueeze(0).to(DEVICE)
        label = int(label)
        maps, diagnostics, prediction, p_dog = make_attributions(
            model, image, trimap_distribution, label, condition, masked
        )
        labels.append(label)
        predictions.append(prediction)
        prob_dog.append(p_dog)
        foreground = pixels.numpy().astype(bool)
        for method in METHODS:
            heat = maps[method]
            test_maps[method].append(heat.astype(np.float16))
            localization_rows.append(
                {
                    **cell_meta,
                    "sample_id": sample_id,
                    "class": label,
                    "prediction": prediction,
                    "correct": int(prediction == label),
                    "method": method,
                    "threshold": selected_thresholds[method],
                    **safe_localization_metrics(heat, foreground, selected_thresholds[method]),
                }
            )
        completeness_rows.append(
            {**cell_meta, "sample_id": sample_id, "class": label, **diagnostics}
        )
        faith, curves = faithfulness_curves(
            model, image, trimap_distribution, maps, sample_id, label, condition, masked
        )
        for row in faith:
            faith_rows.append({**cell_meta, "class": label, **row})
        for row in curves:
            curve_rows.append({**cell_meta, "class": label, **row})

    outputs = cell_output_paths(cell["cell_id"])
    write_npz(
        outputs["maps"],
        sample_ids=np.asarray(test_ids),
        labels=np.asarray(labels, dtype=np.int8),
        predictions=np.asarray(predictions, dtype=np.int8),
        probability_dog=np.asarray(prob_dog, dtype=np.float32),
        **{f"map_{name}": np.stack(values).astype(np.float16) for name, values in test_maps.items()},
    )
    write_json(
        outputs["thresholds"],
        {
            "source_split": "validation",
            "validation_n": len(validation_ids),
            "iou_selection_scores": validation_iou,
            "tie_rule": "strict improvement only; exact ties keep the lower threshold from the ascending grid",
            "thresholds": selected_thresholds,
        },
    )
    write_csv(outputs["localization"], localization_rows)
    write_csv(outputs["completeness"], completeness_rows)
    write_csv(outputs["faithfulness"], faith_rows)
    write_csv(outputs["curves"], curve_rows)
    print(f"Evaluated {cell['cell_id']}", flush=True)


def run_all() -> None:
    plan, _ = preflight()
    global DEVICE
    torch.set_num_threads(min(4, torch.get_num_threads()))
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train.DEVICE = DEVICE
    image_dir, trimap_dir = ds.detect_dataset_dirs(str(REPO_ROOT))
    samples, pairing = ds.pair_images_and_trimaps(image_dir, trimap_dir)
    if pairing.n_missing_trimap or not samples:
        raise RuntimeError(f"Complete paired image/Trimap data required: {pairing.summary()}")
    samples_by_id = {
        Path(image_path).stem: (image_path, ds.CLASS_TO_IDX[ds.breed_to_cat_dog(breed)], trimap_path)
        for image_path, breed, trimap_path in samples
    }
    split = json.loads((FROZEN_INPUT_ROOT / "config/experiment_b_split_ids.json").read_text(encoding="utf-8"))
    if not set(plan["explanation_test_ids"]).issubset(split["test"]):
        raise RuntimeError("Test image IDs changed after preflight")
    run_by_name = {run["run_name"]: run for run in plan["training_matrix"]}
    for cell in plan["evaluation_cells"]:
        evaluate_cell(
            cell,
            run_by_name[cell["run_name"]],
            samples_by_id,
            plan["validation_explanation_ids"],
            plan["explanation_test_ids"],
        )
    from .aggregate_experiment_c import aggregate_experiment_c
    from .build_experiment_c_report import write_report

    aggregate_experiment_c(OUTPUT_ROOT, plan)
    write_report(OUTPUT_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run the 27 planned explanation/faithfulness cells")
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("No evaluation launched. Run after Stage 2 approval with --execute.")
    plan, outputs = preflight()
    print(f"Preflight passed: {len(plan['evaluation_cells'])} cells; {len(outputs)} planned outputs.")
    run_all()


if __name__ == "__main__":
    main()
