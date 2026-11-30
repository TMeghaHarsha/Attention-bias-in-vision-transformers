"""Train and evaluate the CE-only lambda extension in an isolated result root.

This script is deliberately separate from the completed Experiment B runner.
It reads the frozen B split and reuses the B training/evaluation functions, but
all new writes are routed to a unique Experiment D directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import dataset as ds
from . import evaluate_experiment_b_sweep as evaluator
from . import experiment_a_matrix_alignment as exp
from . import train_experiment_b as trainer

PROJECT = Path.cwd().resolve()
INPUT_ROOT = (PROJECT / "results/experiment_B_validation_faithfulness_20261028_02").resolve()
OUTPUT_ROOT = (PROJECT / "results/experiment_D_alignment_lambda_extension_20261029_01").resolve()
FROZEN_ROOT = (PROJECT / "results/experiment_B_validation_faithfulness_20261028_02").resolve()
LAMBDA_VALUES = (0.30, 0.40)
SEEDS = (42, 43, 44)
CONDITIONS = ("uniform", "trimap")


def check_safe_paths(*, require_output_absent: bool) -> None:
    if INPUT_ROOT == OUTPUT_ROOT or INPUT_ROOT in OUTPUT_ROOT.parents or OUTPUT_ROOT in INPUT_ROOT.parents:
        raise RuntimeError("Input and output roots overlap")
    if OUTPUT_ROOT == FROZEN_ROOT or FROZEN_ROOT in OUTPUT_ROOT.parents or OUTPUT_ROOT in FROZEN_ROOT.parents:
        raise RuntimeError("Output root overlaps frozen Experiment B")
    if not INPUT_ROOT.is_dir():
        raise FileNotFoundError(f"Missing read-only input root: {INPUT_ROOT}")
    if not (INPUT_ROOT / "config/experiment_b_split_ids.json").is_file():
        raise FileNotFoundError("Frozen split IDs are missing")
    if require_output_absent:
        if OUTPUT_ROOT.exists():
            raise FileExistsError(f"Refusing existing output root: {OUTPUT_ROOT}")
    elif not OUTPUT_ROOT.is_dir():
        raise FileNotFoundError(f"Expected already-created extension output root: {OUTPUT_ROOT}")


def planned_run_names() -> list[str]:
    return [f"lambda_{lam:0.2f}".replace(".", "p") + f"_seed{seed}" for lam in LAMBDA_VALUES for seed in SEEDS]


def preflight() -> None:
    check_safe_paths(require_output_absent=True)
    print(json.dumps({
        "status": "PREFLIGHT_OK_NO_OUTPUT_CREATED",
        "input_root_read_only": str(INPUT_ROOT),
        "input_split_ids": str(INPUT_ROOT / "config/experiment_b_split_ids.json"),
        "input_training_protocol": str(INPUT_ROOT / "config/experiment_plan.md"),
        "input_checkpoints_for_reference": [str(INPUT_ROOT / "checkpoints" / n / "best_validation.pt") for n in (
            f"lambda_0p{v}_seed{s}" for v in ("00", "05", "10", "20") for s in SEEDS
        )],
        "output_root_new_only": str(OUTPUT_ROOT),
        "planned_checkpoint_paths": [str(OUTPUT_ROOT / "checkpoints" / n / "best_validation.pt") for n in planned_run_names()],
        "planned_log_paths": [str(OUTPUT_ROOT / "logs" / n / "training.csv") for n in planned_run_names()],
        "planned_evaluation_outputs": [str(OUTPUT_ROOT / "tables" / n) for n in (
            "classification_metrics.csv", "localization_metrics.csv", "validation_metrics.csv",
            "per_image_classification.csv", "thresholds.json", "experiment_metadata.json"
        )],
        "run_names": planned_run_names(),
        "expected_training_runs": 6,
        "expected_masked_inference_cells": 12,
        "expected_classification_rows": 12,
        "expected_localization_rows": 72,
        "training_controls": {"loss": "standard Cross-Entropy + lambda * existing matrix alignment loss", "class_balancing": "none", "epochs": trainer.EPOCHS, "batch_size": trainer.BATCH, "optimizer": "AdamW", "lr": trainer.LR, "weight_decay": trainer.WD, "schedule": "cosine", "seeds": SEEDS},
        "checkpoint_selection": "highest validation accuracy under Uniform inference; strict > retains earliest epoch on ties",
        "extension_decision_rule": "Consider lambda=0.50 only if lambda=0.40 test learned-attention IoU exceeds lambda=0.20 by at least 0.020 and exceeds it in all three matched seeds.",
    }, indent=2))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=lambda x: float(x) if isinstance(x, np.generic) else str(x))


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_splits():
    images, trimaps = ds.detect_dataset_dirs(str(PROJECT))
    samples, _ = ds.pair_images_and_trimaps(images, trimaps)
    ids = json.loads((INPUT_ROOT / "config/experiment_b_split_ids.json").read_text(encoding="utf-8"))
    by_id = {Path(p).stem: (p, ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)], m) for p, b, m in samples}
    missing = {s: [ident for ident in ids[s] if ident not in by_id] for s in ("train", "validation", "test")}
    missing = {s: values for s, values in missing.items() if values}
    if missing:
        raise RuntimeError(f"Frozen split references unavailable images: {missing}")
    return ids, {s: [by_id[k] for k in ids[s]] for s in ("train", "validation", "test")}


def train_extension(train_ds, val_ds, lambda_values=LAMBDA_VALUES, manifest_name="extension_training_runs.json") -> list[dict]:
    trainer.ROOT = OUTPUT_ROOT
    trainer.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_metadata = []
    for lam in lambda_values:
        for seed in SEEDS:
            name = f"lambda_{lam:0.2f}".replace(".", "p") + f"_seed{seed}"
            for p in (OUTPUT_ROOT / "checkpoints" / name, OUTPUT_ROOT / "logs" / name):
                if p.exists():
                    raise FileExistsError(f"Refusing to reuse run path: {p}")
            metadata = trainer.train_one("two_head_masked", lam, seed, train_ds, val_ds)
            metadata["loss"] = "standard_cross_entropy_plus_alignment"
            metadata["class_balancing"] = "none"
            metadata["split_sha256"] = hash_file(INPUT_ROOT / "config/experiment_b_split_ids.json")
            # train_one writes this metadata before the two control fields are added.
            save_json(OUTPUT_ROOT / "logs" / name / "extension_metadata.json", metadata)
            run_metadata.append(metadata)
            print(f"TRAINING_COMPLETE {name} best_epoch={metadata['best_epoch']} val_acc={metadata['best_validation_accuracy']:.6f} seconds={metadata['training_seconds']:.1f}", flush=True)
    save_json(OUTPUT_ROOT / "config" / manifest_name, {
        "input_split": str(INPUT_ROOT / "config/experiment_b_split_ids.json"),
        "split_sha256": hash_file(INPUT_ROOT / "config/experiment_b_split_ids.json"),
        "runs": run_metadata,
        "device": str(trainer.DEVICE),
        "class_balancing": "none",
    })
    return run_metadata


def evaluate_extension(splits, run_metadata, lambda_values=LAMBDA_VALUES, suffix="") -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluator.DEVICE = device
    evaluator.train.DEVICE = device
    val = splits["validation"]
    test = splits["test"]
    vds = evaluator.EvalDS(val, False)
    tds = evaluator.EvalDS(test, False)
    vl = DataLoader(vds, batch_size=64, shuffle=False, num_workers=0)
    tl = DataLoader(tds, batch_size=64, shuffle=False, num_workers=0)
    class_rows, loc_rows, val_rows, prediction_rows = [], [], [], []
    threshold_records = {}
    meta_by_run = {m["run"]: m for m in run_metadata}
    for lam in lambda_values:
        model_name = f"lambda_{lam:0.2f}".replace(".", "p")
        for seed in SEEDS:
            model_id = f"{model_name}_seed{seed}"
            checkpoint = OUTPUT_ROOT / "checkpoints" / model_id / "best_validation.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing required checkpoint: {checkpoint}")
            cp = torch.load(checkpoint, map_location=device, weights_only=False)
            model = trainer.make_model("two_head_masked")
            model.load_state_dict(cp["model_state_dict"])
            for condition in CONDITIONS:
                val_cls, val_maps = evaluator.infer(model, True, vl, val, condition)
                test_cls, test_maps = evaluator.infer(model, True, tl, test, condition)
                thresholds = evaluator.tune_thresholds(val_maps)
                threshold_records[f"{model_id}::{condition}"] = thresholds
                local, per_image = evaluator.loc_metrics(test_maps, thresholds, model_id, condition, "test")
                loc_rows.extend(local)
                for row in per_image:
                    prediction_rows.append({k: row[k] for k in ("model_id", "condition", "split", "sample_id", "ground_truth", "prediction", "prob_cat", "prob_dog", "confidence", "correct")})
                class_rows.append({
                    "model_id": model_id, "model": model_name, "architecture": "two_head_masked",
                    "lambda": lam, "seed": seed, "condition": condition,
                    "checkpoint": str(checkpoint), "checkpoint_sha256": hash_file(checkpoint),
                    "checkpoint_epoch": int(cp["epoch"]), "decision_rule": "argmax", **test_cls,
                })
                val_rows.append({"model_id": model_id, "seed": seed, "condition": condition,
                                 "checkpoint_epoch": int(cp["epoch"]), **val_cls})
            print(f"EVALUATION_COMPLETE {model_id}", flush=True)
    write_csv(OUTPUT_ROOT / f"tables/classification_metrics{suffix}.csv", class_rows)
    write_csv(OUTPUT_ROOT / f"tables/localization_metrics{suffix}.csv", loc_rows)
    write_csv(OUTPUT_ROOT / f"tables/validation_metrics{suffix}.csv", val_rows)
    write_csv(OUTPUT_ROOT / f"tables/per_image_classification{suffix}.csv", prediction_rows)
    save_json(OUTPUT_ROOT / f"tables/thresholds{suffix}.json", threshold_records)
    save_json(OUTPUT_ROOT / f"config/experiment_metadata{suffix}.json", {
        "source_input_root": str(INPUT_ROOT), "output_root": str(OUTPUT_ROOT),
        "protocol_source": str(INPUT_ROOT / "config/experiment_plan.md"),
        "split_source": str(INPUT_ROOT / "config/experiment_b_split_ids.json"),
        "split_sha256": hash_file(INPUT_ROOT / "config/experiment_b_split_ids.json"),
        "runs": run_metadata, "inference_conditions": CONDITIONS,
        "classification": "argmax, evaluated on the full frozen test split",
        "localization": "learned_mean attention; bilinear 6x6 to 96x96; max-normalized; validation-selected threshold grid 0.05..0.95 step 0.05; foreground is trimap label 1 at 96x96 nearest-neighbor resize",
        "class_balancing": "none; standard CE only",
    })


def run_lambda50_stage() -> None:
    """Run the conditional .50 stage only after the validation-only rule passes."""
    check_safe_paths(require_output_absent=False)
    comparison = OUTPUT_ROOT / "tables/validation_localization_comparison.csv"
    if not comparison.is_file():
        raise FileNotFoundError("Validation-only lambda comparison is required before lambda=.50")
    import pandas as pd
    frame = pd.read_csv(comparison)
    ref = frame[(frame["lambda"] == 0.20) & (frame["condition"] == "trimap")]
    candidate = frame[(frame["lambda"] == 0.40) & (frame["condition"] == "trimap")]
    if set(ref["seed"].astype(int)) != set(SEEDS) or set(candidate["seed"].astype(int)) != set(SEEDS):
        raise RuntimeError("Validation continuation evidence must contain all three matched seeds")
    paired = candidate.set_index("seed")["mean_iou"] - ref.set_index("seed")["mean_iou"]
    mean_gain = float(paired.mean())
    if mean_gain < 0.020 or not bool((paired > 0).all()):
        raise RuntimeError(f"Validation continuation rule failed; lambda=.40 paired gains={paired.to_dict()}, mean={mean_gain:.6f}")
    for name in planned_run_names() + [f"lambda_0p50_seed{s}" for s in SEEDS]:
        if name.startswith("lambda_0p50"):
            for path in (OUTPUT_ROOT / "checkpoints" / name, OUTPUT_ROOT / "logs" / name):
                if path.exists():
                    raise FileExistsError(f"Refusing existing lambda=.50 run path: {path}")
    for filename in ("tables/classification_metrics_lambda_0p50.csv", "tables/localization_metrics_lambda_0p50.csv",
                     "tables/validation_metrics_lambda_0p50.csv", "tables/per_image_classification_lambda_0p50.csv",
                     "tables/thresholds_lambda_0p50.json", "config/experiment_metadata_lambda_0p50.json",
                     "config/lambda_0p50_training_runs.json"):
        path = OUTPUT_ROOT / filename
        if path.exists():
            raise FileExistsError(f"Refusing existing lambda=.50 output: {path}")
    print(json.dumps({"status": "LAMBDA_050_VALIDATION_RULE_PASSED", "paired_validation_iou_gains": paired.to_dict(),
                      "mean_validation_iou_gain": mean_gain, "planned_run_names": [f"lambda_0p50_seed{s}" for s in SEEDS],
                      "output_root": str(OUTPUT_ROOT), "expected_training_runs": 3,
                      "expected_inference_cells": 6}, indent=2), flush=True)
    ids, splits = resolve_splits()
    train_ds = exp.CachedMatrixDataset(splits["train"], True)
    val_ds = exp.CachedMatrixDataset(splits["validation"], False)
    start = time.time()
    metadata = train_extension(train_ds, val_ds, lambda_values=(0.50,), manifest_name="lambda_0p50_training_runs.json")
    print(f"LAMBDA_050_TRAINING_SECONDS {time.time()-start:.1f}", flush=True)
    evaluate_extension(splits, metadata, lambda_values=(0.50,), suffix="_lambda_0p50")


def validation_decision_only() -> None:
    """Record validation-only localization evidence for the staged lambda decision."""
    check_safe_paths(require_output_absent=False)
    target = OUTPUT_ROOT / "tables/validation_localization_decision.csv"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite validation decision evidence: {target}")
    _, splits = resolve_splits()
    validation = splits["validation"]
    val_ds = evaluator.EvalDS(validation, False)
    loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluator.DEVICE = device
    evaluator.train.DEVICE = device
    rows = []
    for lam in LAMBDA_VALUES:
        model_name = f"lambda_{lam:0.2f}".replace(".", "p")
        for seed in SEEDS:
            mid = f"{model_name}_seed{seed}"
            checkpoint = OUTPUT_ROOT / "checkpoints" / mid / "best_validation.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
            cp = torch.load(checkpoint, map_location=device, weights_only=False)
            model = trainer.make_model("two_head_masked")
            model.load_state_dict(cp["model_state_dict"])
            for condition in CONDITIONS:
                _, maps = evaluator.infer(model, True, loader, validation, condition)
                thresholds = evaluator.tune_thresholds(maps)
                loc, _ = evaluator.loc_metrics(maps, thresholds, mid, condition, "validation")
                learned = next(r for r in loc if r["map_type"] == "learned_mean")
                rows.append({"lambda": lam, "seed": seed, "condition": condition,
                             "map_type": "learned_mean", "mean_iou": learned["mean_iou"],
                             "threshold": learned["threshold_from_validation"], "n": learned["n"],
                             "selection_split": "validation_only"})
    write_csv(target, rows)
    print(f"VALIDATION_DECISION_EVIDENCE_WRITTEN {target} rows={len(rows)}", flush=True)


def validation_comparison_all() -> None:
    """Evaluate lambda=.20 controls and new arms on validation only."""
    check_safe_paths(require_output_absent=False)
    target = OUTPUT_ROOT / "tables/validation_localization_comparison.csv"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite validation comparison: {target}")
    _, splits = resolve_splits()
    validation = splits["validation"]
    val_ds = evaluator.EvalDS(validation, False)
    loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluator.DEVICE = device
    evaluator.train.DEVICE = device
    rows = []
    for lam in (0.20, 0.30, 0.40):
        model_name = f"lambda_{lam:0.2f}".replace(".", "p")
        checkpoint_root = OUTPUT_ROOT if lam > 0.20 else INPUT_ROOT
        for seed in SEEDS:
            mid = f"{model_name}_seed{seed}"
            checkpoint = checkpoint_root / "checkpoints" / mid / "best_validation.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
            cp = torch.load(checkpoint, map_location=device, weights_only=False)
            model = trainer.make_model("two_head_masked")
            model.load_state_dict(cp["model_state_dict"])
            for condition in CONDITIONS:
                _, maps = evaluator.infer(model, True, loader, validation, condition)
                thresholds = evaluator.tune_thresholds(maps)
                loc, _ = evaluator.loc_metrics(maps, thresholds, mid, condition, "validation")
                learned = next(r for r in loc if r["map_type"] == "learned_mean")
                rows.append({"lambda": lam, "seed": seed, "condition": condition,
                             "map_type": "learned_mean", "mean_iou": learned["mean_iou"],
                             "threshold": learned["threshold_from_validation"], "n": learned["n"],
                             "selection_split": "validation_only", "checkpoint": str(checkpoint)})
    write_csv(target, rows)
    print(f"VALIDATION_COMPARISON_WRITTEN {target} rows={len(rows)}", flush=True)


def run() -> None:
    preflight()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    (OUTPUT_ROOT / "config").mkdir()
    (OUTPUT_ROOT / "tables").mkdir()
    (OUTPUT_ROOT / "checkpoints").mkdir()
    (OUTPUT_ROOT / "logs").mkdir()
    ids, splits = resolve_splits()
    # Preserve a copy of the split and explicitly identify it as sourced from B.
    split_path = OUTPUT_ROOT / "config/experiment_b_split_ids.json"
    with split_path.open("x", encoding="utf-8") as f:
        json.dump(ids, f, indent=2)
    print(f"CACHED_SPLIT sizes={{{', '.join(f'{k}:{len(v)}' for k,v in ids.items())}}}", flush=True)
    train_ds = exp.CachedMatrixDataset(splits["train"], True)
    val_ds = exp.CachedMatrixDataset(splits["validation"], False)
    start = time.time()
    metadata = train_extension(train_ds, val_ds)
    print(f"TRAINING_STAGE_SECONDS {time.time()-start:.1f}", flush=True)
    evaluate_extension(splits, metadata)
    print("EXTENSION_TRAINING_AND_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--validation-decision-only", action="store_true")
    parser.add_argument("--validation-comparison-all", action="store_true")
    parser.add_argument("--lambda-50-stage", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight()
    elif args.validation_decision_only:
        validation_decision_only()
    elif args.validation_comparison_all:
        validation_comparison_all()
    elif args.lambda_50_stage:
        run_lambda50_stage()
    else:
        run()
