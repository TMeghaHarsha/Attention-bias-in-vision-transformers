"""Re-evaluate all CE-only baseline/alignment checkpoints in one protocol pass."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import evaluate_experiment_b_sweep as evaluator
from . import extend_alignment_lambda_sweep as extension
from . import train_experiment_b as trainer

PROJECT = Path(__file__).resolve().parents[2]
ROOT_B = (PROJECT / "results/experiment_B_validation_faithfulness_20261028_02").resolve()
ROOT_D = (PROJECT / "results/experiment_D_alignment_lambda_extension_20261029_01").resolve()
ROOT_F = (PROJECT / "results/experiment_F_alignment_lambda_refinement_20261029_01").resolve()
ROOT_G = (PROJECT / "results/experiment_G_lambda_final_confirmation_20261029_01").resolve()
FROZEN = tuple((PROJECT / "results" / n).resolve() for n in (
    "experiment_B_validation_faithfulness_20261028_02",
    "experiment_C_multiseed_remedies_explanations_20261028_01",
    "experiment_D_alignment_lambda_extension_20261029_01",
    "experiment_E_alignment_lambda_refinement_20261029_01",
    "experiment_F_alignment_lambda_refinement_20261029_01"))
LAMBDAS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50)
OUT_NAMES = (
    "protocol_matched_full_test_classification.csv",
    "protocol_matched_full_test_localization.csv",
    "protocol_matched_full_test_per_image.csv",
    "protocol_matched_full_test_validation_thresholds.json",
    "protocol_matched_full_test_metadata.json")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_path(lam: float | None, seed: int) -> tuple[Path, str, str]:
    if lam is None:
        return ROOT_B / "checkpoints" / f"reference_baseline_seed{seed}" / "best_validation.pt", "reference_baseline", "ordinary"
    if lam in (0.35, 0.40, 0.45) and seed in (45, 46):
        root = ROOT_G
    else:
        root = ROOT_B if lam <= 0.20 else ROOT_D if lam in (0.30, 0.40, 0.50) else ROOT_F if lam in (0.35, 0.45) else ROOT_G
    run = f"lambda_{lam:0.2f}".replace(".", "p") + f"_seed{seed}"
    return root / "checkpoints" / run / "best_validation.pt", "two_head_masked", run


def planned_models():
    models = [(None, s) for s in (42, 43, 44)]
    for lam in LAMBDAS:
        seeds = (42, 43, 44, 45, 46) if lam in (0.35, 0.40, 0.45) else (42, 43, 44)
        models.extend((lam, s) for s in seeds)
    return models


def preflight() -> None:
    split = ROOT_B / "config/experiment_b_split_ids.json"
    if not split.is_file():
        raise FileNotFoundError(split)
    for root in FROZEN:
        if ROOT_G == root or ROOT_G in root.parents or root in ROOT_G.parents:
            raise RuntimeError(f"Fresh evaluation output overlaps protected experiment: {root}")
    inputs = [checkpoint_path(lam, seed)[0] for lam, seed in planned_models()]
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")
    if len({digest(p) for p in inputs}) != len(inputs):
        # This catches accidental duplicate checkpoint path resolution, but
        # identical checkpoint bytes may legitimately occur; paths are checked too.
        paths = [str(p.resolve()) for p in inputs]
        if len(set(paths)) != len(paths):
            raise RuntimeError("Multiple planned cells resolve to the same checkpoint path")
    outdir = ROOT_G / "tables"
    conflicts = [str(outdir / name) for name in OUT_NAMES if (outdir / name).exists()]
    if conflicts:
        raise FileExistsError(f"Refusing existing reevaluation outputs: {conflicts}")
    split_hash = digest(split)
    for prior in (ROOT_D, ROOT_F, ROOT_G):
        p = prior / "config/experiment_b_split_ids.json"
        if not p.is_file() or digest(p) != split_hash:
            raise RuntimeError(f"Split hash mismatch or missing split in {prior}")
    print(json.dumps({"status": "REEVALUATION_PREFLIGHT_OK",
                      "read_only_checkpoint_roots": [str(ROOT_B), str(ROOT_D), str(ROOT_F), str(ROOT_G)],
                      "protected_roots": [str(p) for p in FROZEN],
                      "split": str(split), "split_sha256": split_hash,
                      "planned_checkpoint_count": len(inputs),
                      "planned_checkpoint_paths": [str(p) for p in inputs],
                      "planned_cells": "3 ordinary + 33 masked checkpoints × applicable inference conditions = 69",
                      "output_paths": [str(outdir / n) for n in OUT_NAMES],
                      "threshold_selection": "validation split only, grid 0.05-0.95 step 0.05",
                      "test_split_use": "final metrics only"}, indent=2))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run() -> None:
    preflight()
    # Existing split reader is read-only; it resolves the B split against files.
    extension.INPUT_ROOT = ROOT_B
    _, splits = extension.resolve_splits()
    val, test = splits["validation"], splits["test"]
    vloader = DataLoader(evaluator.EvalDS(val, False), batch_size=64, shuffle=False, num_workers=0)
    tloader = DataLoader(evaluator.EvalDS(test, False), batch_size=64, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    evaluator.DEVICE = device
    evaluator.train.DEVICE = device
    trainer.DEVICE = device
    classes, localizations, per_images = [], [], []
    thresholds_all = {}
    source_inputs = []

    for lam, seed in planned_models():
        checkpoint, architecture, run_name = checkpoint_path(lam, seed)
        model_id = f"reference_baseline_seed{seed}" if lam is None else run_name
        cp = torch.load(checkpoint, map_location=device, weights_only=False)
        model = trainer.make_model(architecture)
        model.load_state_dict(cp["model_state_dict"])
        conditions = ("ordinary",) if lam is None else ("uniform", "trimap")
        for condition in conditions:
            code_condition = "reference" if condition == "ordinary" else condition
            val_cls, val_rows = evaluator.infer(model, lam is not None, vloader, val, code_condition)
            thresholds = evaluator.tune_thresholds(val_rows)
            test_cls, test_rows = evaluator.infer(model, lam is not None, tloader, test, code_condition)
            loc, per = evaluator.loc_metrics(test_rows, thresholds, model_id, code_condition, "test")
            for row in loc:
                row.update({"lambda": "reference" if lam is None else lam, "seed": seed,
                            "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint)})
            for row in per:
                row.update({"lambda": "reference" if lam is None else lam, "seed": seed,
                            "checkpoint_sha256": digest(checkpoint)})
            localizations.extend(loc)
            per_images.extend(per)
            classes.append({"model_id": model_id, "architecture": architecture,
                            "lambda": "reference" if lam is None else lam,
                            "seed": seed, "condition": condition,
                            "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
                            "checkpoint_epoch": int(cp["epoch"]), "decision_rule": "argmax",
                            "threshold_selection_split": "validation", **test_cls})
            thresholds_all[f"{model_id}::{condition}"] = thresholds
            source_inputs.append({"model_id": model_id, "lambda": "reference" if lam is None else lam,
                                  "seed": seed, "condition": condition,
                                  "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
                                  "validation_n": len(val), "test_n": len(test),
                                  "validation_accuracy": val_cls["accuracy"]})
        print(f"REEVALUATED {model_id} conditions={len(conditions)}", flush=True)

    out = ROOT_G / "tables"
    write_csv(out / OUT_NAMES[0], classes)
    write_csv(out / OUT_NAMES[1], localizations)
    write_csv(out / OUT_NAMES[2], per_images)
    with (out / OUT_NAMES[3]).open("x", encoding="utf-8") as f:
        json.dump(thresholds_all, f, indent=2)
    with (out / OUT_NAMES[4]).open("x", encoding="utf-8") as f:
        json.dump({"split_sha256": digest(ROOT_B / "config/experiment_b_split_ids.json"),
                   "protocol": "same evaluator for all CE-only checkpoints",
                   "attention_map": "learned_mean; average learned heads and query dimension",
                   "resize_normalization": "bilinear 6x6 to 96x96; divide by maximum",
                   "foreground": "trimap label 1 resized to 96x96 with nearest neighbor",
                   "thresholds": "chosen using validation rows only; grid 0.05-0.95 by 0.05",
                   "classification": "argmax, test split",
                   "class_balancing": "none; standard CE only",
                   "inputs": source_inputs,
                   "output_root": str(ROOT_G)}, f, indent=2)
    print(f"REEVALUATION_COMPLETE cells={len(classes)} localization_rows={len(localizations)} per_image_rows={len(per_images)}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight()
    else:
        run()
