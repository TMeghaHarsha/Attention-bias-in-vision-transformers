"""Final CE-only confirmation of the lambda=.35/.40/.45 region.

Runs two new matched seeds (45, 46) in a fresh output directory and keeps all
previous experiment roots read-only. The existing three-seed evaluations are
reused only after split/protocol checks during preflight.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path

from . import extend_alignment_lambda_sweep as base

PROJECT = Path(__file__).resolve().parents[2]
INPUT_ROOT = (PROJECT / "results/experiment_B_validation_faithfulness_20261028_02").resolve()
EXTENSION_ROOT = (PROJECT / "results/experiment_D_alignment_lambda_extension_20261029_01").resolve()
REFINEMENT_ROOT = (PROJECT / "results/experiment_F_alignment_lambda_refinement_20261029_01").resolve()
OUTPUT_ROOT = (PROJECT / "results/experiment_G_lambda_final_confirmation_20261029_01").resolve()
PROTECTED_ROOTS = tuple((PROJECT / "results" / name).resolve() for name in (
    "experiment_B_validation_faithfulness_20261028_02",
    "experiment_C_multiseed_remedies_explanations_20261028_01",
    "experiment_D_alignment_lambda_extension_20261029_01",
    "experiment_E_alignment_lambda_refinement_20261029_01",
    "experiment_F_alignment_lambda_refinement_20261029_01",
))
LAMBDA_VALUES = (0.35, 0.40, 0.45)
NEW_SEEDS = (45, 46)
OLD_SEEDS = (42, 43, 44)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_disjoint(path: Path, protected: Path) -> None:
    if path == protected or path in protected.parents or protected in path.parents:
        raise RuntimeError(f"Output/input path overlaps protected experiment: {protected}")


def preflight() -> None:
    split = INPUT_ROOT / "config/experiment_b_split_ids.json"
    if not split.is_file():
        raise FileNotFoundError(f"Frozen split is missing: {split}")
    for protected in PROTECTED_ROOTS:
        check_disjoint(OUTPUT_ROOT, protected)
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Refusing existing output directory: {OUTPUT_ROOT}")

    # Verify all prior CE-only checkpoints and their saved test metrics exist.
    source_by_lam = {0.35: REFINEMENT_ROOT, 0.40: EXTENSION_ROOT, 0.45: REFINEMENT_ROOT}
    required = [INPUT_ROOT / "tables/classification_metrics.csv",
                INPUT_ROOT / "tables/localization_metrics.csv"]
    for lam in LAMBDA_VALUES:
        root = source_by_lam[lam]
        for seed in OLD_SEEDS:
            run = f"lambda_{lam:0.2f}".replace(".", "p") + f"_seed{seed}"
            required.extend((root / "checkpoints" / run / "best_validation.pt",
                             root / "tables/classification_metrics.csv",
                             root / "tables/localization_metrics.csv"))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required input/evidence is missing: {path}")
    hashes = {
        str(INPUT_ROOT / "config/experiment_b_split_ids.json"): sha256(split),
        str(EXTENSION_ROOT / "config/experiment_b_split_ids.json"): sha256(EXTENSION_ROOT / "config/experiment_b_split_ids.json"),
        str(REFINEMENT_ROOT / "config/experiment_b_split_ids.json"): sha256(REFINEMENT_ROOT / "config/experiment_b_split_ids.json"),
    }
    if len(set(hashes.values())) != 1:
        raise RuntimeError(f"Prior experiments do not share the frozen split hash: {hashes}")

    runs = [f"lambda_{lam:0.2f}".replace(".", "p") + f"_seed{seed}"
            for lam in LAMBDA_VALUES for seed in NEW_SEEDS]
    print(json.dumps({
        "status": "PREFLIGHT_OK_NO_OUTPUT_CREATED",
        "read_only_input_roots": [str(INPUT_ROOT), str(EXTENSION_ROOT), str(REFINEMENT_ROOT)],
        "split_path": str(split), "split_sha256": hashes[str(split)],
        "prior_split_hashes": hashes,
        "protected_experiment_roots": [str(x) for x in PROTECTED_ROOTS],
        "new_output_root": str(OUTPUT_ROOT),
        "planned_run_names": runs,
        "planned_checkpoint_paths": [str(OUTPUT_ROOT / "checkpoints" / r / "best_validation.pt") for r in runs],
        "planned_log_paths": [str(OUTPUT_ROOT / "logs" / r / "training.csv") for r in runs],
        "planned_evaluation_outputs": [str(OUTPUT_ROOT / "tables" / n) for n in (
            "classification_metrics.csv", "localization_metrics.csv", "validation_metrics.csv",
            "per_image_classification.csv", "thresholds.json")],
        "expected_training_runs": 6, "new_inference_cells": 12,
        "protocol": {"architecture": "two_head_masked", "loss": "standard CE + lambda * existing matrix alignment loss",
                     "class_balancing": "none", "seeds": NEW_SEEDS, "epochs": base.trainer.EPOCHS,
                     "batch_size": base.trainer.BATCH, "optimizer": "AdamW", "learning_rate": base.trainer.LR,
                     "weight_decay": base.trainer.WD, "scheduler": "cosine",
                     "checkpoint_selection": "highest Uniform validation accuracy; strict > retains earliest epoch on ties"},
        "reused_prior_results": "seeds 42-44 at lambda .35/.40/.45 plus B baseline and lambda 0/.05/.10/.20 and D lambda .30/.50; full frozen test, same learned_mean IoU evaluator",
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    preflight()
    if args.preflight:
        return
    base.INPUT_ROOT = INPUT_ROOT
    base.OUTPUT_ROOT = OUTPUT_ROOT
    base.FROZEN_ROOT = PROTECTED_ROOTS[0]
    base.LAMBDA_VALUES = LAMBDA_VALUES
    base.SEEDS = NEW_SEEDS
    base.train_extension = functools.partial(
        base.train_extension, lambda_values=LAMBDA_VALUES,
        manifest_name="confirmation_training_runs.json")
    base.evaluate_extension = functools.partial(
        base.evaluate_extension, lambda_values=LAMBDA_VALUES)
    base.run()


if __name__ == "__main__":
    main()
