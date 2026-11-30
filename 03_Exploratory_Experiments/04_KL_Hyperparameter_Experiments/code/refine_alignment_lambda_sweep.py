"""CE-only λ=.35/.45 refinement using the frozen Experiment B split."""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

from . import extend_alignment_lambda_sweep as base

PROJECT = Path.cwd().resolve()
INPUT_ROOT = (PROJECT / "results/experiment_B_validation_faithfulness_20261028_02").resolve()
PREVIOUS_EXTENSION_ROOT = (PROJECT / "results/experiment_D_alignment_lambda_extension_20261029_01").resolve()
OUTPUT_ROOT = (PROJECT / "results/experiment_F_alignment_lambda_refinement_20261029_01").resolve()
PROTECTED_ROOTS = (
    (PROJECT / "results/experiment_B_validation_faithfulness_20261028_02").resolve(),
    (PROJECT / "results/experiment_C_multiseed_remedies_explanations_20261028_01").resolve(),
    PREVIOUS_EXTENSION_ROOT,
    (PROJECT / "results/experiment_E_alignment_lambda_refinement_20261029_01").resolve(),
)
LAMBDA_VALUES = (0.35, 0.45)
SEEDS = (42, 43, 44)


def preflight() -> None:
    if not INPUT_ROOT.is_dir() or not (INPUT_ROOT / "config/experiment_b_split_ids.json").is_file():
        raise FileNotFoundError("Frozen Experiment B input or split is missing")
    if not PREVIOUS_EXTENSION_ROOT.is_dir():
        raise FileNotFoundError("Previous extension results are missing")
    for protected in PROTECTED_ROOTS:
        if OUTPUT_ROOT == protected or OUTPUT_ROOT in protected.parents or protected in OUTPUT_ROOT.parents:
            raise RuntimeError(f"Refusing output path overlapping protected results: {protected}")
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Refusing existing output root: {OUTPUT_ROOT}")
    required_previous = [
        PREVIOUS_EXTENSION_ROOT / "tables/classification_metrics.csv",
        PREVIOUS_EXTENSION_ROOT / "tables/localization_metrics.csv",
        PREVIOUS_EXTENSION_ROOT / "tables/classification_metrics_lambda_0p50.csv",
        PREVIOUS_EXTENSION_ROOT / "tables/localization_metrics_lambda_0p50.csv",
    ]
    for path in required_previous:
        if not path.is_file():
            raise FileNotFoundError(f"Missing previous extension result: {path}")
    run_names = [f"lambda_{lam:0.2f}".replace(".", "p") + f"_seed{seed}" for lam in LAMBDA_VALUES for seed in SEEDS]
    print(json.dumps({
        "status": "PREFLIGHT_OK_NO_OUTPUT_CREATED",
        "read_only_input_roots": [str(INPUT_ROOT), str(PREVIOUS_EXTENSION_ROOT)],
        "frozen_split": str(INPUT_ROOT / "config/experiment_b_split_ids.json"),
        "existing_results_reused_for_comparison": [str(path) for path in required_previous],
        "protected_roots": [str(path) for path in PROTECTED_ROOTS],
        "new_output_root": str(OUTPUT_ROOT),
        "planned_run_names": run_names,
        "planned_checkpoint_paths": [str(OUTPUT_ROOT / "checkpoints" / name / "best_validation.pt") for name in run_names],
        "planned_log_paths": [str(OUTPUT_ROOT / "logs" / name / "training.csv") for name in run_names],
        "planned_evaluation_outputs": [str(OUTPUT_ROOT / "tables" / name) for name in (
            "classification_metrics.csv", "localization_metrics.csv", "validation_metrics.csv",
            "per_image_classification.csv", "thresholds.json")],
        "expected_training_runs": 6,
        "expected_classification_cells": 12,
        "expected_localization_rows": 72,
        "training_protocol": {"seeds": SEEDS, "epochs": base.trainer.EPOCHS, "batch_size": base.trainer.BATCH,
                              "optimizer": "AdamW", "learning_rate": base.trainer.LR,
                              "weight_decay": base.trainer.WD, "scheduler": "cosine",
                              "loss": "standard CE + lambda * existing alignment loss",
                              "class_balancing": "none",
                              "checkpoint_selection": "best Uniform validation accuracy; earliest epoch retained on ties"},
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    preflight()
    if args.preflight:
        return
    # Route the already-reviewed implementation to this fresh result root and
    # only the two selected λ values. All source roots remain read-only.
    base.INPUT_ROOT = INPUT_ROOT
    base.OUTPUT_ROOT = OUTPUT_ROOT
    base.FROZEN_ROOT = PROTECTED_ROOTS[0]
    base.LAMBDA_VALUES = LAMBDA_VALUES
    # These functions' defaults were bound when the base module was imported;
    # pass the selected lambda values explicitly to prevent stale defaults.
    base.train_extension = functools.partial(
        base.train_extension, lambda_values=LAMBDA_VALUES,
        manifest_name="refinement_training_runs.json")
    base.evaluate_extension = functools.partial(
        base.evaluate_extension, lambda_values=LAMBDA_VALUES)
    base.run()


if __name__ == "__main__":
    main()
