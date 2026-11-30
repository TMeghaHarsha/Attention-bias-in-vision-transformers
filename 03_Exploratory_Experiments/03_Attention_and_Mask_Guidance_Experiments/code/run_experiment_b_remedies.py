"""Prepare or run the seed-matched Experiment C remedy ablation.

The default action is a read-only preflight. Training/evaluation requires the
explicit ``--execute`` flag and always writes to the fixed new Experiment C
root. The completed Experiment B directory is an immutable input source.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import dataset as ds
from . import experiment_a_matrix_alignment as exp
from . import train_experiment_b as train


REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_INPUT_ROOT = (REPO_ROOT / "results/experiment_B_validation_faithfulness_20261028_02").resolve()
OUTPUT_ROOT = (REPO_ROOT / "results/experiment_C_multiseed_remedies_explanations_20261028_01").resolve()
EXPECTED_OUTPUT_ROOT = (REPO_ROOT / "results/experiment_C_multiseed_remedies_explanations_20261028_01").resolve()
PLAN_PATH = REPO_ROOT / "phase1/masking/experiment_c_protocol.json"
SEEDS = (42, 43, 44)
LAM = 0.0
BATCH = 64
EPOCHS = 20
LR = 1e-4
WD = 1e-4
THRESHOLD_MIN = 0.10
THRESHOLD_MAX = 0.90
THRESHOLD_STEP = 0.01
MACRO_F1_TOLERANCE = 0.01
DEVICE = torch.device("cpu")


def resolved(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def is_within(path: Path, parent: Path) -> bool:
    try:
        resolved(path).relative_to(resolved(parent))
        return True
    except ValueError:
        return False


def assert_safe_output(path: Path) -> Path:
    """Allow writes only under the one approved, currently absent output root."""
    target = resolved(path)
    frozen = resolved(FROZEN_INPUT_ROOT)
    expected = resolved(EXPECTED_OUTPUT_ROOT)
    if target == frozen or is_within(target, frozen) or is_within(frozen, target):
        raise RuntimeError(f"Refusing output path that overlaps frozen Experiment B: {target}")
    if target != expected and not is_within(target, expected):
        raise RuntimeError(f"Refusing output outside approved Experiment C root: {target}")
    if target == resolved(REPO_ROOT / "results"):
        raise RuntimeError("Refusing the shared results directory as an output root")
    return target


def inspect_existing_run(run: dict[str, object]) -> str:
    """Classify an existing run without changing it; partial runs are never restarted."""
    ck_dir = assert_safe_output(Path(run["checkpoint_dir"]))
    log_dir = assert_safe_output(Path(run["log_dir"]))
    if not ck_dir.exists() and not log_dir.exists():
        return "not_started"
    if not ck_dir.is_dir() or not log_dir.is_dir():
        raise RuntimeError(f"Partial run directories detected; refusing restart: {run['run_name']}")
    required_checkpoints = [
        ck_dir / "best_validation.pt",
        ck_dir / "final_epoch.pt",
        *(ck_dir / f"epoch_{epoch:02d}.pt" for epoch in (5, 10, 15, 20)),
    ]
    log_path = log_dir / "training.csv"
    missing = [path for path in required_checkpoints + [log_path] if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"Run {run['run_name']} has incomplete artifacts; preserving and refusing restart: "
            + ", ".join(map(str, missing))
        )
    with log_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != EPOCHS or [int(row["epoch"]) for row in rows] != list(range(1, EPOCHS + 1)):
        raise RuntimeError(f"Run {run['run_name']} log is not a complete 1..{EPOCHS} history")
    for path in required_checkpoints:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        expected_epoch = int(path.stem.split("_")[-1]) if path.stem.startswith("epoch_") else None
        if int(payload.get("seed", -1)) != int(run["seed"]):
            raise RuntimeError(f"Checkpoint seed mismatch for {path}")
        if payload.get("architecture") != run["architecture"] or payload.get("remedy") != run["remedy"]:
            raise RuntimeError(f"Checkpoint configuration mismatch for {path}")
        if expected_epoch is not None and int(payload.get("epoch", -1)) != expected_epoch:
            raise RuntimeError(f"Checkpoint epoch mismatch for {path}")
        if path.name == "final_epoch.pt" and int(payload.get("epoch", -1)) != EPOCHS:
            raise RuntimeError(f"Final checkpoint does not end at epoch {EPOCHS}: {path}")
        if path.name == "best_validation.pt" and "validation_accuracy" not in payload:
            raise RuntimeError(f"Best checkpoint lacks its validation selection score: {path}")
    metadata_path = log_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("run_name") != run["run_name"] or int(metadata.get("seed", -1)) != int(run["seed"]):
            raise RuntimeError(f"Existing metadata mismatch for {run['run_name']}")
        return "complete"
    return "complete_metadata_missing"


def validate_preflight(resume: bool = False) -> tuple[list[Path], list[dict[str, object]]]:
    if resolved(FROZEN_INPUT_ROOT) != resolved(
        REPO_ROOT / "results/experiment_B_validation_faithfulness_20261028_02"
    ):
        raise RuntimeError("Frozen input root does not match the approved Experiment B directory")
    assert_safe_output(OUTPUT_ROOT)
    if OUTPUT_ROOT.exists() and not resume:
        raise FileExistsError(
            f"Refusing existing Experiment C output directory (empty or not): {OUTPUT_ROOT}"
        )
    if resume and (not OUTPUT_ROOT.exists() or not OUTPUT_ROOT.is_dir()):
        raise FileNotFoundError(f"Resume requires the existing Experiment C output directory: {OUTPUT_ROOT}")

    inputs = [
        FROZEN_INPUT_ROOT / "config/experiment_b_split_ids.json",
        FROZEN_INPUT_ROOT / "config/checkpoint_provenance.json",
        FROZEN_INPUT_ROOT / "tables/validation_metrics.csv",
        PLAN_PATH,
    ]
    for seed in SEEDS:
        inputs.extend(
            [
                FROZEN_INPUT_ROOT / f"checkpoints/reference_baseline_seed{seed}/best_validation.pt",
                FROZEN_INPUT_ROOT / f"checkpoints/lambda_0p00_seed{seed}/best_validation.pt",
            ]
        )
    images_dir, trimaps_dir = ds.detect_dataset_dirs(str(REPO_ROOT))
    dataset_paths = [Path(images_dir).resolve(), Path(trimaps_dir).resolve()]
    missing = [p for p in inputs if not p.is_file()]
    missing.extend(p for p in dataset_paths if not p.is_dir())
    if missing:
        raise FileNotFoundError("Missing required read-only inputs:\n" + "\n".join(map(str, missing)))

    protocol = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if resolved(Path(protocol["required_output_root"])) != OUTPUT_ROOT:
        raise RuntimeError("Protocol output root differs from the approved fixed Experiment C root")
    split = json.loads(inputs[0].read_text(encoding="utf-8"))
    train_ids, validation_ids, test_ids = (set(split[k]) for k in ("train", "validation", "test"))
    if (len(train_ids), len(validation_ids), len(test_ids)) != (5164, 1112, 1114):
        raise RuntimeError("Frozen split counts differ from the audited Experiment B split")
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise RuntimeError("Frozen split IDs overlap")
    if not set(protocol["validation_explanation_ids"]).issubset(validation_ids):
        raise RuntimeError("Fixed explanation validation IDs are not a subset of the frozen validation split")
    if not set(protocol["explanation_test_ids"]).issubset(test_ids):
        raise RuntimeError("Fixed explanation test IDs are not a subset of the frozen test split")

    provenance = json.loads(inputs[1].read_text(encoding="utf-8"))
    recorded = {row["path"].replace("/", "\\"): row for row in provenance["checkpoints"]}
    for checkpoint in inputs[4:]:
        relative = str(checkpoint.relative_to(FROZEN_INPUT_ROOT)).replace("/", "\\")
        row = recorded.get(relative)
        if row is None:
            raise RuntimeError(f"Control checkpoint is absent from the frozen provenance manifest: {relative}")
        if checkpoint.stat().st_size != int(row["bytes"]):
            raise RuntimeError(f"Control checkpoint size differs from provenance: {checkpoint}")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != row["sha256"]:
            raise RuntimeError(f"Control checkpoint hash differs from provenance: {checkpoint}")

    runs: list[dict[str, object]] = []
    for seed in SEEDS:
        for architecture, model_prefix, lam in (
            ("reference_baseline", "reference_baseline", None),
            ("two_head_masked", "lambda_0p00", LAM),
        ):
            for remedy in ("class_weighted_ce", "balanced_sampler"):
                name = f"{model_prefix}_{remedy}_seed{seed}"
                runs.append(
                    {
                        "run_name": name,
                        "architecture": architecture,
                        "lambda": lam,
                        "remedy": remedy,
                        "seed": seed,
                        "checkpoint_dir": OUTPUT_ROOT / "checkpoints/remedies" / name,
                        "log_dir": OUTPUT_ROOT / "logs/remedies" / name,
                    }
                )
    if resume:
        frozen_split = FROZEN_INPUT_ROOT / "config/experiment_b_split_ids.json"
        output_split = OUTPUT_ROOT / "config/experiment_b_split_ids.json"
        output_plan = OUTPUT_ROOT / "config/experiment_c_protocol.json"
        manifest_path = OUTPUT_ROOT / "config/input_manifest.json"
        for path in (output_split, output_plan, manifest_path):
            if not path.is_file():
                raise RuntimeError(f"Resume marker missing; refusing to proceed: {path}")
        if output_split.read_bytes() != frozen_split.read_bytes():
            raise RuntimeError("Existing Experiment C split differs from frozen input; refusing resume")
        if output_plan.read_bytes() != PLAN_PATH.read_bytes():
            raise RuntimeError("Existing Experiment C protocol differs from current plan; refusing resume")
        for run in runs:
            run["resume_state"] = inspect_existing_run(run)
        results_to_guard = [
            OUTPUT_ROOT / "tables/class_remedy_results.csv",
            OUTPUT_ROOT / "tables/class_remedy_predictions.csv",
            OUTPUT_ROOT / "predictions/validation_class_thresholds.json",
            OUTPUT_ROOT / "logs/remedies/training_runs.json",
        ]
        existing_results = [path for path in results_to_guard if path.exists()]
        if existing_results:
            raise RuntimeError(
                "Classification outputs already exist; refusing to overwrite or silently rerun: "
                + ", ".join(map(str, existing_results))
            )
    else:
        for run in runs:
            run["resume_state"] = "not_started"
    return inputs + dataset_paths, runs


def output_plan_paths(runs: list[dict[str, object]]) -> list[Path]:
    paths = [
        OUTPUT_ROOT / "config/experiment_b_split_ids.json",
        OUTPUT_ROOT / "config/input_manifest.json",
        OUTPUT_ROOT / "config/experiment_c_protocol.json",
        OUTPUT_ROOT / "tables/class_remedy_results.csv",
        OUTPUT_ROOT / "tables/class_remedy_predictions.csv",
        OUTPUT_ROOT / "predictions/validation_class_thresholds.json",
        OUTPUT_ROOT / "logs/remedies/training_runs.json",
        OUTPUT_ROOT / "tables/explanations/per_seed_summary.csv",
        OUTPUT_ROOT / "tables/explanations/across_seed_summary.csv",
        OUTPUT_ROOT / "tables/explanations/paired_image_bootstrap.csv",
        OUTPUT_ROOT / "tables/faithfulness/per_image_curves.csv",
        OUTPUT_ROOT / "tables/faithfulness/per_seed_summary.csv",
        OUTPUT_ROOT / "tables/faithfulness/across_seed_summary.csv",
        OUTPUT_ROOT / "tables/faithfulness/paired_image_bootstrap.csv",
        OUTPUT_ROOT / "REPORT.md",
    ]
    for run in runs:
        ck = Path(run["checkpoint_dir"])
        lg = Path(run["log_dir"])
        paths.extend(
            [
                ck / "best_validation.pt",
                ck / "final_epoch.pt",
                *(ck / f"epoch_{ep:02d}.pt" for ep in (5, 10, 15, 20)),
                lg / "training.csv",
                lg / "metadata.json",
            ]
        )
    protocol = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    for cell in protocol["evaluation_cells"]:
        cell_id = str(cell["cell_id"])
        paths.extend(
            [
                OUTPUT_ROOT / "predictions/explanations" / f"{cell_id}.npz",
                OUTPUT_ROOT / "predictions/explanations" / f"{cell_id}_thresholds.json",
                OUTPUT_ROOT / "tables/explanations" / f"{cell_id}_localization.csv",
                OUTPUT_ROOT / "tables/explanations" / f"{cell_id}_completeness.csv",
                OUTPUT_ROOT / "tables/faithfulness" / f"{cell_id}_metrics.csv",
                OUTPUT_ROOT / "tables/faithfulness" / f"{cell_id}_curves.csv",
            ]
        )
    return [assert_safe_output(p) for p in paths]


def print_preflight(inputs: list[Path], runs: list[dict[str, object]]) -> None:
    outputs = output_plan_paths(runs)
    print("Experiment C preflight (read-only; no directories or files created)")
    print(f"Frozen input root: {FROZEN_INPUT_ROOT}")
    print(f"Required new output root: {OUTPUT_ROOT}")
    print("Read-only inputs:")
    for path in inputs:
        print(f"  {path}")
    print("Training run names:")
    for run in runs:
        print(f"  {run['run_name']} [{run.get('resume_state', 'not_started')}]")
    print(f"Expected new training runs: {len(runs)}")
    print("Expected result cells: 18 model/seed/remedy cells")
    print("Expected classification condition cells: 27 (9 ordinary, 9 Uniform, 9 Trimap)")
    print("Expected explanation/faithfulness cells: 27")
    protocol = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    print("Planned explanation/faithfulness cells:")
    for cell in protocol["evaluation_cells"]:
        print(
            f"  {cell['cell_id']} | checkpoint={cell['checkpoint_path']} | "
            f"condition={cell['inference_condition']} | "
            f"test_ids={cell['test_image_count']} from {cell['test_image_ids_ref']}"
        )
    print("Planned output paths:")
    for path in outputs:
        print(f"  {path}")
    print(f"Total planned output files: {len(outputs)}")
    print("Execution is disabled unless --execute is supplied.")


def writecsv(path: Path, rows: list[dict[str, object]]) -> None:
    path = assert_safe_output(path)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def seedall(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(y: np.ndarray, pred: np.ndarray, p_dog: np.ndarray) -> dict[str, object]:
    pr, re, f1, _ = precision_recall_fscore_support(
        y, pred, labels=[0, 1], average=None, zero_division=0
    )
    mp, mr, mf, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(mf),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "cat_precision": float(pr[0]),
        "cat_recall": float(re[0]),
        "cat_f1": float(f1[0]),
        "dog_precision": float(pr[1]),
        "dog_recall": float(re[1]),
        "dog_f1": float(f1[1]),
        "cat_average_precision": float(average_precision_score(1 - y, 1.0 - p_dog)),
        "dog_average_precision": float(average_precision_score(y, p_dog)),
        "cat_roc_auc": float(roc_auc_score(1 - y, 1.0 - p_dog)),
        "dog_roc_auc": float(roc_auc_score(y, p_dog)),
        "dog_probability_brier": float(brier_score_loss(y, p_dog)),
        "confusion_matrix_cat_dog": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def collect(model, masked: bool, loader: DataLoader, condition: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: list[int] = []
    dog_probabilities: list[float] = []
    with torch.no_grad():
        for x, mask, y, _, _ in loader:
            xx = x.to(DEVICE)
            mm = mask.to(DEVICE)
            if masked and condition == "uniform":
                mm = torch.full_like(mm, 1.0 / 36.0)
            logits = model(xx, mask=mm) if masked else model(xx)
            labels.extend(y.tolist())
            dog_probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    return np.asarray(labels, dtype=np.int64), np.asarray(dog_probabilities, dtype=np.float64)


def select_cat_recall_threshold(
    y: np.ndarray,
    p_dog: np.ndarray,
    *,
    source_split: str,
    macro_f1_tolerance: float = MACRO_F1_TOLERANCE,
) -> tuple[float, dict[str, object]]:
    """Validation-only rule: max Cat recall under a macro-F1 noninferiority bound.

    Ties are broken by higher macro-F1, higher accuracy, closest cutoff to 0.50,
    then the smaller cutoff. The 0.50 cutoff is explicitly included, ensuring
    that at least one candidate meets the noninferiority bound.
    """
    if source_split != "validation":
        raise ValueError("Classification thresholds may be selected from validation data only")
    # Torch argmax resolves an exact class tie to Cat (class index zero).
    argmax_metrics = metrics(y, (p_dog > 0.50).astype(np.int64), p_dog)
    floor = float(argmax_metrics["macro_f1"]) - macro_f1_tolerance
    grid = np.round(
        np.arange(THRESHOLD_MIN, THRESHOLD_MAX + THRESHOLD_STEP / 2, THRESHOLD_STEP), 2
    )
    grid = sorted(set(map(float, grid)) | {0.50})
    feasible: list[tuple[tuple[float, ...], float, dict[str, object]]] = []
    for threshold in grid:
        result = metrics(y, (p_dog >= threshold).astype(np.int64), p_dog)
        if float(result["macro_f1"]) + 1e-12 < floor:
            continue
        rank = (
            float(result["cat_recall"]),
            float(result["macro_f1"]),
            float(result["accuracy"]),
            -abs(threshold - 0.50),
            -threshold,
        )
        feasible.append((rank, threshold, result))
    if not feasible:
        raise RuntimeError("Threshold rule has no feasible cutoff; expected 0.50 to be feasible")
    _, threshold, selected_metrics = max(feasible, key=lambda item: item[0])
    return threshold, {
        "threshold": threshold,
        "objective": "maximize_validation_cat_recall",
        "constraint": "validation_macro_f1 >= argmax_macro_f1 - 0.01",
        "macro_f1_tolerance": macro_f1_tolerance,
        "argmax_metrics": argmax_metrics,
        "selected_threshold_metrics": selected_metrics,
        "deterministic_tie_break": [
            "higher Cat recall",
            "higher macro-F1",
            "higher accuracy",
            "closest threshold to 0.50",
            "smaller threshold",
        ],
    }


def train_remedy(
    run: dict[str, object],
    trds,
    vads,
    weights: torch.Tensor,
    train_labels: np.ndarray,
) -> Path:
    name = str(run["run_name"])
    kind = str(run["architecture"])
    lam = run["lambda"]
    remedy = str(run["remedy"])
    seed = int(run["seed"])
    model, init_record = train.make_seeded_model(kind, seed)
    model.to(DEVICE)
    weights = weights.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce = nn.CrossEntropyLoss(weight=weights if remedy == "class_weighted_ce" else None)
    if remedy == "balanced_sampler":
        counts = np.bincount(train_labels, minlength=2)
        sample_weights = np.asarray([1 / counts[label] for label in train_labels], dtype=np.float64)
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights), num_samples=len(sample_weights), replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
        loader = DataLoader(trds, batch_size=BATCH, sampler=sampler, num_workers=0)
    else:
        loader = DataLoader(
            trds, batch_size=BATCH, shuffle=True, num_workers=0,
            generator=torch.Generator().manual_seed(seed),
        )
    vl = DataLoader(vads, batch_size=BATCH, shuffle=False, num_workers=0)
    ck_dir = assert_safe_output(OUTPUT_ROOT / "checkpoints/remedies" / name)
    log_dir = assert_safe_output(OUTPUT_ROOT / "logs/remedies" / name)
    ck_dir.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    history: list[dict[str, object]] = []
    best_accuracy = -1.0
    best_epoch = 0
    started = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        count = 0
        for x, mask, y, _, _ in loader:
            xx, mm, yy = x.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            if kind == "reference_baseline":
                logits = model(xx)
            else:
                logits = model(xx, mask=mm)
            loss = ce(logits, yy)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(y)
            count += len(y)
        sched.step()
        vy, vp = collect(model, kind == "two_head_masked", vl, "uniform")
        val_argmax = metrics(vy, (vp > 0.50).astype(np.int64), vp)
        threshold, threshold_record = select_cat_recall_threshold(vy, vp, source_split="validation")
        history.append(
            {
                "epoch": epoch,
                "train_ce": loss_sum / count,
                "validation_accuracy_argmax": val_argmax["accuracy"],
                "validation_macro_f1_argmax": val_argmax["macro_f1"],
                "validation_cat_recall_argmax": val_argmax["cat_recall"],
                "validation_cat_recall_threshold": threshold_record["selected_threshold_metrics"]["cat_recall"],
                "validation_macro_f1_threshold": threshold_record["selected_threshold_metrics"]["macro_f1"],
                "validation_dog_threshold": threshold,
                "learning_rate": opt.param_groups[0]["lr"],
            }
        )
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "architecture": kind,
            "lambda": lam,
            "remedy": remedy,
            "run_name": name,
            "class_weights": weights.cpu().tolist(),
            "selection_condition": "uniform" if kind == "two_head_masked" else "ordinary",
        }
        torch.save(state, assert_safe_output(ck_dir / "final_epoch.pt"))
        if epoch in (5, 10, 15, 20):
            torch.save(state, assert_safe_output(ck_dir / f"epoch_{epoch:02d}.pt"))
        if float(val_argmax["accuracy"]) > best_accuracy:
            best_accuracy = float(val_argmax["accuracy"])
            best_epoch = epoch
            torch.save(
                {**state, "validation_accuracy": best_accuracy},
                assert_safe_output(ck_dir / "best_validation.pt"),
            )
        writecsv(log_dir / "training.csv", history)
        print(f"{name} epoch {epoch:02d}/{EPOCHS}", flush=True)

    metadata = {
        **run,
        "best_epoch": best_epoch,
        "best_validation_accuracy_argmax": best_accuracy,
        "checkpoint_selection": "highest validation accuracy under ordinary/Uniform inference",
        "threshold_rule": "validation Cat recall maximum subject to macro-F1 within 0.01 of argmax",
        "threshold_tie_break": ["macro-F1 desc", "accuracy desc", "distance to 0.50 asc", "threshold asc"],
        "matched_initialization": init_record,
        "class_weights": weights.cpu().tolist(),
        "weighting_source": "corrected training split class counts only" if remedy == "class_weighted_ce" else None,
        "training_seconds": time.time() - started,
    }
    metadata_path = assert_safe_output(log_dir / "metadata.json")
    with metadata_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(metadata, indent=2, default=str))
    return ck_dir / "best_validation.pt"


def recover_missing_metadata(run: dict[str, object]) -> None:
    """Record metadata for a fully trained run without retraining or rewriting its artifacts."""
    name = str(run["run_name"])
    kind = str(run["architecture"])
    seed = int(run["seed"])
    ck_dir = assert_safe_output(Path(run["checkpoint_dir"]))
    log_dir = assert_safe_output(Path(run["log_dir"]))
    best = torch.load(ck_dir / "best_validation.pt", map_location=DEVICE, weights_only=False)
    _, init_record = train.make_seeded_model(kind, seed)
    metadata = {
        "run_name": name,
        "architecture": kind,
        "lambda": run["lambda"],
        "remedy": run["remedy"],
        "seed": seed,
        "best_epoch": int(best["epoch"]),
        "best_validation_accuracy_argmax": float(best["validation_accuracy"]),
        "checkpoint_selection": "highest validation accuracy under ordinary/Uniform inference; earliest epoch retained on a tie",
        "threshold_rule": "validation Cat recall maximum subject to macro-F1 within 0.01 of argmax",
        "threshold_tie_break": ["macro-F1 desc", "accuracy desc", "distance to 0.50 asc", "threshold asc"],
        "matched_initialization": init_record,
        "class_weights": best.get("class_weights"),
        "weighting_source": "corrected training split class counts only" if run["remedy"] == "class_weighted_ce" else None,
        "training_seconds": None,
        "recovered_metadata_after_epoch20": True,
        "recovery_note": "Training log and checkpoints verified through epoch 20; only missing metadata was written. Training was not restarted.",
    }
    path = assert_safe_output(log_dir / "metadata.json")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(metadata, indent=2, default=str))


def run_experiment(resume: bool = False) -> None:
    inputs, runs = validate_preflight(resume=resume)
    print_preflight(inputs, runs)
    split_path = FROZEN_INPUT_ROOT / "config/experiment_b_split_ids.json"
    if not resume:
        if OUTPUT_ROOT.exists():
            raise FileExistsError(f"Output root appeared after preflight; refusing to continue: {OUTPUT_ROOT}")
        assert_safe_output(OUTPUT_ROOT).mkdir(parents=True, exist_ok=False)
        for directory in ("config", "tables", "predictions"):
            assert_safe_output(OUTPUT_ROOT / directory).mkdir(parents=True, exist_ok=False)
        split_copy = assert_safe_output(OUTPUT_ROOT / "config/experiment_b_split_ids.json")
        with split_copy.open("xb") as handle:
            handle.write(split_path.read_bytes())
        protocol_copy = assert_safe_output(OUTPUT_ROOT / "config/experiment_c_protocol.json")
        with protocol_copy.open("xb") as handle:
            handle.write(PLAN_PATH.read_bytes())
        input_manifest = {
            "read_only_input_root": str(FROZEN_INPUT_ROOT),
            "output_root": str(OUTPUT_ROOT),
            "inputs": [
                {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in inputs
                if path.is_file()
            ],
            "dataset_directories": [str(path) for path in inputs if path.is_dir()],
        }
        manifest_path = assert_safe_output(OUTPUT_ROOT / "config/input_manifest.json")
        with manifest_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(input_manifest, indent=2))
    else:
        # Preflight already verified the copied split/config and classified every run.
        pass

    global DEVICE
    torch.set_num_threads(min(4, torch.get_num_threads()))
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train.DEVICE = DEVICE
    images, trimaps = ds.detect_dataset_dirs(str(REPO_ROOT))
    samples, _ = ds.pair_images_and_trimaps(images, trimaps)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    by_id = {
        Path(path).stem: (path, ds.CLASS_TO_IDX[ds.breed_to_cat_dog(breed)], mask)
        for path, breed, mask in samples
    }
    train_rows = [by_id[sample_id] for sample_id in split["train"]]
    validation_rows = [by_id[sample_id] for sample_id in split["validation"]]
    test_rows = [by_id[sample_id] for sample_id in split["test"]]
    train_ds = exp.CachedMatrixDataset(train_rows, True)
    validation_ds = exp.CachedMatrixDataset(validation_rows, False)
    test_ds = exp.CachedMatrixDataset(test_rows, False)
    labels = np.asarray([label for _, label, _ in train_rows], dtype=np.int64)
    counts = np.bincount(labels, minlength=2)
    class_weights = torch.tensor(labels.size / (2 * counts), dtype=torch.float32)

    run_checkpoints: dict[str, Path] = {}
    for seed in SEEDS:
        for architecture, prefix, lam in (
            ("reference_baseline", "reference_baseline", None),
            ("two_head_masked", "lambda_0p00", LAM),
        ):
            control_name = f"{prefix}_seed{seed}"
            run_checkpoints[f"{prefix}_cross_entropy_seed{seed}"] = (
                FROZEN_INPUT_ROOT / "checkpoints" / control_name / "best_validation.pt"
            )
    run_checkpoints.update(
        {
            str(run["run_name"]): OUTPUT_ROOT / "checkpoints/remedies" / str(run["run_name"]) / "best_validation.pt"
            for run in runs
        }
    )
    for run in runs:
        state = str(run["resume_state"])
        if state == "complete":
            print(f"Skipping verified completed run without changes: {run['run_name']}", flush=True)
            continue
        if state == "complete_metadata_missing":
            recover_missing_metadata(run)
            print(f"Recovered metadata only; preserved training artifacts: {run['run_name']}", flush=True)
            continue
        if state != "not_started":
            raise RuntimeError(f"Unrecognized run state {state!r}; refusing action for {run['run_name']}")
        train_remedy(run, train_ds, validation_ds, class_weights, labels)

    # Classification uses the test split. Re-validate every training artifact
    # first so no test inference starts unless the full remedy matrix is intact.
    for run in runs:
        state = inspect_existing_run(run)
        if state != "complete":
            raise RuntimeError(
                f"Training verification failed before classification for {run['run_name']}: {state}"
            )
    print("All 12 remedy logs, checkpoints, and metadata verified; beginning classification validation.", flush=True)

    result_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    threshold_records: dict[str, object] = {}
    for run_name, checkpoint_path in run_checkpoints.items():
        is_control = checkpoint_path.is_relative_to(FROZEN_INPUT_ROOT)
        if not is_control:
            checkpoint_path = assert_safe_output(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        if "reference_baseline" in run_name:
            kind, lam, masked = "reference_baseline", None, False
        else:
            kind, lam, masked = "two_head_masked", LAM, True
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        model = train.make_model(kind).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        conditions = ("ordinary",) if not masked else ("uniform", "trimap")
        val_loader = DataLoader(validation_ds, batch_size=BATCH, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0)
        for condition in conditions:
            used_condition = "uniform" if condition == "ordinary" else condition
            yv, pv = collect(model, masked, val_loader, used_condition)
            threshold, threshold_record = select_cat_recall_threshold(yv, pv, source_split="validation")
            key = f"{run_name}::{condition}"
            threshold_records[key] = threshold_record
            yt, pt = collect(model, masked, test_loader, used_condition)
            for decision_rule, cutoff in (("argmax", 0.50), ("validation_cat_recall_constrained", threshold)):
                pred = (pt > cutoff if decision_rule == "argmax" else pt >= cutoff).astype(np.int64)
                result_rows.append(
                    {
                        "model": run_name,
                        "architecture": kind,
                        "lambda": lam,
                        "seed": int(checkpoint["seed"]),
                        "condition": condition,
                        "checkpoint": str(checkpoint_path),
                        "checkpoint_epoch": int(checkpoint["epoch"]),
                        "decision_rule": decision_rule,
                        "dog_probability_threshold": cutoff,
                        "validation_macro_f1_argmax": threshold_record["argmax_metrics"]["macro_f1"],
                        "validation_macro_f1_floor": float(threshold_record["argmax_metrics"]["macro_f1"]) - MACRO_F1_TOLERANCE,
                        **metrics(yt, pred, pt),
                    }
                )
                for row, y, probability, prediction in zip(test_rows, yt, pt, pred):
                    prediction_rows.append(
                        {
                            "model": run_name,
                            "condition": condition,
                            "decision_rule": decision_rule,
                            "sample_id": Path(row[0]).stem,
                            "ground_truth": int(y),
                            "prob_dog": float(probability),
                            "dog_probability_threshold": cutoff,
                            "prediction": int(prediction),
                            "correct": int(prediction == y),
                        }
                    )
    writecsv(OUTPUT_ROOT / "tables/class_remedy_results.csv", result_rows)
    writecsv(OUTPUT_ROOT / "tables/class_remedy_predictions.csv", prediction_rows)
    threshold_path = assert_safe_output(OUTPUT_ROOT / "predictions/validation_class_thresholds.json")
    with threshold_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(threshold_records, indent=2))
    runs_path = assert_safe_output(OUTPUT_ROOT / "logs/remedies/training_runs.json")
    run_metadata = [
        json.loads((Path(run["log_dir"]) / "metadata.json").read_text(encoding="utf-8"))
        for run in runs
    ]
    with runs_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({"runs": run_metadata, "device": str(DEVICE), "seed_values": list(SEEDS)}, indent=2, default=str))
    print("Experiment C remedy training and classification evaluation complete.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the planned training and classification evaluation. Without this flag, only preflight runs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume only untouched runs after validating the existing output root; completed runs are skipped, partial runs abort.",
    )
    args = parser.parse_args()
    inputs, runs = validate_preflight(resume=args.resume)
    print_preflight(inputs, runs)
    if args.execute:
        run_experiment(resume=args.resume)


if __name__ == "__main__":
    main()
