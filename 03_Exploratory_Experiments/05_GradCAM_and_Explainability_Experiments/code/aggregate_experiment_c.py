"""Aggregate Experiment C per-image explanation and faithfulness artifacts."""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .run_experiment_b_remedies import OUTPUT_ROOT, assert_safe_output


BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 2718


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path = assert_safe_output(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite aggregate: {path}")
    if not rows:
        raise ValueError(f"Refusing to write empty aggregate: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _rng_for(key: str) -> np.random.Generator:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed = (BOOTSTRAP_SEED + int.from_bytes(digest[:4], "little")) % (2**32)
    return np.random.default_rng(seed)


def bootstrap_mean_interval(values: list[float], key: str) -> tuple[float, float]:
    if not values:
        raise ValueError("Cannot bootstrap an empty list")
    data = np.asarray(values, dtype=np.float64)
    rng = _rng_for(key)
    indices = rng.integers(0, len(data), size=(BOOTSTRAP_REPLICATES, len(data)))
    means = data[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _numeric(row: dict[str, str], key: str) -> float:
    return float(row[key])


def summarize_per_seed(
    rows: list[dict[str, str]], metrics: tuple[str, ...], domain: str
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        for stratum in ("overall", "cat", "dog"):
            if stratum == "overall" or (stratum == "cat" and int(row["class"]) == 0) or (
                stratum == "dog" and int(row["class"]) == 1
            ):
                key = (
                    row["cell_id"], row["run_name"], row["architecture"], row["remedy"],
                    row["seed"], row["condition"], row["method"], stratum,
                )
                grouped[key].append(row)
    result: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        for metric in metrics:
            values = [_numeric(row, metric) for row in group]
            low, high = bootstrap_mean_interval(values, "|".join(key) + "|" + metric)
            result.append(
                {
                    "domain": domain,
                    "cell_id": key[0],
                    "run_name": key[1],
                    "architecture": key[2],
                    "remedy": key[3],
                    "seed": int(key[4]),
                    "condition": key[5],
                    "method": key[6],
                    "stratum": key[7],
                    "metric": metric,
                    "n_images": len(values),
                    "mean": float(np.mean(values)),
                    "sample_sd_across_images": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "bootstrap95_low": low,
                    "bootstrap95_high": high,
                    "bootstrap_unit": "image",
                }
            )
    return result


def summarize_across_seeds(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in per_seed:
        key = (
            row["architecture"], row["remedy"], row["condition"], row["method"],
            row["stratum"], row["metric"],
        )
        grouped[key].append(row)
    result = []
    for key, group in sorted(grouped.items()):
        values = np.asarray([float(row["mean"]) for row in group], dtype=np.float64)
        result.append(
            {
                "architecture": key[0], "remedy": key[1], "condition": key[2], "method": key[3],
                "stratum": key[4], "metric": key[5], "n_seeds": len(values),
                "seed_values": ";".join(f"{row['seed']}:{float(row['mean']):.8g}" for row in group),
                "mean_across_seeds": float(values.mean()),
                "sample_sd_across_seeds": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "interpretation": "descriptive across three matched seeds",
            }
        )
    return result


def paired_bootstrap_by_seed(
    values_by_seed: dict[int, dict[str, float]], key: str
) -> dict[str, Any]:
    """Bootstrap shared image IDs, averaging paired differences over fixed seeds."""
    if not values_by_seed:
        raise ValueError("No paired seed data")
    seeds = sorted(values_by_seed)
    common_ids = set.intersection(*(set(values_by_seed[seed]) for seed in seeds))
    ids = sorted(common_ids)
    if not ids:
        raise ValueError("Paired comparison has no common sample IDs")
    matrix = np.asarray([[values_by_seed[seed][sample_id] for sample_id in ids] for seed in seeds])
    seed_means = matrix.mean(axis=1)
    rng = _rng_for(key)
    indices = rng.integers(0, len(ids), size=(BOOTSTRAP_REPLICATES, len(ids)))
    boot = matrix[:, indices].mean(axis=2).mean(axis=0)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "n_seeds": len(seeds),
        "n_images": len(ids),
        "mean_difference": float(seed_means.mean()),
        "sample_sd_across_seeds": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
        "bootstrap95_low": float(low),
        "bootstrap95_high": float(high),
        "bootstrap_unit": "paired image IDs; seed set held fixed",
        "seed_differences": ";".join(f"{seed}:{mean:.8g}" for seed, mean in zip(seeds, seed_means)),
    }


def _metric_records(
    rows: list[dict[str, str]], metric_names: tuple[str, ...]
) -> dict[tuple[str, ...], dict[str, float]]:
    result: dict[tuple[str, ...], dict[str, float]] = {}
    for row in rows:
        base = (
            row["cell_id"], row["run_name"], row["architecture"], row["remedy"],
            row["seed"], row["condition"], row["method"], row["sample_id"],
        )
        result[base] = {metric: float(row[metric]) for metric in metric_names}
    return result


def paired_contrasts(
    localization_rows: list[dict[str, str]], faithfulness_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    metric_sets = [
        (localization_rows, ("iou", "precision", "recall", "dice", "foreground_mass", "background_mass"), "localization"),
        (faithfulness_rows, ("deletion_auc", "insertion_auc"), "faithfulness"),
    ]
    for rows, metric_names, domain in metric_sets:
        records = _metric_records(rows, metric_names)
        # Method contrasts are paired within every exact model/seed/cell/image.
        method_groups: dict[tuple[str, ...], dict[str, tuple[str, dict[str, float]]]] = defaultdict(dict)
        for key, values in records.items():
            cell_id, run_name, architecture, remedy, seed, condition, method, sample_id = key
            group = (cell_id, run_name, architecture, remedy, seed, condition, sample_id)
            method_groups[group][method] = (sample_id, values)
        method_diffs: dict[tuple[str, ...], dict[int, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
        for group, methods in method_groups.items():
            if "learned_attention" not in methods:
                continue
            reference = methods["learned_attention"][1]
            for method, (_, values) in methods.items():
                if method == "learned_attention":
                    continue
                for metric in metric_names:
                    key = (group[2], group[3], group[5], method, "learned_attention", metric)
                    method_diffs[key][int(group[4])][group[6]] = values[metric] - reference[metric]

        # Remedy-versus-CE-control contrasts pair identical seeds, conditions, and image IDs.
        by_key: dict[tuple[str, ...], dict[str, tuple[str, dict[str, float]]]] = defaultdict(dict)
        for key, values in records.items():
            cell_id, run_name, architecture, remedy, seed, condition, method, sample_id = key
            group = (architecture, seed, condition, method, sample_id)
            by_key[group][remedy] = (run_name, values)
        remedy_diffs: dict[tuple[str, ...], dict[int, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
        for group, remedies in by_key.items():
            control = remedies.get("cross_entropy_control")
            if control is None:
                continue
            for remedy, (_, values) in remedies.items():
                if remedy == "cross_entropy_control":
                    continue
                for metric in metric_names:
                    key = (group[0], remedy, group[2], group[3], metric)
                    remedy_diffs[key][int(group[1])][group[4]] = values[metric] - control[1][metric]

        for contrast_type, diff_map in (("method_vs_learned_attention", method_diffs), ("remedy_vs_cross_entropy_control", remedy_diffs)):
            for key, per_seed in sorted(diff_map.items()):
                result = paired_bootstrap_by_seed(per_seed, domain + contrast_type + repr(key))
                output.append(
                    {
                        "domain": domain,
                        "contrast_type": contrast_type,
                        "architecture": key[0],
                        "treatment": key[1],
                        "condition": key[2],
                        "method": key[3],
                        "reference": key[4] if contrast_type == "method_vs_learned_attention" else "cross_entropy_control",
                        "metric": key[5] if contrast_type == "method_vs_learned_attention" else key[4],
                        **result,
                    }
                )
    return output


def aggregate_experiment_c(output_root: Path, plan: dict[str, Any]) -> None:
    if output_root.resolve() != OUTPUT_ROOT.resolve():
        raise RuntimeError("Aggregation is permitted only in the fixed Experiment C output root")
    cell_localization = []
    cell_faithfulness = []
    curve_rows = []
    for cell in plan["evaluation_cells"]:
        paths = {
            "localization": output_root / "tables/explanations" / f"{cell['cell_id']}_localization.csv",
            "faithfulness": output_root / "tables/faithfulness" / f"{cell['cell_id']}_metrics.csv",
            "curves": output_root / "tables/faithfulness" / f"{cell['cell_id']}_curves.csv",
        }
        cell_localization.extend(read_csv(paths["localization"]))
        cell_faithfulness.extend(read_csv(paths["faithfulness"]))
        curve_rows.extend(read_csv(paths["curves"]))

    loc_metrics = ("iou", "precision", "recall", "dice", "foreground_mass", "background_mass")
    faith_metrics = ("deletion_auc", "insertion_auc")
    loc_seed = summarize_per_seed(cell_localization, loc_metrics, "localization")
    faith_seed = summarize_per_seed(cell_faithfulness, faith_metrics, "faithfulness")
    loc_across = summarize_across_seeds(loc_seed)
    faith_across = summarize_across_seeds(faith_seed)
    paired = paired_contrasts(cell_localization, cell_faithfulness)
    write_csv(output_root / "tables/explanations/per_seed_summary.csv", loc_seed)
    write_csv(output_root / "tables/explanations/across_seed_summary.csv", loc_across)
    write_csv(output_root / "tables/explanations/paired_image_bootstrap.csv", [row for row in paired if row["domain"] == "localization"])
    write_csv(output_root / "tables/faithfulness/per_image_curves.csv", curve_rows)
    write_csv(output_root / "tables/faithfulness/per_seed_summary.csv", faith_seed)
    write_csv(output_root / "tables/faithfulness/across_seed_summary.csv", faith_across)
    write_csv(output_root / "tables/faithfulness/paired_image_bootstrap.csv", [row for row in paired if row["domain"] == "faithfulness"])

