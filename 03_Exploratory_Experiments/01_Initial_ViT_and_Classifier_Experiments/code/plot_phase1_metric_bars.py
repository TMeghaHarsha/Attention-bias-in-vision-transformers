"""Generate full-test metric bar charts for a Phase 1 run."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CONDITIONS = (
    ("one_head_baseline", "baseline", "One-head\nBaseline"),
    ("one_head_masked", "masked_uniform", "One-head\nMasked + Uniform"),
    ("one_head_masked", "masked_trimap", "One-head\nMasked + Trimap"),
    ("two_head_baseline", "baseline", "Two-head\nBaseline"),
    ("two_head_masked", "masked_uniform", "Two-head\nMasked + Uniform"),
    ("two_head_masked", "masked_trimap", "Two-head\nMasked + Trimap"),
)
COLORS = ("#4C78A8", "#F58518", "#E45756", "#4C78A8", "#F58518", "#E45756")
GRADCAM_METHODS = (
    ("pre_value", "Pre-value"),
    ("pre_layer_attention", "Pre-layer input"),
    ("post_attention", "Post-attention"),
)
IOU_METHODS = (("attention", "Attention"),) + GRADCAM_METHODS


def _load_rows(metrics_path: Path) -> list[dict[str, str]]:
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No evaluation records found in {metrics_path}")
    if any(row.get("split") != "held_out_test" for row in rows):
        raise ValueError("Metric bar charts require held_out_test records only.")
    return rows


def _means(rows: list[dict[str, str]], metric: str) -> dict[tuple[str, str], float]:
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if metric == "accuracy":
            value = float(row["label"] == row["predicted_class"])
        elif metric == "attention_foreground_ratio":
            value = float(row["attention_foreground_ratio"])
        elif metric == "attention_cosine_to_trimap":
            value = float(row["attention_cosine_to_trimap_patch_mask"])
        elif metric == "attention_iou":
            value = float(row["attention_iou_at_q75"])
        else:
            method, measure = metric.rsplit(":", 1)
            value = float(row[f"{method}_{measure}"])
        values[(row["architecture"], row["condition"])].append(value)

    expected = {(architecture, condition) for architecture, condition, _ in CONDITIONS}
    if set(values) != expected:
        raise ValueError(f"Expected the six Phase 1 model conditions; found {sorted(values)}")
    counts = {key: len(group) for key, group in values.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(f"Unequal test sample counts across conditions: {counts}")
    return {key: float(np.mean(group)) for key, group in values.items()}


def _plot_bars(
    output: Path,
    title: str,
    ylabel: str,
    series: list[tuple[str, dict[tuple[str, str], float], str]],
    *,
    ylim: tuple[float, float] | None = None,
) -> None:
    x = np.arange(len(CONDITIONS))
    width = 0.78 / len(series)
    fig, axis = plt.subplots(figsize=(12, 6.5))
    for index, (name, values, color) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        heights = [
            values[(architecture, condition)]
            for architecture, condition, _ in CONDITIONS
        ]
        bars = axis.bar(
            x + offset,
            heights,
            width=width * 0.92,
            label=name if len(series) > 1 else None,
            color=color if len(series) > 1 else COLORS,
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, height in zip(bars, heights):
            axis.annotate(
                f"{height:.3f}",
                (bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90 if len(series) > 2 else 0,
            )
    axis.set_xticks(x, [label for _, _, label in CONDITIONS])
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    if ylim:
        axis.set_ylim(*ylim)
    else:
        max_value = max(
            values[(architecture, condition)]
            for _, values, _ in series
            for architecture, condition, _ in CONDITIONS
        )
        axis.set_ylim(0, max(0.1, max_value * 1.22))
    if len(series) > 1:
        axis.legend(ncols=len(series), loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate(metrics_path: Path, output_dir: Path) -> None:
    rows = _load_rows(metrics_path)
    sample_counts: dict[str, int] = {}
    for architecture, condition, _ in CONDITIONS:
        count = sum(
            row["architecture"] == architecture and row["condition"] == condition
            for row in rows
        )
        sample_counts[f"{architecture}:{condition}"] = count

    accuracy = _means(rows, "accuracy")
    attention_foreground = _means(rows, "attention_foreground_ratio")
    attention_cosine = _means(rows, "attention_cosine_to_trimap")
    metrics = {
        "pre_value": _means(rows, "pre_value:foreground_ratio"),
        "pre_layer_attention": _means(rows, "pre_layer_attention:foreground_ratio"),
        "post_attention": _means(rows, "post_attention:foreground_ratio"),
        "attention_iou": _means(rows, "attention_iou"),
        "pre_value_iou": _means(rows, "pre_value:iou_at_q75"),
        "pre_layer_attention_iou": _means(rows, "pre_layer_attention:iou_at_q75"),
        "post_attention_iou": _means(rows, "post_attention:iou_at_q75"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_bars(
        output_dir / "01_attention_foreground_ratio.png",
        "Test Attention Foreground Ratio",
        "Attention mass inside trimap foreground / total attention mass",
        [("Attention", attention_foreground, "#72B7B2")],
        ylim=(0, 1),
    )
    _plot_bars(
        output_dir / "02_test_accuracy.png",
        "Held-out Test Accuracy",
        "Accuracy",
        [("Accuracy", accuracy, "#4C78A8")],
        ylim=(0, 1),
    )
    _plot_bars(
        output_dir / "03_gradcam_foreground_ratio.png",
        "Test Grad-CAM Foreground Ratio",
        "Attribution mass inside trimap foreground / total attribution mass",
        [
            ("Pre-value", metrics["pre_value"], "#4C78A8"),
            ("Pre-layer input", metrics["pre_layer_attention"], "#F58518"),
            ("Post-attention", metrics["post_attention"], "#54A24B"),
        ],
        ylim=(0, 1),
    )
    _plot_bars(
        output_dir / "04_attention_trimap_cosine_similarity.png",
        "Attention-to-Trimap Cosine Similarity",
        "Cosine similarity (6x6 attention map vs 6x6 trimap mask)",
        [("Attention vs trimap", attention_cosine, "#B279A2")],
        ylim=(0, 1),
    )
    _plot_bars(
        output_dir / "05_iou_at_q75.png",
        "Held-out Test Localization IoU (@ 75th-percentile threshold)",
        "IoU against trimap foreground",
        [
            ("Attention", metrics["attention_iou"], "#72B7B2"),
            ("Pre-value Grad-CAM", metrics["pre_value_iou"], "#4C78A8"),
            ("Pre-layer-input Grad-CAM", metrics["pre_layer_attention_iou"], "#F58518"),
            ("Post-attention Grad-CAM", metrics["post_attention_iou"], "#54A24B"),
        ],
        ylim=(0, 1),
    )

    has_rollout_ig = any("rollout_iou_at_q75" in row for row in rows)
    if has_rollout_ig:
        metrics["rollout_iou"] = _means(rows, "rollout:iou_at_q75")
        metrics["ig_iou"] = _means(rows, "integrated_gradients:iou_at_q75")
        _plot_bars(
            output_dir / "06_all_methods_localization_iou.png",
            "Held-out Test Localization IoU Across All Explanation Methods (@ q75)",
            "IoU against trimap foreground",
            [
                ("Attention", metrics["attention_iou"], "#72B7B2"),
                ("Rollout", metrics["rollout_iou"], "#4E79A7"),
                ("Pre-value Grad-CAM", metrics["pre_value_iou"], "#A0CBE8"),
                ("Pre-layer Grad-CAM", metrics["pre_layer_attention_iou"], "#F28E2B"),
                ("Post-attn Grad-CAM", metrics["post_attention_iou"], "#59A14F"),
                ("Integrated Grads", metrics["ig_iou"], "#E15759"),
            ],
            ylim=(0, 1),
        )

    checkpoint_by_condition = {
        f"{row['architecture']}:{row['condition']}": {
            "path": row["checkpoint"],
            "epoch": int(row["checkpoint_epoch"]),
        }
        for row in rows
    }
    charts_list = [
        "01_attention_foreground_ratio.png",
        "02_test_accuracy.png",
        "03_gradcam_foreground_ratio.png",
        "04_attention_trimap_cosine_similarity.png",
        "05_iou_at_q75.png",
    ]
    if has_rollout_ig:
        charts_list.append("06_all_methods_localization_iou.png")

    manifest = {
        "source_metrics": str(metrics_path.resolve()),
        "split": "held_out_test",
        "condition_sample_counts": sample_counts,
        "checkpoints": checkpoint_by_condition,
        "charts": charts_list,
        "definitions": {
            "attention_foreground_ratio": "Mean over test images of attention-map mass on trimap foreground divided by total attention-map mass.",
            "accuracy": "Mean fraction of correct predicted labels over test images.",
            "gradcam_foreground_ratio": "Mean over test images of each named Grad-CAM map mass on trimap foreground divided by total map mass.",
            "attention_cosine_similarity": "Mean cosine between each 6x6 attention map and its corresponding 6x6 ground-truth trimap patch mask.",
            "iou_at_q75": "Mean per-image IoU after thresholding each attention or Grad-CAM map at its 75th percentile against trimap foreground.",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Generated metric bar charts in {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    generate(args.metrics, args.output_dir)


if __name__ == "__main__":
    main()
