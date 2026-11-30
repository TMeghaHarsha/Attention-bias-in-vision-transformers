"""Central human-facing report generation for one Phase 1 run."""
from __future__ import annotations

import datetime
from pathlib import Path

from .phase1_analysis import CONDITIONS, DISPLAY, markdown_table


def _fmt(value):
    return "n/a" if value is None else f"{value:.4f}"


def _pct(value, reference):
    return "n/a" if reference == 0 else f"{100.0 * value / abs(reference):.2f}%"


def _comparison(left, right, label, left_name, right_name):
    rows = []
    for metric, left_value, right_value in [
        ("Accuracy", left["classification"]["accuracy"], right["classification"]["accuracy"]),
        ("Precision", left["classification"]["precision_macro"], right["classification"]["precision_macro"]),
        ("Recall", left["classification"]["recall_macro"], right["classification"]["recall_macro"]),
        ("Macro F1", left["classification"]["f1_macro"], right["classification"]["f1_macro"]),
    ]:
        difference = left_value - right_value
        rows.append({"Metric": metric, left_name: _fmt(left_value), right_name: _fmt(right_value),
                     "Difference": _fmt(difference), "% change": _pct(difference, right_value)})
    for metric, title in [("foreground_ratio", "Foreground attention ratio"),
                          ("background_ratio", "Background attention ratio"),
                          ("cosine", "Attention cosine"), ("pearson", "Attention Pearson"),
                          ("spearman", "Attention Spearman"), ("iou", "Attention IoU"),
                          ("dice", "Attention Dice")]:
        left_value = left["attention"][metric]
        right_value = right["attention"][metric]
        difference = left_value - right_value
        rows.append({"Metric": title, left_name: _fmt(left_value), right_name: _fmt(right_value),
                     "Difference": _fmt(difference), "% change": _pct(difference, right_value)})
    for metric, title in [("foreground_ratio", "Grad-CAM foreground ratio"), ("iou", "Grad-CAM IoU")]:
        left_value = left["gradcam"][metric]
        right_value = right["gradcam"][metric]
        difference = left_value - right_value
        rows.append({"Metric": title, left_name: _fmt(left_value), right_name: _fmt(right_value),
                     "Difference": _fmt(difference), "% change": _pct(difference, right_value)})
    return f"### {label}\n\n" + markdown_table(rows, ["Metric", left_name, right_name, "Difference", "% change"])


def write_run_report(run_path: Path, cfg: dict, pairing, split_sizes: tuple,
                     checkpoint_rows, classification, attention_summary,
                     gradcam_summary, verification_text, resemblance):
    by_condition = {row["condition"]: row for row in classification}

    def condition_data(condition):
        return {
            "classification": by_condition[condition],
            "attention": {key: value["mean"] for key, value in attention_summary[condition].items()},
            "gradcam": {key: value["mean"] for key, value in gradcam_summary[condition].items()},
        }

    class_rows = [{"Condition": DISPLAY[row["condition"]], "Accuracy": _fmt(row["accuracy"]),
                   "Precision": _fmt(row["precision_macro"]), "Recall": _fmt(row["recall_macro"]),
                   "Macro F1": _fmt(row["f1_macro"]), "N": row["n_samples"]} for row in classification]
    attention_rows = [{
        "Condition": DISPLAY[c], "Foreground": _fmt(attention_summary[c]["foreground_ratio"]["mean"]),
        "Background": _fmt(attention_summary[c]["background_ratio"]["mean"]),
        "Cosine": _fmt(attention_summary[c]["cosine"]["mean"]),
        "Pearson": _fmt(attention_summary[c]["pearson"]["mean"]),
        "Spearman": _fmt(attention_summary[c]["spearman"]["mean"]),
        "IoU": _fmt(attention_summary[c]["iou"]["mean"]),
        "Dice": _fmt(attention_summary[c]["dice"]["mean"]),
    } for c in CONDITIONS]
    gradcam_rows = [{"Condition": DISPLAY[c],
                     "Foreground ratio": _fmt(gradcam_summary[c]["foreground_ratio"]["mean"]),
                     "IoU": _fmt(gradcam_summary[c]["iou"]["mean"])} for c in CONDITIONS]
    checkpoint_table = [{"Model": row["model"], "Selection": row["selection"],
                         "Epoch": row["epoch"], "Checkpoint": row["checkpoint"]}
                        for row in checkpoint_rows]
    trimap = condition_data("masked_trimap")
    baseline = condition_data("baseline")
    uniform = condition_data("masked_uniform")
    train_size, val_size, test_size = split_sizes
    masked_accuracy = uniform["classification"]["accuracy"]
    baseline_accuracy = baseline["classification"]["accuracy"]
    report = [
        "# Phase 1 Run Report: Semantic Masking", "",
        "## 1. Run Information", "",
        f"- Run ID: `{run_path.name}`",
        f"- Report generated: `{datetime.datetime.now().isoformat(timespec='seconds')}`",
        "- Dataset: Oxford-IIIT Pets, binary cat/dog classification",
        f"- Paired images: {pairing.n_paired}; missing trimaps: {pairing.n_missing_trimap}; unparsable filenames: {pairing.n_unparsable_filename}",
        f"- Split sizes: train {train_size}, validation {val_size}, test {test_size}; seed {cfg['data']['seed']}",
        f"- Image size: {cfg['model']['img_size']} x {cfg['model']['img_size']}; patch size: {cfg['model']['patch_size']}; embedding dimension: {cfg['model']['embed_dim']}; MLP dimension: {cfg['model']['mlp_dim']}; dropout: {cfg['model']['dropout']}",
        f"- Transformer layers: {cfg['model']['num_layers']}; attention heads per layer: {cfg['model']['num_heads']}",
        f"- Batch size: {cfg['training']['batch_size']}; epochs: {cfg['training']['epochs']}; mask loss weight: {cfg['training']['mask_loss_weight']} (diagnostic only)", "",
        markdown_table(checkpoint_table, ["Model", "Selection", "Epoch", "Checkpoint"]),
        "## 2. Architecture", "",
        "| Model | Layer 1 | Layer 2 |", "|---|---|---|",
        "| Baseline | Head 1 learned; Head 2 learned | Head 1 learned; Head 2 learned |",
        "| Masked | Head 1 frozen/mask-guided; Head 2 learned | Head 1 frozen/mask-guided; Head 2 learned |", "",
        "To extend the existing dual-head experiment while preserving the one-fixed/one-learned design, we use Head 1 as the frozen mask-guided head and Head 2 as the learned head in both Transformer layers. This is a controlled continuation of the existing design, not a claim that the professor explicitly specified the freeze placement.", "",
        "## 3. Frozen / Learned Verification", "",
        "Head 1 is implemented as a registered buffer, so it is absent from optimizer parameter groups. Head 2 remains standard trainable Q/K/V attention.",
        f"Head 2 versus mask cosine diagnostic: `{resemblance:.6f}`; no mask imitation or auxiliary localization loss was used.", "",
        "```text", verification_text, "```", "",
        "## 4. Classification Results", "",
        markdown_table(class_rows, ["Condition", "Accuracy", "Precision", "Recall", "Macro F1", "N"]),
        "## 5. Attention Results", "",
        "Final encoder-layer attention is query-averaged. Foreground mass uses the actual continuous trimap patch distribution; top-k IoU uses the number of nonzero foreground patches.", "",
        markdown_table(attention_rows, ["Condition", "Foreground", "Background", "Cosine", "Pearson", "Spearman", "IoU", "Dice"]),
        "## 6. Grad-CAM Results", "",
        "Grad-CAM foreground ratio uses nonnegative CAM mass inside the actual foreground. IoU uses the top 25 percent of CAM pixels.", "",
        markdown_table(gradcam_rows, ["Condition", "Foreground ratio", "IoU"]),
        "## 7. Key Comparisons", "",
        _comparison(uniform, baseline, "PRIMARY: Masked Uniform - Baseline", "Masked Uniform", "Baseline"),
        _comparison(trimap, baseline, "DIAGNOSTIC: Masked Trimap - Baseline", "Masked Trimap", "Baseline"),
        _comparison(trimap, uniform, "DIAGNOSTIC: Masked Trimap - Masked Uniform", "Masked Trimap", "Masked Uniform"),
        "## 8. Interpretation", "",
        f"- PRIMARY baseline vs masked-uniform classification: accuracy {_fmt(baseline_accuracy)} vs {_fmt(masked_accuracy)}.",
        f"- PRIMARY attention: foreground ratio {_fmt(baseline['attention']['foreground_ratio'])} vs {_fmt(uniform['attention']['foreground_ratio'])}; cosine {_fmt(baseline['attention']['cosine'])} vs {_fmt(uniform['attention']['cosine'])}.",
        f"- PRIMARY Grad-CAM: foreground ratio {_fmt(baseline['gradcam']['foreground_ratio'])} vs {_fmt(uniform['gradcam']['foreground_ratio'])}; IoU {_fmt(baseline['gradcam']['iou'])} vs {_fmt(uniform['gradcam']['iou'])}.",
        f"- DIAGNOSTIC masked-trimap accuracy is {_fmt(trimap['classification']['accuracy'])}; the model was trained with trimaps in both masked conditions, and only test-time mask differs.",
        "- Overall interpretation: report classification and localization separately. Opposite movement is a tradeoff, not a simple success/failure label.", "",
        "## 9. Limitations", "",
        "- Only final encoder-layer attention is exposed.",
        "- The saved checkpoints are final-epoch checkpoints; no best-validation checkpoint is selected.",
        "- Attention alignment is not identical to causal explanation; Grad-CAM has independent normalization and resolution limitations.",
        "- Trimap boundary value 3 is treated as non-foreground.",
        "- Fixed Head 1 uses a seeded random orthogonal value projection.",
        "- Results use one fixed seed and one split.", "",
        "## 10. Phase 1 Decision", "",
        "This run shows whether the fixed semantic pathway changes measured behavior. The decision is the evidence in the tables above: classify the run as a classification improvement/degradation and a localization/alignment improvement/degradation independently, retaining the uniform-mask control.", "",
        "## 11. Recommended Next Experimental Question", "",
        "Before implementing Phase 2, test stability across additional fixed seeds or checkpoint-selection policies while keeping the architecture and training objective unchanged.", "",
        "## Raw Artifacts", "",
        "CSV/JSON metrics, plots, and separate visualization images are stored in this run directory. This `RUN_REPORT.md` is the single human-facing summary.",
    ]
    (run_path / "RUN_REPORT.md").write_text("\n".join(report), encoding="utf-8")
