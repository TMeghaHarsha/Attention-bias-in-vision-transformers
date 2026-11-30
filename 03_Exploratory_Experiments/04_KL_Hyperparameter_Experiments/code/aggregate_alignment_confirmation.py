"""Create a protocol-matched summary from frozen prior runs and Experiment G."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "results/experiment_G_lambda_final_confirmation_20261029_01"
SOURCES = {
    "B": PROJECT / "results/experiment_B_validation_faithfulness_20261028_02",
    "D": PROJECT / "results/experiment_D_alignment_lambda_extension_20261029_01",
    "F": PROJECT / "results/experiment_F_alignment_lambda_refinement_20261029_01",
    "G": OUT,
}
PROTECTED = [SOURCES[k].resolve() for k in ("B", "D", "F")]


def read_metrics():
    reevaluated = SOURCES["G"] / "tables/protocol_matched_full_test_classification.csv"
    reevaluated_loc = SOURCES["G"] / "tables/protocol_matched_full_test_localization.csv"
    if reevaluated.is_file() and reevaluated_loc.is_file():
        # Prefer the fresh, centralized re-evaluation so every historical and
        # new checkpoint is summarized from one evaluator invocation/protocol.
        return (pd.read_csv(reevaluated).assign(source="G_reevaluated"),
                pd.read_csv(reevaluated_loc).assign(source="G_reevaluated"))
    cls_parts, loc_parts = [], []
    for name in ("B", "D", "F", "G"):
        root = SOURCES[name]
        c = pd.read_csv(root / "tables/classification_metrics.csv")
        l = pd.read_csv(root / "tables/localization_metrics.csv")
        if name == "D":
            # The staged lambda=.50 run was intentionally stored in separate
            # files by the original extension workflow.
            c50 = root / "tables/classification_metrics_lambda_0p50.csv"
            l50 = root / "tables/localization_metrics_lambda_0p50.csv"
            if not c50.is_file() or not l50.is_file():
                raise FileNotFoundError("Saved lambda=.50 staged evaluation is incomplete")
            c = pd.concat([c, pd.read_csv(c50)], ignore_index=True)
            l = pd.concat([l, pd.read_csv(l50)], ignore_index=True)
        cls_parts.append(c.assign(source=name))
        loc_parts.append(l.assign(source=name))
    cls = pd.concat(cls_parts, ignore_index=True)
    loc = pd.concat(loc_parts, ignore_index=True)
    return cls, loc


def aggregate() -> tuple[pd.DataFrame, pd.DataFrame]:
    cls, loc = read_metrics()
    # One row per seed, condition, lambda; all IoU values are the saved
    # validation-thresholded learned_mean evaluation on the frozen 1,114 IDs.
    loc = loc[(loc.map_type == "learned_mean") & (loc.split == "test")].copy()
    cls = cls.copy()
    cls.loc[cls.condition == "reference", "condition"] = "ordinary"
    loc.loc[loc.condition == "reference", "condition"] = "ordinary"

    joined = cls.merge(
        loc[["model_id", "condition", "mean_iou", "n", "threshold_from_validation", "source"]],
        on=["model_id", "condition"], suffixes=("_classification", "_localization"),
        validate="one_to_one")
    joined["lambda"] = pd.to_numeric(joined["lambda"], errors="coerce")
    summary = []
    for (condition, lam), group in joined.groupby(["condition", "lambda"], dropna=False):
        group = group.sort_values("seed")
        if condition == "ordinary":
            lam_label = "N/A"
        else:
            lam_label = f"{float(lam):.2f}"
        row = {"Condition": "Ordinary Baseline" if condition == "ordinary" else
              ("Masked + Uniform" if condition == "uniform" else "Masked + Trimap (oracle/diagnostic)"),
              "lambda": lam_label,
              "n_seeds": len(group),
              "seed_values": ";".join(str(int(x)) for x in group.seed),
              "Accuracy (mean ± sample SD)": f"{group.accuracy.mean():.3f} ± {group.accuracy.std(ddof=1):.3f}",
              "Macro-F1 (mean ± sample SD)": f"{group.macro_f1.mean():.3f} ± {group.macro_f1.std(ddof=1):.3f}",
              "Foreground IoU (mean ± sample SD)": f"{group.mean_iou.mean():.3f} ± {group.mean_iou.std(ddof=1):.3f}",
              "mean_accuracy": group.accuracy.mean(), "sd_accuracy": group.accuracy.std(ddof=1),
              "mean_macro_f1": group.macro_f1.mean(), "sd_macro_f1": group.macro_f1.std(ddof=1),
              "mean_foreground_iou": group.mean_iou.mean(), "sd_foreground_iou": group.mean_iou.std(ddof=1),
              "test_images_per_seed": ";".join(str(int(x)) for x in group.n_localization),
              "validation_thresholds": ";".join(f"{int(s)}:{t:.2f}" for s, t in zip(group.seed, group.threshold_from_validation)),
              "sources": ";".join(sorted(set(group.source_classification) | set(group.source_localization)))}
        summary.append(row)
    sdf = pd.DataFrame(summary)
    expected = 19  # one ordinary baseline plus 9 lambda values in 2 conditions
    if len(sdf) != expected:
        raise RuntimeError(f"Expected {expected} consolidated rows, found {len(sdf)}")
    required = {(c, round(v, 2)) for c in ("uniform", "trimap")
                for v in (0.00, 0.05, 0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50)}
    actual = {("uniform" if x.startswith("Masked + Uniform") else "trimap", float(lam))
              for x, lam in zip(sdf.Condition, sdf["lambda"]) if lam != "N/A"}
    if actual != required:
        raise RuntimeError(f"Missing/extra condition-lambda cells: missing={required-actual}, extra={actual-required}")
    sdf["Absolute IoU change vs λ=0"] = "N/A"
    sdf["Relative IoU improvement (%)"] = "N/A"
    for condition, label in (("uniform", "Masked + Uniform"),
                             ("trimap", "Masked + Trimap (oracle/diagnostic)")):
        ref_rows = sdf[(sdf.Condition == label) & (sdf["lambda"] == "0.00")]
        if len(ref_rows) != 1:
            raise RuntimeError(f"Expected one λ=0 reference for {condition}")
        reference_iou = float(ref_rows.iloc[0].mean_foreground_iou)
        for idx in sdf.index[sdf.Condition == label]:
            value = float(sdf.at[idx, "mean_foreground_iou"])
            change = value - reference_iou
            relative = (change / reference_iou * 100.0) if reference_iou else float("nan")
            sdf.at[idx, "Absolute IoU change vs λ=0"] = f"{change:+.4f}"
            sdf.at[idx, "Relative IoU improvement (%)"] = f"{relative:+.1f}%"
    # Stable presentation order: ordinary, then each practical Uniform lambda,
    # then each oracle Trimap lambda.
    order = {"Ordinary Baseline": 0, "Masked + Uniform": 1,
             "Masked + Trimap (oracle/diagnostic)": 2}
    sdf["_condition_order"] = sdf.Condition.map(order)
    sdf["_lambda_order"] = pd.to_numeric(sdf["lambda"], errors="coerce").fillna(-1)
    sdf = sdf.sort_values(["_condition_order", "_lambda_order"]).drop(columns=["_condition_order", "_lambda_order"])

    # Within-seed paired IoU differences for the focal three lambdas, only on
    # matched seeds 42-46. The t interval is descriptive and not a significance claim.
    focal = joined[(joined.condition.isin(["uniform", "trimap"])) & joined["lambda"].isin([0.35, 0.40, 0.45])]
    paired_rows = []
    for cond in ("uniform", "trimap"):
        pivot = focal[focal.condition == cond].pivot(index="seed", columns="lambda", values="mean_iou").dropna()
        for other in (0.35, 0.45):
            delta = (pivot[0.40] - pivot[other]).astype(float)
            n = len(delta)
            mean = float(delta.mean())
            sd = float(delta.std(ddof=1))
            # t(0.975,4)=2.776 for n=5; for any partial table use normal 1.96 only descriptively.
            critical = 2.776 if n == 5 else 1.96
            half = critical * sd / np.sqrt(n) if n > 1 else float("nan")
            paired_rows.append({"condition": cond, "contrast": f"0.40 minus {other:.2f}",
                                "n_matched_seeds": n, "seed_values": ";".join(map(str, pivot.index.tolist())),
                                "paired_iou_differences": ";".join(f"{x:.6f}" for x in delta),
                                "mean_paired_difference": mean, "sample_sd_paired_difference": sd,
                                "descriptive_95pct_t_interval_low": mean-half,
                                "descriptive_95pct_t_interval_high": mean+half,
                                "wins_for_lambda_0p40": int((delta > 0).sum()),
                                "note": "small-n descriptive interval; not a statistical-significance claim"})
    return sdf, pd.DataFrame(paired_rows)


def main():
    if not OUT.is_dir():
        raise FileNotFoundError(f"Experiment G output is missing: {OUT}")
    for root in PROTECTED:
        if OUT.resolve() == root or OUT.resolve() in root.parents or root in OUT.resolve().parents:
            raise RuntimeError(f"Output overlaps frozen experiment: {root}")
    for name in ("consolidated_confirmation_results_same_protocol.csv", "paired_seed_comparisons_same_protocol.csv", "confirmation_report_same_protocol.md"):
        if (OUT / "tables" / name).exists() if name.endswith(".csv") else (OUT / name).exists():
            raise FileExistsError(f"Refusing to overwrite existing result: {name}")
    summary, paired = aggregate()
    table_path = OUT / "tables/consolidated_confirmation_results_same_protocol.csv"
    pair_path = OUT / "tables/paired_seed_comparisons_same_protocol.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(table_path, index=False)
    paired.to_csv(pair_path, index=False)
    report = [
        "# Final alignment-loss λ confirmation",
        "",
        "## Evaluation consistency",
        "All summarized predictions use the frozen Experiment B split (SHA-256 `97bca0e839aaa5cfc2e20ba7e09718d16eced2722019117bb521df437059dec2`). Localization uses learned-mean attention, bilinear 6×6→96×96 upsampling, max normalization, a threshold selected on validation data only from 0.05–0.95 in 0.05 increments, and foreground from trimap label 1 resized with nearest-neighbor interpolation. Test-set threshold selection was not used.",
        "",
        "The Experiment C baseline IoU (0.344 ± 0.001) and Experiment B baseline IoU (0.307 ± 0.003) differ because their evaluation pipelines differed. Experiment C used a fixed balanced 100-image test subset (50 cats and 50 dogs), selected its IoU threshold on a 40-image validation subset, and min-max normalized the upsampled attention map. Experiment B used the full 1,114-image test split, selected the threshold on the full validation split, and divided the upsampled attention map by its maximum without subtracting its minimum. Both use the same learned-head attention concept, but the subset, threshold-selection data, and normalization differ. This confirmation uses Experiment B's full-split procedure throughout, making 0.307 ± 0.003 the protocol-matched baseline.",
        "",
        "## Paired-seed comparison",
        "See `tables/paired_seed_comparisons_same_protocol.csv` for within-seed λ=0.40 minus λ=0.35/0.45 IoU differences. Five-seed intervals are descriptive small-sample t intervals and do not establish statistical significance.",
        "",
        "## Safeguards",
        "Only standard CE was used, with no class-balancing method. Existing B/D/F result folders were read only. The Trimap row is an oracle/diagnostic condition because it uses ground-truth masks at inference; Uniform is the practical localization comparison.",
        "",
        "## Consolidated results",
        "All entries are mean ± sample SD across seeds: n=3 generally, n=5 for λ=0.35, 0.40, and 0.45. IoU changes are computed from unrounded means against each condition's λ=0 reference.",
        "",
    ]
    headers = ["Condition", "λ", "Accuracy (mean ± SD)", "Macro-F1 (mean ± SD)",
               "Foreground IoU (mean ± SD)", "Absolute IoU change vs λ=0", "Relative IoU improvement"]
    report.append("| " + " | ".join(headers) + " |")
    report.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in sdf.iterrows():
        vals = [row["Condition"], row["lambda"], row["Accuracy (mean ± sample SD)"],
                row["Macro-F1 (mean ± sample SD)"], row["Foreground IoU (mean ± sample SD)"],
                row["Absolute IoU change vs λ=0"], row["Relative IoU improvement (%)"]]
        report.append("| " + " | ".join(str(v) for v in vals) + " |")
    report.extend(["", f"CSV: `tables/{table_path.name}`."])
    (OUT / "confirmation_report_same_protocol.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"WROTE {table_path} rows={len(summary)}")
    print(f"WROTE {pair_path} rows={len(paired)}")


if __name__ == "__main__":
    main()
