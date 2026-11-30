"""Build the Experiment C Markdown report from completed, new-root artifacts."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .run_experiment_b_remedies import OUTPUT_ROOT, assert_safe_output


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def render_report(output_root: Path = OUTPUT_ROOT) -> str:
    if output_root.resolve() != OUTPUT_ROOT.resolve():
        raise RuntimeError("Report generation is permitted only in the fixed Experiment C output root")
    classification = read_rows(output_root / "tables/class_remedy_results.csv")
    localization = read_rows(output_root / "tables/explanations/across_seed_summary.csv")
    faithfulness = read_rows(output_root / "tables/faithfulness/across_seed_summary.csv")
    if len(classification) != 54:
        raise RuntimeError(f"Expected 54 separate classification condition/decision rows, found {len(classification)}")
    if not localization or not faithfulness:
        raise RuntimeError("Explanation and faithfulness aggregates are incomplete")

    lines = [
        "# Experiment C: Multi-seed Cat-recall remedies and explanation evaluation",
        "",
        "## Design and safeguards",
        "",
        "The study used the frozen duplicate-grouped Experiment B split and seeds 42, 43, and 44. The ordinary baseline and masked λ=0 model were compared under ordinary, Uniform, and privileged Trimap inference as appropriate. Trimap results are oracle-conditioned and are not combined with mask-free results.",
        "",
        "New remedy checkpoints were selected by validation accuracy under ordinary inference for the baseline and Uniform inference for masked models. Strict improvement retains the earliest epoch on a tie. The six Experiment B cross-entropy control checkpoints were reused without modification.",
        "",
        "Dog-probability cutoffs were selected using validation data only: maximize Cat recall subject to macro-F1 being within 0.01 of validation argmax macro-F1. Argmax and thresholded test metrics are shown as separate decision rules. No method, model, threshold, or subset was selected from test performance.",
        "",
        "The exact 27 inference cells, fixed 40-image validation subset, and 100-image explanation/faithfulness test subset are recorded in `config/experiment_c_protocol.json`.",
        "",
        "## Classification results",
        "",
        "All 54 rows (27 condition cells × two decision rules) are in `tables/class_remedy_results.csv`. Per-image probabilities and decisions are in `tables/class_remedy_predictions.csv`. The complete test split has 1,114 images. Report each seed, means, sample SDs, class metrics, and calibration measures from those artifacts; do not collapse ordinary, Uniform, and Trimap results.",
        "",
        "## Localization results",
        "",
        "Six methods were evaluated on the same fixed 100 test IDs. Per-image class-stratified metrics are in `tables/explanations/`; per-seed means and image-bootstrap intervals are in `per_seed_summary.csv`; cross-seed means and sample SDs are in `across_seed_summary.csv`. Paired image-bootstrap method/control contrasts are in `paired_image_bootstrap.csv`.",
        "",
        "## Deletion/insertion faithfulness",
        "",
        "The five attribution methods and seeded random-order control used 6×6 patch rankings, 11 fractions, normalized-zero replacement, and the fixed ground-truth class target. Per-image curves and AUCs are in `tables/faithfulness/`; per-seed, cross-seed, and paired image-bootstrap summaries are reported in the adjacent summary tables. For Trimap cells, the ground-truth Trimap was held fixed during image perturbations; these are conditional privileged-input diagnostics.",
        "",
        "## Carry-forward correction to Experiment B narrative",
        "",
        "The saved Experiment B classification CSV supports baseline Cat recall 0.426 ± 0.061 and Dog recall 0.843 ± 0.041 across seeds; its section 5 prose values 0.434 and 0.849 are inconsistent with those rows. The frozen report remains unchanged.",
        "",
        "## Reproducibility and limitations",
        "",
        "Per-seed results and image-level intervals are provided. With three seeds, cross-seed SD is descriptive rather than strong population-level evidence. Deletion/insertion results are perturbation evidence and do not establish causal explanation quality. Trimap-conditioned results use ground-truth mask information.",
        "",
        "See `config/experiment_c_protocol.json` for the complete matrix, checkpoints, methods, selection rules, and image IDs.",
        "",
    ]
    return "\n".join(lines)


def write_report(output_root: Path = OUTPUT_ROOT) -> Path:
    path = assert_safe_output(output_root / "REPORT.md")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite Experiment C report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = render_report(output_root)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(report)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write REPORT.md after all Stage 2 artifacts exist")
    args = parser.parse_args()
    if not args.write:
        raise SystemExit("No report generated. Use --write after Stage 2 completes.")
    print(write_report())


if __name__ == "__main__":
    main()
