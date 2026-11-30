# Experiment C protocol (prepared, not executed)

This protocol uses the frozen Experiment B split and checkpoints as read-only inputs. Its required output root is `C:\Users\thota\Desktop\BTP A\results\experiment_C_multiseed_remedies_explanations_20261028_01`. The directory is intentionally not created during Stage 1.

The machine-readable [protocol](experiment_c_protocol.json) enumerates all 18 model/seed/training-condition rows, all 27 inference/evaluation cells, each checkpoint path, each condition, the methods, and the fixed validation and test image IDs.

## Training matrix

All arms use seeds 42, 43, and 44. Keep the ordinary two-head baseline and masked D2 with λ=0. The masked arm is the validation-selected masked model used for the earlier Cat-recall diagnostic. Use the frozen Experiment B best-validation checkpoint as the CE control for each architecture and seed; train only the 12 remedy runs below.

| Architecture | λ | Training objective | Seeds | Ne3w runs |
|---|---:|---|---|---:|
| Ordinary baseline | — | Cross-entropy control from frozen checkpoints | 42, 43, 44 | 0 |
| Ordinary baseline | — | Training-count inverse-frequency weighted cross-entropy | 42, 43, 44 | 3 |
| Ordinary baseline | — | Inverse-frequency balanced sampler | 42, 43, 44 | 3 |
| Masked D2 | 0.00 | Cross-entropy control from frozen checkpoints | 42, 43, 44 | 0 |
| Masked D2 | 0.00 | Training-count inverse-frequency weighted cross-entropy | 42, 43, 44 | 3 |
| Masked D2 | 0.00 | Inverse-frequency balanced sampler | 42, 43, 44 | 3 |

Use 20 epochs, batch size 64, AdamW at 1e-4, weight decay 1e-4, and the saved cosine schedule. The class weights and sampler weights come only from the corrected training split. Select the best checkpoint by validation accuracy, using ordinary inference for the baseline and Uniform inference for masked models.

New remedy checkpoints use a strict validation-accuracy improvement rule, so an exact tie keeps the earliest epoch. The six frozen CE controls remain the saved Experiment B best-validation checkpoints, read-only and unchanged: they use the same corrected split, architecture, seed, and validation-accuracy criterion. Reusing them preserves the matched control results and avoids silently creating a new control training run.

Run names encode architecture, objective, and seed, for example `reference_baseline_class_weighted_ce_seed42` and `lambda_0p00_balanced_sampler_seed44`. The script preflight lists every run and every planned path before execution.

## Classification and threshold rule

Evaluate the full frozen 1,114-image test split. Report argmax separately from the validation-selected threshold result. For each model and inference condition, search Dog-probability thresholds 0.10–0.90 by 0.01 (including 0.50), maximize validation Cat recall subject to validation macro-F1 being at least argmax macro-F1 minus 0.01, then break ties by higher macro-F1, higher accuracy, cutoff closest to 0.50, and smaller cutoff. The test set must not select a checkpoint, cutoff, or condition.

Report accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1, confusion counts, Cat false negatives, per-class PR-AUC and ROC-AUC, and calibration/Brier score. Show all seed values, mean and sample SD across seeds, and paired differences against each architecture's CE control. Use paired image bootstrap intervals with the same test IDs; with three seeds, describe seed variation without strong significance claims.

## Inference conditions

- **Ordinary:** baseline without a mask.
- **Uniform:** masked model with fixed 1/36 mask distribution.
- **Trimap:** masked model with ground-truth foreground occupancy. Treat as a privileged oracle diagnostic and keep its results separate from ordinary and Uniform inference.

The 18 model/seed/training cells produce 27 inference cells: 9 ordinary, 9 Uniform, and 9 Trimap.

## Explanation and faithfulness cells

Run each of the 27 inference cells on the exact 100 test IDs and fixed 40 validation IDs listed in `experiment_c_protocol.json`. The test IDs are copied from the two saved Experiment B explanation artifacts and include the five continuity examples. Do not reselect the subset.

For every cell, evaluate learned attention, attention rollout, pre-value Grad-CAM, post-attention Grad-CAM, positive Integrated Gradients, and absolute Integrated Gradients. Use the fixed ground-truth class as the attribution target. Fit map thresholds only on the fixed validation IDs, separately for method, model, and inference condition; freeze them before test scoring. Report foreground IoU, precision, recall, Dice, foreground mass, class-stratified values, and IG completeness diagnostics.

For deletion/insertion, use the same 100 test IDs, the five faithfulness maps (the six localization maps above except absolute IG), a seeded random-order control, 6×6 patches, 11 fixed fractions from zero through all 36 patches, normalized-zero replacement, and target-class softmax probability. Report per-image curves, AUC, and paired image-bootstrap intervals. Under Trimap inference, hold the ground-truth Trimap fixed while perturbing image patches; label these scores as conditional oracle-input faithfulness, not mask-free deployment evidence.

The JSON enumerates the exact cell ID, checkpoint source, inference condition, method list, image-ID reference, and Trimap perturbation policy for every one of these evaluations.

Aggregation reports per-seed means and image-level SD/95% intervals, class-stratified results, mean and sample SD across the three seeds, per-image deletion/insertion curves and AUC, and paired image-bootstrap contrasts against learned attention and the architecture-matched CE control.

## Leakage and output safeguards

The frozen split, validation metrics, and six control checkpoints are read only from the Experiment B input root. Training writes only to the exact new Experiment C output root. The script rejects a missing output-root setting, an output path overlapping or containing the frozen directory, and any already-existing output directory (including an empty one). It defaults to preflight only; training and classification evaluation require `--execute`.

The separate `experiment_c_explanations.py`, `aggregate_experiment_c.py`, and `build_experiment_c_report.py` implement the 27-cell evaluator, aggregation, and report generation. Evaluation and report writing require explicit flags and are not run during Stage 1. Do not invoke the Experiment B explanation, sweep, figures, or report scripts with their old default roots.

## Review-only report correction

Do not edit the frozen Experiment B report. In a new report or review copy, replace the section 5 sentence “mean Cat recall is 0.434 while Dog recall is 0.849” with:

> Across the three saved baseline test rows, mean Cat recall is 0.426 (sample SD 0.061) and mean Dog recall is 0.843 (sample SD 0.041); Cat false negatives remain the main classification weakness.

This correction follows `tables/classification_metrics.csv`; the section 4 table already reports the supported rounded values.
