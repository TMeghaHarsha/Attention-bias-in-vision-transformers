# Experiment C — Preliminary explainability comparison (four-image smoke)

> This report preserves the preliminary smoke-stage analysis. The complete Stage 2 validation comparison is now available in [`stage_2_validation_comparison.md`](stage_2_validation_comparison.md); use that report for full-validation conclusions.

## Executive summary

The toolkit is implemented and passed unit tests. A small, frozen four-image validation smoke compared existing Grad-CAM with Grad-CAM++, two explicitly labeled SS-CAM classifier adaptations, Integrated Gradients, and an adapted VX-CODE search. This is a smoke-stage diagnostic only. There is no evidence to select a final winner. SS-Grad-CAM classifier adaptation had the highest mean foreground IoU on the four dog-target maps at threshold 0.20 (0.329); Grad-CAM was higher than Grad-CAM++ on both targets. The target-wise ordering differs, and all estimates are highly uncertain at n=4.

IG required the most gradient evaluations as steps increased. Its one-image convergence check suggests useful stability around 32–64 steps, but the four-image comparison used 16 steps to limit CPU work. VX-CODE adaptation needed 52 model-evaluation images per explanation with 36 singleton patch scores, four shortlisted candidates and r=2, compared with one forward/backward for CAM methods. Insertion/deletion needed an additional 26 model evaluations per method-image and is listed separately.

## Model, checkpoint, and protocol

Model is the existing 96×96 two-head ViT + CNN classifier, with 36 patches, two transformer layers, ImageNet normalization and cat=0/dog=1. The reference is the preserved ordinary CE seed-42 checkpoint (SHA `7754e4dd15d4b4404f5bfb0775e997e4ad7f94955a9651bc3ec85cf1892e20e4`). Frozen split SHA: `97bca0e839aaa5cfc2e20ba7e09718d16eced2722019117bb521df437059dec2`. Four fixed validation IDs: `Abyssinian_1`, `american_bulldog_104`, `Abyssinian_10`, `american_bulldog_113`. The first two were correctly classified, the latter two misclassified. Every method generated explicit cat and dog targets. Ground-truth trimaps were only accessed by evaluation code.

Metrics evaluate each positive normalized display map at thresholds 0.05, 0.10, 0.20, 0.30, 0.50. Signed IG and VX maps additionally have negative attribution maps evaluated separately in `localization.csv`. The compact table below shows threshold 0.20 positive-map results. FAR/BAR are normalized activation mass inside/outside the trimap foreground and therefore do not change with the pixel threshold. Pointing accuracy likewise remains constant per map.

## Localization at threshold 0.20 (positive maps, n=4 images per target)

| Method | Target | IoU | Pointing | FAR | BAR | FG coverage |
|---|---:|---:|---:|---:|---:|---:|
| Existing Grad-CAM | Cat | 0.175 | 0.000 | 0.177 | 0.823 | 0.583 |
| Grad-CAM++ | Cat | 0.141 | 0.250 | 0.184 | 0.816 | 0.434 |
| SS-Grad-CAM (adaptation) | Cat | 0.191 | 0.250 | 0.264 | 0.736 | 0.491 |
| SS-Grad-CAM++ (adaptation) | Cat | 0.175 | 0.250 | 0.242 | 0.758 | 0.394 |
| Integrated Gradients, 16 steps | Cat | 0.041 | 0.000 | 0.222 | 0.778 | 0.053 |
| VX-CODE (adaptation) | Cat | 0.073 | 0.500 | 0.276 | 0.724 | 0.078 |
| Existing Grad-CAM | Dog | 0.277 | 0.500 | 0.434 | 0.566 | 0.435 |
| Grad-CAM++ | Dog | 0.217 | 0.750 | 0.422 | 0.578 | 0.342 |
| SS-Grad-CAM (adaptation) | Dog | 0.329 | 0.750 | 0.489 | 0.511 | 0.524 |
| SS-Grad-CAM++ (adaptation) | Dog | 0.190 | 0.500 | 0.383 | 0.617 | 0.370 |
| Integrated Gradients, 16 steps | Dog | 0.075 | 0.500 | 0.262 | 0.738 | 0.107 |
| VX-CODE (adaptation) | Dog | 0.153 | 0.500 | 0.506 | 0.494 | 0.164 |

Complete threshold-by-threshold data and negative-map rows are in `results/smoke_20261030_12/localization.csv`; aggregated threshold-0.20 values are in `localization_summary_threshold_0p20.csv`. The four-image subset is far too small for performance claims.

## Faithfulness and sanity diagnostics

Insertion/deletion AUC used 12 patch steps, zero in normalized input space, and target logits. Each curve used 26 model evaluations (13 insertion + 13 deletion), separate from explanation generation.

| Image / target | Method | Insertion AUC | Deletion AUC |
|---|---|---:|---:|
| Abyssinian_1 / cat | IG 16 | 0.905 | -0.107 |
| Abyssinian_1 / cat | VX-CODE adaptation | 0.311 | 0.742 |
| american_bulldog_104 / dog | IG 16 | -0.312 | -0.502 |
| american_bulldog_104 / dog | VX-CODE adaptation | 0.154 | -1.133 |

These unstable, contrasting AUCs demonstrate sensitivity to image and ordering; they are not method quality scores by themselves. The complete CSV records score and baseline. Randomizing the final classifier layer on a copy changed the one inspected Grad-CAM map (Pearson r=0.435); this is one limited sanity check, not an exhaustive parameter-randomization study.

IG convergence on Abyssinian_1 cat target: 16→32, 32→64 and 64→128 normalized-map Pearson correlations were 0.99973, 0.99993 and 0.99998. Completeness errors were 0.01571, 0.000873, 0.0000176, 0.000183. The small rebound at 128 is consistent with approximation/numerical effects; this one sample does not establish universal convergence.

## Runtime and pass counts

Single CPU smoke timings below use two warm-up calls followed by five measured repeats on the fixed `Abyssinian_1` cat target; the CSV reports mean, median and sample standard deviation. They are a one-image timing microbenchmark, not broad per-image timings. Memory tracking is unavailable/not measured. Pass counts are single-example-equivalent model evaluations, not Python batch invocations.

| Method | Mean sec/image-target | Median sec | Forward evals | Backward evals | Memory |
|---|---:|---:|---:|---:|---|
| Existing Grad-CAM | 0.00865 | 0.00778 | 1 | 1 | N/A |
| Grad-CAM++ | 0.00295 | 0.00275 | 1 | 1 | N/A |
| SS-Grad-CAM adaptation | 0.00272 | 0.00259 | 1 | 1 | N/A |
| SS-Grad-CAM++ adaptation | 0.00292 | 0.00298 | 1 | 1 | N/A |
| Integrated Gradients, 16 steps | 0.02315 | 0.02312 | 18 | 16 | N/A |
| VX-CODE adaptation, 4 candidates, r=2 | 0.03707 | 0.03460 | 52 | 0 | N/A |

Faithfulness overhead adds 26 evaluations per method-image. The benchmark environment reported PyTorch CPU-only; no GPU timing is claimed. Runtime deviations between methods can be caused by Python hook/setup overhead at this small model size.

## Qualitative comparison

Eight comparison grids are in `results/smoke_20261030_12/*_comparison_grid.png`, showing each of four fixed images with trimap foreground and all methods for both cat and dog targets. Correct and incorrect examples were fixed in advance. In the inspected Abyssinian_1 cat-target grid, CAM variants highlight mixed animal/background regions, while 16-step IG is visibly noisy; this is a low-resolution, low-step smoke visualization and not a qualitative ranking. No images were selected by visual attractiveness.

## Compatibility and recommendation

| Method | Original model type | ViT compatibility | Adaptation | Implemented |
|---|---|---|---|---|
| Existing Grad-CAM | CNN/classifier-compatible | Direct via existing token target | None | Yes, reused |
| Grad-CAM++ | CNN classifier | Spatial-token feature grid | Token layer in place of conv layer | Yes |
| SS-Grad-CAM | Object detector, box-specific score | Spatial formula can apply to feature grid | Explicit class logit replaces box score | Yes, adaptation |
| SS-Grad-CAM++ | Object detector, box-specific score | Spatial formula can apply to feature grid | Explicit class logit replaces box score | Yes, adaptation |
| Integrated Gradients | General differentiable model | Direct | None | Yes |
| VX-CODE | Faster R-CNN / DETR detector | Not direct | Logit coalition reward; candidate restriction | Yes, adaptation |
| Attention rollout | ViT attention visualization | Direct attention access | Not class-specific | Not added |

Keep existing Grad-CAM as the reference. For the next experiment stage, compare Grad-CAM++ and both SS-CAM adaptations at full validation scale first; consider IG at 32 or 64 steps once runtime is budgeted. The current numbers do not support choosing one. VX-CODE adaptation is methodologically interesting for collective patch effects but is slower and defines a different game; retain it as a limited comparative analysis. Freeze any threshold on validation before a test-split report.

## Broader evaluation is not run

The full 1,112-image validation and 1,114-image test sets were not evaluated. Do not launch all test explanations until the sample-level adaptations and runtime are reviewed. Suggested next command for another validation-only, 32-step smoke (choose a new output path):

```powershell
python -m src.run_smoke --steps 32 --output results/smoke_20261030_09
```

The same runner can evaluate the frozen validation split with `--all-validation` after method review; `reports/further_evaluation_plan.md` records the exact command and compute accounting. Full test remains a separate, later stage.

## Files and results

- Implementation: `src/explainers.py`, `src/evaluation.py`, `src/run_smoke.py`.
- Tests: `tests/test_explainers.py`.
- Config and research: `configs/default_config.json`, `literature/`.
- Smoke: `results/smoke_20261030_12/` (maps, predictions, localization, runtime/pass counts, faithfulness, IG convergence and randomization sanity).
- Source inspection report: `reports/method_implementation_report.md`.
