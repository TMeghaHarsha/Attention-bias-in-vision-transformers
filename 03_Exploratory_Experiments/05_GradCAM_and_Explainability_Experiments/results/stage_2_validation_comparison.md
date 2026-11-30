# Experiment C — Stage 2 full validation comparison

## Executive summary

Stage 2 evaluated six primary configurations on all 1,112 frozen validation images, for both explicit targets (cat and dog), using the ordinary seed-42 baseline. It did not train or fine-tune the model and did not read or score the test split. The checkpoint and frozen-split hashes matched their prescribed values, and the model state was unchanged after explanation generation.

There is no evidence for one best method across localization, faithfulness, runtime, and stability. At the prespecified positive-map threshold 0.20, SS-Grad-CAM classifier adaptation had the highest mean IoU for the cat target (0.274); SS-Grad-CAM++ adaptation had the highest for the dog target (0.154), narrowly above SS-Grad-CAM (0.150). Grad-CAM++ did not improve IoU over existing Grad-CAM. IG32 and IG64 maps were highly similar (mean Pearson r=0.99992 across 2,224 image-target pairs), and IG64 reduced mean absolute completeness error, but IG had low foreground IoU and substantially higher runtime. The four-image-per-target probability-based insertion/deletion results were mixed. VX-CODE was deterministic in the repeated order check, but remained a slower, constrained classifier adaptation with low cat-target localization.

## Scope, provenance, and protocol

- Reference: ordinary CE seed-42 `reference_baseline` / `two_head_baseline`; checkpoint SHA-256 `7754e4dd15d4b4404f5bfb0775e997e4ad7f94955a9651bc3ec85cf1892e20e4`.
- Split: 5,164 train / **1,112 validation** / 1,114 test IDs; frozen split SHA-256 `97bca0e839aaa5cfc2e20ba7e09718d16eced2722019117bb521df437059dec2`. All 1,112 unique validation IDs were verified and evaluated.
- Architecture: 96×96 RGB, 16×16 patches, 36 tokens on a 6×6 grid, two transformer blocks with two heads per block, final normalized token grid and CNN classification head. ImageNet preprocessing uses the existing `JointTransform(train=False)`. Class IDs are cat=0 and dog=1.
- Both target logits were explained independently for every image. Trimaps were accessed only after explanation generation by localization evaluation; foreground is trimap value 1.
- Model predictions were correct on 811/1,112 validation images (72.9%): 208/366 cats and 603/746 dogs. The four fixed faithfulness examples represent correct and incorrect cats and dogs.
- Methods: existing Grad-CAM, Grad-CAM++, SS-Grad-CAM classifier adaptation, SS-Grad-CAM++ classifier adaptation, IG32, and IG64. VX-CODE was evaluated separately on 40 predetermined images (10 from each true-class × prediction-correctness stratum), both targets.

The complete primary outputs are in `results/full_validation_comparison/stage2_full_20261030_01/`. Provenance, selected IDs, device, and hashes are in `provenance/`. The full per-image metric table separates explanation target from actual image class and includes all thresholds and signed IG maps; aggregated tables report means, sample standard deviations and medians across images. Those standard deviations describe variation across this validation sample, not variation across training seeds.

## Implementation review

Grad-CAM++ uses the final `model.norm` token representation as a 6×6 feature grid and the positive-gradient channel weighting. Its alpha coefficient uses the practical gradient-power form with the `exp(target logit)` score transform, an epsilon-clamped denominator, and finite-value handling. This is the common practical approximation; the code does not construct full second- and third-order autograd graphs.

The two SS methods are explicitly **classifier adaptations**, not exact detector-method reproductions. They use the caller-selected target-class logit in place of a detector's box-conditioned class score. SS-Grad-CAM uses spatially averaged gradients for channel weights and the per-channel normalized absolute-gradient spatial sensitivity map. SS-Grad-CAM++ substitutes the Grad-CAM++ weighted-gradient channel combination and retains that spatial map. Both use the same 6×6 token features. The method equations and adaptation limits are documented in `reports/method_implementation_report.md` and `literature/method_comparison.md`.

IG follows the straight baseline-to-input path with midpoint Riemann integration. Its baseline is zero in ImageNet-normalized space (dataset-mean RGB), not a black image. Channel attributions are summed for the spatial map; signed raw values are retained and positive and negative maps are stored separately. Mean completeness error fell from 0.005395 logit units at 32 steps to 0.002290 at 64 steps. Display maps are independently min-max normalized per image and target. The negative map is retained and evaluated separately; positive maps are used for the main localization and insertion/deletion ordering.

For localization, each positive (and, for IG, negative) display map is normalized independently to [0,1]. IoU/coverage use thresholds 0.05, 0.10, 0.20, 0.30, and 0.50. Pointing accuracy uses the maximum-activation pixel. FAR/BAR use the normalized activation mass and thus do not depend on the threshold. These conventions make maps comparable as spatial displays but discard absolute attribution scale; signed raw arrays remain saved separately. Grad-CAM++ and both SS adaptations have positive ReLU maps; IG's signed attributions are summed over channels before positive/negative splitting.

Tests and smoke checks: `python -m pytest tests -q` passed (3 tests); source syntax checks passed. The Stage 2 smoke on the four predetermined images covered all primary methods, both targets, probability/logit faithfulness, and VX; it confirmed finite outputs and unchanged model parameters before the full run. The complete run again verified the checkpoint state was unchanged.

## Full validation localization

Table below summarizes the **positive map** at threshold 0.20, pooled over actual cat and dog images (n=1,112 per explanation target). IoU shows mean ± sample SD; pointing accuracy, FAR, and foreground coverage are means. Table A also contains medians, BAR, negative attribution rows, actual image-class strata, all thresholds, and differences from Grad-CAM.

| Method | Cat target IoU | Cat pointing | Cat FAR / coverage | Dog target IoU | Dog pointing | Dog FAR / coverage |
|---|---:|---:|---:|---:|---:|---:|
| Existing Grad-CAM | 0.258 ± 0.181 | 0.300 | 0.302 / 0.624 | 0.129 ± 0.113 | 0.287 | 0.308 / 0.226 |
| Grad-CAM++ | 0.241 ± 0.177 | 0.309 | 0.301 / 0.554 | 0.128 ± 0.118 | 0.268 | 0.298 / 0.224 |
| SS-Grad-CAM adaptation | **0.274 ± 0.179** | **0.518** | 0.362 / 0.582 | 0.150 ± 0.115 | **0.394** | 0.335 / 0.270 |
| SS-Grad-CAM++ adaptation | 0.228 ± 0.171 | 0.452 | 0.348 / 0.446 | **0.154 ± 0.121** | 0.379 | 0.328 / 0.271 |
| IG32 | 0.055 ± 0.036 | 0.444 | 0.329 / 0.064 | 0.085 ± 0.040 | **0.533** | 0.352 / 0.105 |
| IG64 | 0.055 ± 0.036 | 0.443 | 0.329 / 0.064 | 0.085 ± 0.040 | **0.534** | 0.352 / 0.106 |

Grad-CAM++ did not outperform existing Grad-CAM in IoU: its difference was −0.0176 for the cat target and −0.00064 for the dog target. Its cat-target pointing score was slightly higher, but dog-target pointing was lower. The SS adaptations changed the trade-off: SS-Grad-CAM improved mean IoU over the baseline for both targets (+0.0157 cat, +0.0216 dog) and produced higher pointing scores, while SS-Grad-CAM++ decreased cat-target IoU (−0.0309) but improved dog-target IoU (+0.0256). These gains are target-dependent and localization-only.

IG's pointing scores were competitive or highest, especially for the dog target, but its maps covered relatively little of the foreground and had much lower IoU. A point at the foreground is not equivalent to a well-overlapping explanation. At threshold 0.20, the most favorable localization method depends on the target and metric; this does not identify the most faithful explanation.

Actual image class and prediction correctness also matter. For cat images explained for the cat target, CAM IoU was generally higher on incorrectly classified cats than on correctly classified cats (e.g. SS-Grad-CAM 0.351 vs 0.297). For dog images explained for the dog target, it was higher on correctly classified dogs than on incorrect dogs (SS-Grad-CAM 0.180 vs 0.115; SS-Grad-CAM++ 0.181 vs 0.113). This difference in direction cautions against summarizing the set by target class alone. Full correctness-stratified means/SDs and sample counts are in `table_A_correctness_summary.csv`.

## Faithfulness and sanity checks

Faithfulness used four fixed images, both explicit targets, 12 patch steps, a zero normalized-space replacement baseline, and positive-map patch order. The subset IDs were `Abyssinian_1` (correct cat), `Abyssinian_10` (incorrect cat), `american_bulldog_104` (correct dog), and `american_bulldog_113` (incorrect dog). Each map was scored using both target logit and target probability, with separate insertion and deletion AUCs. Each curve requires 26 model evaluations per reward (13 levels for insertion and deletion); these costs are excluded from explanation-generation runtimes.

Probability is the more readily interpretable bounded primary reward. Logit AUCs are preserved in Table C, including negative dog-target values; they are not rescaled. Logits can be negative and have arbitrary scale, while probabilities compress changes near 0 and 1. On these four images, IG64 had the highest cat-target probability insertion AUC (0.793, SD 0.076), and Grad-CAM++ had the highest dog-target insertion AUC (0.462, SD 0.102). Lower deletion AUC is usually preferable: IG64 was lowest for cat target (0.527, SD 0.100), while SS-Grad-CAM was lowest for dog target (0.217, SD 0.112). The method that looks strongest changes by target and by curve direction. With n=4 per target, these values do not establish a faithfulness winner, and insertion/deletion is sensitive to the baseline and can move images off-distribution.

Faithfulness scoring time was measured separately from explanation generation: mean 51.0 ms per logit curve and 49.7 ms per probability curve, 4.84 seconds total for 96 curves. Each curve used 26 model evaluations. The AUCs were reproduced exactly when timing the saved protocol.

IG32-to-IG64 positive-map correlation was 0.99992 ± 0.00003 across 2,224 image-target maps, suggesting the displayed maps were already stable at 32 steps for this implementation and dataset. Completeness improved at 64 steps. This stability does not rescue IG's low foreground overlap, and the extra integration cost should be justified by the use case.

Changing the target class produced different maps: cat-versus-dog map correlations were negative on average for all methods with finite correlations. Constant/zero maps have undefined correlations and are excluded from the reported finite means (n shown in Table D). Final-classifier-layer randomization on a deep-copied model changed some maps substantially but left others highly correlated; this check used only one image and one randomized layer, so it is not a full parameter-randomization test. It supplies no basis for a strong method ranking.

## Runtime and computational cost

The randomized CPU benchmark used the same four class/correctness-stratum images, both targets, one warm-up per method/image-target, and three timed repeats in randomized method order (24 observations per method). The table gives mean ± sample SD and median milliseconds. Full-validation totals are sums of the measured per-image-target explanation function times; they exclude data loading, CSV/NPZ serialization, and figure generation.

| Method | Mean ± SD ms | Median ms | Forward / backward evaluations per map | Sum over full validation |
|---|---:|---:|---:|---:|
| Existing Grad-CAM | 10.10 ± 5.43 | 10.22 | 1 / 1 | 32.5 s |
| Grad-CAM++ | 5.05 ± 1.24 | 5.56 | 1 / 1 | 17.4 s |
| SS-Grad-CAM adaptation | **4.83 ± 1.27** | 5.32 | 1 / 1 | 16.5 s |
| SS-Grad-CAM++ adaptation | 5.40 ± 1.20 | 5.79 | 1 / 1 | 17.1 s |
| IG32 | 77.89 ± 22.09 | 71.51 | 34 / 32 | 238.9 s |
| IG64 | 129.31 ± 28.79 | 123.33 | 66 / 64 | 317.3 s |

The measured full explanation-function times sum to about 10.7 minutes for 13,344 maps. SS-Grad-CAM was fastest in this benchmark; existing Grad-CAM's legacy implementation had higher setup/hook overhead. IG cost increased with steps. These CPU timings are from a modest four-image benchmark and should not be read as hardware-independent rankings. Per-method peak memory was unavailable; process RSS after calls is recorded in `benchmarks/runtime_per_image_target.csv` and `benchmarks/randomized_benchmark_repeats.csv`. The machine used CPU-only PyTorch 2.10.0, 16 logical CPUs and 15.7 GB RAM; the resource snapshot is in `provenance/system_resources.json`.

## Limited VX-CODE investigation

The detector-based original uses box-conditioned class/IoU rewards and Detectron2 prediction structures. The BTP implementation instead uses explicit target-logit coalition reward, zero normalized-space insertion, singleton top-m candidate restriction, greedy group selection, and within-bundle ordering. It is a classifier adaptation, not the original detector VX-CODE result. For r=2, m=4 it used 52 forward evaluation images per explanation and no backward pass.

The fixed subset had 40 images (10 per actual class × prediction-correctness stratum), and both targets were evaluated. At threshold 0.20, r=2,m=4 gave mean IoU 0.036 cat target and 0.171 dog target, with pointing 0.25 and 0.60 respectively. On the same 40 images the gradient methods ranged from IoU 0.045–0.250 for the cat target and 0.079–0.143 for the dog target; VX dog-target IoU was higher than the gradient methods on this subset, while its cat-target IoU was lower. It is a subset result and cannot be compared as if all methods shared sample size.

Sensitivity: r=1,m=4 produced almost the same dog-target localization as r=2,m=4 and only a small cat-target IoU change; m=2 reduced dog-target IoU from 0.171 to 0.104 and lowered forward evaluations from 52 to 42. Runtime was about 65 ms/map for r=2,m=4, compared with roughly 5–6 ms for CAM methods and 62/118 ms for IG on the same subset. Repeated r=2,m=4 runs returned the same selected patch order in 80/80 image-target pairs. This is a deterministic repeat check, not robustness to input perturbations. The adaptation may reveal collective patch contributions but the current search and reward do not support claiming superiority.

## Qualitative comparisons

Sixteen matched grids (input, foreground mask, all six primary maps; both targets) are under `figures/grids/`. Selection includes all four correct/incorrect cat/dog strata plus mechanically chosen high/low mean pairwise method-map agreement examples: `Sphynx_44` / dog target (r≈0.99996) and `British_Shorthair_155` / cat target (r≈0.02795). Eight additional matched grids with the VX-CODE map are under `figures/grids_with_vx/`, for the four fixed correctness-stratum examples and both targets. Ground-truth masks were only used for display and metrics.

## Conclusions and recommendations

1. **Grad-CAM++ vs Grad-CAM:** Grad-CAM++ did not improve IoU on full validation. Retain Grad-CAM as the reference.
2. **SS adaptations:** SS-Grad-CAM gave the strongest cat-target IoU and pointing accuracy, and was the quickest method in the timed benchmark. SS-Grad-CAM++ had the strongest dog-target IoU. Their class/target dependence means they merit further consideration, but they are classifier adaptations and do not win every metric.
3. **IG steps:** 64 steps slightly reduced completeness error, while map correlation with 32 steps was already near 1.0. IG32 is the more efficient default if IG is included.
4. **IG usefulness:** IG was poor by IoU/coverage but strong on pointing and the cat-target insertion check. Those mixed signals make IG a useful complementary method, not the overall localization choice.
5. **VX-CODE:** The limited experiment suggests a possibly useful dog-target collective patch signal, with high cost and candidate dependence. Keep it exploratory and do not run it at full validation scale until the additional value is clearer.
6. **Faithfulness:** No method has sufficiently broad or consistent evidence to be called most faithful. Repeat faithfulness with a larger, predeclared balanced subset and one primary reward convention before method selection.
7. **Practical choice:** The evidence does not support one overall winner. For the next BTP stage, carry forward existing Grad-CAM as a reference and SS-Grad-CAM as an efficient candidate, retain IG32 as a complementary input-attribution method, and keep the SS-Grad-CAM++ dog-target result as a target-specific finding. Freeze any selection on validation before a separate held-out test stage.

## Output files

- `tables/table_A_localization.csv`: per-image localization for all primary methods and thresholds; negative IG rows are separate.
- `tables/table_A_localization_summary.csv`: mean, SD, median, N, and difference from Grad-CAM by target and actual image class.
- `tables/table_A_target_summary.csv`: same metrics pooled across actual image classes, separately by target.
- `tables/table_A_correctness_summary.csv`: prediction-correctness and actual-class breakdown at threshold 0.20.
- `tables/table_B_efficiency.csv`, `benchmarks/`: repeated timings, pass counts, per-image runtimes, and limited VX runtime/configuration records.
- `tables/table_C_faithfulness.csv` and `_summary.csv`: image-level and aggregated probability/logit insertion/deletion AUCs.
- `tables/table_D_stability_per_image.csv` and `_summary.csv`: IG32/64 convergence, class-target sensitivity, VX repeated order, and completeness error; `tables/parameter_randomization_sanity.csv` records the one-image randomized-layer check.
- `tables/table_E_overall_comparison.csv`: descriptive evidence summary without a scalar winner score.
- `tables/table_F_vx_sensitivity.csv` and `table_F_vx_subset_matched_comparison.csv`: candidate/r sensitivity and same-subset comparisons.
- `maps/raw/`, `maps/display/`, `figures/`, `faithfulness/`, `benchmarks/`, `logs/`, and `provenance/` hold outputs and metadata. The original four-image smoke at `results/smoke_20261030_12/` was preserved.

## References and implementation context

- [Grad-CAM++](https://arxiv.org/abs/1710.11063)
- [SS-Grad-CAM++ (CVPR Workshops 2024)](https://openaccess.thecvf.com/content/CVPR2024W/XAI4CV/html/Yamauchi_Spatial_Sensitive_Grad-CAM_Improved_Visual_Explanation_for_Object_Detectors_via_CVPRW_2024_paper.html)
- [Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html)
- [VX-CODE paper](https://arxiv.org/html/2412.00666) and [official reference implementation](https://github.com/tttt-0814/VX-CODE)

