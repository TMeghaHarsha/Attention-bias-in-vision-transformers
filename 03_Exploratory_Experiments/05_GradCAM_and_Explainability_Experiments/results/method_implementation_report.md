# Experiment C method implementation report

## Scope and model

This report covers an explainability toolkit only. No training, fine-tuning, or checkpoint edits were performed. The inspected architecture is the existing `ViTWithCNNClassifier`/`two_head_baseline`: 96×96 RGB, ImageNet normalization, 6×6 patches, two transformer blocks with two learned attention heads, final LayerNorm tokens reshaped to `(B,128,6,6)`, then the existing two-layer CNN classifier. The existing Grad-CAM default target is the post-attention/post-LayerNorm tensor (`model.norm` output), before the CNN head.

The smoke checkpoint is the provenance-checked ordinary CE seed-42 reference baseline under Experiment B, SHA-256 `7754e4dd15d4b4404f5bfb0775e997e4ad7f94955a9651bc3ec85cf1892e20e4`. It is a preserved copy of the existing baseline checkpoint and is not modified. Frozen split SHA-256 is `97bca0e839aaa5cfc2e20ba7e09718d16eced2722019117bb521df437059dec2`. Preprocessing and source trimap conventions are reused from the existing shared dataset module. Trimaps are only loaded in evaluation code; only label 1 is foreground.

## Implemented methods

### Existing Grad-CAM reference

Reused the project's `post_attention` Grad-CAM implementation. For target class `c`, it computes channel weights by spatially averaging `∂y_c/∂A`, sums weighted token activations, applies ReLU and normalizes the visualization. `A` is the last normalized token tensor. It is included for a like-for-like reference.

### Grad-CAM++

Implemented the Grad-CAM++ positive gradient weighting at the same 6×6 representation. The class score is an explicitly chosen class logit; the smooth `exp(logit)` transform is used for the derivative to avoid vanishing second-order terms in the piecewise-linear classifier. For feature `A_kij`, practical coefficients use the conventional gradient-power form `α_kij = g²/(2g² + Σ_ab A_kab g³_kab + ε)` and channel weights `w_k=Σ_ij α_kij ReLU(g_kij)`. The map is `ReLU(Σ_k w_k A_k)`. Invalid values are sanitized; denominators are epsilon-clamped. The calculation uses one forward and one backward evaluation per image/target. Raw patch-resolution map and normalized 96×96 visualization remain distinct.

This is a Grad-CAM++ adaptation to spatial transformer tokens entering a CNN head rather than a convolutional backbone layer. Both classes can be targeted independently.

### SS-Grad-CAM and SS-Grad-CAM++ classifier adaptations

The CVPRW 2024 paper gives SS-CAM as a channel-weighted activation map multiplied elementwise by the space map `S_kij=|∂Y/∂A_kij| / max_ij |∂Y/∂A_kij|`, followed by ReLU. SS-Grad-CAM uses GAP channel weights `w_k=mean_ij ∂Y/∂A_kij`. SS-Grad-CAM++ replaces this channel weighting with the Grad-CAM++ weighted gradient combination while retaining the space map.

The original methods target a detector's class score for a specific predicted box. This classifier does not have detection boxes. The adaptation replaces that scalar with the caller's explicit target-class logit and uses the same last normalized 6×6 token grid. SS-Grad-CAM++ reuses the gradient-power coefficient approximation described above. The code labels both outputs `classifier-adaptation`; detector fidelity claims do not transfer. One forward and one backward evaluation are used per image/target. The original ICIP 2022 full text was not available as a local attachment in this workspace; the spatial map equation was cross-checked in the 2024 primary paper, which restates SS-CAM.

### Integrated Gradients

Direct input-space method. For each target class, the implementation uses the midpoint Riemann sum over the straight path from baseline to image, with chunked interpolation batches to control memory. Baseline is all zeros in ImageNet-normalized space, equivalent to dataset-mean RGB, not a black image. Channel attributions are summed only for the scalar visualization; signed raw values and negative-only maps are retained separately. Completeness error is `|Σ_i IG_i − (y_c(x)−y_c(x'))|`. Smoke default was 16 steps; convergence was checked at 16/32/64/128 on one predetermined image. Runtime and pass counts scale with steps.

### VX-CODE classifier adaptation

The official checkout is detector-specific. It depends on Detectron2 detector outputs (`Instances`, `Boxes`, proposals/class scores), and rewards combine proposal IoU with class-score similarity. The core code is `run_vxcode.py`, `src/explanations/vxcode.py`, `src/explanations/base.py`, `src/utils/reward_functions.py`, `src/utils/utils.py`, detector configs, and bundled DETR code. It partitions a detector image into patches, evaluates candidate subsets by insertion/deletion, greedily chooses patches, uses grouped patch permutations/interactions, and produces a patch reward heatmap. Pair combinations and repeated model forwards can be costly; the public code exposes `num_patches_per_step` (`r`), `topk`, `box_area_ratio`, `use_ps`, `use_rs`, `ratio_to_stop_combination`, and batch size to govern cost.

The paper's self-context game considers coalition reward differences and grouped interactions; it also states the greedy order is not guaranteed to be the optimal `π*` permutation. Unrestricted cost is approximately `O(n^(r+1)/r)` reward evaluations; the paper's patch selection and step restriction reduce this in its detector experiments. The paper's task-specific numbers are not treated as evidence for this classifier.

Adaptation: use target-class logit `f(S)=y_c(x_S)` for insertion on a zero normalized-space canvas, with target class explicit. The singleton target-logit reward selects a top-m candidate shortlist, grouped rewards select the next set, and a within-bundle order is chosen by cumulative coalition score. The raw map stores signed successive logit marginal gains in that order. This adapts the self-context greedy procedure but not the detector reward or exact cooperative-game outputs. Smoke uses four shortlist candidates and r=2; its 52 model-evaluation images per explanation (36 singleton candidates, empty baseline, grouped rewards and within-bundle order) made it the slowest method in this CPU smoke. Decision: **adaptable with justified changes**, but only the adaptation is implemented and it must not be cited as original VX-CODE output.

### Other candidate

Existing attention rollout code in Experiment B was inspected. It combines attention matrices and residual connections but has no explicit class-logit gradient, so its relevance is not class-specific. It was not added to this comparison as a classifier explanation method. No additional candidate was implemented.

## Unified interface and output semantics

`src/explainers.py` returns a structured `Explanation`: method, explicit target class, raw signed values, positive and negative components, normalized positive and negative maps, runtime, forward/backward evaluation counts, validity and configuration. CAM raw maps are 6×6; input IG and VX maps preserve 96×96 semantics. Display maps are interpolated and normalized for visualization. This transformation is not used to overwrite raw values. The smoke runner saves each new method's signed raw tensor, positive/negative components and normalized displays in separate arrays in `results/smoke_20261030_12/raw_attributions/`; the reused baseline exposes only its existing normalized heatmap and patch CAM. Calls accept the current model, input tensor, target, optional mask and method configuration; the runner records device and hashes.

## Tests and smoke check

`python -m pytest tests -q` passes 3 tests. Tests cover the Grad-CAM++ coefficient equation on a known tensor, finite outputs for all five new methods, output resolution, explicit cat/dog targets, VX reproducibility and checkpoint/model state invariance. A predetermined four-image validation smoke includes correctly and incorrectly classified cats and dogs. Every method runs for both class targets; no test-split images or full dataset evaluation were run. The smoke report, maps, metric CSVs, runtime data, IG convergence data and randomization check are under `results/smoke_20261030_12/`.

The randomization sanity check randomizes the final classifier linear layer only on a deep-copied model for one fixed sample. Grad-CAM map Pearson correlation with the original was 0.4355; this one-image result is illustrative, not a broad sanity conclusion. IG map correlations between 16→32, 32→64 and 64→128 steps were 0.99973, 0.99993 and 0.99998; completeness errors were 0.01571, 0.000873, 0.0000176 and 0.000183 logit units. On that image, numerical completeness improved sharply by 64 steps, with a small non-monotonic remainder at 128 due approximation/numerics.

## Limitations

- Only four validation images were used for preliminary localization and runtime. Threshold-0.20 averages cannot establish generalization or rank methods.
- Runtime is CPU-only and repeated only on one image/target after two warm-ups; it does not estimate across-image variability. No GPU was available.
- No full-scale evaluation, broad insertion/deletion, layer randomization sweep, or threshold calibration was performed.
- SS-CAM and VX-CODE outputs are task adaptations. VX-CODE candidate restriction can miss important patches; grouped marginal equal allocation is not exact Shapley value computation.
- A zero normalized baseline, logits as faithfulness score, and trimap foreground definition have known limitations. Insertion/deletion can be sensitive to the replacement baseline and may move images off-manifold.
- Gradient-power Grad-CAM++ coefficients are the practical approximation used by common implementations; exact higher-order differentiation is not claimed.

## References

See `literature/method_comparison.md` and `literature/vx_code_paper_notes.md` for citations, source links and the compatibility matrix.
