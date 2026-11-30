# Final experiment report — KL guidance with uniform and trimap targets

**Completed:** 2026-11-05  
**Status:** Training, full test evaluation, and five-image visual analysis completed.  
**Device:** CPU, PyTorch 2.10.0+cpu.  
**Run seed:** 42 for all three arms.

## 1. Research objective

This experiment compares ordinary classification against two attention-guided masked ViT training conditions at λ=0.40. Following the owner's clarification, Uniform and Trimap are separate training targets for the fixed head and KL term, and each model is evaluated using its matching fixed-head mask. This creates a new Uniform-target training condition beyond the verified Experiment A protocol, which used trimap targets during training and treated Uniform versus Trimap primarily as inference conditions. That deviation is recorded in `EXPERIMENT_CONFIGURATION.json`.

The three arms are:

1. **Baseline:** ordinary two-learned-head ViT, no fixed head and no KL term.
2. **Masked + Uniform + λ=0.40:** two learned heads and one fixed head; uniform distribution is used as the fixed-head attention and KL target in training and inference.
3. **Masked + Trimap + λ=0.40:** same masked architecture; foreground occupancy from the trimap is used as the fixed-head attention and KL target in training and inference. Since test trimaps are supplied at inference, this is an oracle/diagnostic condition, not deployment-equivalent.

## 2. Background and project evolution

The project progresses from ordinary ViT baselines through mask-guided heads, λ-controlled KL alignment, archived random attention inversion, and explainability comparisons. Experiment A selected λ=0.40 provisionally for practical Uniform inference based on a five-seed mean learned-attention IoU of 0.387 ± 0.029. Experiment B (random inversion) was not used. Experiment C compared Grad-CAM variants and other explainers; its existing SS-Grad-CAM classifier adaptation was reused for this visual and localization analysis.

See [project audit](PROJECT_AUDIT.md) and [experiment history](EXPERIMENT_HISTORY.md) for implementation details, historical source references, and risks.

## 3. Mathematical objective

For masked arms, each learned attention head's probability row is compared with the fixed-head target row. The implementation computes

\[
D_{KL}(T\|A)=\sum_j T_j\left[\log(\max(T_j,\epsilon))-\log(\max(A_j,\epsilon))\right],\quad \epsilon=10^{-8},
\]

averaged over batch, two transformer layers, two learned heads, and all query rows. The fixed target is detached. The total loss is

\[
L_{total}=L_{CE}+0.40\,L_{KL}.
\]

The baseline uses `L_total = L_CE`. A forward/backward and optimizer-step smoke test showed finite loss, nonzero trainable gradients and updates, no gradients on fixed-head buffers, and unchanged fixed buffers.

## 4. Data and training configuration

Dataset: Oxford-IIIT Pets cat/dog. Images are bilinearly resized to 96×96, ImageNet-normalized, and embedded as 36 row-major 16×16 patches. Trimap label 1 is foreground; labels 2 and 3 are non-foreground. Patch targets are average-pooled foreground occupancy and normalized to sum to one. Online training uses the existing paired horizontal flip; the cached transform follows the project's verified implementation.

The frozen stratified split is 5,164 train / 1,112 validation / 1,114 test (70/15/15), split seed 42, SHA-256 `97bca0e839aaa5cfc2e20ba7e09718d16eced2722019111bb521df437059dec2`. All 7,390 image/trimap pairs were present. Architecture, batch size 64, 20 epochs, AdamW, learning rate 1e-4, weight decay 1e-4, cosine schedule (`T_max=20`), and seed 42 were held constant. Initial patch embedding SHA matched across all arms. Masked models initialized shared weights from the paired baseline initialization, zero-initializing added fixed-head projection columns.

Best checkpoints are selected by validation accuracy under each arm's matching inference condition; strict improvement means earliest epoch wins ties. The selected epochs are 20, 20, and 16 for Baseline, Uniform, and Trimap respectively. Every arm also has actual epoch 5, 10, 15, and 20 checkpoints and a final epoch checkpoint with optimizer and scheduler state.

## 5. Classification results

All metrics below use the same held-out 1,114 test examples and each model's validation-selected best checkpoint. Confusion matrices use rows = true [cat, dog], columns = predicted [cat, dog].

| Model | Best epoch | Accuracy | Macro precision | Macro recall | Macro-F1 | Cat P/R/F1 | Dog P/R/F1 | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|---|---|
| Baseline | 20 | 0.7047 | 0.6573 | 0.6431 | 0.6480 | 0.5523 / 0.4681 / 0.5067 | 0.7624 / 0.8181 / 0.7892 | `[[169,192],[137,616]]` |
| Masked + Uniform + λ=0.40 | 20 | 0.7101 | 0.6625 | 0.6348 | 0.6415 | 0.5714 / 0.4211 / 0.4848 | 0.7535 / 0.8486 / 0.7983 | `[[152,209],[114,639]]` |
| Masked + Trimap + λ=0.40 | 16 | 0.7190 | 0.6759 | 0.6638 | 0.6685 | 0.5755 / 0.5069 / 0.5390 | 0.7764 / 0.8207 / 0.7979 | `[[183,178],[135,618]]` |

The one-seed results are descriptive. Trimap has the highest test accuracy and macro-F1 in this run; its inference uses ground-truth trimaps, so this does not establish a deployment advantage. Uniform is 0.0054 higher in accuracy than baseline but 0.0064 lower in macro-F1. A multi-seed confirmation is needed before drawing a reliable ranking.

## 6. Localization and explainability methodology

**Attention maps:** average the two learned heads and query dimension to produce one 36-patch map; bilinearly upsample to 96×96 and divide by its maximum, matching the Experiment A full-test convention. Thresholds are selected on validation only from 0.05 through 0.95 in increments of 0.05, maximizing mean foreground IoU separately for each arm. Test ground truth is the trimap label-1 mask resized with nearest-neighbor interpolation. Foreground ratio is normalized attention mass inside foreground; background ratio is one minus foreground ratio. IoU and coverage use thresholded heatmaps; pointing accuracy checks whether the maximum pixel is in foreground.

**SS-Grad-CAM:** the verified Experiment C implementation targets the explicit ground-truth class logit on the final normalized 6×6 token features. Its spatial sensitivity is per-channel absolute gradient normalized by its spatial maximum; the channel weights are spatially averaged gradients. The positive map is bilinearly resized and min-max normalized per image, as defined in that implementation. SS-Grad-CAM thresholds are separately selected on validation only using the same grid. The result is a classifier adaptation, not the detector-specific original method. Attention and SS-Grad-CAM are separate measurements.

Localization averages over 1,114 test images. These thresholded map scores are descriptive; a single seed, oracle Trimap model, and per-image map normalization limit claims about generalization and absolute attribution strength.

| Model | Attention FG ratio | Attention BG ratio | Attention IoU | Attention coverage | Attention pointing | SS-Grad-CAM FG ratio | SS-Grad-CAM BG ratio | SS-Grad-CAM IoU | SS-Grad-CAM coverage | SS-Grad-CAM pointing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.3088 | 0.6912 | 0.3082 | 0.9787 | 0.4174 | 0.3636 | 0.6364 | 0.2599 | 0.6321 | 0.4686 |
| Masked + Uniform + λ=0.40 | 0.3009 | 0.6991 | 0.3010 | 0.9964 | 0.3330 | 0.3590 | 0.6410 | 0.2605 | 0.6275 | 0.4461 |
| Masked + Trimap + λ=0.40 | 0.4752 | 0.5248 | 0.5346 | 0.7916 | 0.8815 | 0.2901 | 0.7099 | 0.2083 | 0.5230 | 0.3492 |

The Uniform KL target did not increase learned-attention IoU in this single run; the Trimap target produced substantially greater attention overlap, as expected for a model trained and evaluated with trimap supervision. Conversely, SS-Grad-CAM scores were lower for the Trimap arm than for the other arms. This difference shows that attention alignment and gradient attribution do not move together and should not be conflated.

## 7. Checkpoint progression and qualitative analysis

For each of the five preselected test images, the report package contains:

1. `01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png`: 3 model rows × 6 columns (label, original, epochs 5/10/15/20), using the real corresponding checkpoint at each epoch.
2. `02_ATTENTION_HEAD_HEATMAPS.png`: 3 rows × 8 columns (label, original, learned L1H1/L1H2, fixed L1, learned L2H1/L2H2, fixed L2). Each raw 36×36 query-key attention matrix is averaged over queries to obtain 36 key-patch values; those values are reshaped to 6×6 and repeated into a crisp 36×36 spatial map using nearest-neighbor expansion. Panels use `viridis`, visible patch boundaries, and per-head min-max display normalization; they are standalone with no image overlay or blur. Baseline has no fixed head; those cells are explicitly marked “No fixed head.” Uniform fixed attention remains spatially constant.
3. `03_PRE_VS_POST_ATTENTION_GRADCAM.png`: 3 rows × 4 columns. Pre-attention is the input tokens to the final encoder layer's attention block; post-attention is final LayerNorm tokens after the transformer and before the CNN classifier. Both use the project's `generate_gradcam_comparison` implementation and ground-truth target class.

The Grad-CAM figures use a display-only, high-contrast `jet` overlay with gamma adjustment and stronger opacity. Attention panels show standalone 36×36 matrices. The visual-style update did not rerun training or recalculate evaluation metrics. The figures show variation between heads and models, but five examples do not establish a global trend. They were selected from the frozen test split using a pre-existing deterministic correctness/class stratification, not chosen by heatmap appearance.

## 8. Limitations and deviations

- This is one matched seed. The original Experiment A λ=0.40 result was a five-seed provisional candidate; the present three-arm result does not replace that multi-seed evidence.
- Uniform-target KL training is a new owner-selected condition. It intentionally changes the fixed-head/KL target from the verified Experiment A trimap target.
- The Trimap arm receives ground-truth trimaps at test time and is an oracle diagnostic.
- Classification checkpoint selection follows each arm's corresponding inference condition. Therefore conditions have different validation best epochs.
- SS-Grad-CAM is an explicit classifier adaptation and its per-image normalized map scores measure localization under this protocol, not causal faithfulness.
- Localization threshold selection uses the full validation set and only then evaluates the full test set; map normalization and threshold conventions affect the scores.
- Training was CPU-only. Training durations are recorded in `training/training_summary.json`.

## 9. Conclusions and next research

In this matched-seed run, the Trimap-target model had the highest classification metrics and learned-attention localization overlap, but its test-time use of ground-truth masks makes the comparison diagnostic. The Uniform-target model was close to baseline in accuracy and attention IoU, with marginally higher accuracy and lower macro-F1. SS-Grad-CAM localization was slightly higher for Uniform than Baseline and lower for Trimap. These results do not establish a universally superior model or explanation method.

Recommended next step: repeat the three-arm comparison over several matched seeds, keeping splits, target definitions, checkpoint selection, and validation-only threshold calibration fixed. Report Uniform as the practical condition and Trimap as oracle diagnostic in separate conclusions.

## 10. Artifacts

- Training configurations, histories, logs, and checkpoints: [`training/`](training/)
- Classification metrics, confusion matrices, thresholds, selected IDs, localization CSV, and raw maps: [`evaluation/`](evaluation/)
- Comparison plots: [`comparison_figures/`](comparison_figures/)
- Five ordered image families: [`VISUAL_ANALYSIS/`](VISUAL_ANALYSIS/)
- Auditing and history: [`PROJECT_AUDIT.md`](PROJECT_AUDIT.md), [`EXPERIMENT_HISTORY.md`](EXPERIMENT_HISTORY.md)
- Reproduction scripts: [`train_combined.py`](train_combined.py), [`evaluate_combined.py`](evaluate_combined.py), [`regenerate_attention_figures.py`](regenerate_attention_figures.py), [`regenerate_gradcam_figures.py`](regenerate_gradcam_figures.py), [`visualization_style.py`](visualization_style.py)
