# Methodology and experimental protocol

## Purpose and model identities

Compare five primary entries: (R1) ordinary D2 ViT; (R2) historical Masked + Uniform KL alignment, lambda 0.40; (A) a precisely labeled SM-ViT-derived/adapted model; (B) D2 with classification and trimap segmentation heads; (C) D2 with image-derived saliency-conditioned attention-logit bias. Keep R1/R2 checkpoint bytes and experiment records immutable. Their saved evaluations remain reference provenance; do not promote a selected seed to a multi-seed estimate.

The frozen data membership comes from the Experiment A/G ID manifests (5,164/1,112/1,114). Use those exact IDs. The old root split verification file is incompatible. The split fingerprint is project-declared but its algorithm is not yet independently reproduced. Verify every ID exists, groups do not cross splits, and class counts match before any training. Binary labels: cat=0, dog=1. RGB bilinear resize 96x96, ImageNet normalization, 16x16 nonoverlapping patches, 36 row-major tokens, 128 dimensions, two layers, two learned heads, no CLS, existing CNN classifier for D2 references.

## Fair training design

Use matched seeds and initialization where parameter shapes permit; record seed, exact config, code revision/hash, split membership fingerprint, environment, parameters, training wall time, and best epoch. Train custom D2 models with a common budget/optimizer/scheduler/batch size based on the historical 20-epoch AdamW setup. Choose hyperparameters using validation only. Report per-seed results; never pick a single seed from among many and present it as typical. Preserve best-validation and final checkpoints plus optimizer state for new models. No test-set peeking during selection.

New models should be evaluated with identical test IDs and deterministic, non-augmented preprocessing. Report accuracy, balanced accuracy, per-class precision/recall/F1, macro-F1, ROC-AUC, PR-AUC, MCC, confusion matrix and calibration if available. For imbalance, include class-wise behavior and macro/balanced summaries, not accuracy alone.

## Model definitions

### A: salient guidance

The official implementation uses U2-Net-generated image saliency, ViT-B/16, a CLS token, and an attention-score change only on CLS query. The official full U2-Net and ImageNet21k ViT-B/16 initialization have now been downloaded and hashed. The separate Stanford Dogs fine-tuned checkpoint request returned HTTP 401. A no-CLS D2 method is an adaptation, not exact SM-ViT, and is compared against D2 on a common input scale. Never input ground-truth test trimaps. The official ViT-B/16 architecture remains a separate reproduction track; it is not represented by the D2 adaptation.

### B: multi-task

Use the D2 encoder and existing CNN classification pathway, plus a spatial segmentation head producing a 96x96 foreground logit/mask from the 6x6 feature grid. Train with `L = L_CE + lambda_seg * L_seg`; `L_seg` is BCE+Dice. The saved pilot uses label 1 as foreground and treats 2 and 3 as non-foreground. A separate boundary-exclusion ablation uses labels 1/2 as valid foreground/background and ignores label 3 in both BCE and Dice. Segmentation masks are supervision for train and evaluation truth only. Select lambda_seg on validation. At inference, segmentation predictions are model outputs and do not receive test truth.

### C: saliency-conditioned attention bias

Input saliency comes from the same frozen RGB-only detector/cache as A. The implementation averages each 16x16 patch saliency and centers the 36 patch values; it applies additive logit bias `S'_{qk}=QK^T/sqrt(d)+beta*b_k`, broadcast over queries. It is numerically stable, with pre/post-bias attention extractable. This differs from official SM-ViT's CLS-only rule and from a fixed semantic head; label it mask-conditioned bias. Ablate beta and layer placement on validation.

## Explanation methods

Run SS-Grad-CAM and HiResCAM on all five models, for explicit predicted-class and ground-truth-class targets as separate analyses where useful. SS-Grad-CAM targets the class logit and final normalized Transformer token tensor; HiResCAM targets `cnn_classifier.relu2`, the last spatial CNN feature map before GAP/linear readout. SS-Grad-CAM follows the current classifier adaptation (GAP channel weights and normalized per-channel absolute-gradient space map) and is not the detector-original method. HiResCAM uses location-wise activation-gradient products at `cnn_classifier.relu2`; in eval mode the feature map feeds GAP, identity dropout, and one linear layer, matching the theorem setting. Do not claim the theorem for the Transformer token target or official ViT-B/16. Preserve signed raw maps, positive maps, normalization, target class, timing and method settings.

## Evaluation

- Localization: map-vs-foreground-trimap IoU/Dice at validation-selected threshold, pointing accuracy, foreground area ratio (FAR) and coverage. Report Cat-target/Dog-target separately, and attention vs SS-Grad-CAM vs HiResCAM as distinct sources.
- Segmentation: foreground IoU/Dice and any boundary metric for the multi-task segmentation output. Do not fill other models' entries with zero; use N/A.
- Faithfulness: insertion/deletion using a fixed, documented baseline, step schedule, target logit/probability, perturbation order and random-order baseline; report curves/AUC and paired per-image values. These measure sensitivity to perturbation, not trimap overlap.
- Compute: parameter count, MAC/FLOPs under a named convention, batch-1 latency with warm-up and repeated timings on fixed hardware, explanation latency, training time, and saliency detector cost separately.
- Statistics: per-seed summaries, paired per-image/bootstrap confidence intervals for test metrics where appropriate, paired seed differences, and no significance claim from a few seeds. Keep test results sealed until model choices are frozen.

## Qualitative and reporting

Choose five test IDs once from the frozen test manifest without examining model outcomes. For each model show image, trimap, predicted segmentation when available, class/confidence, SS-Grad-CAM, HiResCAM; include saliency and before/after attention for bias methods. Keep all architectures on identical images. Preserve failure cases and explanation disagreements. Tables use N/A where the model has no segmentation output. Separate main comparisons from ablations.

## Execution gates

1. Complete split/class recount and resolve hash algorithm.
2. Obtain/locate official U2-Net and optional ViT weights or explicitly proceed with an adapted, non-reproduction SM-guided model.
3. Freeze equations and protocol; document mismatched historical reference seed protocol.
4. Implement new models in isolated files and smoke-check shape, finite losses, gradients, checkpoint round-trip, and both attribution maps.
5. Pilot seeds and validation-only parameter choices.
6. Matched final runs, held-out test, explanation/evaluation and reporting.

No results may be fabricated. A missing dependency or incompatible architecture is reported as N/A/blocker, never concealed with substituted oracle masks.
