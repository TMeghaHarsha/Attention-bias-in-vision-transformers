# Existing project audit (Phase 0)

## Scope and evidence inspected

The repository contains the original Phase 1 custom ViT implementation under `phase1/masking/`, organized Experiment A alignment records under `experiment_A_lambda_alignment/`, later confirmation results under `results/experiment_G_lambda_final_confirmation_20261029_01/`, the SM-ViT source checkout under `sm-vit-main/`, and Experiment C explanation code/results under `experiment_C_explainability_comparison/`. Existing reports and artifact manifests were inspected alongside model, dataset, explanation, and training code. Historical experiment directories are left untouched.

## Current architecture and data path

`phase1/masking/model.py` defines the custom ViT: RGB image -> Conv2d patch projection -> row-major 6x6 sequence of 36 tokens with learned positions -> two pre-norm Transformer-style residual blocks -> final LayerNorm -> spatial reshape to 128x6x6 -> two-convolution CNN classifier -> two logits. Each block uses two learned 64-dimensional scaled dot-product heads in D2. Masked variants append an extra fixed semantic head per block. That head broadcasts the supplied 36-element patch distribution over queries and aggregates a fixed-buffer value projection. There is no CLS token. The baseline uses CE only. Alignment variants use `L_CE + lambda * mean KL(T_mask || A_learned)` with a detached fixed-head target.

`phase1/masking/dataset.py` pairs image and trimap by filename stem, maps cat=0/dog=1, uses RGB and ImageNet normalization, 96px bilinear image resize, 16px patches, native-resolution trimap binarization `(trimap == 1)`, nearest resize for the binary mask, and average pooling to row-major patch foreground fractions. Labels 2 (background) and 3 (uncertain boundary) are excluded from the foreground target. Its generic seeded stratified split is not the duplicate-grouped frozen split; new work must consume saved frozen ID lists instead of regenerating with that helper.

## Frozen split audit

Directly recounting IDs yields train cats/dogs 1,673/3,491, validation 366/746, and test 361/753; all 7,390 image IDs resolve to files and the two ID manifests agree. Two frozen ID files are present and agree by split membership: `experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json` and `results/experiment_G_lambda_final_confirmation_20261029_01/config/experiment_b_split_ids.json`. They contain 5,164/1,112/1,114 entries. The top-level `split_verification.json` is an older, incompatible 5,173/1,108/1,109 split and is stale relative to the authoritative Experiment A/G artifacts. The supplied SHA-256 `97bca0...59dec2` appears in authoritative result metadata, but it is not the SHA-256 of either ID JSON under ordinary raw/canonical JSON serialization or simple concatenated IDs. We therefore record it as the project-declared split fingerprint, not as independently recomputed. The direct class recount matches the counts in the request.

## Reference model registration

R1 ordinary D2: authoritative checkpoint family is `experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/` (best validation and epoch snapshots); the protocol-matched full-test table also includes ordinary seeds 42-44. The seed-42 checkpoint hash is recorded in Experiment C as `7754e4dd...e20e4`, with 17 as best epoch in the protocol-matched full-test CSV. Architecture is D2, two layers/two learned heads, CNN head, CE objective. The corresponding full test table reports 0.6984 accuracy for seed 42. For fairness, the table's multi-seed reference rows are preferable to comparing only one selected seed.

R2 Masked + Uniform KL: selected checkpoint is `results/experiment_G_lambda_final_confirmation_20261029_01/checkpoints/lambda_0p40_seed45/best_validation.pt`; declared SHA-256 `6f21e00f...a980de37`; seed 45; best epoch 5; lambda 0.40; two learned plus one fixed head per layer, 96/16, 128 embedding, 2 layers, CNN head; 20 epochs, batch 64, AdamW 1e-4, weight decay 1e-4, cosine T_max 20; CE + lambda KL, selection by uniform-mask validation accuracy. Saved test metrics report n=1,114 and accuracy 0.67774, macro-F1 0.57236, cat recall 0.27978, dog recall 0.86853. This selected-seed package reflects selection across lambda 0.40 seeds 42-46, so its single seed is not an unbiased multi-seed summary. Do not substitute trimap-inference outputs. The historical checkpoint is weights-only and lacks optimizer/scheduler state; preserve its provenance and do not overwrite it.

## Existing explanation and evaluation assets

Experiment A has attention extraction, mask alignment, localization, training histories, and protocol-matched classification tables. Experiment C has existing Grad-CAM, SS-Grad-CAM and SS-Grad-CAM++ classifier adaptations, integrated gradients, faithfulness/localization tooling, timing, smoke outputs, and a test suite. SS-Grad-CAM targets an explicit class logit and captures normalized post-encoder tokens before the CNN classifier; it is a classifier adaptation of a detector-oriented method. Existing reports contain validation/full-test results under their stated protocol, which must not be mixed across threshold, split, map normalization, or sample-size differences.

## SM-ViT source audit and compatibility

The checkout is the official implementation described by its README, with ViT-B/16 pretrained assumptions, CLS token, 768-dimensional published config, and 400px main input settings. Actual attention code in `sm-vit-main/models/modeling.py` modifies only CLS-query attention logits: for positions marked non-salient (`mask < 0.5` after prepending a zero CLS entry), it adds `max_j(score_CLS,j) * coeff_max`, then applies softmax. This is not a per-query additive bias. It uses CUDA-specific `.to('cuda')` / `.cuda()` calls and allocates masks on default CUDA, so it is not CPU/device agnostic. The source data path produces masks from the U2-Net salient object detector; `U2Net/u2net_test.py` expects `U2Net/model/pre_trained/u2net.pth`, which is absent. The ViT pretrained weights are also not in the inspected checkout. Its legacy install requests Python 3.6/PyTorch 1.5/Apex, incompatible with the local project runtime without modernization.

Because the custom D2 has no CLS token and uses 128-dimensional spatial classifier features, faithful insertion of the published CLS-only mechanism is not possible without changing the reference backbone or redefining the method. A no-CLS all-query or all-token variant would be an adaptation and must be labeled accordingly. No saliency output may use test trimaps. At present, primary official U2-Net mask generation is blocked by the missing weights.

## HiResCAM audit status

The supplied file is `Hirus Cam.pdf`; its arXiv HTML version was also consulted to verify equations and theorem scope. Authors: Rachel Lea Draelos and Lawrence Carin, v4 dated 21 Nov 2021. Its defining map is the spatially resolved activation-gradient product, summed across channels (typically followed by ReLU for a positive evidence map): `L_ij = ReLU(sum_k A_kij * dY/dA_kij)`. Grad-CAM instead averages each channel gradient spatially into a single channel weight before combining activations, which can discard spatial gradient variation. HiResCAM's theorem applies to the last convolutional feature maps of CNNs ending in one fully connected layer; it does not apply automatically to arbitrary selected layers or downstream nonlinear heads. For the implemented attribution, target the output of the CNN classifier's final ReLU feature map: in eval mode it feeds GAP, identity dropout, and one linear classifier. That matches the paper's theorem setting for the CNN classifier head. Do not claim the theorem for the Transformer token-grid target; SS-Grad-CAM continues to target those tokens. Detailed equation/page review is in `hirescam_method_review.md`.

## Reuse and change boundaries

Reuse: frozen ID manifests; pairing conventions and mask resampling; D2 model building blocks and classifier; training/evaluation conventions; checkpoint hashes/configs; SS-Grad-CAM code and explanation result schema; metrics/plotting helpers where protocol-compatible. New code belongs under `results/next_research_phase/` or new dedicated source files. Do not edit historical experiment files or checkpoints. New multi-task segmentation must use segmentation labels only in its auxiliary loss; test labels are evaluation-only. Saliency masks must be generated from RGB images by a frozen non-oracle pipeline.

## Outstanding blockers

1. The declared split fingerprint's exact construction has not been recovered; use the verified ID files as primary and document that mismatch.
2. U2-Net pretrained weights are missing; SM-ViT saliency-map generation cannot begin.
3. Official SM-ViT pretrained ViT weights are missing. A from-scratch custom adaptation would not reproduce the paper's pretrained setup.
4. The local HiResCAM PDF cannot be rendered in this runtime, but its official arXiv HTML equations (1)-(3), theorem sections 3.5-3.7, and section 4 were inspected.
5. No additional split-count blocker remains: counts and image membership were directly verified.

The project record contains no additional trained model beyond the experiments catalogued here.
