# Project audit

**Audit date:** 2026-11-05  
**Scope:** source, configuration, experiment reports, saved histories, evaluation tables, checkpoint manifests, visual artifacts, and dataset/split records in the workspace. Historical experiment folders were read only.

## Research objective and data flow

The project studies binary cat/dog classification on Oxford-IIIT Pets while encouraging Vision Transformer attention to localize the pet. Images are resized to 96×96 and normalized with ImageNet channel statistics. A 16×16 patch projection makes 36 spatial tokens on a row-major 6×6 grid. The label is cat=0 or dog=1. Trimap value 1 is foreground; values 2 (background) and 3 (boundary/ambiguous) are treated as non-foreground. The frozen stratified split is 70/15/15 (5,164/1,112/1,114) with seed 42 and SHA-256 `97bca0e839aaa5cfc2e20ba7e09718d16eced2722019111bb521df437059dec2`.

The principal Phase 1 model embeds patches, adds learned positional embeddings, passes tokens through two transformer encoder blocks, normalizes the output tokens, reshapes them to a 128×6×6 spatial feature map, and classifies through a two-layer CNN with batch normalization, global average pooling, and a two-class linear layer. It has no CLS token. Image and trimap receive paired horizontal flips in training; color jitter is applied in the online transform. The cached experiment datasets use deterministic resized/normalized inputs, then random paired flips.

## Authoritative model and attention structure

`phase1/masking/model.py` is the canonical modular Phase 1 implementation used by Experiment A. The masked architecture (`two_head_masked`) has, in each of two layers, two trainable scaled dot-product heads and one fixed semantic head. The fixed head receives a supplied 36-element normalized trimap occupancy distribution and uses a registered, non-trainable value-projection buffer. Its mask attention is repeated across queries. Learned head weights and the fixed buffer are separate. The baseline architecture (`two_head_baseline`) has two learned heads per layer and no fixed head. Attention extraction is via `return_attn=True` and `layer_attention_maps`; per-head matrices have query and key patch dimensions (36×36). Query averaging gives a key-patch heatmap, which is reshaped row-major and upsampled to image resolution.

The verified training/evaluation protocol for Experiment A trains masked models with the ground-truth occupancy distribution supplied to the fixed head. The primary deployment-like evaluation supplies a uniform 1/36 distribution. Ground-truth trimap inference is an oracle/diagnostic condition. Thus “uniform” and “trimap” in the confirmed Experiment A are inference mask conditions on a trained checkpoint, not independently trained model architectures. This distinction is material to the proposed three-model comparison and remains unresolved (see Open methodological decisions).

## Losses and optimization

The confirmed Experiment A matrix-alignment implementation computes row-wise `KL(T_mask || A_learned)` for both learned heads in both layers. `T_mask` is the detached fixed-head attention distribution; `A_learned` is softmax-normalized learned attention. It clamps probabilities at epsilon `1e-8`, sums over keys, and averages over batch, layer, head, and query. The training objective is standard cross-entropy plus λ times this mean KL term. The mask target receives no gradient; learned attention Q/K does. The implementation includes finite-value and row-normalization checks, and its documented focused checks cover gradient flow and fixed-buffer stability.

Confirmed settings are 20 epochs, batch size 64, AdamW, learning rate 1e-4, weight decay 1e-4, cosine schedule (`T_max=20`), and per-run seeds. Best checkpoint selection is highest validation accuracy under uniform-mask inference, retaining the earliest epoch on ties; final-epoch weights are separately retained. Checkpoints at epochs 5, 10, 15, and 20 are saved in the Experiment A runs.

## Mask and preprocessing details

The trimap is binarized at source resolution using `(trimap == 1)`, nearest-neighbor resized to 96×96, average-pooled within each 16×16 patch, flattened row-major, and normalized to a probability distribution. A zero-foreground mask falls back to uniform. Uniform inference uses a uniform 36-patch distribution. The baseline does not consume a mask. No random inversion method is part of this experiment.

## Evaluation and explainability

Experiment A primary classification is evaluated on the frozen full test split under uniform inference for masked models; trimap inference is explicitly diagnostic. Localization in the λ confirmation study uses the mean of the learned-head attention maps, query-averaged, bilinear upsampled from 6×6 to 96×96, divided by each map maximum, and thresholded at a threshold selected using validation only (0.05–0.95 in increments of 0.05). Ground truth is trimap label 1 resized with nearest-neighbor interpolation. Attention metrics are not Grad-CAM metrics.

Experiment C's existing Grad-CAM default targets the final normalized 6×6 token tensor immediately before the CNN classifier. Its SS-Grad-CAM implementation is a classifier adaptation of a detector method: it uses explicit target-class logits, GAP channel weights, a per-channel normalized absolute-gradient spatial map, and the same token grid. It is the verified implementation to reuse if execution is later enabled; do not substitute the old seed-42 baseline's saved maps for these new models. Experiment C's full-validation comparison found SS-Grad-CAM had the best cat-target IoU (0.274) and pointing accuracy among compared methods; SS-Grad-CAM++ had the best dog-target IoU (0.154). The evidence is target- and metric-dependent and does not establish a universal explainability winner.

Pre-attention features in the model are the output of the second transformer block before final LayerNorm; post-attention features are the output after final LayerNorm and before the CNN classifier. The Experiment C implementation report describes the existing Grad-CAM at the post-attention normalized tensor. A pre-attention Grad-CAM must therefore be implemented through the existing captured activation path only after confirming exact hooks and gradient retention in the runnable environment.

## Project evolution and authoritative evidence

The workspace includes legacy one- and two-head models, earlier masking and attention-alignment work, multiple λ sweeps and confirmations, the separate random-inversion proposal/analysis, and explainability tooling. The canonical λ result is the organized Experiment A protocol-matched full-test reevaluation and its final confirmation report, not older balanced-subset values. The random-inversion folder is archival and explicitly must not be continued. Experiment C's full-validation Stage 2 report supersedes its four-image smoke for method comparison, while the smoke remains useful implementation evidence only.

The frozen split has a single recorded hash across the authoritative A/C outputs. Experiment A reports mean results over 3 or 5 seeds. λ=0.40 is a provisional practical localization candidate for uniform inference: mean foreground IoU 0.387 ± 0.029 over five seeds, accuracy 0.667 ± 0.014, macro-F1 0.557 ± 0.046. λ=0.35 and λ=0.45 comparisons are imprecise; the report does not establish statistical superiority. Trimap λ=0.40 IoU is 0.501 ± 0.033, but this uses ground-truth trimaps at inference and is diagnostic only.

## Artifact and checkpoint organization

Historical source and result folders are preserved. Experiment A has organized primary checkpoints and manifests under `experiment_A_lambda_alignment/checkpoints/` and `manifests/`, and raw source outputs under `results/raw/`. The latest λ=0.40 selected-run package (`lambda_ssgradcam_results_20261105/`) records a selected seed-45 run, 20-epoch history, saved test metrics, and five sample IDs. Its own provenance report says its model-dependent outputs could not be regenerated in the current Python runtime; historical source checkpoints are weights-only and lack optimizer/scheduler state. The package is therefore not a substitute for a three-condition comparison.

## Known issues and implementation risks

- The default Windows Store `python.exe` launcher could not start, but the project-local `.tmp/venvs/lambda_ssgradcam/Scripts/python.exe` is usable and contains PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, and scikit-learn 1.9.1. A fresh forward/backward smoke test of the Experiment A KL objective passed: finite CE + 0.4·KL, expected `(B, 3, 36, 36)` attention per layer, and nonzero learned-parameter gradients. Existing baseline and λ=0.40 epoch 5/10/15/20 checkpoints from the organized Experiment A tree also loaded strictly into their corresponding model constructors and reported matching epoch metadata.
- Earlier provenance for `lambda_ssgradcam_results_20261105/` reflects a different runtime invocation and says that package itself did not freshly validate model-dependent outputs. A separate archived smoke/load record reports checks for two checkpoint families; it does not verify the historical package visual outputs or complete training state.
- The recent λ=0.40 package has one masked-uniform selected run; it does not contain a separate trimap-condition training run or new model-specific SS-Grad-CAM checkpoint progression outputs.
- The proposed comparison mixes a baseline architecture with masked architecture and also treats uniform/trimap inference conditions as separate models. Experiment A documents that uniform and trimap are evaluation conditions on the same trained masked checkpoint. Training three distinct models this way would either duplicate one checkpoint or introduce a new, unverified training protocol.
- The lambda confirmation report supports λ=0.40 as provisional, not a statistically confirmed optimum. Seed selection among 42–46 for the recent single-run package used validation accuracy and must not be generalized into a matched three-condition seed protocol without a decision.
- Saved historical metrics may use different test subsets, map normalization, thresholds, or targets. The full-split protocol-matched A results are the appropriate reference; older subset values must not be mixed.
- The recent package states its saved model checkpoints do not contain optimizer/scheduler state, limiting exact resume/reconstruction.
- No full original-project test suite or fresh smoke training is documented in this archive.

## Open methodological decisions blocking the combined run

1. Does “Masked + Trimap + Lambda” mean the same Experiment A model trained with trimap targets and evaluated with trimap at inference (oracle/diagnostic), or a separate model trained under another mask regime? The verified protocol already uses trimap targets during masked-model training and compares uniform versus trimap inference on that same checkpoint.
2. Should baseline and masked conditions use matched initialization/training seeds from an existing paired run, or should the recent seed-45 λ=0.40 checkpoint be the fixed masked reference? The former is needed for a fair new three-arm training comparison; the latter would not match a newly trained baseline.
3. What baseline architecture should be used? Experiment A's ordinary baseline and masked model differ in the presence of the fixed head, while the recent λ package uses only the masked architecture.

These choices affect model identity, training, and interpretation. A decision on these choices is required before a three-condition training comparison.
