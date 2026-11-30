# Experiment B — Random attention inversion (proposal; not run)

## Goal and starting point
Test whether randomized complementing of post-softmax attention weights in the existing ordinary BaselineViT changes predictions and Grad-CAM localization. The starting model is the existing standard-CE, no-alignment, no-balancing ordinary baseline checkpoint `reference_baseline_seed42` copied locally to `checkpoints/reference_baseline_seed42/best_validation.pt`. No ground-truth mask or trimap is accepted by the modification API. This study is separate from the λ-alignment experiment and does not retrain the baseline.

## Inspected architecture and explicit interpretation
The existing `BaselineViT` uses two `StandardMultiHeadAttention` blocks, each with one fused learned QKV projection. In each block, post-softmax `A` and value vectors `V` are available immediately before `A @ V`; attention output then passes through the existing output projection and residual path. `return_attn=True` exposes maps but by itself cannot change the forward output. Existing mask-guided attention is a separate learned-model feature and is not used here.

Chosen minimal interpretation: at inference, use each existing block's already-computed post-softmax matrix A; draw independent Bernoulli entry-selection indicators with probability p; complement selected entries as `1-A`; renormalize rows; multiply this altered matrix by the **same existing V**. The additional non-learned branch is mixed with the original branch before output projection: `O=(1-alpha)(A@V)+alpha(A'@V)`, with alpha=0.5 default and configurable. This genuinely changes the forward-pass prediction for p>0. Apply in both transformer blocks by default; layer selection remains configurable. Diagonal entries are eligible by default. A zero/near-zero row-sum falls back to the original row. The unmodified model remains available and p=0 must reproduce its output. This interpretation is a documented assumption because the professor's intended combination rule is unspecified; confirm with the professor before treating it as the definitive architecture.

## Parameters and evaluation plan
Run p in {0.3, 0.6, 0.9}; use five independent randomization seeds 101–105 per p, for 15 randomized inference cells, alongside one unmodified baseline condition. Each draw uses the same frozen 1,114-image test IDs, preprocessing and Grad-CAM target protocol. Foreground masks are read only for evaluation/localization. The inference random seed is recorded separately from training/checkpoint seed. Save predictions, per-example metrics, maps and logs in distinct p/seed directories. Evaluation must not change model selection, p, thresholds, explanation method, or selected images based on test outcomes.

## Safeguards and interpretation
No retraining, class balancing, λ loss, or mask-conditioned attention is part of the initial experiment. Validation is the only permitted source for any threshold choice, and the threshold rule must be frozen before test evaluation. Test metrics are descriptive confirmation only. Report accuracy, macro-F1, foreground IoU, random-draw variability, and representative successes/failures without equating visually different maps with faithfulness or localization with classification. Never overwrite results; refuse any non-empty output root and explicitly forbid paths under the frozen Experiment A/result tree.

## Implementation status
The randomized attention transform, forward-pass hooks, configuration, provenance manifest, and synthetic tests are present. The evaluator currently provides a fail-closed preflight only; full prediction/Grad-CAM/metric output generation is not yet implemented. No evaluation has been run. The `--execute` option exits intentionally.

## Checkpoint architecture correction

Inspection of the actual seed-42 checkpoint showed that it is the repository's `two_head_baseline` (`ViTWithCNNClassifier`) rather than the separate historical `BaselineViT` class with fused `StandardMultiHeadAttention`. The checkpoint has two `LearnedHead` modules in each of two transformer blocks. The implementation uses the existing `two_head_baseline` model and attaches the same A/A-prime/V mixing to each saved learned head before the existing concatenation and output projection. The hook also supports `StandardMultiHeadAttention`, but that path is not used for this checkpoint. This preserves the specified equation and checkpoint weights while correcting the initial class-name assumption.

The professor has not approved the alpha combination rule. `alpha=0.5` remains a configurable implementation assumption.
