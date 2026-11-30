# SM-ViT method review

## Paper method as implemented in the supplied source

The official checkout describes Salient Mask-Guided Vision Transformer for fine-grained visual classification (Demidov et al., VISAPP 2023). It uses an off-the-shelf salient object detector (U²-Net) to predict an image-derived foreground saliency mask, maps that mask to patch positions, and modifies a ViT encoder's self-attention to make salient patches relatively stronger. It is not the same as a semantic head receiving Oxford-IIIT ground-truth trimap occupancy, and it is not the same as a KL loss aligning learned attention to that head.

Inspection of `sm-vit-main/models/modeling.py`, class `Attention.forward`, is decisive. Raw scaled dot-product logits are formed for all heads and query-key pairs. If a mask is present, the implementation constructs a CLS-prefixed mask (CLS slot 0, patch mask shifted by one), computes the maximum CLS-query logit per head, then adds `coeff_max * max_as` to CLS-query logits at positions where the mask value is below 0.5. It then applies ordinary softmax. This guides the CLS query only. The `coeff_max` values documented in the source command-line help are 0.25 for CUB/NABirds and 0.30 for Stanford Dogs. Do not substitute an all-query bias, fixed attention distribution, or a trimap-derived mask and call it exact SM-ViT.

## Saliency generation and preprocessing

The official SOD path in `sm-vit-main/U2Net/u2net_test.py` loads U²-Net trained weights from `U2Net/model/pre_trained/u2net.pth`, runs the input image through the detector at its own 320px transform, normalizes its output, thresholds/refines it, and returns salient regions for dataset processing. The dataset code uses image-derived masks and transforms masks alongside image crops/flips. It is independent of task ground-truth trimaps. The expected U²-Net weights do not exist in this checkout, so primary mask generation is currently blocked. Do not create substitute masks from Oxford trimaps for model input.

The README's principal SM-ViT configurations use ViT-B/16 at 400x400 and pretrained ViT-B/16 weights; custom data handling normalizes RGB by ImageNet statistics. The supplied source has a CLS token and hidden size 768 for ViT-B/16. It assumes old PyTorch/CUDA/Apex workflows, includes hardcoded CUDA tensor placements, and does not offer a drop-in 96px custom D2 constructor. The model-zoo weights and ImageNet21k NPZ are not in the checkout.

## Adaptation decision

The reference D2 has 36 patch tokens, no CLS token, embedding dimension 128, two custom blocks, and a CNN spatial head. The official guide's target query therefore does not exist. Adding a CLS token changes the D2 architecture and pretrained geometry; applying its CLS-only equation to any ordinary patch would invent a new target. Recommended controlled route is a clearly named **SM-ViT-inspired saliency-guided D2 adaptation** only after defining and preregistering a principled no-CLS mechanism, validated separately. It must not be named exact SM-ViT. Exact source-faithful reproduction requires a separate ViT-B/16 scale/protocol arm, official U²-Net and ViT weights, and explicit acknowledgment that it is not a controlled D2 comparison. With current missing weights, neither paper-faithful training nor official mask generation is executable.

## Reproducibility checklist

- Pin official source commit/version and all U²-Net / ViT checkpoint hashes.
- Cache input-derived saliency probabilities, binaries, thresholding configuration, image IDs, and hashes.
- Apply deterministic inference transforms; use matched geometric transforms for training image and mask.
- Keep ground-truth trimaps solely for localization/segmentation evaluation, never for saliency-map input or primary test inference.
- Record saliency detector runtime and failure/fallback cases; any fallback must be image-only and prespecified.
- Mark attribution validity separately from source-faithfulness: a modified D2 is an adaptation.

## Source limitations found

`Attention.forward` calls `.to(device='cuda')` and `.cuda()` for intermediates, limiting CPU and non-default-device execution. Source install docs prescribe Python 3.6, PyTorch 1.5.1 and Apex. U²-Net and ViT pretrained weights are absent. The source combines a CLS classifier and dataset-specific crop pipeline, unlike the task's 96px full-image preprocessing. These are substantive adaptations/dependencies, not cosmetic setup changes.
