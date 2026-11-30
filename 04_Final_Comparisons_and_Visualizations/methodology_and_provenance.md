# Visualization methodology and provenance

## Scope and reference

The reference file `BTP resultss.pdf` was not present in the project archive or repository. The closest local reference, `results/phase1/runs/run_20261015_124857_d8671ce8/BTP Latest results.pdf`, was checked for the numbered layout and attention/explanation figure organization. This package uses newly computed maps from saved checkpoints; no old map is relabeled as a new result.

## Models, inputs, and checkpoints

All three models use 96x96 RGB input, ImageNet normalization, a 16x16 patch embedding, a row-major 6x6 token grid, 128-dimensional embeddings, two Transformer layers, two learned heads per layer, no CLS token, and the CNN classifier. The multi-task model additionally emits 96x96 segmentation logits. Its trimap was never passed during inference. SM-D2 receives the cached normalized RGB-only U2-Net saliency map as a separate input; this repository model is a non-CLS adaptation of SM-ViT, not the official CLS-query-only design. IEA-D2 uses a detached per-query inverse-entropy gate clipped to [0.25, 4]; the attention shown is post-scaling.

Strict state-dictionary loading succeeded for 213 checkpoint files in the three model families. Epoch 5, 10, 15, 20, best-validation, and final checkpoints are indexed separately in the manifest. Checkpoint progression figures use the actual seed-42 epoch checkpoints; best and final metadata remain distinct.

## Common held-out images

A deterministic sample of three cats and two dogs was selected from the frozen test split using seed 20261111, without inspecting model predictions or explanations. The exact IDs and split membership are in `sample_selection.json`; each model uses the same five files. Bilinear image resizing and nearest-neighbor trimap resizing match the experiment pipeline. Trimaps are used only for plots/metrics.

## Explanation conventions

SS-Grad-CAM uses the repository's Experiment C classifier-adapted implementation: class logit target, final normalized Transformer tokens spatialized to 6x6, channel weights from spatially averaged gradients, spatial absolute-gradient weighting, positive clamp, bilinear upsample, and the implementation's per-map min-max display normalization. The checkpoint progression uses the ground-truth class target for every epoch. If the positive clamp yields an all-zero map, the raw map is retained and the panel is explicitly marked empty; no alternate explainer or display normalization is substituted. HiResCAM uses the final CNN spatial feature map (`cnn_classifier.relu2`) before global average pooling and a single linear classifier. Signed maps are saved before display normalization; positive evidence is overlaid with the same jet colormap and 0.43 opacity.

Pre/post SS-Grad-CAM compares gradients with respect to the input of Transformer block 2 and the output of the final LayerNorm. The tensors are different and both have nonzero gradient connectivity to the class logit; no test trimap conditions either activation.

Attention extraction saves the full 36x36 query-key matrix per layer/head from the model's actual forward pass. The figure displays the query-averaged key mass reshaped to the corresponding 6x6 row-major patch grid; models are not averaged across heads. Color scale is fixed from 0 to 1. SM maps are after saliency guidance, multi-task maps are the shared learned backbone, and IEA maps are after inverse-entropy scaling.

## Segmentation and thresholds

The multi-task predicted foreground probability is sigmoid(segmentation logits). The binary output uses the saved validation-selected threshold 0.50; test trimaps were not used to tune it. Attention localization thresholds are separately selected on the 1,112-image validation split with known trimap pixels only; threshold details are in `validation_attention_thresholds.json`. SS-Grad-CAM and HiResCAM localization use the prespecified display threshold 0.50 on normalized positive maps.

## Metric sample sizes

Classification and multi-task segmentation comparison plots use saved full-test metrics on n=1,114 images. Explanation, attention localization, segmentation example metrics, and insertion/deletion curves in this package use only the five selected test examples and are labeled accordingly. No validation metric is presented as test performance.

## Faithfulness curves

Insertion and deletion curves are recomputed for SS-Grad-CAM and HiResCAM on the five sample images, targeting each ground-truth class. Input-space zero is the baseline; patch order uses the mean positive attribution in each 16x16 patch with stable row-major tie handling. For an all-zero map, ties follow row-major patch order and this is documented as a null explanation curve. For SM-D2, the original RGB-derived saliency map is held fixed for each perturbation, so the curves evaluate the classifier conditional on its original saliency input.

## Training curves

All curves use saved per-epoch histories. The multi-task history records total objective and BCE+soft-Dice segmentation loss but no separate CE column; the classification CE line is algebraically recovered as total - lambda_seg x segmentation loss using the recorded values and lambda_seg=1, and is identified as derived. IEA-D2 has no entropy regularization loss; its saved per-layer/head mean entropy, inverse-entropy gate, and upper clipping fractions are plotted as scaling diagnostics.

## Limitations and interpretation

Fixed-five explanation metrics are descriptive and not estimates over the entire test set. HiResCAM's theoretical faithfulness condition applies only to the reviewed classifier tail (final spatial feature map -> global average pooling -> one linear layer; dropout is identity in eval mode). The result is not a general guarantee that all visual regions are causally faithful. The comparison reference was unavailable locally, so exact page-by-page style matching could not be verified.

## Provenance files

See `visualization_manifest.json` for exact checkpoint paths and SHA-256 hashes, `sample_predictions.csv` for per-image confidence/correctness, `figure_index.csv` for figures, and `fixed_five_localization_metrics.csv` / `fixed_five_insertion_deletion_curves.csv` for per-image test-sample data.
