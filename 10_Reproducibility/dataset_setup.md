# Dataset setup

The full Oxford-IIIT Pet dataset is not included. Keep the folder layout `DATA_ROOT/images/` and `DATA_ROOT/trimaps/`, with image stems and matching `<stem>.png` trimaps. Set the environment variable `BTP_DATA_ROOT` to the directory containing those two folders before running training or evaluation. The default is the parent of `Submission/`.

The frozen split is packaged as `split_ids.json` and `split_ids_legacy.json` in this folder. It contains 7,390 project IDs (5,164 train, 1,112 validation, 1,114 test). It differs by 41 IDs from the commonly cited 7,349 canonical image count; preserve the frozen run split and report this 41-ID discrepancy when describing dataset-wide results.

Trimap labels are 1 foreground, 2 background, 3 uncertain. Fixed-mask and KL models use trimap-derived supervision during training. The fixed-mask and KL final comparison inference uses a uniform attention mask. The SM-ViT-inspired model consumes RGB plus U²-Net image saliency, not the ground-truth trimap. Multi-task training uses trimaps as segmentation targets; inference uses RGB only.

For SM-ViT-inspired reproduction, the U²-Net model source is included in its model `code/` folder, but the full U²-Net checkpoint and full saliency cache are not. Set `U2NET_WEIGHTS` to a compatible checkpoint and `BTP_SALIENCY_CACHE` to generated `<stem>.npz` files containing a `normalized` array. The one selected sample artifact is not a complete cache.
