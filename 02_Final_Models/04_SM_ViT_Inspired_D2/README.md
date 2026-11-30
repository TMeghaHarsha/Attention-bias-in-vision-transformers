# Model 04 — SM-ViT-Inspired D2

This is a D2 adaptation inspired by saliency-guided attention, not an exact reproduction of SM-ViT. U²-Net produces image-derived saliency; pixel saliency is pooled to the 6×6 patch grid and a query-dependent saliency bias with coefficient 0.30 is added to attention scores before Softmax. The classifier uses cross-entropy. The model has no CLS token, so guidance is applied through the documented D2 adaptation.

- Code: model, training, evaluation launcher, saliency generator and local U²-Net implementation are under `code/`.
- Configuration: `configs/selected_model.json`.
- Checkpoint: `results/checkpoints/best_validation.pt` (seed 42, best validation; hash recorded).
- Inference uses RGB plus cached U²-Net saliency. It does not consume ground-truth trimaps.

The full saliency cache and external U²-Net weights are not included. Set `BTP_DATA_ROOT`, `BTP_SALIENCY_CACHE` and `U2NET_WEIGHTS` as described in `10_Reproducibility/`. The cache contains one selected example only. Smoke inference was not rerun because this environment does not expose a runnable Python interpreter.
