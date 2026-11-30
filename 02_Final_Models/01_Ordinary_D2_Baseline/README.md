# Model 01 — Ordinary D2 Baseline

Two learned attention heads per transformer block, two blocks total, 96×96 RGB input, 16×16 patches (36 tokens), 128-dimensional patch embeddings, and a CNN classification head. The checkpoint is the seed-42 best-validation ordinary D2 run.

- Code: `code/model.py`, `code/train.py`, `code/evaluate.py`, `code/dataset.py`.
- Configuration: `configs/selected_model.json`.
- Checkpoint provenance: `results/checkpoints/best_validation.pt` and retained epoch snapshots; SHA-256 values are in `10_Reproducibility/checkpoint_hashes.json`.
- Primary input: RGB only. No trimap is supplied to the model.
- Test protocol: 1,114 held-out images. The matched five-image attention and SS-Grad-CAM results are reported separately in the comparison folder.

The selected architecture source is shared in `01_Common_Code/code/shared_models/phase1_model.py`. Data are external; set `BTP_DATA_ROOT` as described in `10_Reproducibility/dataset_setup.md`. Inference was not rerun during this reorganization because the local Python launcher is unavailable.
