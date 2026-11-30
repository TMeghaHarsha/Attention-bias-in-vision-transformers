# Model 02 — Fixed Mask-Guided D2

Two transformer blocks, two learned heads and one fixed semantic head in each block. Trimap-derived patch occupancy is used to guide training; the experiment uses cross-entropy only. The final comparison uses a uniform 1/36 distribution at inference, so the test trimap is not an input.

- Code: architecture and dataset modules plus the original fixed-mask training/evaluation pipeline are under `code/`.
- Configuration: `configs/selected_model.json`; source Phase 1 settings are retained beside it.
- Checkpoint: seed-42 λ=0 run, selected under the uniform-mask validation condition. Its exact source hash matches the archived checkpoint.
- Results: selected checkpoint, epoch snapshots and classification/localization CSVs are in `results/`.

`code/train.py` and `code/evaluate.py` are final-model launchers backed by the shared frozen-split runner in `01_Common_Code/code/training/`. The recovered four-architecture historical pipeline is preserved under `03_Exploratory_Experiments/03_Attention_and_Mask_Guidance_Experiments/code/`. Dataset setup is in `10_Reproducibility/dataset_setup.md`. A fresh inference smoke test could not run in this environment because Python is unavailable.

