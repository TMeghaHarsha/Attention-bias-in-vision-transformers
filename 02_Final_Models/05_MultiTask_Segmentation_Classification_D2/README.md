# Model 05 — Multi-Task Segmentation + Classification D2

A shared two-block D2 backbone feeds a cat/dog classifier and foreground segmentation head. The selected training objective is `L = L_CE + 1.0 × (L_BCE + L_Dice)`. Ground-truth trimaps supervise segmentation during training; inference uses RGB only and predicts the segmentation itself.

- Code: `code/research_models.py`, `code/train_d2_experiment.py`, `code/train_multitask.py`, and `code/evaluate.py`.
- Configuration: `configs/selected_model.json` records the selected seed-42 λ_seg=1.0 run.
- Checkpoint: `results/checkpoints/multitask_lam1_seed42_best_validation.pt`; epoch snapshots recovered from the former SM-ViT folder are correctly filed under `results/checkpoints/multitask_lam1_seed42/`.
- Results: selected λ=1.0 classification/segmentation, localization, faithfulness, history and checkpoints are under `results/`. λ=0.1, λ=0.25, boundary-excluded λ=0.5 and pilot validation outputs, configs and histories are in `03_Exploratory_Experiments/07_Other_Experiments/results/multitask_loss_weights/`.

The selected test segmentation IoU is 0.5565. Dataset setup is documented in `10_Reproducibility/`. A local checkpoint inference smoke test could not run because Python is unavailable in this workspace.


