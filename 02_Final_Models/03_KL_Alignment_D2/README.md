# Model 03 — KL-Alignment D2 (λ = 0.40)

D2 with two learned heads and a fixed mask-guided attention target. Training adds the row-wise KL alignment objective to classification cross-entropy:

`L = L_CE + 0.40 · D_KL(T_mask || A_learned)`.

The final comparison uses uniform-mask inference. The selected checkpoint is the seed-45 best-validation λ=0.40 confirmation run; its SHA-256 matches the archived source checkpoint.

- Code: `code/train.py` and `code/evaluate.py` launch the final λ=0.40 model through shared frozen-split utilities. Recovered attention-alignment, sweep and confirmation scripts are filed under `03_Exploratory_Experiments/04_KL_Hyperparameter_Experiments/code/`.
- Configuration: `configs/selected_model.json` records the final λ=0.40 setting. Exploratory sweep configurations remain under `03_Exploratory_Experiments/04_KL_Hyperparameter_Experiments/`.
- Results: checkpoint, epoch snapshots, per-image metrics and same-protocol tables are retained in `results/`.

Trimaps provide training targets. Test trimaps are used only for localization scoring, not as model inputs. Dataset and inference instructions are in `10_Reproducibility/`. No new inference was run during assembly because the local Python launcher is unavailable.

