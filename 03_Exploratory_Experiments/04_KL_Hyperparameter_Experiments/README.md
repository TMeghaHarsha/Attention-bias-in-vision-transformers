# KL Hyperparameter Experiments

**Purpose and motivation.** Explore attention-alignment objectives and select a KL coefficient using validation evidence before fixing the final D2 comparison.

**Implementation.** `code/` contains the alignment, lambda sweep, confirmation, reevaluation and report-generation scripts. `results/` holds per-run metrics, configs, checkpoints/provenance where present. The archived selected exploratory sweep config at λ=0.20 belongs to that experiment; the primary final Model 03 checkpoint is the distinct λ=0.40 confirmation run documented in `02_Final_Models/03_KL_Alignment_D2/`.

**Results and lessons.** Keep the exploratory sweep protocol separate from the final λ=0.40 checkpoint and its uniform-mask inference condition. Do not use test results to retune λ.

**Relation to final models.** This folder preserves the selection history for Model 03. Its exploratory checkpoints and tables are not interchangeable with the selected Model 03 result.
