# Initial ViT and Classifier Experiments

**Purpose and motivation.** Establish a simple cat/dog baseline and test whether a patch-token ViT benefits from multiple attention heads, a spatial classifier and mask-guided branches.

**Implementation.** The folder preserves flattened/FNN and CNN classifier trials, early D2 configurations, one-head versus two-head studies, early masking conditions, and initial attention/Grad-CAM scripts and artifacts. Use per-run metadata; no single set of hyperparameters describes every run.

**Results and lessons.** The retained histories, checkpoints and plots document the design path leading to the two-learned-head, two-layer D2 backbone. Early runs are historical and should not be compared as if they shared the later frozen split and evaluation protocol.

**Relation to final models.** This work motivates Model 01 and the later controlled Model 02 comparison. It is not part of the five-model final metric table.
