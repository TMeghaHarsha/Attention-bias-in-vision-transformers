# Attention and Mask Guidance Experiments

**Purpose and motivation.** Test fixed trimap-derived attention guidance, mask input conditions and localization behavior during early ViT development.

**Implementation.** `code/` contains recovered attention/mask training and evaluation scripts. `results/` retains mask conditions, per-image/per-seed metrics, run configs and figures. Distinguish trimap guidance during training from uniform-mask or trimap-oracle inference; these are different protocols.

**Results and lessons.** The fixed semantic branch can be evaluated with uniform input at inference, while trimap inference is an oracle diagnostic that uses ground truth. Localisation results depend on sample, threshold and attribution target. Use the raw tables and the condition recorded with each run.

**Relation to final models.** This line leads to Model 02, Fixed Mask-Guided D2. Its exploratory sweeps and early runs are not substituted for the selected final checkpoint/results.
