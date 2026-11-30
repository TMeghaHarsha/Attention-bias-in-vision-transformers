# Grad-CAM and Explainability Experiments

**Purpose and motivation.** Compare explanation methods for spatial localization and faithfulness, then settle on an explanation protocol for later visualization.

**Implementation.** `code/` contains Grad-CAM, Grad-CAM++, SS-Grad-CAM, SS-Grad-CAM++, IG-32, rollout and evaluation utilities, with original configs/protocols and outputs retained under `configs/` and `results/`.

**Results and lessons.** Explainability metrics depend on target class, sample subset, normalization and threshold. Cat-target and dog-target SS-Grad-CAM rows are distinct; do not average or relabel them without an explicit protocol. Five-image measurements are diagnostic rather than full-test estimates.

**Relation to final models.** This work informs the explanation methods in the five-model comparison, but the method-selection experiments and their figures are not the same artifact as the final matched five-image model grids.
