# D2 vs D3

**Purpose and motivation.** Compare transformer depth variants to determine whether adding a third block improves classification or localization on the fixed image resolution and patch grid.

**Implementation.** Training/evaluation scripts are in `code/`; run-specific settings, histories, checkpoints, maps and comparison figures are in `results/`. The material includes controlled baseline/mask conditions where stated by each run record.

**Results and lessons.** Consult the included per-run metrics and reports; depth changes affect capacity and training behavior, so compare only matched split, seed, optimizer and inference settings. The available package does not establish that D3 should replace the chosen D2 backbone.

**Relation to final models.** The D2 backbone was retained for the five primary models. D2-vs-D3 artifacts remain exploratory and are excluded from the final five-model comparison.
