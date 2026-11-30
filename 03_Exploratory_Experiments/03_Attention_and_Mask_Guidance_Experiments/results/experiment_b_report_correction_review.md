# Experiment B report correction (review copy only)

Do not edit `results/experiment_B_validation_faithfulness_20261028_02/REPORT.md`.

In section 5, replace:

> The baseline’s confusion matrix averaged across seeds shows that Cat false negatives are the main classification weakness: mean Cat recall is 0.434 while Dog recall is 0.849.

With:

> Across the three saved baseline test rows, mean Cat recall is 0.426 (sample SD 0.061) and mean Dog recall is 0.843 (sample SD 0.041); Cat false negatives remain the main classification weakness.

The replacement is supported by the per-seed values in `results/experiment_B_validation_faithfulness_20261028_02/tables/classification_metrics.csv`. The existing section 4 table already reports these rounded means and standard deviations.

This note is for the new Experiment C report or a separate report review copy only.
