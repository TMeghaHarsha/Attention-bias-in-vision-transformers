# Historical further-evaluation plan

> The validation-only Stage 2 run described here has since been completed. See [`stage_2_validation_comparison.md`](stage_2_validation_comparison.md) for the measured full-validation, faithfulness, runtime, stability, and limited VX results. This file is retained as the original planning record.

## Current scope

The validated pilot is `results/smoke_20261030_12/`: four fixed validation samples, cat/dog target maps, five threshold metrics, limited insertion/deletion (two images), one-image IG step convergence and one copied-model parameter randomization check. The report does not select thresholds or inspect any test sample.

## Exact next command

After reviewing the adaptation and smoke outputs, run the whole frozen validation split with IG at 32 steps and VX-CODE candidate limit 4:

```powershell
cd "C:\Users\thota\Desktop\BTP A\experiment_C_explainability_comparison"
python -m pytest tests -q
python -m src.run_smoke --all-validation --steps 32 --vx-candidate-limit 4 --output results/full_validation_20261030_01
```

This is a validation-only broad comparison; output refuses to overwrite an existing folder and stays within Experiment C. It records 1,112 validation IDs × 2 explicit target classes; localization results include positive maps for all methods and negative maps for signed IG/VX outputs. Qualitative overlays are saved only for the predetermined correct/incorrect cat/dog IDs, while metrics are saved for all. Faithfulness remains limited to the fixed cat/dog two-image subset. Do not change sample order or select examples after viewing scores.

## Estimated work

The current smoke measurements imply approximately these single-example-equivalent forward evaluations for a full validation pass (not a wall-clock guarantee): baseline Grad-CAM about 2,224; Grad-CAM++/SS-Grad-CAM/SS-Grad-CAM++ about 6,672 total; IG with 32 steps about 75,616; VX-CODE with four candidates and r=2 about 115,648 (36 singleton scores, baseline, group combinations and within-bundle ordering per target). Overall, roughly 200,160 forward evaluations plus about 80,064 backward evaluations, before the 104 limited faithfulness curve evaluations (26 per map × 4 method-image curves). File output includes four selected overlays plus CSVs, not maps for the full split. This machine has CPU-only PyTorch. Runtime will depend on CPU, threading, data loading and plotting; broad-run duration is not guaranteed. Memory profiling is not yet implemented.

## Before any held-out test report

Review validation maps and metrics, resolve any remaining implementation concerns, then freeze method settings, thresholds, target conventions, and the faithfulness baseline. Run test evaluation only as a separately configured stage after that review. Do not use test results to tune thresholds or VX-CODE search parameters. If all-validation costs are unacceptable, run predetermined class-balanced validation subsets first and mark them as subsets.
