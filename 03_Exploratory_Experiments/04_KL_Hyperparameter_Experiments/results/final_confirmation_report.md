# Final alignment-loss λ confirmation study

## Evaluation protocol
All 36 eligible checkpoints were freshly evaluated with one evaluator on the frozen Experiment B split (5,164 train / 1,112 validation / 1,114 test; split SHA-256 `97bca0e839aaa5cfc2e20ba7e09718d16eced2722019117bb521df437059dec2`). Classification uses argmax. Localization uses averaged learned-head attention, bilinear 6×6 to 96×96 upsampling, division by the map maximum, and foreground defined by trimap label 1 resized with nearest neighbor. Each threshold was selected on validation only from 0.05 to 0.95 by 0.05; test data were used only for final metrics.

## Baseline IoU discrepancy
Experiment C reported 0.344 ± 0.001 from a fixed, balanced 100-image test subset (50 cats and 50 dogs), thresholds selected on a 40-image validation subset, and min-max normalization of the upsampled attention map. Experiment B reported 0.307 ± 0.003 using all 1,114 test images, the full validation split for threshold selection, and division by the map maximum without subtracting its minimum. Both map the learned attention heads, but the test subset, validation threshold pool, and normalization differ. The comparable baseline here is the fresh full-test evaluation: 0.307 ± 0.003.

## Consolidated results
Entries are mean ± sample SD across seeds: n=3 except λ=0.35, 0.40, and 0.45, which have n=5. Absolute and relative IoU changes use unrounded condition-specific λ=0 means. Trimap is an oracle/diagnostic condition because it receives ground-truth trimap information at inference; Uniform is the practical comparison.

| Condition | λ | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) | Foreground IoU (mean ± SD) | Absolute IoU change vs λ=0 | Relative IoU improvement |
| --- | --- | --- | --- | --- | --- | --- |
| Ordinary Baseline | N/A | 0.708 ± 0.009 | 0.640 ± 0.010 | 0.307 ± 0.003 | N/A | N/A |
| Masked + Uniform | 0.00 | 0.681 ± 0.006 | 0.593 ± 0.042 | 0.306 ± 0.001 | +0.0000 | +0.0% |
| Masked + Uniform | 0.05 | 0.675 ± 0.015 | 0.570 ± 0.012 | 0.353 ± 0.004 | +0.0465 | +15.2% |
| Masked + Uniform | 0.10 | 0.673 ± 0.011 | 0.573 ± 0.024 | 0.364 ± 0.003 | +0.0579 | +18.9% |
| Masked + Uniform | 0.20 | 0.664 ± 0.007 | 0.573 ± 0.027 | 0.375 ± 0.003 | +0.0681 | +22.2% |
| Masked + Uniform | 0.30 | 0.669 ± 0.008 | 0.565 ± 0.024 | 0.380 ± 0.017 | +0.0736 | +24.0% |
| Masked + Uniform | 0.35 | 0.670 ± 0.014 | 0.545 ± 0.035 | 0.378 ± 0.021 | +0.0720 | +23.5% |
| Masked + Uniform | 0.40 | 0.667 ± 0.014 | 0.557 ± 0.046 | 0.387 ± 0.029 | +0.0807 | +26.3% |
| Masked + Uniform | 0.45 | 0.664 ± 0.016 | 0.550 ± 0.034 | 0.377 ± 0.016 | +0.0709 | +23.1% |
| Masked + Uniform | 0.50 | 0.657 ± 0.019 | 0.552 ± 0.039 | 0.380 ± 0.024 | +0.0732 | +23.9% |
| Masked + Trimap (oracle/diagnostic) | 0.00 | 0.719 ± 0.013 | 0.627 ± 0.045 | 0.308 ± 0.004 | +0.0000 | +0.0% |
| Masked + Trimap (oracle/diagnostic) | 0.05 | 0.707 ± 0.007 | 0.594 ± 0.022 | 0.420 ± 0.005 | +0.1121 | +36.4% |
| Masked + Trimap (oracle/diagnostic) | 0.10 | 0.713 ± 0.006 | 0.598 ± 0.031 | 0.446 ± 0.007 | +0.1379 | +44.8% |
| Masked + Trimap (oracle/diagnostic) | 0.20 | 0.709 ± 0.008 | 0.599 ± 0.036 | 0.478 ± 0.009 | +0.1703 | +55.3% |
| Masked + Trimap (oracle/diagnostic) | 0.30 | 0.699 ± 0.006 | 0.577 ± 0.028 | 0.492 ± 0.020 | +0.1840 | +59.8% |
| Masked + Trimap (oracle/diagnostic) | 0.35 | 0.698 ± 0.006 | 0.563 ± 0.037 | 0.490 ± 0.022 | +0.1818 | +59.1% |
| Masked + Trimap (oracle/diagnostic) | 0.40 | 0.700 ± 0.014 | 0.577 ± 0.055 | 0.501 ± 0.033 | +0.1937 | +62.9% |
| Masked + Trimap (oracle/diagnostic) | 0.45 | 0.692 ± 0.013 | 0.570 ± 0.038 | 0.491 ± 0.017 | +0.1828 | +59.4% |
| Masked + Trimap (oracle/diagnostic) | 0.50 | 0.684 ± 0.019 | 0.567 ± 0.059 | 0.495 ± 0.026 | +0.1874 | +60.9% |

## Matched-seed interpretation
For Uniform, λ=0.40 exceeded λ=0.35 in all five matched seeds by a mean 0.0087 IoU; the descriptive 95% paired t interval was −0.0020 to 0.0194. Against λ=0.45, λ=0.40 was higher in only one of five seeds, and the mean paired difference was 0.0098 with a wide interval (−0.0324 to 0.0519), driven by one large seed-specific gain. These five-seed intervals are imprecise and do not establish statistical significance. Trimap shows the same non-significant pattern and remains diagnostic only.

## Recommendation
λ=0.40 is the current practical candidate because it has the highest five-seed mean Uniform IoU (0.387 ± 0.029) and beat λ=0.35 in all five matched seeds. The advantage over λ=0.45 is not reproducible across seeds, so treat λ=0.40 as a provisional selection rather than a statistically confirmed optimum. This supports ending the current focused confirmation; no broad λ search is justified by these results.

## Files
Canonical table: `tables/consolidated_confirmation_results_same_protocol.csv`.
Paired-seed results: `tables/paired_seed_comparisons_same_protocol.csv`.
Fresh per-checkpoint outputs are saved under `tables/protocol_matched_full_test_*`.
