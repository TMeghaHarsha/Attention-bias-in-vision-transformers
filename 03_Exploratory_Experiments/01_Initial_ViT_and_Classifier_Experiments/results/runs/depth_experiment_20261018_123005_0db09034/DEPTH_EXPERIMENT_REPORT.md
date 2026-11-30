# Transformer Depth Experiment: 2, 3, and 4 Layers

- Run ID: `depth_experiment_20261018_123005_0db09034`
- Run directory: `C:\Users\thota\Desktop\BTP A\results\phase1\runs\depth_experiment_20261018_123005_0db09034`
- Design: two learned attention heads per layer; masked models add one fixed mask-guided head at every layer.
- Split seed: 42; pair count: 7390; train/validation/test: 5173/1108/1109.
- Training: 20 epochs, batch size 64, AdamW lr=0.0001, weight decay=0.0001.
- Validation and primary masked test selection use uniform masks; trimap test-time use is diagnostic only.
- One random seed per configuration: the depth sweep is exploratory, not a repeatability or significance study.
- Device: `cpu`; no pretrained weights or historical checkpoints were used.

## Configurations and training status

| Configuration | Layers | Learned heads/layer | Mask-guided heads/layer | Parameters | Completed epochs | Best epoch | Best validation accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `depth2_baseline` | 2 | 2 | 0 | 460,770 | 20 | 15 | 0.7184 |
| `depth2_masked` | 2 | 2 | 1 | 477,154 | 20 | 4 | 0.6958 |
| `depth3_baseline` | 3 | 2 | 0 | 593,250 | 20 | 15 | 0.7103 |
| `depth3_masked` | 3 | 2 | 1 | 617,826 | 20 | 8 | 0.6715 |
| `depth4_baseline` | 4 | 2 | 0 | 725,730 | 20 | 11 | 0.7229 |
| `depth4_masked` | 4 | 2 | 1 | 758,498 | 20 | 4 | 0.6769 |

## Training and validation trends

| Configuration | Final train loss | Final validation loss | Final train accuracy | Final validation accuracy | Accuracy gap |
|---|---:|---:|---:|---:|---:|
| `depth2_baseline` | 0.5120 | 0.5728 | 0.7489 | 0.7058 | 0.0431 |
| `depth2_masked` | 0.4775 | 0.6459 | 0.7690 | 0.6245 | 0.1444 |
| `depth3_baseline` | 0.4968 | 0.5810 | 0.7557 | 0.6895 | 0.0661 |
| `depth3_masked` | 0.4726 | 0.6864 | 0.7785 | 0.5903 | 0.1882 |
| `depth4_baseline` | 0.5013 | 0.5789 | 0.7560 | 0.7148 | 0.0412 |
| `depth4_masked` | 0.4449 | 0.6541 | 0.7953 | 0.6327 | 0.1626 |

## Full held-out test classification

| Configuration | Condition | Accuracy | Macro-F1 | Samples |
|---|---|---:|---:|---:|
| `depth2_baseline` | Baseline | 0.7187 | 0.6308 | 1109 |
| `depth2_masked` | Masked + Uniform | 0.6844 | 0.5169 | 1109 |
| `depth2_masked` | Masked + Trimap | 0.6871 | 0.4895 | 1109 |
| `depth3_baseline` | Baseline | 0.7205 | 0.6608 | 1109 |
| `depth3_masked` | Masked + Uniform | 0.6691 | 0.5829 | 1109 |
| `depth3_masked` | Masked + Trimap | 0.7024 | 0.6165 | 1109 |
| `depth4_baseline` | Baseline | 0.6952 | 0.6054 | 1109 |
| `depth4_masked` | Masked + Uniform | 0.6745 | 0.5683 | 1109 |
| `depth4_masked` | Masked + Trimap | 0.6952 | 0.5755 | 1109 |

## Attention localization and explanations

See `tables/master_metrics.csv` and `analysis/metric_summaries.json` for per-layer, per-head, per-condition means, standard deviations, and sample counts. Attention relevance is the mean over query rows for each key token, reshaped row-major to 6×6, then bilinearly upsampled to 96×96. Foreground ratio is relevance mass over the binary trimap foreground; IoU thresholds the map at its spatial mean. The identical metric is applied to rollout and attribution maps.

Full-test raw attention, rollout, and attribution rows are saved per configuration and condition in the `analysis/` folder.
Integrated Gradients: signed attribution sums and completeness errors are recorded for all test samples; signed 96×96 maps for fixed examples are archived in `analysis/selected_signed_integrated_gradients.npz`. Localization uses the explicitly labeled positive attribution map with 15 steps.
Attention/gradient localization disagreement is quantified for 49905 paired per-image comparisons in `analysis/attention_explanation_comparison.csv`; the attention reference is the final-layer mean IoU of the two learned heads.

## Mask-guided information propagation

Inference-time diagnostic ablations zero the fixed mask-head output immediately before that layer's output projection. They are distribution-shifting diagnostics, not primary conditions. `analysis/mask_propagation_diagnostics.csv` reports logit changes, prediction changes, hidden-state differences by layer, and learned-attention changes by layer for the full test set.

- `depth2_masked`, ablate `layer_1`: prediction-change rate 0.0379; relative hidden RMS by layer [0.1981, 0.2028]; relative learned-attention RMS by layer [0.0, 0.0699].
- `depth2_masked`, ablate `layer_2`: prediction-change rate 0.0505; relative hidden RMS by layer [0.0, 0.1704]; relative learned-attention RMS by layer [0.0, 0.0].
- `depth2_masked`, ablate `all_layers`: prediction-change rate 0.0586; relative hidden RMS by layer [0.1981, 0.2619]; relative learned-attention RMS by layer [0.0, 0.0699].
- `depth3_masked`, ablate `layer_1`: prediction-change rate 0.1326; relative hidden RMS by layer [0.184, 0.1976, 0.2125]; relative learned-attention RMS by layer [0.0, 0.0618, 0.1044].
- `depth3_masked`, ablate `layer_2`: prediction-change rate 0.1226; relative hidden RMS by layer [0.0, 0.1553, 0.1695]; relative learned-attention RMS by layer [0.0, 0.0, 0.0602].
- `depth3_masked`, ablate `layer_3`: prediction-change rate 0.1244; relative hidden RMS by layer [0.0, 0.0, 0.1595]; relative learned-attention RMS by layer [0.0, 0.0, 0.0].
- `depth3_masked`, ablate `all_layers`: prediction-change rate 0.1605; relative hidden RMS by layer [0.184, 0.2555, 0.3391]; relative learned-attention RMS by layer [0.0, 0.0618, 0.1369].
- `depth4_masked`, ablate `layer_1`: prediction-change rate 0.0748; relative hidden RMS by layer [0.172, 0.1793, 0.1851, 0.1965]; relative learned-attention RMS by layer [0.0, 0.0652, 0.0645, 0.0689].
- `depth4_masked`, ablate `layer_2`: prediction-change rate 0.0875; relative hidden RMS by layer [0.0, 0.1666, 0.1719, 0.1788]; relative learned-attention RMS by layer [0.0, 0.0, 0.0549, 0.0601].
- `depth4_masked`, ablate `layer_3`: prediction-change rate 0.0857; relative hidden RMS by layer [0.0, 0.0, 0.157, 0.1659]; relative learned-attention RMS by layer [0.0, 0.0, 0.0, 0.048].
- `depth4_masked`, ablate `layer_4`: prediction-change rate 0.0685; relative hidden RMS by layer [0.0, 0.0, 0.0, 0.1754]; relative learned-attention RMS by layer [0.0, 0.0, 0.0, 0.0].
- `depth4_masked`, ablate `all_layers`: prediction-change rate 0.1109; relative hidden RMS by layer [0.172, 0.2328, 0.2809, 0.3426]; relative learned-attention RMS by layer [0.0, 0.0652, 0.0821, 0.1149].

## Fixed qualitative examples

| Image ID | True label | Selection reason | Predictions by model and mask condition |
|---|---:|---|---|
| `german_shorthaired_167` | 1 | highest_attention_iou_among_baseline_errors | depth2_baseline: baseline=1; depth2_masked: masked_uniform=1, masked_trimap=1; depth3_baseline: baseline=0; depth3_masked: masked_uniform=1, masked_trimap=0; depth4_baseline: baseline=0; depth4_masked: masked_uniform=1, masked_trimap=0 |
| `keeshond_101` | 1 | baseline_correct | depth2_baseline: baseline=1; depth2_masked: masked_uniform=1, masked_trimap=1; depth3_baseline: baseline=1; depth3_masked: masked_uniform=1, masked_trimap=1; depth4_baseline: baseline=1; depth4_masked: masked_uniform=1, masked_trimap=1 |
| `Birman_136` | 0 | masking_harms_prediction | depth2_baseline: baseline=0; depth2_masked: masked_uniform=1, masked_trimap=1; depth3_baseline: baseline=0; depth3_masked: masked_uniform=1, masked_trimap=0; depth4_baseline: baseline=0; depth4_masked: masked_uniform=1, masked_trimap=1 |
| `shiba_inu_91` | 1 | masking_improves_prediction | depth2_baseline: baseline=0; depth2_masked: masked_uniform=1, masked_trimap=1; depth3_baseline: baseline=0; depth3_masked: masked_uniform=1, masked_trimap=1; depth4_baseline: baseline=0; depth4_masked: masked_uniform=1, masked_trimap=1 |
| `Ragdoll_5` | 0 | attention_gradient_disagreement_depth3_baseline | depth2_baseline: baseline=1; depth2_masked: masked_uniform=0, masked_trimap=0; depth3_baseline: baseline=1; depth3_masked: masked_uniform=1, masked_trimap=1; depth4_baseline: baseline=1; depth4_masked: masked_uniform=1, masked_trimap=0 |

The selected-example figures use the same held-out images across depths and conditions. Checkpoint progression figures use the genuine epoch 5/10/15/20 checkpoints and post-attention Grad-CAM.

## Overfitting, uncertainty, and limitations

Training/validation histories include every epoch. Uncertainty bands in the layer plots show per-image standard deviation, not a confidence interval. Only one seed was trained per configuration, so no repeatability claims or statistical-significance claims are made. All metrics shown are based on completed, explicitly counted samples; skipped/corrupt samples are not silently replaced. Mask-head ablations are inference diagnostics and may induce distribution shift.

## Artifacts

- Figures: `C:\Users\thota\Desktop\BTP A\results\phase1\runs\depth_experiment_20261018_123005_0db09034\figures`
- Master metrics CSV: `C:\Users\thota\Desktop\BTP A\results\phase1\runs\depth_experiment_20261018_123005_0db09034\tables\master_metrics.csv`
- Reproducibility manifest: `C:\Users\thota\Desktop\BTP A\results\phase1\runs\depth_experiment_20261018_123005_0db09034\manifest.json`
- Per-sample metrics: `C:\Users\thota\Desktop\BTP A\results\phase1\runs\depth_experiment_20261018_123005_0db09034\analysis`
- Report: `C:\Users\thota\Desktop\BTP A\results\phase1\runs\depth_experiment_20261018_123005_0db09034\DEPTH_EXPERIMENT_REPORT.md`
