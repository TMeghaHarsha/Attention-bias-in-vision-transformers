# Depth Experiment: 2-Layer vs 3-Layer (Revised Presentation)

> **Run ID:** `depth_experiment_20261018_123005_0db09034`
> **Active configurations:** depth2_baseline, depth2_masked, depth3_baseline, depth3_masked
> Four-layer results archived in analysis CSVs but excluded from this presentation.

## Setup

| Parameter | Value |
|---|---|
| Resolution | 96×96 | Patch | 16×16 | Tokens | 36 | Emb-dim | 128 |
| Learned heads/layer | 2 (all) | Mask-guided heads | 0 (baseline) / 1 (masked) |
| Optimizer | AdamW lr=1e-4 wd=1e-4 | Batch | 64 | Epochs | 20 |
| Split seed | 42 | Test samples | 1,109 |

## Classification Results

| Config | Condition | Accuracy | Macro-F1 |
|---|---|---:|---:|
| `depth2_baseline` | Baseline | 71.9% | 0.631 |
| `depth2_masked` | Masked + Uniform | 68.4% | 0.517 |
| `depth2_masked` | Masked + Trimap (diag.) | 68.7% | 0.489 |
| `depth3_baseline` | Baseline | 72.0% | 0.661 |
| `depth3_masked` | Masked + Uniform | 66.9% | 0.583 |
| `depth3_masked` | Masked + Trimap (diag.) | 70.2% | 0.616 |

## Generated Figures

| Filename |
|---|
| `01_training_loss.png` |
| `02_validation_loss.png` |
| `03_training_accuracy.png` |
| `04_validation_accuracy.png` |
| `05_train_val_loss_combined.png` |
| `06_test_accuracy.png` |
| `07_test_macro_f1.png` |
| `08_test_precision.png` |
| `09_test_recall.png` |
| `10_confusion_matrices_depth2.png` |
| `11_confusion_matrices_depth3.png` |
| `12_attention_foreground_ratio_by_layer.png` |
| `13_attention_iou_by_layer.png` |
| `14_gradcam_localization_iou.png` |
| `15_ig_localization_iou.png` |
| `16_rollout_localization_iou_depth2.png` |
| `17_rollout_localization_iou_depth3.png` |
| `18_all_methods_iou_depth2.png` |
| `19_all_methods_iou_depth3.png` |
| `20_d2_baseline_layer_attention_german_shorthaired_167.png` |
| `21_d2_masked_uniform_layer_attention_german_shorthaired_167.png` |
| `22_d2_masked_trimap_layer_attention_german_shorthaired_167.png` |
| `23_d2_checkpoint_progression_german_shorthaired_167.png` |
| `24_d3_baseline_layer_attention_german_shorthaired_167.png` |
| `25_d3_masked_uniform_layer_attention_german_shorthaired_167.png` |
| `26_d3_masked_trimap_layer_attention_german_shorthaired_167.png` |
| `27_d3_checkpoint_progression_german_shorthaired_167.png` |
| `28_example_german_shorthaired_167_attention_rollout.png` |
| `29_example_german_shorthaired_167_gradcam.png` |
| `30_example_german_shorthaired_167_integrated_gradients.png` |
| `31_d2_baseline_layer_attention_keeshond_101.png` |
| `32_d2_masked_uniform_layer_attention_keeshond_101.png` |
| `33_d2_masked_trimap_layer_attention_keeshond_101.png` |
| `34_d2_checkpoint_progression_keeshond_101.png` |
| `35_d3_baseline_layer_attention_keeshond_101.png` |
| `36_d3_masked_uniform_layer_attention_keeshond_101.png` |
| `37_d3_masked_trimap_layer_attention_keeshond_101.png` |
| `38_d3_checkpoint_progression_keeshond_101.png` |
| `39_example_keeshond_101_attention_rollout.png` |
| `40_example_keeshond_101_gradcam.png` |
| `41_example_keeshond_101_integrated_gradients.png` |
| `42_d2_baseline_layer_attention_Birman_136.png` |
| `43_d2_masked_uniform_layer_attention_Birman_136.png` |
| `44_d2_masked_trimap_layer_attention_Birman_136.png` |
| `45_d2_checkpoint_progression_Birman_136.png` |
| `46_d3_baseline_layer_attention_Birman_136.png` |
| `47_d3_masked_uniform_layer_attention_Birman_136.png` |
| `48_d3_masked_trimap_layer_attention_Birman_136.png` |
| `49_d3_checkpoint_progression_Birman_136.png` |
| `50_example_Birman_136_attention_rollout.png` |
| `51_example_Birman_136_gradcam.png` |
| `52_example_Birman_136_integrated_gradients.png` |
| `53_d2_baseline_layer_attention_shiba_inu_91.png` |
| `54_d2_masked_uniform_layer_attention_shiba_inu_91.png` |
| `55_d2_masked_trimap_layer_attention_shiba_inu_91.png` |
| `56_d2_checkpoint_progression_shiba_inu_91.png` |
| `57_d3_baseline_layer_attention_shiba_inu_91.png` |
| `58_d3_masked_uniform_layer_attention_shiba_inu_91.png` |
| `59_d3_masked_trimap_layer_attention_shiba_inu_91.png` |
| `60_d3_checkpoint_progression_shiba_inu_91.png` |
| `61_example_shiba_inu_91_attention_rollout.png` |
| `62_example_shiba_inu_91_gradcam.png` |
| `63_example_shiba_inu_91_integrated_gradients.png` |
| `64_d2_baseline_layer_attention_Ragdoll_5.png` |
| `65_d2_masked_uniform_layer_attention_Ragdoll_5.png` |
| `66_d2_masked_trimap_layer_attention_Ragdoll_5.png` |
| `67_d2_checkpoint_progression_Ragdoll_5.png` |
| `68_d3_baseline_layer_attention_Ragdoll_5.png` |
| `69_d3_masked_uniform_layer_attention_Ragdoll_5.png` |
| `70_d3_masked_trimap_layer_attention_Ragdoll_5.png` |
| `71_d3_checkpoint_progression_Ragdoll_5.png` |
| `72_example_Ragdoll_5_attention_rollout.png` |
| `73_example_Ragdoll_5_gradcam.png` |
| `74_example_Ragdoll_5_integrated_gradients.png` |