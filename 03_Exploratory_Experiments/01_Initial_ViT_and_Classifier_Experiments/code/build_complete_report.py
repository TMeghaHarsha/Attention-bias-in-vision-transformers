import csv,json
from pathlib import Path
R=Path('results/experiment_A_complete_comparison_20261028_1430')
def rows(p):
 with (R/p).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def f(x,n=3):return f'{float(x):.{n}f}'
cls=rows('tables/classification_all_lambda.csv');long=rows('tables/classification_long.csv');loc=rows('tables/localization_all_lambda.csv');delta=rows('tables/improvement_over_reference.csv');per=rows('tables/per_image_results.csv')
A=['| Training λ | Reference Acc / F1 | Masked + Uniform Acc / F1 | Masked + Trimap Acc / F1 |','|---:|---:|---:|---:|']
for r in cls:A.append(f"| {float(r['lambda']):.2f} | {f(r['reference_accuracy'])} / {f(r['reference_macro_f1'])} | {f(r['uniform_accuracy'])} / {f(r['uniform_macro_f1'])} | {f(r['trimap_accuracy'])} / {f(r['trimap_macro_f1'])} |")
B=['| Model / condition | Accuracy | Macro-F1 | Cat P/R | Dog P/R | Confusion [Cat,Dog] |','|---|---:|---:|---:|---:|---|']
for r in long:
 n='Reference baseline' if r['model_id']=='reference_baseline' else f"λ={float(r['lambda']):.2f} Masked + {r['condition'].title()}"
 B.append(f"| {n} | {f(r['accuracy'])} | {f(r['macro_f1'])} | {f(r['cat_precision'])}/{f(r['cat_recall'])} | {f(r['dog_precision'])}/{f(r['dog_recall'])} | `{r['confusion_matrix_cat_dog']}` |")
C=['| λ | Condition | Δ accuracy pp | Δ macro-F1 pp | Δ learned IoU pp | Δ all-head IoU pp | Δ learned FG mass pp |','|---:|---|---:|---:|---:|---:|---:|']
for r in delta:C.append(f"| {float(r['lambda']):.2f} | {r['condition'].title()} | {float(r['accuracy_delta_pp']):+.2f} | {float(r['macro_f1_delta_pp']):+.2f} | {float(r['learned_mean_iou_delta_pp']):+.2f} | {float(r['combined_all_heads_iou_delta_pp']):+.2f} | {float(r['learned_mean_foreground_mass_delta_pp']):+.2f} |")
L=['| λ | Condition | Learned IoU | Combined all-head IoU | Learned FG mass | Combined FG mass |','|---:|---|---:|---:|---:|---:|']
for r in loc:
 for c in ['uniform','trimap']:L.append(f"| {float(r['lambda']):.2f} | {c.title()} | {f(r[c+'_learned_mean_iou'])} | {f(r[c+'_combined_all_heads_iou'])} | {f(r[c+'_learned_mean_foreground_mass'])} | {f(r[c+'_combined_all_heads_foreground_mass'])} |")
heads=['learned_layer1_head1','learned_layer1_head2','learned_layer2_head1','learned_layer2_head2'];H=['| λ | Condition | L1 H1 | L1 H2 | L2 H1 | L2 H2 |','|---:|---|---:|---:|---:|---:|']
for r in loc:
 for c in ['uniform','trimap']:H.append(f"| {float(r['lambda']):.2f} | {c.title()} | "+' | '.join(f(r[c+'_'+h+'_iou']) for h in heads)+' |')
S=['| Image | GT | Reference | λ=.20 Uniform | λ=.20 Trimap |','|---|---|---|---|---|']
for sid in ['keeshond_101','British_Shorthair_114','yorkshire_terrier_115','wheaten_terrier_49','boxer_65']:
 rr=[x for x in per if x['sample_id']==sid];r=next(x for x in rr if x['model_id']=='reference_baseline');u=next(x for x in rr if x['model_id']=='lambda_0p20' and x['condition']=='uniform');t=next(x for x in rr if x['model_id']=='lambda_0p20' and x['condition']=='trimap')
 S.append(f"| `{sid}` | {r['ground_truth']} | {r['prediction']} ({'correct' if r['correct']=='True' else 'error'}) | {u['prediction']} ({'correct' if u['correct']=='True' else 'error'}), IoU {f(u['learned_mean_iou'])} | {t['prediction']} ({'correct' if t['correct']=='True' else 'error'}), IoU {f(t['learned_mean_iou'])} |")
report=f"""# Complete Experiment A — Attention-Matrix Alignment

**Dataset:** Oxford-IIIT Pets, binary Cat vs Dog. **Split:** seed 42; 5,173 train / 1,108 validation / 1,109 test. **Reference PDF:** workspace `Latest BTP results.pdf` (the inspected file has 36 pages; the referenced layout pages 1–26 were used).

## 1. Executive summary

This completes the λ ∈ {{0, .05, .10, .20}} sweep for the existing D2 `two_head_masked` architecture under Masked + Uniform and Masked + Trimap. The original ordinary two-learned-head D2 baseline is a separate shared reference. Every reported test result is measured on the fixed held-out split; model selection and localization thresholds use validation only.

Reference test accuracy / macro-F1: **{f(cls[0]['reference_accuracy'])} / {f(cls[0]['reference_macro_f1'])}**. Masked + Uniform results have lower accuracy and macro-F1 than the reference at all four λ values. Learned-attention IoU improves modestly over the reference under Uniform. Trimap is an oracle diagnostic because it passes a normalized GT foreground distribution to the retained fixed mask head; all-head IoU includes that direct mask head and is not a learned-attention or deployment result.

## 2. Objective and verified architecture

The research question is whether auxiliary matrix alignment makes learned attention more foreground-localized while retaining the fixed mask-guided head. The 96×96 input is embedded as a 6×6 grid (36 tokens), width 128. D2 has two encoder layers. Each reference layer has two learned scaled-dot-product heads (dimension 64); each masked layer adds a fixed mask head, giving attention shapes `(B,2,36,36)` and `(B,3,36,36)` respectively. Masked head order is learned 1, learned 2, fixed. The fixed head repeats its normalized mask distribution over query rows and has no learned attention parameters. The layer concatenates head outputs and projects them; the final normalized tokens feed a CNN classifier. The model does not create one combined attention matrix for its classifier. All-head aggregation below is only for analysis.

D3 was investigated in a separate depth experiment (three encoder layers). It is not pooled into this D2 comparison; its old results use different initialization/training and are contextual only.

## 3. Auxiliary objective and mask processing

Let `Tᶫᵢⱼ` be the detached fixed-head target for layer ℓ, query i, key j, and `Aᶫʰᵢⱼ` the corresponding learned-head row. The implemented loss is the mean over batch, layers, learned heads, and queries of `Σⱼ Tᶫᵢⱼ [log(max(Tᶫᵢⱼ,ε)) − log(max(Aᶫʰᵢⱼ,ε))]`, `ε=1e-8`. The total is `L_CE + λ L_align`. Trimap label 1 is foreground; labels 2 and boundary 3 are non-foreground. The binary mask is nearest-resized, average-pooled per 16×16 patch to fractional occupancy, then normalized for the fixed head.

## 4. Training and reproducibility

| Setting | Value |
|---|---|
| Masked arms | two_head_masked, D2; λ 0/.05/.10/.20; seed 42 |
| Reference | ordinary two_head_baseline, D2, historical seed 2101 |
| Training | 20 epochs, batch 64, AdamW lr 1e-4, weight decay 1e-4, cosine schedule |
| Split | stratified 70/15/15, seed 42; identical IDs |
| Primary inference | Masked + Uniform, fixed-head input 1/36 per patch |
| Diagnostic inference | Masked + Trimap, GT foreground occupancy distribution |
| Checkpoint | Best validation accuracy under Uniform; final epoch separately retained |

λ=0 denotes masked training without the extra penalty, not the ordinary reference. Masked best/final weights for all four λ were verified tensor-identical to the prior seed-42 experiment. Epoch 5/10/15/20 snapshots were replayed to complete the progression. Verification and configs are in `config/`. The three-seed table is prior evidence for masked λ=0 versus masked λ=.20 only; the full sweep is a one-seed pilot. The previous validation-only selection chose λ=.20; no test metric was used to choose it.

## 5. Table A — Classification comparison

The reference is repeated across λ for convenience; λ does not apply to that architecture.

{chr(10).join(A)}

Per-class precision/recall and confusion matrices (Cat, Dog ordering):

{chr(10).join(B)}

## 6. Table B — Attention localization

For each learned head, relevance at each key is mean attention across query rows. `learned_mean` averages four learned heads. Maps are bilinearly enlarged from 6×6 to 96×96 and max-normalized. GT is resized trimap class 1. Per-map thresholds are selected from .05 to .95 by validation IoU, then frozen on test. Foreground mass is the share of total normalized map sum inside the foreground.

{chr(10).join(L)}

Learned head IoU:

{chr(10).join(H)}

Combined/all-head is an analysis aggregation only. In Trimap condition it includes the GT-fed fixed head, so its high IoU is oracle-influenced. The baseline has no fixed head; its combined map equals learned-head aggregation. Full thresholds, per-head values, dispersion and n are in `tables/localization_all_lambda.csv` and `tables/localization_long.csv`.

## 7. Table C — Differences from reference

Positive values indicate an increase; negative values indicate a decrease. Deltas are percentage points (100×metric difference).

{chr(10).join(C)}

## 8. Selected test images

The five identities from the reference figures were confirmed in the fixed test split: Keeshond 101 (Dog), British Shorthair 114 (Cat), Yorkshire Terrier 115 (Dog), Wheaten Terrier 49 (Dog), Boxer 65 (Dog). Same images are used throughout and include correct and incorrect predictions. Full predictions, probabilities, correctness, learned IoU and mass are in `tables/per_image_results.csv`.

{chr(10).join(S)}

## 9. Checkpoint progression and Grad-CAM

Five progression figures in `figures/checkpoint_progression_gradcam/` compare the baseline and all masked λ/condition rows at epochs 5, 10, 15, 20. Every CAM target is fixed to the same image’s GT class for all rows/checkpoints; prediction and confidence are separately labeled. Each CAM is generated from that panel’s checkpoint. `checkpoint_predictions.csv` records predictions by sample/condition/epoch.

Pre-value Grad-CAM uses the per-head V vectors `(B,36,64)` immediately before `A @ V`; class-score gradients flow through the weighted aggregation. Post-attention Grad-CAM uses final normalized tokens `(B,36,128)` before the CNN classifier. The implementation’s comparison helper computes both activations, score and gradients from the same forward graph. Raw attention rollout is residual-aware propagation over learned heads only, not a class-gradient explanation. Integrated Gradients uses zero in normalized image space as baseline and 15 steps. Signed, positive and absolute arrays and completeness errors are preserved in NPZ/JSON. Selected CAM/IG localization uses a descriptive fixed .5 threshold on max-normalized maps; this is only five-image diagnostic evidence, not full-test metric.

- [Checkpoint progressions](figures/checkpoint_progression_gradcam/)
- [Attention maps](figures/attention_maps/)
- [Explanation heatmaps](figures/explanation_heatmaps/)
- [Explanation overlays](figures/explanation_overlays/)
- [Grad-CAM comparisons](figures/gradcam/)
- [Selected explanation metrics](tables/selected_explanation_localization.csv)

## 10. Training, classification and localization figures

- [Training and validation histories](figures/training_histories/training_histories.png)
- [Confusion matrices](figures/confusion_matrices/confusion_matrices_all_conditions.png)
- [Classification across λ](figures/classification_comparisons/classification_all_lambda.png)
- [Localization across λ](figures/localization_comparisons/localization_all_lambda.png)

Masked training CE, accuracy, validation accuracy, and auxiliary KL are logged every epoch. Validation CE is directly evaluated at retained epochs 5, 10, 15, 20 only; unsaved values are not interpolated. The ordinary baseline has its full saved loss/accuracy history. Sparse validation loss values are in `tables/validation_loss_at_saved_checkpoints.csv`.

## 11. Seed variability and failures

The prior matched three-seed confirmation (masked λ=0 vs λ=.20) reports:

| Masked arm | Accuracy mean±SD | Macro-F1 mean±SD | Learned IoU mean±SD | FG mass mean±SD |
|---|---:|---:|---:|---:|
| λ=0 | 0.673±0.015 | 0.544±0.063 | 0.314±0.011 | 0.327±0.010 |
| λ=.20 | 0.671±0.021 | 0.546±0.056 | 0.349±0.016 | 0.332±0.011 |

Cat recall is a persistent failure: the reference confusion matrix is `[[128,232],[80,669]]`, and many Cat images are classified as Dog. The oracle Trimap input can change classification because the fixed head contributes to the representation. The full-sweep models are single-seed and the original reference is an older, configuration-compatible checkpoint with a distinct seed; avoid causal or robust-generalization claims.

## 12. Conclusions and limitations

- Uniform-condition learned IoU exceeds the ordinary reference for all λ (about +0.007 to +0.043 absolute), with λ=.20 largest in this fixed test comparison.
- Classification is weaker than the ordinary reference for every λ; λ=.10 is the strongest masked classification row but does not close the gap.
- Trimap localization, especially all-head aggregation, is privileged and GT-influenced; it is not a normal deployment result.
- Attention and CAMs are descriptive and do not establish causal faithfulness. Full-test localization is reported for attention; CAM/IG metrics here are selected-image-only.
- Three-seed evidence covers only masked λ=0 and .20. Extend all arms and a fresh same-schedule reference over matched seeds.
- The retained masked architecture requires a mask-attention input. Uniform is non-oracle, not fully mask-free inference.
- Masked validation CE is available at saved checkpoints only; validation accuracy is logged every epoch.

## 13. Major tables and files

- [Table A classification](tables/classification_all_lambda.csv)
- [Table B localization / heads](tables/localization_all_lambda.csv)
- [Table C differences](tables/improvement_over_reference.csv)
- [Per-image predictions](tables/per_image_results.csv)
- [Checkpoint predictions](tables/checkpoint_predictions.csv)
- [Three-seed masked confirmation](tables/per_seed_results.csv)
- [Thresholds and test outputs](predictions/)
- [Configs, scripts, split and provenance](config/)

## 14. Recommended next experiments

Repeat the full λ sweep and ordinary two-head reference with at least three matched seeds and confidence intervals. Add a truly mask-free learned-mask path only if deployment requires no mask input. Evaluate CAM/IG on a held-out sample with thresholds frozen on validation; perturbation tests are needed before making faithfulness claims. Test boundary handling and realistic mask noise.
"""
(R/'REPORT.md').write_text(report,encoding='utf-8')
(R/'README.md').write_text('# Complete Experiment A deliverables\n\nRead [REPORT.md](REPORT.md) or [REPORT.pdf](REPORT.pdf). Tables, predictions, checkpoints, configs, logs and figures are all in this folder.\n\nPrimary files: `tables/classification_all_lambda.csv`, `tables/localization_all_lambda.csv`, `tables/improvement_over_reference.csv`, `tables/per_image_results.csv`, `tables/checkpoint_predictions.csv`, `tables/per_seed_results.csv`.\n',encoding='utf-8')
print('report built',report.count('## '),'sections')
