# Mask-guided Vision Transformers, Multi-task Learning, Inverse-Entropy Attention, and Explainability

## Oxford-IIIT Pets cat-dog experimental comparison

**Research phase:** next phase, completed runs reported through 11 November 2026  
**Workspace:** `results/next_research_phase/`  
**Primary test split:** frozen Experiment A/G membership, 1,114 images  
**Hardware:** CPU only, PyTorch 2.10.0+cpu; CUDA unavailable  
**Run scope:** five held-out D2 checkpoints evaluated; six new D2 runs completed plus the preserved pilot (seven completed next-phase runs total)

## Executive summary

This phase adds three distinct D2 experiments while preserving the prior work: a multi-task segmentation/classification model, an image-saliency-guided D2 adaptation, and a D2 model with additive saliency attention-logit bias. The ordinary D2 and lambda=0.40 KL checkpoints remain the historical references. The official full U2-Net and official ImageNet21k ViT-B/16 initialization were downloaded, hashed, and recorded. The official Stanford Dogs fine-tuned SM-ViT file returned HTTP 401. The D2 saliency models are custom no-CLS adaptations and are not presented as a source-faithful SM-ViT reproduction.

Across the five test-evaluated checkpoints, the validation-selected multi-task D2 with `lambda_seg=1.0` had the highest accuracy (0.7235), Macro-F1 (0.6787), Cat recall (0.5402), ROC-AUC (0.7474), and foreground segmentation IoU (0.5565). The SM-ViT-inspired D2 adaptation had the highest Dog recall (0.8752). The historical KL model had the highest mean attention localization IoU on the five fixed qualitative samples, while the multi-task D2 had the highest SS-Grad-CAM IoU and KL D2 had the highest HiResCAM IoU on that small sample subset. Ordinary D2 HiResCAM had the best average insertion/deletion result among the tested five-sample curves. These explanation metrics are five-image diagnostics, not full-test estimates.

The per-image bootstrap intervals quantify uncertainty over the fixed test images conditional on each fitted checkpoint. They do not quantify run-to-run variability. Every new model has one completed seed. No cross-seed significance claim is made.

## 1. Research motivation and questions

The experiments ask whether image-derived saliency guidance or a jointly learned foreground segmentation task can improve a compact cat-dog ViT classifier, and whether attention or gradient-based explanations overlap the foreground. Three distinctions govern interpretation:

1. Ground-truth trimaps are supervision/evaluation targets only. Every test-time classifier input is RGB; saliency-conditioned models additionally receive a U2-Net prediction derived from RGB.
2. The custom D2 saliency model has no CLS token and changes all query rows. It is therefore an SM-ViT-inspired adaptation, not the official CLS-query-only mechanism.
3. Trimap overlap measures localization. It does not establish perturbation faithfulness; insertion/deletion are separately measured with a fixed image perturbation protocol.

## 2. Dataset, splits, and preprocessing

The authoritative frozen split manifests were used: 5,164 training images, 1,112 validation images, and 1,114 test images. The historical stale root split file was not used. The authoritative class counts are 1,673 Cat / 3,491 Dog for training, 366 / 746 for validation, and 361 / 753 for test. All IDs were checked against image files. RGB is resized bilinearly to 96x96 and ImageNet-normalized. The custom D2 uses 16x16 patches, a 6x6 grid (36 tokens), 128-dimensional embeddings, two Transformer layers, two learned heads per layer, and the existing CNN classifier.

The five qualitative test IDs were selected without inspecting prediction correctness, using seed 42: `Persian_269`, `Bengal_38`, `english_cocker_spaniel_5`, `boxer_43`, and `beagle_140`. They are identical across all five evaluated architectures.

## 3. Official weights and reproducibility

| Artifact | Status | Bytes | SHA-256 |
|---|---|---:|---|
| Official U2-Net full checkpoint, `weights/u2net/u2net.pth` | Downloaded; strict state-dictionary load and finite-output inference succeeded | 176,290,937 | `10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58` |
| Official ViT-B/16 ImageNet21k initialization, `weights/sm_vit/ViT-B_16.npz` | Downloaded; NPZ signature and ViT-B/16 embedding shape inspected; not used to initialize D2 | 412,815,506 | `ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d` |
| Official Stanford Dogs SM-ViT task checkpoint | SharePoint returned HTTP 401; no substitute retained | N/A | N/A |

Sources: [U-2-Net repository](https://github.com/xuebinqin/U-2-Net), [SM-ViT repository](https://github.com/demidovd98/sm-vit), [official ViT model storage](https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz), and [Stanford Dogs fine-tuned checkpoint](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/dmitry_demidov_mbzuai_ac_ae/ETgkV4GFNVtKjvADenZsZZsBCo07hWu5EazVuANq5_i3bQ?e=TCvN5Y).

The official Stanford Dogs file is a task-fine-tuned checkpoint, distinct from the downloaded generic ViT initialization. No unsupported head transfer was attempted. Official ViT-B/16 fine-tuning was not run: the available runtime is CPU-only, the official architecture is substantially larger than D2, the upstream path expects a CUDA/Apex-era setup and 400x400 input, and the fine-tuned checkpoint was inaccessible. The official-method reproduction is therefore blocked. All completed D2 runs train their D2 parameters from their recorded initialization; the ViT-B/16 NPZ was not silently substituted.

## 4. Image-only U2-Net saliency

U2-Net processed all 7,390 frozen train/validation/test images. The input pipeline follows the official 320px square `RescaleT` warp and `ToTensorLab(flag=0)` normalization, then stores the sigmoid `d1` probability resized to 96x96. Each ID has raw probability, per-image min-max normalized probability, and a normalized map thresholded at 0.5. The manifest records the checkpoint hash, image IDs, preprocessing, and that no ground-truth mask was used.

The completed manifest reports 7,390 successes, zero failed IDs, zero empty binary maps, and zero maps flagged nearly uniform (normalized standard deviation below 0.02). Median normalized-map standard deviation is 0.4529; the minimum is 0.0486. Median thresholded foreground fraction is 0.3282; no map is empty or above 98% foreground. These summary checks do not establish semantic correctness on every image. The deterministic, stratified 20-image visual audit includes ten cats and ten dogs from train/validation; visual inspection shows usable subject-focused maps in most sampled cases, including foliage/grass backgrounds, small subjects, and a partially occluded dog. The montage is saved at `qualitative_comparisons/saliency_sanity_20.png` with its ID list.



## 5. Model definitions

### 5.1 Historical ordinary and KL-alignment references

The ordinary D2 is the historical seed-42 checkpoint. The second reference is the historical masked + uniform KL model at `lambda=0.40`, seed 45, selected from its historical seed set. Its historical selection provenance is retained; it is not treated as a matched-seed estimate. Its inference mask remains the fixed uniform 36-patch mask, as in its historical evaluation protocol.

### 5.2 Multi-task segmentation/classification D2

The segmentation head upsamples spatial D2 features to a 96x96 foreground logit map. The trained objective is:

`L = L_CE + lambda_seg * (L_BCE + L_soft-Dice)`.

The preserved pilot uses foreground `trimap == 1`; labels 2 and 3 are non-foreground. It was not modified. Three additional 20-epoch seed-42 settings were trained: `lambda_seg` in {0.1, 0.25, 1.0}. Settings were compared on validation. Lambda 1.0 was selected because it had the highest best validation accuracy (0.7293) and the highest best-checkpoint validation foreground IoU (0.5444) among those sweep settings. A separate 20-epoch boundary-exclusion ablation uses foreground=1, background=2, and ignores label 3 in both BCE and Dice. Its selected checkpoint was epoch 18; its boundary-excluded validation foreground IoU was 0.6162. That value excludes uncertain pixels and must not be compared directly with all-pixel IoUs. At test inference, only RGB enters the model; trimaps are used only for reported segmentation truth metrics.

### 5.3 SM-ViT-inspired saliency-guided D2 adaptation

Official SM-ViT uses a CLS token and adjusts CLS-query attention only. D2 has no CLS. This adaptation derives a patch saliency vector `s_k` from U2-Net, computes each query's maximum scaled query-key score `m_q`, then adds `0.30 * mean_head(m_q) * s_k` to every query-key row before softmax. It is a custom all-query adaptation. The source's CLS token, source's exact thresholding semantics, ViT-B/16 geometry, and 400px crop pipeline are not reproduced. One seed-42 run completed 20 epochs; the best checkpoint was epoch 13 (validation accuracy 0.7248).

### 5.4 Additive saliency attention-logit bias D2

For saliency averaged over each patch, the implementation centers the 36 values and applies:

`A = softmax(QK^T / sqrt(d) + beta * (s_k - mean(s)))`.

The centered key bias broadcasts over queries and heads in the selected layer(s). The completed run used `beta=0.5` in both Transformer layers, seed 42, 20 epochs; the best checkpoint was epoch 16 (validation accuracy 0.7284). Before-bias and after-bias attention are extracted. This was the preregistered initial beta setting, not the winner of a completed {0.1, 0.25, 0.5, 1, 2} sweep. The beta sweep and layer-placement ablations remain incomplete.

### 5.5 SS-Grad-CAM and HiResCAM

SS-Grad-CAM uses an explicit Cat or Dog class logit and the final normalized 6x6 Transformer token tensor. It preserves the project's classifier adaptation: global-average gradient channel weights and a per-channel spatially normalized absolute-gradient map. It is not ordinary Grad-CAM and is not the original detector-instance target.

HiResCAM uses the final CNN feature map `cnn_classifier.relu2` before global average pooling. The signed map is `sum_k(A^k_ij * dY^c/dA^k_ij)`; positive evidence is displayed separately. In evaluation mode this feature map feeds GAP, identity dropout, and a single linear readout, matching the theorem's CNN structural condition. That condition is not asserted for pure Transformer ViT-B/16. For each of the five models, both methods were run for Cat and Dog targets on all five fixed samples; signed/raw and display arrays, runtimes, and panels are saved.

## 6. Training results and validation selection

| Run | Seed | Epochs | Best epoch | Best validation accuracy | Best-checkpoint validation foreground IoU | Training seconds |
|---|---:|---:|---:|---:|---:|---:|
| Multi-task pilot, lambda=0.5 (preserved) | 42 | 20 | 18 | 0.7212 | 0.5297 | 1,065.7 |
| Multi-task, lambda=0.1 | 42 | 20 | 20 | 0.7257 | 0.5060 | 1,504.1 |
| Multi-task, lambda=0.25 | 42 | 20 | 18 | 0.7230 | 0.5173 | 1,656.8 |
| Multi-task, lambda=1.0 (selected) | 42 | 20 | 18 | 0.7293 | 0.5444 | 2,433.5 |
| Multi-task boundary-exclusion ablation, lambda=0.5 | 42 | 20 | 18 | 0.7212 | 0.6162 (label 3 excluded) | 609.8 |
| SM-ViT-inspired D2 adaptation | 42 | 20 | 13 | 0.7248 | N/A | 1,614.3 |
| Attention-bias D2, beta=0.5, both layers | 42 | 20 | 16 | 0.7284 | N/A | 1,602.7 |

Best-validation and final checkpoints, optimizer state, per-epoch checkpoints, histories, and run configurations are saved. Training curves are under `plots/training/`. The lambda=0.1 runner initially recorded a faulty per-epoch IoU aggregate; that history field is null, and the table uses an independent validation-only checkpoint evaluation. For lambda=0.25 and lambda=1.0, validation IoU uses valid pixel counts and union aggregation. The pilot checkpoint and its original history remain preserved.

All new completed entries have one seed. Three-seed confirmation was not completed. The boundary-exclusion ablation is validation-only and was not added to held-out test comparisons. Do not interpret boundary label 3 as ignored in the original pilot or lambda sweep: it is treated as non-foreground there.








## 7. Held-out classification results

All new model choices were fixed using training/validation only before this phase's test evaluation. The test set contains 361 cats and 753 dogs. No test trimap enters any model forward pass. Test metrics are calculated from the authoritative test IDs.

| Model/checkpoint | Accuracy | Macro-F1 | Cat recall | Dog recall | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary D2, seed 42 | 0.6984 | 0.6479 | 0.4931 | 0.7968 | 0.7195 | 0.2969 |
| KL D2, lambda=0.40, historical seed 45 | 0.6777 | 0.5724 | 0.2798 | 0.8685 | 0.6476 | 0.1808 |
| Multi-task D2, lambda=1.0, seed 42 | **0.7235** | **0.6787** | **0.5402** | 0.8114 | **0.7474** | **0.3582** |
| SM-ViT-inspired D2 adaptation, seed 42 | 0.7172 | 0.6388 | 0.3878 | **0.8752** | 0.7097 | 0.3021 |
| Attention-bias D2, beta=0.5, seed 42 | 0.6957 | 0.6391 | 0.4626 | 0.8074 | 0.7095 | 0.2815 |

Confusion matrices use Cat first, Dog second. Ordinary: `[[178,183],[153,600]]`; KL: `[[101,260],[99,654]]`; multi-task: `[[195,166],[142,611]]`; SM-inspired: `[[140,221],[94,659]]`; attention-bias: `[[167,194],[145,608]]`. The KL checkpoint has strong Dog recall but low Cat recall. The saliency-guided custom model also favors Dog recall. The multi-task checkpoint has the best balanced performance among these five single checkpoints.




## 8. Segmentation results

The lambda=1.0 multi-task test checkpoint has foreground IoU 0.5565, background IoU 0.7569, mean IoU 0.6567, foreground Dice 0.7151, precision 0.6627, recall 0.7765, and pixel accuracy 0.8138. It is the only tested model with a predicted segmentation head. All values use model-predicted segmentation and test trimaps only as metrics truth. The report does not assign segmentation zeros to other models.

The lambda validation sweep table and selected test point are in `comparison_tables/segmentation.csv`; the validation plot is `plots/comparison/multitask_segmentation_sweep.png`.



## 9. Explanation localization and faithfulness

Localization and faithfulness are computed on the five deterministic test examples, not on all 1,114 test images. The localization map threshold is 0.5 after per-map positive normalization. Trimap label 3 is excluded from localization metric denominators; label 1 is foreground, label 2 background. Pointing accuracy checks whether the maximum map point lies on foreground. FAR is the fraction of thresholded activated known pixels outside foreground. Background attribution ratio is normalized map mass on known background divided by total known-pixel attribution. Coverage is the proportion of foreground pixels above the threshold.

| Map source | Highest mean IoU on fixed five | Mean IoU | Interpretation |
|---|---|---:|---|
| Mean attention, layers and heads | KL D2 | 0.4979 | Class-agnostic; this is a five-image subset result |
| Post-bias attention | Bias D2 | 0.3940 | Pre-bias attention mean IoU is 0.2100 on the same subset |
| SS-Grad-CAM | Multi-task D2, Cat target | 0.4310 | Highest among the tested model/target cells |
| HiResCAM | KL D2, Cat target | 0.2850 | Highest among the tested model/target cells |

Faithfulness uses normalized-space zero patches as the baseline; patch ranking is the mean attribution in each 16x16 patch. Insertion starts from zero and reveals patches by descending attribution; deletion starts with the image and removes patches in that order. There are 36 steps. The random-order baseline averages three seed-42 random patch permutations per example/method/target. On five examples averaged over both target classes, ordinary D2 HiResCAM had insertion AUC 0.559 and deletion AUC 0.451, the best combined directional behavior among the tested model/method averages. These small-sample curves are descriptive. A higher localization IoU is not treated as proof of higher faithfulness.




Panels preserve both correct and incorrect predictions. For example, on `Persian_269` ordinary D2, KL D2, SM-inspired D2, and bias D2 predicted Dog incorrectly; multi-task predicted Cat correctly. On `Bengal_38`, all five predicted Dog incorrectly. On `boxer_43`, ordinary, multi-task, SM-inspired, and bias models predicted Cat incorrectly, while KL predicted Dog correctly. Full fixed-sample details and all 25 model/sample panels are in the explanations folder. Cat-target and Dog-target arrays are stored separately, as are attention matrices for each layer/head; the bias model includes pre- and post-bias maps.

## 10. Statistical analysis and research questions

Paired, class-stratified bootstrap intervals use 5,000 image resamples and preserve 361 Cat / 753 Dog sampling counts. They quantify test-image uncertainty conditional on these checkpoints, not training-seed uncertainty.

| Paired comparison | Metric | Difference | 95% image-bootstrap CI |
|---|---|---:|---:|
| Multi-task lambda=1 minus ordinary | Accuracy | +0.0251 | [+0.0045, +0.0458] |
| Multi-task lambda=1 minus ordinary | Macro-F1 | +0.0309 | [+0.0072, +0.0553] |
| SM-inspired D2 minus ordinary | Accuracy | +0.0189 | [+0.0009, +0.0377] |
| SM-inspired D2 minus ordinary | Macro-F1 | -0.0090 | [-0.0313, +0.0138] |
| Bias D2 beta=0.5 minus ordinary | Accuracy | -0.0027 | [-0.0206, +0.0162] |
| Bias D2 beta=0.5 minus ordinary | Macro-F1 | -0.0087 | [-0.0291, +0.0122] |
| SM-inspired D2 minus KL | Accuracy | +0.0395 | [+0.0162, +0.0628] |
| SM-inspired D2 minus KL | Macro-F1 | +0.0665 | [+0.0337, +0.1001] |
| Bias D2 beta=0.5 minus KL | Accuracy | +0.0180 | [-0.0063, +0.0431] |
| Bias D2 beta=0.5 minus KL | Macro-F1 | +0.0668 | [+0.0359, +0.0988] |

These intervals do not replace multi-seed analysis. In this single-seed comparison, multi-task learning improved classification metrics over ordinary D2 and also produced foreground segmentation. The SM-inspired D2 exceeded the historical KL checkpoint on accuracy and Macro-F1, but did not improve Macro-F1 over ordinary D2. The beta=0.5 bias model exceeded KL Macro-F1 but did not exceed ordinary D2 classification. With different historical seed-selection status and one seed per new model, these comparisons are descriptive and not causal claims. The five-image attribution/localization sample is too small to test whether improved localization improves classification.

## 11. Computational efficiency

Batch-1 latency was measured on CPU with 10 warmups and 100 repetitions on one fixed 96x96 sample. Test-evaluator latency is separately recorded as amortized batch-32 inference. The official U2-Net forward at 320x320 averaged 561 ms (sample SD 24 ms, 10 runs) without disk I/O. That detector cost dominates D2 inference and must be added to end-to-end latency for saliency-conditioned deployment. SS-Grad-CAM and HiResCAM are gradient-based and slower than classification inference; per-model means and sample standard deviations are recorded in `evaluation/computational_cost/benchmark_summary.json`.

| Model | Parameters | Batch-1 CPU latency (ms) | Batch-32 amortized test latency (ms/image) | Training time (s) |
|---|---:|---:|---:|---:|
| Ordinary D2 | 460,770 | 1.035 | 0.208 | Historical, not rerun |
| KL D2 lambda=0.40 | 477,154 | 1.025 | 0.228 | Historical, not rerun |
| Multi-task D2 lambda=1 | 534,755 | 1.201 | 0.255 | 2,433.5 |
| SM-inspired D2 | 460,770 | 1.210 | 0.257 | 1,614.3 |
| Attention-bias D2 | 460,770 | 1.303 | 0.253 | 1,602.7 |



GPU memory and FLOPs/MACs are unavailable because no GPU profiler was present and a consistent MAC convention was not established. U2-Net saliency generation and model inference are reported separately.

## 12. Plots, tables, and saved outputs

The comparison plots are in `plots/comparison/`; per-run training curves are in `plots/training/`. Separate machine-readable tables cover classification, segmentation, localization, faithfulness, computational cost, ablations, and the master comparison. `evaluation/classification/test_predictions.csv` contains exactly 5,570 unique model/image predictions. The multi-task evaluator also saved 1,114 predicted segmentation PNGs. The explanation folder contains 25 fixed-sample panels, 100 raw attribution NPZs, layer/head attention maps, and runtime records.

## 13. Limitations and incomplete experiments

The following items are not completed and are not imputed:

- The original source-faithful official SM-ViT ViT-B/16 was not trained. The official Stanford Dogs checkpoint fetch failed HTTP 401; the generic ViT initialization was not adapted to D2. The successful SM result is a custom D2 adaptation.
- The boundary-exclusion multi-task ablation is complete on train/validation, but is not test-evaluated. The existing pilot and lambda sweep treat trimap label 3 as non-foreground.
- The beta grid `{0.1, 0.25, 0.5, 1, 2}` and the first/second/both layer-placement ablation are incomplete. Beta 0.5 is an initial run, not a completed sweep-selected optimum.
- Three-seed confirmation is incomplete for all newly trained architectures. Every new reported result is one seed; no cross-seed mean or standard deviation is claimed.
- Full-test SS-Grad-CAM/HiResCAM localization and full-test faithfulness were not computed. These are reported only for the five fixed examples. Official pure ViT-B/16 explanations are N/A because that model was not trained.
- FLOPs/MACs and GPU memory are N/A. No hidden substitute detector or trimap-derived saliency was used.

The historical Experiment A/B/C directories were not modified; all new experiment artifacts are isolated under `results/next_research_phase/`.

## 14. Conclusions

For the completed single-seed D2 runs, multi-task lambda=1 provides the strongest overall test classification and the only learned foreground segmentation output. It improves Cat recall and balances the Cat/Dog tradeoff compared with the historical KL model. The custom saliency-guided model is notably Dog-recall oriented and outperforms the historical KL checkpoint on accuracy and Macro-F1, but it is not an exact SM-ViT reproduction and does not exceed ordinary D2 Macro-F1. The beta=0.5 attention-bias run is not a demonstrated classification improvement over ordinary D2; beta and layer ablations remain necessary before drawing a broader conclusion. The five-image maps show that attention overlap, gradient-map localization, and insertion/deletion behavior differ by method and model. No single explanation score is a proxy for predictive quality.

## References

1. Demidov et al., *Salient Mask-Guided Vision Transformer for Fine-Grained Visual Classification*, VISAPP 2023; [official source repository](https://github.com/demidovd98/sm-vit).
2. Qin et al., *U2-Net: Going Deeper with Nested U-Structure for Salient Object Detection*, Pattern Recognition 2020; [official repository](https://github.com/xuebinqin/U-2-Net).
3. Draelos and Carin, *Use HiResCAM instead of Grad-CAM for faithful explanations of convolutional neural networks*, arXiv:2011.08891v4; [paper](https://arxiv.org/abs/2011.08891).
4. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021; [paper](https://arxiv.org/abs/2010.11929).


# Final experiment: inverse-entropy attention scaling (IEA-D2)

## Advisor hypothesis and diagnostic

For a query patch, let the learned attention scores be `S_ij = Q_i K_j^T / sqrt(d)`, `P_ij = softmax_j(S_ij)`, and Shannon entropy `H_i = -sum_j P_ij log(P_ij + 1e-8)`. The proposal predicts diffuse background-query distributions with higher entropy than concentrated object-query distributions. This was checked on the seed-42 ordinary baseline over all 1,112 validation images, all four layer/head combinations and 40,032 query observations per head. Trimap labels 1 and 2 define known foreground/background pixels; label 3 is excluded. Patch occupancy is foreground pixels divided by known pixels, and binary foreground queries use occupancy at least 0.5.

The premise was not supported by this baseline. Foreground-minus-background entropy was positive (foreground queries were slightly more entropic) in every layer/head: +0.0040, +0.0174, +0.0027 and +0.0175 nats for L1H1, L1H2, L2H1 and L2H2. Entropy-occupancy Spearman correlations were 0.010, 0.012, 0.006 and 0.110. Inverse-entropy foreground AUCs were 0.502, 0.497, 0.508 and 0.457. These values are effectively near chance, with L2H2 below chance. Large p-values can arise from 40k correlated query observations and do not make the tiny correlations practically useful. Images, not query patches, are the sampling units; these descriptive correlations are not treated as independent-sample significance tests.

![Baseline query-entropy heatmaps](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/entropy_diagnostics/query_entropy_heatmaps_by_layer_head.png)

![Baseline foreground/background entropy](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/entropy_diagnostics/foreground_background_entropy_boxplots.png)

![Baseline entropy occupancy relationship](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/entropy_diagnostics/entropy_vs_foreground_occupancy.png)

![Baseline entropy distributions](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/entropy_diagnostics/entropy_histograms_by_layer_head.png)

![Baseline inverse entropy scale distribution](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/entropy_diagnostics/baseline_inverse_entropy_scales.png)

## IEA-D2 formulation and implementation

The model retains the custom D2 design: RGB 96x96 input, 16x16 non-overlapping row-major patches, a 6x6 grid with 36 tokens, 128-dimensional embeddings, two Transformer layers, two learned heads per layer, no CLS token and the existing CNN classifier. It does not use trimaps, U2-Net or external saliency maps. For each batch, layer, head and query, it computes `P = softmax(S)`, `H = -sum_j P log(P + epsilon)`, and `g = clamp(1 / (H + epsilon), 0.25, 4.0)` with `epsilon = 1e-8`. The primary model detaches `g` from autograd and applies it as a query-specific scalar across keys: `S_modified = g * S`; `A_modified = softmax(S_modified)`; `O = A_modified @ V`. Entropy is not averaged across queries, heads or layers, and the gate is not applied to `V`. The training objective remains ordinary cross-entropy; there is no entropy loss.

At the typical initial entropy near `log(36) = 3.584`, the inverse gate is about 0.28, below one. Scaling logits downward flattens the resulting row; it does not suppress the query's residual-stream contribution. Thus the mechanism is not presumed to remove background information.

The isolated implementation is `entropy_attention_d2.py`. Its state-dictionary keys match the ordinary D2 model, allowing strict initialization from the corresponding seed-42/43/44 ordinary baseline checkpoints. The zero-strength path was bit-identical to the ordinary model after loading identical weights. Unit tests check uniform versus concentrated entropy, inverse ordering, gate bounds, unit-gate and inactive equivalence, output shapes, row sums, finite entropy/logits/gradients and nonzero Q/K/V gradients (3 tests passed).

## Pilot sensitivity and final configuration

Four two-epoch, seed-42 validation pilots compared detached `g_max=2,4,8` and a differentiable `g_max=4` gate. All candidates used the same matched initialization and data order. At epoch two, each detached candidate had validation accuracy 0.7041 and Macro-F1 0.6666; the differentiable run had accuracy 0.7059 and Macro-F1 0.6677. No pilot gate reached the upper clip, so the three detached clipping variants were numerically identical in the pilot. The differentiable gate remained finite; a two-epoch comparison cannot establish better stability or localization. The primary setting is a detached gate with `g_max=4`; the pilots are screening diagnostics, not checkpoint selection evidence. Candidate run records are retained in `entropy_attention/tables/pilot_sensitivity.csv`.

The final primary configuration uses AdamW, learning rate 1e-4, weight decay 1e-4, batch size 64, cosine learning-rate schedule, 20 epochs and cross-entropy. It uses the authoritative frozen Experiment A/G manifest (5,164 train, 1,112 validation, 1,114 test). Each primary seed begins from the matching ordinary seed checkpoint (42, 43 or 44); the seed controls initialization provenance and the data order/augmentations. No test data was accessed for architecture, clipping, epoch or threshold selection. One validation-selected checkpoint per seed was evaluated on test. Three seeds completed; training took 596.0, 589.4 and 581.0 seconds (mean 588.8 seconds, SD 7.5). Every epoch checkpoint, best-validation checkpoint, final checkpoint, optimizer/scheduler state, JSON/CSV history, config and base-checkpoint hash is saved per run.

![IEA-D2 train and validation loss](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/training_loss.png)

![IEA-D2 train and validation accuracy](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/training_accuracy.png)

![IEA-D2 validation Macro-F1](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/validation_macro_f1.png)

![IEA-D2 entropy and gate histories](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/entropy_mean_by_layer_head.png)

![IEA-D2 validation query entropy by layer and head](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/val_entropy_mean_by_layer_head.png)

![IEA-D2 gate means](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/gate_mean_by_layer_head.png)

![IEA-D2 validation inverse-entropy gate means](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/val_gate_mean_by_layer_head.png)

![IEA-D2 gate clipping frequencies](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/gate_max_fraction_by_layer_head.png)

![IEA-D2 validation gate clipping frequencies](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/val_gate_max_fraction_by_layer_head.png)

## Held-out classification and attention results

The entropy model was evaluated for all 1,114 frozen test images separately for each selected seed. Mean and SD below are across the three trained seeds, not across bootstrap samples. IEA-D2 achieved accuracy 0.7008 +/- 0.0081, Macro-F1 0.6595 +/- 0.0085, Cat recall 0.5439 +/- 0.0089, Dog recall 0.7760 +/- 0.0080, ROC-AUC 0.7491 +/- 0.0048, PR-AUC 0.8563 +/- 0.0045, MCC 0.3190 +/- 0.0170, Brier score 0.1879 +/- 0.0009 and 15-bin ECE 0.0406 +/- 0.0067. The mean confusion matrix across seeds is not reported as a pooled matrix; each exact matrix is in `full_test_classification.csv`.

Compared descriptively with the single evaluated ordinary seed-42 reference, IEA-D2's mean accuracy was +0.0024 and Macro-F1 +0.0116, while Cat recall was +0.0508. The ordinary reference is one checkpoint and the three IEA checkpoints are a small seed sample; these are not matched-pair significance claims. The six-model compact comparison is below; the full metric, sample-count and provenance table is saved as `entropy_attention/tables/six_model_master_comparison.csv`.

| Model | Seeds / selection | Test accuracy | Test Macro-F1 | Cat recall | Attention IoU | SS-Grad-CAM IoU | HiResCAM IoU |
|---|---|---:|---:|---:|---:|---:|---:|
| Ordinary D2 ViT | seed42 reference (single evaluated checkpoint) | 0.6984 | 0.6479 | 0.4931 | 0.3039 | 0.1281 | 0.1172 |
| KL alignment D2 lambda=0.40 | seed45 selected historical checkpoint | 0.6777 | 0.5724 | 0.2798 | 0.4979 | 0.1650 | 0.1937 |
| Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected) | seed42 single checkpoint | 0.7235 | 0.6787 | 0.5402 | 0.0698 | 0.2155 | 0.1133 |
| SM-ViT-inspired D2 adaptation | seed42 single checkpoint | 0.7172 | 0.6388 | 0.3878 | 0.3063 | 0.1124 | 0.0992 |
| Additive saliency attention-bias D2 beta=0.5 both layers | seed42 single checkpoint | 0.6957 | 0.6391 | 0.4626 | 0.3944 | 0.1325 | 0.1127 |
| Inverse-Entropy Attention D2 (IEA-D2, detached g_max=4) | 3 matched seeds (42,43,44); mean Â± SD across trained seeds | 0.7008 Â± 0.0081 | 0.6595 Â± 0.0085 | 0.5439 Â± 0.0089 | 0.3475 Â± 0.0022 | 0.1522 Â± 0.1665 | 0.1119 Â± 0.1430 |
 In the six-model comparison, IEA-D2's mean accuracy and Macro-F1 are below the single selected multi-task lambda=1 checkpoint (0.7235, 0.6787); its mean accuracy is above the historical KL lambda=0.40 checkpoint (0.6777) and below the SM-ViT-inspired checkpoint (0.7172) while above the attention-bias checkpoint (0.6957) in accuracy. Its mean Macro-F1 (0.6595) exceeds the KL checkpoint (0.5724) and the SM-ViT adaptation (0.6388) and bias checkpoint (0.6391), but is below the multi-task checkpoint. These reference architectures are single selected checkpoints, so comparisons are descriptive.

![Six-model accuracy, Macro-F1 and Cat recall](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/six_model_classification.png)

The key attention map is the query-averaged key mass `r_j = (1/36) sum_i A_ij`, reshaped row-major to 6x6 and bilinearly upsampled to 96x96. Layer/head results are retained separately; the all-head mean is an analysis-only aggregation, not the attention matrix used by the classifier. Each threshold was selected on validation by maximizing foreground IoU over known trimap pixels, then frozen. The same interpolation and threshold-selection protocol was applied to the ordinary seed-42 baseline for a matched diagnostic. On the full test split, ordinary all-head attention foreground IoU was 0.3481, versus IEA-D2 post-scaling seed IoUs 0.3452, 0.3495 and 0.3479 (mean 0.3475). Mean foreground attention mass changed from 0.3683 before scaling to 0.3675 after scaling; background mass changed from 0.6317 to 0.6325. There is no practical localization or foreground-mass improvement.

The baseline's test foreground-minus-background entropy difference was +0.0129 nats and inverse-entropy AUC was 0.468. For IEA-D2's post-scaling attention distribution, those were +0.0215/+0.0464/+0.0361 nats and AUC 0.445/0.444/0.431 for seeds 42/43/44. Original, pre-scaling attention had positive foreground-minus-background entropy differences as well (+0.0572/+0.0807/+0.0792 nats), and inverse-entropy AUC remained below chance (0.442/0.446/0.434). Thus the initial baseline hypothesis is unsupported, and inverse entropy does not produce a useful foreground/background query discriminator after training.

Post-scaling query entropy is higher than pre-scaling entropy because the inverse gates are generally below one and soften each row. Full-test mean gate values range approximately 0.285-0.421 across seed/layer/head cells; almost no gates hit either clip. Layer 2 is generally more concentrated than layer 1 before scaling, and head differences vary by seed. Seed 43 Layer 2 Head 2 has the largest upper-tail concentration (post-attention maximum probability p95 about 0.442), but the clipped-gate frequency is below 0.1%; this is not a global attention collapse. The mean effective-key count and peak-attention distributions are reported in `full_test_gate_diagnostics.csv`.

![Six-model attention localization](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/six_model_attention_localization.png)

![Foreground and background query entropy differences](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/foreground_background_entropy_difference.png)

![Inverse-entropy foreground discrimination AUC](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/inverse_entropy_foreground_auc.png)

![Entropy gate and attention concentration](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/inverse_entropy_gates_and_attention_peaks.png)

![Layer/head attention IoU](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/iea_attention_iou_layer_head.png)

## Explanations and faithfulness

IEA-D2 SS-Grad-CAM and HiResCAM use the validated project implementations, explicit Cat and Dog logits, and the same five fixed test samples used by the previous report. SS-Grad-CAM uses the final normalized 6x6 Transformer token target. HiResCAM uses the final CNN spatial activation before global average pooling and preserves signed arrays separately from positive-evidence display maps. Raw arrays, overlays, confidence/prediction metadata, and pre/post entropy attention maps are saved. The fixed five-example localization/faithfulness measurements are qualitative diagnostics, not full-test estimates.

Across the five images and both target logits, IEA-D2 mean SS-Grad-CAM IoU was 0.152 and mean HiResCAM IoU 0.112. These are below the prior five-model SS-Grad-CAM/HiResCAM localization values and vary substantially by example/target. Mean insertion AUC was 0.518 and deletion AUC 0.461 across the fixed-five method/target curves; individual curves often did not beat the random-order baseline. These results do not establish causal faithfulness. The measurement uses zero replacement in normalized RGB space, patch ranking by mean positive normalized attribution, 36 steps, and three random orders at seed 42.

![Six-model matched explanation examples](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/six_model_matched_Persian_269.png)

![IEA-D2 insertion/deletion curves](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/iea_insertion_deletion_examples.png)

## Computational cost and comparison artifact

The IEA-D2 parameter count is 460,770, unchanged from ordinary D2. CPU timing used 20 warmups and 100 repetitions, PyTorch 2.10.0+cpu with four Torch threads. Ordinary batch-1 latency was 0.879 ms; IEA-D2 batch-1 means were 1.244, 1.167 and 1.252 ms (mean about 1.221 ms, about 39% above ordinary). At batch 32, IEA-D2 latency was 0.200-0.223 ms/image versus 0.189 for ordinary. Per-query entropy and second softmax add compute but no learned parameters. GPU and MAC/FLOP profiling remain unavailable.

The six-row master comparison is `entropy_attention/tables/six_model_master_comparison.csv`. It keeps full-test classification (1,114 images per seed), full-test attention localization (1,114 images per seed), segmentation metrics (where applicable), fixed-five explanation metrics, training-seed status, parameter count, training duration, inference timing and explanation runtime separate. N/A means not available or not applicable; it is not an estimated zero. Per-seed classification/predictions, per-layer/head localization, checkpoint hashes, pilot results, threshold manifests and all plots remain in the isolated `entropy_attention/` tree.

![Six-model fixed-five explanation localization](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/six_model_explanation_iou.png)

![IEA-D2 training validation curves](../03_Exploratory_Experiments/06_Entropy_Attention_Experiments/results/plots/validation_loss.png)

## Limitations and conclusion

The central intuition was explicitly tested and was weak or reversed: in the baseline, foreground queries were not lower-entropy than background queries; inverse-entropy AUCs were near 0.5, often below it. IEA-D2 reliably changes sharpness by scaling logits, but this does not itself suppress the residual contribution of a diffuse query. Its full-test attention IoU and foreground attention mass are essentially unchanged from baseline. Classification performance is competitive with the historical single-checkpoint models but does not exceed the multi-task model in accuracy or Macro-F1. The mean Cat recall is higher than the seed-42 ordinary reference, but three IEA seeds and one ordinary checkpoint do not isolate an architectural effect.

The gate-gradient ablation was only two epochs and cannot establish a stability/localization winner. The clipping pilot ran two epochs and no candidate reached `g_max`, so it cannot determine long-training clipping sensitivity. The primary three seeds completed, but there is no multi-seed replication for the other five final-comparison checkpoints. Test-mask localization is full-split; SS-Grad-CAM, HiResCAM and insertion/deletion remain fixed-five diagnostics. The advisor transcript PDF itself was not located in the supplied project or attachment folders during this run; implementation followed the complete explicit mathematical specification in the experiment brief.

The result is a implementation and evaluation of the inverse-entropy logit-scaling mechanism, but the diagnostic does not support the advisor's background-high/object-low entropy premise for this baseline, and the mechanism did not improve localization. The observed classification differences are modest and should not be interpreted as proof of a robust gain.
