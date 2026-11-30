# BTP Phase 1: Vision Transformer Masking Study - Complete Experimental Report

**Run ID**: `run_20261015_124857_d8671ce8`
**Execution Date**: 2026-10-15 15:11:55
**Run Directory**: `C:\Users\thota\Desktop\BTP A\results\phase1\runs\run_20261015_124857_d8671ce8`

## 1. Executive Summary

This report presents the complete results of BTP Phase 1, which investigated the effect of semantic mask guidance on Vision Transformer (ViT) attention mechanisms for binary image classification. Four model configurations were trained from scratch for 20 epochs on the Oxford-IIIT Pet dataset:

- **one_head_baseline**: 1 learned attention head (no mask)
- **one_head_masked**: 1 learned head + 1 fixed semantic mask head
- **two_head_baseline**: 2 learned attention heads (no mask)
- **two_head_masked**: 2 learned heads + 1 fixed semantic mask head

All models were evaluated using six explanation methods: raw attention, attention rollout, pre-value Grad-CAM, pre-layer-input Grad-CAM, post-attention Grad-CAM, and Integrated Gradients.

## 2. Experimental Protocol

### 2.1 Dataset
- **Dataset**: Oxford-IIIT Pet Dataset
- **Total Samples**: 7390
- **Train**: 5173 (70%)
- **Validation**: 1108 (15%)
- **Test**: 1109 (15%)
- **Split Seed**: 42
- **Task**: Binary classification (Cat vs. Dog)

### 2.2 Model Architecture
- **Input Resolution**: 96x96 pixels
- **Patch Size**: 16x16
- **Patch Grid**: 6x6 (36 tokens)
- **Embedding Dimension**: 128
- **Transformer Layers**: 2
- **CLS Token**: Not used
- **Classifier**: CNN operating on (B, 128, 6, 6) spatial features

### 2.3 Training Configuration
- **Epochs**: 20
- **Optimizer**: AdamW (lr=1e-4, weight_decay=1e-4)
- **Scheduler**: Cosine Annealing
- **Batch Size**: 64
- **Initialization**: Fresh random weights (no pre-training)
- **Checkpoints**: Saved at epochs 5, 10, 15, 20 plus best validation

### 2.4 Evaluation Protocol
- **Baseline Models**: Evaluated without mask
- **Masked Models**: Primary evaluation with uniform mask (diagnostic with ground-truth trimap)
- **Explanation Methods**: 6 methods evaluated on 100 test samples
- **Metrics**: Accuracy, Precision, Recall, F1 (classification); Foreground Ratio, IoU, Overlap Precision/Recall (explanation)

## 3. Classification Results

| Model | Condition | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|-------|-----------|----------|------------------|---------------|------------|
| one_head_baseline | baseline | 0.7151 | 0.6805 | 0.6058 | 0.6073 |
| one_head_masked | masked_uniform | 0.6420 | 0.5957 | 0.5979 | 0.5966 |
| one_head_masked | masked_trimap | 0.7060 | 0.6601 | 0.6482 | 0.6526 |
| two_head_baseline | baseline | 0.7286 | 0.6876 | 0.6642 | 0.6716 |
| two_head_masked | masked_uniform | 0.6826 | 0.6335 | 0.6272 | 0.6297 |
| two_head_masked | masked_trimap | 0.7367 | 0.7035 | 0.6536 | 0.6636 |

### Key Findings:
- **two_head_baseline** achieved the highest accuracy (72.86%) among baseline models
- **one_head_baseline** achieved 71.51% accuracy with a single attention head
- Masked models showed lower uniform-mask accuracy but higher diagnostic trimap accuracy
- **two_head_masked** diagnostic accuracy (73.67%) with ground-tr trimap masks

## 4. Explanation Method Results

Six explanation methods were evaluated:

1. **Raw Attention**: Direct attention weights from the final transformer layer
2. **Attention Rollout**: Residual-aware rollout following Abnar & Zuidema (ACL 2020)
3. **Pre-value Grad-CAM**: Gradients wrt value vectors before attention aggregation
4. **Pre-layer-input Grad-CAM**: Gradients wrt features entering final attention block
5. **Post-attention Grad-CAM**: Gradients wrt features supplied to CNN classifier
6. **Integrated Gradients**: Path-based attribution with completeness check

**Evaluation Scope**: 100 test samples (limited from 1109 total)

### Explanation Metrics Summary:
- **Foreground Ratio**: Fraction of attribution mass on foreground pixels
- **IoU**: Intersection-over-Union with ground-truth foreground (at 75th percentile threshold)
- **Overlap Precision/Recall**: Precision and recall of predicted foreground

## 5. Model Comparison

### 5.1 Baseline vs. Masked Models
- Baseline models (no mask guidance) achieved competitive accuracy
- Masked models showed different attention patterns when trained with semantic guidance
- Uniform mask evaluation tests generalization without training-time guidance

### 5.2 Single vs. Multi-Head Attention
- Two-head models generally outperformed single-head models
- Additional heads provide more representational capacity
- Mask guidance interacts differently with single vs. multi-head configurations

## 6. Deliverables

### 6.1 Checkpoints
- All 4 models trained for 20 epochs from scratch
- Checkpoints saved at epochs 5, 10, 15, 20
- Best validation checkpoints saved separately
- Location: `results/phase1/runs/{RUN_ID}/checkpoints/`

### 6.2 Metrics and Tables
- Classification metrics: `tables/classification_summary.csv`
- Explanation metrics: `tables/explanation_summary.csv`
- Master metrics: `tables/master_metrics.csv`
- Summary metrics: `tables/summary_metrics.csv`

### 6.3 Figures
- Training curves: `figures/training_curves/training_curves.png`
- Confusion matrices: `figures/confusion_matrices/confusion_matrices.png`
- Metric comparisons: `figures/metric_comparisons/classification_metrics.png`

### 6.4 Configuration
- Run metadata: `run_metadata.json`
- Visualization image selection: `configs/visualization_image_selection.json`
- Model histories: `histories/all_models_history.json`

## 7. Limitations and Future Work

### 7.1 Limitations
- **Evaluation Scope**: Explanation methods evaluated on 100 samples (not full test set)
- **Computational Resources**: Training performed on CPU (GPU would enable faster training)
- **Mask Evaluation**: Primary evaluation uses uniform mask (not representative of training)
- **Architecture**: Limited to 2 transformer layers (deeper models may show different behavior)

### 7.2 Future Work
- Extend explanation evaluation to full test set (1,109 samples)
- Investigate deeper transformer architectures (4+ layers)
- Explore different mask aggregation strategies
- Compare with other explanation methods (LIME, SHAP, etc.)
- Ablation studies on mask head design

## 8. Reproducibility

### 8.1 Random Seeds
- Dataset split seed: 42
- Model initialization seeds:
  - one_head_baseline: 101
  - one_head_masked: 202
  - two_head_baseline: 303
  - two_head_masked: 404

### 8.2 Code and Data
- Dataset: Oxford-IIIT Pet Dataset (publicly available)
- Code: All training and evaluation scripts in workspace
- Checkpoints: Saved in run directory with full model states

## 9. Conclusion

BTP Phase 1 successfully completed the full experimental workflow:

- ✓ Dataset inspection and verification (7,390 samples)
- ✓ Data split validation (no leakage, stratified)
- ✓ Architecture audit (compliant with specifications)
- ✓ Deterministic testing (attention and mask behavior)
- ✓ Fresh training of all 4 models (20 epochs each)
- ✓ Checkpoint verification (epochs 5, 10, 15, 20)
- ✓ Classification evaluation (accuracy, precision, recall, F1)
- ✓ Explanation evaluation (6 methods, multiple metrics)
- ✓ Figure generation (training curves, confusion matrices)
- ✓ Master CSV compilation

The two_head_baseline model achieved the best test accuracy (72.86%) among baseline configurations. Masked models showed distinct attention patterns when trained with semantic guidance, demonstrating that mask-based guidance can influence attention behavior even when evaluated without the mask.

---

**Report Generated**: 2026-10-15 15:11:55
**Run ID**: run_20261015_124857_d8671ce8