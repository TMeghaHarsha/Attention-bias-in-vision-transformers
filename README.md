# BTP Project Submission

This project studies cat/dog classification and spatial localization on Oxford-IIIT Pet using a compact Vision Transformer. The final comparison contains five primary models, supported by model code, configurations, checkpoints, evaluation results, visualizations and reproducibility instructions. Exploratory work is stored separately from the five-model comparison.

## Project contents

1. `00_Project_Overview/` — research report, methodology, historical variants and project timeline.
2. `01_Common_Code/` — shared dataset, model components, explainability, metrics and utilities.
3. `02_Final_Models/` — the five primary models in comparison order. Each has `code/`, `configs/`, `results/` and a README.
4. `03_Exploratory_Experiments/` — seven experiment groups, including entropy-attention research.
5. `04_Final_Comparisons_and_Visualizations/` — five-model results, comparison tables, visualizations and PDFs.
6. `09_Project_Documentation/` — reports and presentations.
7. `10_Reproducibility/` — environment details, dataset setup, checkpoint hashes, run settings and execution guide.

## Research setup

RGB images are resized to 96 × 96 and divided into 16 × 16 patches, producing 36 spatial tokens arranged on a 6 × 6 grid. The D2 backbone uses 128-dimensional embeddings, two Transformer layers and two learned attention heads per layer. A CNN head predicts cat or dog. The primary models add mask-guided attention, KL alignment, RGB-derived saliency guidance, or a segmentation objective to this base design.

The final models differ as follows:

- **Ordinary D2 baseline:** two learned attention heads per layer and classification cross-entropy (CE) loss.
- **Fixed mask-guided D2:** adds a fixed semantic attention branch using trimap-derived training guidance. It uses CE-only loss; uniform-mask inference is used in the primary comparison.
- **KL-alignment D2:** adds a weighted KL divergence between learned attention and trimap-derived attention targets to the CE objective. The selected coefficient is λ = 0.40; uniform-mask inference is used in the primary comparison.
- **SM-ViT-inspired D2:** uses U²-Net saliency generated from RGB images, aggregated from pixels to patches. A query-dependent saliency bias is added to attention scores before softmax. The selected coefficient is 0.30. This is a D2 adaptation, not an exact reproduction of the published SM-ViT architecture.
- **Multi-task D2:** shares the D2 backbone between classification and segmentation heads. Its objective combines classification CE with segmentation binary cross-entropy and Dice losses. The selected segmentation coefficient is λ_seg = 1.0. Trimaps supervise training; primary inference uses RGB only.

## Five-model results

Classification accuracy is measured over the full 1,114-image test set. Attention IoU and SS-Grad-CAM IoU use the same fixed five images and are small-sample localization diagnostics.

| Model | Accuracy | Attention IoU | SS-Grad-CAM IoU |
|---|---:|---:|---:|
| Ordinary D2 Baseline | 0.6984 | 0.3879 | 0.1333 |
| Fixed Mask-Guided D2 | 0.6750 | 0.4064 | 0.2164 |
| KL-Alignment D2, λ = 0.40 | 0.6777 | 0.5070 | 0.1642 |
| SM-ViT-Inspired D2 | 0.7172 | 0.5028 | 0.1714 |
| Multi-Task D2 | 0.7235 | 0.4016 | 0.0780 |

The selected multi-task model has test foreground segmentation IoU of 0.5565. Among these reported values, the multi-task model has the highest classification accuracy, KL alignment has the highest attention IoU, and fixed mask-guided D2 has the highest SS-Grad-CAM IoU.

## Metric and dataset notes

The headline localization values differ from some consolidated source CSV results. Consolidated attention means differ for several models, SS-Grad-CAM results are separated by target class, and the fixed-mask headline row has no matching row in the consolidated table. The available records do not establish the exact five image IDs, checkpoint, aggregation, normalization, threshold and target-class convention for every headline number. Both records are preserved; the localization discrepancy remains unresolved, and the headline values are not presented as recalculated.

The frozen split contains 7,390 IDs: 5,164 training, 1,112 validation and 1,114 test images. This is 41 more than the commonly reported Oxford-IIIT Pet total of 7,349; the additional IDs have not been reconciled. The image and trimap dataset is external and is not included in this project folder.

## Checkpoints and reproducibility

Selected checkpoint SHA-256 hashes and run settings are recorded under `10_Reproducibility/`. Each selected checkpoint matches its archived source checkpoint hash. Multi-task checkpoints and epoch snapshots belong to Model 05. Model 04 is a saliency-guided D2 adaptation. Full U²-Net weights and the complete saliency cache are external. Official fine-tuned Stanford Dogs SM-ViT weights were unavailable in the recorded source.

The recorded environment is Python 3.12.14, PyTorch 2.10.0+cpu and torchvision 0.25.0+cpu on CPU-only Windows 11. Requirements list dependencies but do not pin every historical run environment. End-to-end model imports, checkpoint loading, single-image inference, attention visualization, SS-Grad-CAM and multi-task segmentation inference have not been verified for the packaged launchers.

For reproduction, read `10_Reproducibility/README.md`, `dataset_setup.md` and `execution_guide.md` first. Configure the dataset root, download the external data and required U²-Net weights, and use the model-specific training or evaluation entrypoints. Avoid mixing exploratory results with the five-model comparison.

## Reports and visualizations

`00_Project_Overview/` contains the complete research report, methodology and timeline PDFs. `04_Final_Comparisons_and_Visualizations/` contains the final comparison table, matched-sample visualizations, metrics and experimental-results PDF. `09_Project_Documentation/` retains prior project reports and presentations.
