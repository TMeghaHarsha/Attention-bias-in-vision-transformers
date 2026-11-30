# Methodology overview

## Backbone
RGB is resized to 96x96, divided into 16x16 patches (36 tokens), embedded to width 128, and processed by two Transformer blocks with two learned heads of width 64 each. A CNN classification head predicts cat/dog.

## Progression
Ordinary baseline uses CE. Fixed mask-guided D2 adds a fixed attention branch. KL alignment trains learned attention against trimap-derived targets with CE + lambda*KL and selected lambda 0.40. SM-ViT-inspired D2 uses RGB-derived U²-Net saliency, adapted for a no-CLS backbone and explicitly not exact SM-ViT. Multi-task D2 predicts classification and segmentation from a shared backbone with L=CE+lambda_seg(BCE+soft-Dice), selected lambda_seg=1.0 on validation.

## Evaluation
Classification uses the frozen 1,114-image test split. Explanation localization uses the frozen five-image subset and must be reported as a small diagnostic. Trimaps supervise training or evaluate localization; they are not inference input in primary conditions.
