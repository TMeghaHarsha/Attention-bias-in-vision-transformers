# Visual analysis index

All five images are from the frozen test split and are used across all three figures within their family. Every heatmap uses the same image associated with that family.

| Family | Test image ID | Ground truth | Figure 1: SS-Grad-CAM progression | Figure 2: attention heads | Figure 3: pre/post Grad-CAM |
|---|---|---|---|---|---|
| IMAGE_01 | `Abyssinian_124` | Cat | [01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png](IMAGE_01/01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png) | [02_ATTENTION_HEAD_HEATMAPS.png](IMAGE_01/02_ATTENTION_HEAD_HEATMAPS.png) | [03_PRE_VS_POST_ATTENTION_GRADCAM.png](IMAGE_01/03_PRE_VS_POST_ATTENTION_GRADCAM.png) |
| IMAGE_02 | `Abyssinian_101` | Cat | [01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png](IMAGE_02/01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png) | [02_ATTENTION_HEAD_HEATMAPS.png](IMAGE_02/02_ATTENTION_HEAD_HEATMAPS.png) | [03_PRE_VS_POST_ATTENTION_GRADCAM.png](IMAGE_02/03_PRE_VS_POST_ATTENTION_GRADCAM.png) |
| IMAGE_03 | `american_bulldog_10` | Dog | [01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png](IMAGE_03/01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png) | [02_ATTENTION_HEAD_HEATMAPS.png](IMAGE_03/02_ATTENTION_HEAD_HEATMAPS.png) | [03_PRE_VS_POST_ATTENTION_GRADCAM.png](IMAGE_03/03_PRE_VS_POST_ATTENTION_GRADCAM.png) |
| IMAGE_04 | `american_bulldog_118` | Dog | [01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png](IMAGE_04/01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png) | [02_ATTENTION_HEAD_HEATMAPS.png](IMAGE_04/02_ATTENTION_HEAD_HEATMAPS.png) | [03_PRE_VS_POST_ATTENTION_GRADCAM.png](IMAGE_04/03_PRE_VS_POST_ATTENTION_GRADCAM.png) |
| IMAGE_05 | `Abyssinian_107` | Cat | [01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png](IMAGE_05/01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png) | [02_ATTENTION_HEAD_HEATMAPS.png](IMAGE_05/02_ATTENTION_HEAD_HEATMAPS.png) | [03_PRE_VS_POST_ATTENTION_GRADCAM.png](IMAGE_05/03_PRE_VS_POST_ATTENTION_GRADCAM.png) |

## Figure descriptions

1. **SS-Grad-CAM checkpoint progression:** rows are Baseline, Masked + Uniform + λ=0.40, and Masked + Trimap + λ=0.40. Columns show the model label, the original image, then SS-Grad-CAM overlays from the actual epoch 5, 10, 15, and 20 checkpoint for that model.
2. **Attention head heatmaps:** rows show the three models; columns show the model label, original image, learned heads L1H1 and L1H2, fixed head L1, learned heads L2H1 and L2H2, and fixed head L2. Each head is a standalone 6×6 patch grid formed by averaging attention over queries. The map is not overlaid on the image. Colors show within-head relative relevance. Baseline fixed-head cells are labeled “No fixed head,” because that architecture has no fixed heads. Uniform fixed attention is constant by definition.
3. **Pre-attention vs post-attention Grad-CAM:** rows show the three models; columns show model label, original image, the input tokens to the final encoder layer's attention block, and final normalized transformer tokens before the CNN classifier.

Grad-CAM overlays use `jet`, per-map min-max scaling, light display-only Gaussian smoothing, and moderate heatmap opacity so source details remain visible. Original images use consistent high-quality resizing. These are display-only changes; saved model outputs and evaluation metrics were not changed.
