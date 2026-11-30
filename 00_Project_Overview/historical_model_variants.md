# Historical model variants and experiment record

This file separates prior results from the three new architectures. Historical artifacts and code remain unchanged.

## Original Phase 1 variants

- `one_head_baseline`: one learned attention head per layer; no mask head.
- `one_head_masked`: one learned plus one fixed semantic head per layer.
- `two_head_baseline` (D2 / ordinary reference): two learned heads per layer; no fixed semantic head. This is the ordinary R1 architecture.
- `two_head_masked`: two learned plus one fixed semantic head per layer. The fixed head uses the 36-patch foreground distribution, repeated over queries, and a frozen value projection buffer.

Historical hard masking/semantic-head experiments explored adding explicit mask pathways and foreground-masked inputs. They exposed a deployment mismatch: ground-truth trimap inference is oracle information and must not be used as the primary result. For deployment-like masked-model evaluation, the fixed head receives a uniform patch distribution.

## Experiment A: KL alignment and lambda studies

The final selected mechanism trains learned attention distributions to align to the detached fixed semantic head with `L = CE + lambda * KL`. Earlier sweeps include lambda 0, values across the low-to-mid range, and follow-up checks around 0.30-0.50. The λ=0.40 model was selected as a practical localization/classification trade-off under uniform-mask inference, not as a statistically proven optimum. The historical selected checkpoint for this next phase is seed 45, best epoch 5, selected among seeds 42-46 by validation accuracy. The trimap-at-inference metric is a diagnostic and not the primary model result.

## Ordinary D2 reference

The ordinary D2 model uses the same two-layer, two-learned-head custom encoder and CNN classifier, trained with cross-entropy. Existing protocol-matched test rows include seeds 42-44; the seed-42 checkpoint is the registered primary checkpoint. Broader historical outputs use differing sample sizes/configurations and must remain separate.

## Experiment B archive

`experiment_B_random_attention_inversion/` contains a proposed random attention inversion study and smoke/analysis artifacts. It is archival context only and is not part of the five primary models in the new phase. Its results must not be conflated with saliency attention bias or with mask-guided KL alignment.

## Experiment C explainability work

`experiment_C_explainability_comparison/` contains classifier adaptations of SS-Grad-CAM/SS-Grad-CAM++, Grad-CAM++, integrated gradients, VX-CODE, localization/faithfulness metrics, smoke tests, and reports. SS-Grad-CAM is retained for explicit class-logit attribution. The HiResCAM implementation is defined separately in the explanation code and targets the last CNN feature map before GAP for the architecture-specific theorem conditions.

## New phase separation

The newly added multi-task, additive attention-bias, and saliency-guidance definitions live in `results/next_research_phase/models/research_models.py`. The saliency-guided no-CLS variant is labeled an adaptation, not exact SM-ViT. The only completed new training run is a 20-epoch multi-task seed-42 validation pilot. New held-out evaluation, saliency-dependent pilots, final matched seeds, and ablations remain outstanding; comparison tables preserve N/A for missing results.
