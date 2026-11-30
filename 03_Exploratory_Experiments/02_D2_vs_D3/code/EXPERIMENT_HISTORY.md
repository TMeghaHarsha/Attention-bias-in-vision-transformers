# Experiment history

This record summarizes the three relevant research directions using their preserved reports and artifacts. Experiment B remains archived; no files from it were changed or used as a new training method.

## Experiment A — KL attention alignment with controlled λ

**Question.** Can a KL penalty align learned ViT attention with the fixed mask-guided head and improve foreground localization while retaining classification performance?

**Method.** The authoritative matrix-alignment run uses the two-layer, two-learned-head plus one fixed mask-guided-head architecture. It trains on the fixed Oxford-IIIT Pets split with trimap-derived patch occupancy. For each learned head and query row, it compares the detached fixed-head target distribution `T_mask` to learned attention `A_learned` using `KL(T_mask || A_learned)`. It averages over batch, layers, learned heads, and query rows, then adds the λ-weighted term to cross-entropy. The training configuration is 20 epochs, batch 64, AdamW at 1e-4, weight decay 1e-4, cosine schedule, and saved epoch 5/10/15/20 plus best validation checkpoint. Primary masked inference is uniform; trimap inference is an oracle diagnostic.

**Evidence and decision.** The protocol-matched full-test confirmation evaluated 1,114 test images, with validation-only localization thresholds and 3–5 seeds per λ. At λ=0.40, Masked + Uniform achieved accuracy 0.667 ± 0.014, macro-F1 0.557 ± 0.046, and learned-attention foreground IoU 0.387 ± 0.029. This was the highest five-seed mean Uniform IoU among tested λ values and is retained as a provisional practical candidate. Paired comparisons, especially against λ=0.45, were uncertain; the result is not a statistically confirmed optimum. Masked + Trimap λ=0.40 had IoU 0.501 ± 0.033 but uses ground-truth masks at inference, so it is not deployment-equivalent.

**Authoritative sources.** `experiment_A_lambda_alignment/README.md`, `results/consolidated/final_confirmation_report.md`, and `results/raw/experiment_G_lambda_final_confirmation_20261029_01/confirmation_report_final.md` plus their consolidated CSVs and frozen split metadata.

## Experiment B — Random attention inversion

**Question.** Does randomly complementing attention entries at inference alter predictions or localization?

**Method attempted/proposed.** The archive describes replacing selected post-softmax attention entries with `1-A`, row-renormalizing, and mixing altered and original attention outputs. It is separate from mask-guided attention and does not retrain the baseline. An initial architecture assumption was corrected after inspecting the checkpoint: the actual reference is the project two-head baseline. The proposed mixing coefficient remained an assumption pending advisor confirmation.

**Outcome and decision.** The archived project notes classify this direction as low-value; the preserved archive marks the initial evaluator as fail-closed and says no full evaluation was run for that proposal. An adjacent extended localization analysis contains separate outputs. The artifacts differ in scope and status; they are historical evidence, not a validated recipe.

**Authoritative sources.** `experiment_B_random_attention_inversion/README.md`, its manifests, and `results/extended_localization_analysis/` reports and tables.

## Experiment C — Explainability method comparison

**Question.** Which explanation approaches are compatible and useful for this ViT classifier?

**Methods.** Existing Grad-CAM, Grad-CAM++, SS-Grad-CAM and SS-Grad-CAM++ classifier adaptations, Integrated Gradients, and a constrained VX-CODE classifier adaptation were compared. SS methods use explicit target-class logits and the final normalized 6×6 token feature grid; the detector-specific SS method is adapted to a classifier. Existing attention maps are separately evaluated and are not Grad-CAM.

**Outcome and decision.** The full-validation Stage 2 report supersedes the four-image smoke for comparative evidence. At threshold 0.20, SS-Grad-CAM adaptation had the highest mean IoU for cat target (0.274 ± 0.179) and SS-Grad-CAM++ was highest for dog target (0.154 ± 0.121); SS-Grad-CAM also had the strongest pointing result on both targets among the methods shown. This is target/metric dependent and does not establish a universal best or faithfulness winner. The existing SS-Grad-CAM implementation is a suitable candidate for the project visualizations if available in a runnable model environment.

**Authoritative sources.** `experiment_C_explainability_comparison/reports/stage_2_validation_comparison.md` and `reports/method_implementation_report.md`; the preliminary smoke report is not used as full-scale evidence.

## Combined experiment status

The verified Experiment A protocol by itself does not define three independently trained conditions: Uniform and Trimap were inference masks for the same trimap-supervised masked checkpoint. The protocol was extended with distinct fixed-head/KL targets for separate Uniform and Trimap training runs. The Uniform-target arm is therefore a documented protocol extension; the Trimap arm follows the verified Experiment A target. All three runs, test evaluations, and the visual families are complete. See `FINAL_EXPERIMENT_REPORT.md` for actual outputs and limitations.
