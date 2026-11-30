"""Regenerate only the Grad-CAM figures with the shared high-contrast style."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiment_A_lambda_alignment"))
sys.path.insert(0, str(PROJECT / "experiment_C_explainability_comparison"))
import evaluate_combined as ev
from phase1.masking import dataset as ds, experiment_a_matrix_alignment as exp
from phase1.masking.gradcam import generate_gradcam_comparison
from src.explainers import ss_gradcam
from visualization_style import overlay_heatmap


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    split_file = PROJECT / "experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json"
    split_ids = json.loads(split_file.read_text(encoding="utf-8"))
    images_dir, trimaps_dir = ds.detect_dataset_dirs(str(PROJECT))
    samples, _ = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    by_id = {Path(p).stem: (p, ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)], t) for p, b, t in samples}
    selection = json.loads((PROJECT / "lambda_ssgradcam_results_20261105/test_samples/selection.json").read_text(encoding="utf-8"))
    selected = [r["sample_id"] for r in selection["samples"]]
    if any(ident not in set(split_ids["test"]) for ident in selected):
        raise RuntimeError("A selected image is outside the frozen test split")
    selected_ds = exp.CachedMatrixDataset([by_id[ident] for ident in selected], False)

    models = {}
    for arm, _ in ev.ARMS:
        for epoch in (5, 10, 15, 20):
            model = ev.model_for(arm)
            path = ROOT / "training" / arm / "checkpoints" / f"epoch_{epoch:02d}.pt"
            payload = torch.load(path, map_location=ev.DEVICE, weights_only=False)
            if int(payload["epoch"]) != epoch:
                raise RuntimeError(f"Checkpoint epoch mismatch: {path}")
            model.load_state_dict(payload["model_state_dict"], strict=True)
            model.eval()
            models[(arm, epoch)] = model

    for i, ident in enumerate(selected, 1):
        x, trimap_mask, label, _, _ = selected_ds[i - 1]
        rgb = np.asarray(Image.open(by_id[ident][0]).convert("RGB").resize((384, 384), Image.Resampling.LANCZOS))
        # Three rows: model label, original, true epoch-specific SS-Grad-CAM overlays.
        fig, axes = plt.subplots(3, 6, figsize=(18, 7.4), dpi=180)
        for r, (arm, model_label) in enumerate(ev.ARMS):
            axes[r, 0].text(.03, .5, model_label, ha="left", va="center", fontsize=9, wrap=True)
            axes[r, 0].axis("off")
            axes[r, 1].imshow(rgb, interpolation="nearest")
            axes[r, 1].set_title("Original", fontsize=9); axes[r, 1].axis("off")
            for c, epoch in enumerate((5, 10, 15, 20), start=2):
                m = ev.inference_mask(arm, trimap_mask.unsqueeze(0).to(ev.DEVICE))
                result = ss_gradcam(models[(arm, epoch)], x.unsqueeze(0).to(ev.DEVICE), int(label), mask=m)
                overlay_heatmap(axes[r, c], rgb, result.normalized[0, 0].detach().cpu().numpy(), f"Epoch {epoch}")
        fig.suptitle(f"SS-Grad-CAM Checkpoint Progression — {ident} (GT: {'cat' if label == 0 else 'dog'})", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(ROOT / "VISUAL_ANALYSIS" / f"IMAGE_{i:02d}" / "01_SS_GRADCAM_CHECKPOINT_PROGRESSION.png", bbox_inches="tight")
        plt.close(fig)

        # Existing Grad-CAM implementation: final-layer input tokens versus
        # final normalized post-transformer tokens before the CNN classifier.
        fig, axes = plt.subplots(3, 4, figsize=(14, 7.2), dpi=180)
        for r, (arm, model_label) in enumerate(ev.ARMS):
            axes[r, 0].text(.03, .5, model_label, ha="left", va="center", fontsize=9, wrap=True)
            axes[r, 0].axis("off")
            axes[r, 1].imshow(rgb, interpolation="nearest")
            axes[r, 1].set_title("Original", fontsize=9); axes[r, 1].axis("off")
            model = models[(arm, 20)]
            m = ev.inference_mask(arm, trimap_mask.unsqueeze(0).to(ev.DEVICE))
            results, _, _ = generate_gradcam_comparison(model, x.unsqueeze(0), int(label), ev.DEVICE, arm, mask=m)
            overlay_heatmap(axes[r, 2], rgb, results["pre_layer_attention"].heatmap,
                            "Pre-attention: final block input")
            overlay_heatmap(axes[r, 3], rgb, results["post_attention"].heatmap,
                            "Post-attention: final LayerNorm")
        fig.suptitle(f"Pre-attention vs Post-attention Grad-CAM — {ident}", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(ROOT / "VISUAL_ANALYSIS" / f"IMAGE_{i:02d}" / "03_PRE_VS_POST_ATTENTION_GRADCAM.png", bbox_inches="tight")
        plt.close(fig)
        print(f"Regenerated Grad-CAM figures {i}/5: {ident}", flush=True)


if __name__ == "__main__":
    main()
