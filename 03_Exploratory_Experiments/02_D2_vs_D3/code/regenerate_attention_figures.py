"""Regenerate the attention-head figure family using constant-map-safe scaling."""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiment_A_lambda_alignment"))
import evaluate_combined as ev
from phase1.masking import dataset as ds, experiment_a_matrix_alignment as exp
from visualization_style import attention_matrix


def main():
    ids_json = json.loads((PROJECT / "experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json").read_text(encoding="utf-8"))
    images_dir, trimaps_dir = ds.detect_dataset_dirs(str(PROJECT))
    samples, _ = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    by_id = {Path(p).stem: (p, ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)], t) for p, b, t in samples}
    selection = json.loads((PROJECT / "lambda_ssgradcam_results_20261105/test_samples/selection.json").read_text(encoding="utf-8"))
    selected = [x["sample_id"] for x in selection["samples"]]
    if any(x not in ids_json["test"] for x in selected):
        raise RuntimeError("Selected image is outside frozen test split")
    selected_ds = exp.CachedMatrixDataset([by_id[x] for x in selected], False)
    models = {}
    for arm, _ in ev.ARMS:
        model = ev.model_for(arm)
        payload = torch.load(ROOT / "training" / arm / "checkpoints" / "epoch_20.pt", map_location=ev.DEVICE, weights_only=False)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.eval(); models[arm] = model

    for i, ident in enumerate(selected, 1):
        x, mask, label, _, _ = selected_ds[i - 1]
        rgb = np.asarray(Image.open(by_id[ident][0]).convert("RGB").resize((384, 384), Image.Resampling.LANCZOS))
        fig, axes = plt.subplots(3, 8, figsize=(23, 8), dpi=180)
        headers = ["Model", "Original", "L1 H1 learned", "L1 H2 learned", "L1 fixed", "L2 H1 learned", "L2 H2 learned", "L2 fixed"]
        for j, header in enumerate(headers): axes[0, j].set_title(header, fontsize=9)
        cache={}
        for r, (arm, label_text) in enumerate(ev.ARMS):
            axes[r, 0].text(.03, .5, label_text, ha="left", va="center", fontsize=8, wrap=True); axes[r, 0].axis("off")
            axes[r, 1].imshow(rgb, interpolation="bilinear"); axes[r, 1].axis("off")
            model = models[arm]
            m = ev.inference_mask(arm, mask.unsqueeze(0).to(ev.DEVICE))
            if m is None: model(x.unsqueeze(0).to(ev.DEVICE), return_attn=True)
            else: model(x.unsqueeze(0).to(ev.DEVICE), mask=m, return_attn=True)
            att = model.layer_attention_maps
            cache[arm]=att
            for col, layer_idx in ((4,0),(7,1)):
                if arm == "baseline":
                    axes[r,col].text(.5,.5,"No fixed head",ha="center",va="center",fontsize=9)
                    axes[r,col].set_facecolor("#eeeeee"); axes[r,col].axis("off")
        for r,(arm,_) in enumerate(ev.ARMS):
            for col,layer_idx,head_idx in ((2,0,0),(3,0,1),(4,0,2),(5,1,0),(6,1,1),(7,1,2)):
                if arm=='baseline' and head_idx==2: continue
                attention_matrix(axes[r,col],cache[arm][layer_idx][0,head_idx].detach().cpu().numpy())
        fig.subplots_adjust(left=.02,right=.90,top=.90,bottom=.06,wspace=.25,hspace=.25)
        cax=fig.add_axes([.925,.20,.014,.60])
        fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='viridis'),cax=cax,label='Within-map relative relevance')
        fig.suptitle(f"Layer-wise Attention Head Analysis — {ident}", fontsize=13)
        fig.savefig(ROOT / "VISUAL_ANALYSIS" / f"IMAGE_{i:02d}" / "02_ATTENTION_HEAD_HEATMAPS.png", bbox_inches="tight")
        plt.close(fig)
        print(f"Regenerated attention heatmaps {i}/5: {ident}", flush=True)


if __name__ == "__main__":
    main()
