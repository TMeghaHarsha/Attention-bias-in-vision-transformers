"""Create a deterministic, stratified train/validation U2-Net visual audit."""
from pathlib import Path
import json, random, os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("BTP_DATA_ROOT", ROOT.parent))
SAL_CACHE = Path(os.environ.get("BTP_SALIENCY_CACHE", DATA_ROOT/"saliency_maps"/"cache"))
ids = json.loads((ROOT / "10_Reproducibility/split_ids.json").read_text(encoding="utf-8-sig"))
pool = ids["train"] + ids["validation"]
cats = {"abyssinian","bengal","birman","bombay","british_shorthair","egyptian_mau","maine_coon","persian","ragdoll","russian_blue","siamese","sphynx"}
def label(stem): return "Cat" if "_".join(stem.split("_")[:-1]).lower() in cats else "Dog"
rng = random.Random(42)
samples=[]
for cls in ("Cat", "Dog"):
    candidates=[x for x in pool if label(x)==cls]
    samples.extend(rng.sample(candidates,10))
OUT=ROOT/"04_Final_Comparisons_and_Visualizations/visualizations/saliency_sanity";OUT.mkdir(parents=True,exist_ok=True)
(OUT/"saliency_sanity_20_ids.json").write_text(json.dumps({"seed":42,"source_splits":["train","validation"],"ids":samples},indent=2))
fig,axes=plt.subplots(4,5,figsize=(16,13),constrained_layout=True)
for ax,stem in zip(axes.flat,samples):
    ip=DATA_ROOT/"images"/f"{stem}.jpg"
    if not ip.exists():ip=DATA_ROOT/"images"/f"{stem}.png"
    rgb=np.asarray(Image.open(ip).convert("RGB").resize((120,120),Image.Resampling.BILINEAR))
    trim=np.asarray(Image.open(DATA_ROOT/"trimaps"/f"{stem}.png").resize((120,120),Image.Resampling.NEAREST))
    with np.load(SAL_CACHE/f"{stem}.npz") as z:
        sal=np.asarray(z["normalized"],dtype=np.float32)
    rgb2=np.asarray(Image.fromarray(rgb).resize((96,96),Image.Resampling.BILINEAR))
    trim2=np.asarray(Image.fromarray(trim).resize((96,96),Image.Resampling.NEAREST))
    with np.load(SAL_CACHE/f"{stem}.npz") as z: sal=np.asarray(z["normalized"],dtype=np.float32)
    # Two-by-two specimen: RGB, map, map-on-RGB, and trimap context.
    canvas=np.zeros((192,192,3),dtype=np.uint8)
    canvas[:96,:96]=rgb2
    heat=plt.get_cmap("magma")(sal)[...,:3]
    canvas[:96,96:]=np.uint8(heat*255)
    canvas[96:,:96]=np.uint8(.55*rgb2+.45*heat*255)
    mask=np.zeros((96,96,3),dtype=np.uint8);mask[trim2==1]=[60,190,90];mask[trim2==2]=[55,60,70];mask[trim2==3]=[255,190,40]
    canvas[96:,96:]=mask
    ax.imshow(canvas);ax.set_title(f"{label(stem)} | {stem}",fontsize=8);ax.axis("off")
fig.suptitle("Image-only U2-Net saliency audit (RGB / saliency / overlay / trimap)",fontsize=14,fontweight="bold")
fig.savefig(OUT/"saliency_sanity_20.png",dpi=300)
plt.close(fig)
