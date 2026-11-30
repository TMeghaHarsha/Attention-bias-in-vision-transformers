"""Render isolated training-history plots for completed next-phase runs."""
from pathlib import Path
import json, math
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
HIST = ROOT / "results/next_research_phase/training/histories"
OUT = ROOT / "results/next_research_phase/plots/training"
OUT.mkdir(parents=True, exist_ok=True)

for path in sorted(HIST.glob("*_history.json")):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows:
        continue
    e = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax[0, 0].plot(e, [r.get("train_loss") for r in rows], label="Train total")
    ax[0, 0].plot(e, [r.get("validation_loss") for r in rows], label="Validation total")
    ax[0, 0].set(title="Classification + total objective", xlabel="Epoch", ylabel="Loss")
    ax[0, 0].legend(frameon=False)
    ax[0, 1].plot(e, [r.get("train_accuracy") for r in rows], label="Train")
    ax[0, 1].plot(e, [r.get("validation_accuracy") for r in rows], label="Validation")
    ax[0, 1].set(title="Classification accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    ax[0, 1].legend(frameon=False)
    iou = [r.get("validation_foreground_iou") for r in rows]
    if any(v is not None for v in iou):
        ax[1, 0].plot(e, [float("nan") if v is None else v for v in iou], color="#188977")
    ax[1, 0].set(title="Validation foreground IoU", xlabel="Epoch", ylabel="IoU", ylim=(0, 1))
    seg = [r.get("validation_segmentation_loss") for r in rows]
    if any(v is not None for v in seg):
        ax[1, 1].plot(e, [float("nan") if v is None else v for v in seg], label="Validation segmentation")
    else:
        ax[1, 1].text(.5, .5, "Segmentation loss not recorded in this run", ha="center", va="center", transform=ax[1, 1].transAxes)
    ax[1, 1].set(title="Segmentation objective", xlabel="Epoch", ylabel="BCE + Dice")
    for a in ax.flat:
        a.grid(alpha=.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(path.stem.replace("_history", "").replace("_", " "), fontsize=14, fontweight="bold")
    fig.savefig(OUT / f"{path.stem.replace('_history', '')}.png", dpi=300)
    plt.close(fig)
