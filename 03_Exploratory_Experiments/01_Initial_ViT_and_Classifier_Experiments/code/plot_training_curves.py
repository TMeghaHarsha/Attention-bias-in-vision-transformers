"""
Plot training and validation loss and accuracy curves across all four models.
"""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_curves(
    results_dir: str = "results",
    out_dir: str = "results/figures/curves",
):
    os.makedirs(out_dir, exist_ok=True)
    models = [
        ("one_head_baseline", f"{results_dir}/one_head/baseline/history.json", "#1f77b4", "-"),
        ("one_head_masked",   f"{results_dir}/one_head/masked/history.json",   "#ff7f0e", "--"),
        ("two_head_baseline", f"{results_dir}/two_head/baseline/history.json", "#2ca02c", "-"),
        ("two_head_masked",   f"{results_dir}/two_head/masked/history.json",   "#d62728", "--"),
    ]

    histories = {}
    for name, path, color, style in models:
        if os.path.isfile(path):
            with open(path) as f:
                histories[name] = (json.load(f), color, style)

    if not histories:
        print("No history files found to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    for name, (hist, color, style) in histories.items():
        epochs = list(range(1, len(hist["train_loss"]) + 1))
        axes[0].plot(epochs, hist["train_loss"], label=f"{name} (train)", color=color, linestyle=":", alpha=0.7)
        axes[0].plot(epochs, hist["val_loss"], label=f"{name} (val)", color=color, linestyle=style, linewidth=2)
    axes[0].set_title("Cross-Entropy Loss Across Epochs", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Loss", fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")

    # Accuracy plot
    for name, (hist, color, style) in histories.items():
        epochs = list(range(1, len(hist["train_acc"]) + 1))
        axes[1].plot(epochs, hist["train_acc"], label=f"{name} (train)", color=color, linestyle=":", alpha=0.7)
        axes[1].plot(epochs, hist["val_acc"], label=f"{name} (val)", color=color, linestyle=style, linewidth=2)
    axes[1].set_title("Classification Accuracy Across Epochs", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy", fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out_path = f"{out_dir}/four_models_training_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {out_path}")
    return out_path

if __name__ == "__main__":
    plot_curves()
