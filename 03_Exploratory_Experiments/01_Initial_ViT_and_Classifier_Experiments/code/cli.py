"""
CLI entry point for the Phase 1 masking pipeline.

Usage (from the repository root, so relative config paths resolve):

    python -m phase1.masking.cli smoke-test --config experiments/configs/phase1_masking.yaml
    python -m phase1.masking.cli full       --config experiments/configs/phase1_masking.yaml
    python -m phase1.masking.cli train      --config experiments/configs/phase1_masking.yaml
    python -m phase1.masking.cli evaluate   --config experiments/configs/phase1_masking.yaml --run_dir results/masking/runs/<timestamp>
    python -m phase1.masking.cli visualize  --config experiments/configs/phase1_masking.yaml --run_dir results/masking/runs/<timestamp>

`smoke-test` validates dataset discovery, mask conversion, tensor shapes,
and one forward pass through both models -- WITHOUT training -- before you
commit to a full run. It uses --images_dir/--trimaps_dir if given, and
otherwise auto-detects under the config's data paths; if no dataset is
found at all it falls back to synthetic dummy tensors so the architecture
itself can still be validated in an environment with no dataset present.
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

from . import dataset as ds
from . import evaluate as ev
from . import train as tr
from . import verify
from .model import BaselineViT, DualHeadViT


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _build_models(cfg, device):
    m = cfg["model"]
    baseline = BaselineViT(
        img_size=m["img_size"], patch_size=m["patch_size"], in_chans=m["in_chans"],
        num_classes=m["num_classes"], embed_dim=m["embed_dim"], num_layers=m["num_layers"],
        num_heads=m["num_heads"], mlp_dim=m["mlp_dim"], dropout=m["dropout"],
    ).to(device)
    masked = DualHeadViT(
        img_size=m["img_size"], patch_size=m["patch_size"], in_chans=m["in_chans"],
        num_classes=m["num_classes"], embed_dim=m["embed_dim"], num_layers=m["num_layers"],
        mlp_dim=m["mlp_dim"], dropout=m["dropout"], fixed_head_seed=m.get("fixed_head_seed", 0),
    ).to(device)
    assert m["num_layers"] == 2, "Phase 1 continuation requires 2 Transformer layers"
    assert m["num_heads"] == 2, "Phase 1 continuation requires 2 attention heads per layer"
    return baseline, masked


def _resolve_dataset_dirs(cfg, args):
    if args.images_dir and args.trimaps_dir:
        return args.images_dir, args.trimaps_dir
    config_root = os.path.dirname(os.path.abspath(args.config))
    repo_root = os.path.abspath(os.path.join(config_root, "..", ".."))
    return ds.detect_dataset_dirs(repo_root)


def cmd_smoke_test(args):
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = cfg["model"]
    print(f"Device: {device}")

    images_dir, trimaps_dir = _resolve_dataset_dirs(cfg, args)
    print(f"Looking for dataset at:\n  images:  {images_dir}\n  trimaps: {trimaps_dir}")

    baseline, masked = _build_models(cfg, device)
    n_head1_params = sum(l.self_attn.head1.trainable_parameter_count() for l in masked.layers)
    print(f"DualHeadViT built. Head 1 trainable parameters across all layers: {n_head1_params} (expected 0).")
    assert n_head1_params == 0

    if os.path.isdir(images_dir) and any(
        f.lower().endswith(ds.VALID_IMAGE_EXT) for f in os.listdir(images_dir)
    ):
        samples, report = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
        print(report.summary())
        if not samples:
            print("No usable samples found; falling back to synthetic smoke test.")
            _synthetic_forward_check(baseline, masked, m, device)
            return
        train, val, test = ds.stratified_split(
            samples, cfg["data"]["train_frac"], cfg["data"]["val_frac"],
            cfg["data"]["test_frac"], cfg["data"]["seed"],
        )
        print(f"Split sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")

        train_ds = ds.PetsMaskDataset(train[:8] or train, m["img_size"], m["patch_size"], train=True)
        loader = DataLoader(train_ds, batch_size=min(4, len(train_ds)), shuffle=False)
        imgs, masked_imgs, masks, labels = next(iter(loader))
        print(f"Tensor shapes -> imgs: {tuple(imgs.shape)}, masks: {tuple(masks.shape)}, "
              f"labels: {tuple(labels.shape)}")
        assert masks.shape[1] == masked.num_patches, (
            f"mask has {masks.shape[1]} entries, model expects {masked.num_patches} patches"
        )

        _forward_check(baseline, masked, imgs.to(device), masks.to(device), labels.to(device))
    else:
        print("No dataset found on disk; running a fully synthetic forward-pass check instead.")
        _synthetic_forward_check(baseline, masked, m, device)

    print("\nSmoke test passed.")


def _synthetic_forward_check(baseline, masked, m, device):
    B = 4
    imgs = torch.randn(B, m["in_chans"], m["img_size"], m["img_size"], device=device)
    masks = torch.rand(B, masked.num_patches, device=device)
    masks = masks / masks.sum(dim=1, keepdim=True)
    labels = torch.randint(0, m["num_classes"], (B,), device=device)
    _forward_check(baseline, masked, imgs, masks, labels)


def _forward_check(baseline, masked, imgs, masks, labels):
    baseline.eval()
    masked.eval()
    with torch.no_grad():
        base_logits = baseline(imgs)
        masked_logits, attn = masked(imgs, mask=masks, head_mode="both", return_attn=True)
    print(f"Baseline logits shape: {tuple(base_logits.shape)}")
    print(f"Masked logits shape:   {tuple(masked_logits.shape)}, attn shape: {tuple(attn.shape)}")
    assert base_logits.shape == masked_logits.shape
    # sanity-check ablation modes run without shape errors
    with torch.no_grad():
        masked(imgs, mask=masks, head_mode="head1_only")
        masked(imgs, mask=masks, head_mode="head2_only")
    print("Forward pass (both models, all head_modes) succeeded with matching output shapes.")


def cmd_train(args):
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images_dir, trimaps_dir = _resolve_dataset_dirs(cfg, args)
    m, t, d = cfg["model"], cfg["training"], cfg["data"]

    samples, report = ds.pair_images_and_trimaps(images_dir, trimaps_dir)
    print(report.summary())
    if not samples:
        print("No dataset found; cannot train. Run `smoke-test` first.", file=sys.stderr)
        sys.exit(1)

    train_s, val_s, test_s = ds.stratified_split(samples, d["train_frac"], d["val_frac"],
                                                  d["test_frac"], d["seed"])
    torch.manual_seed(d["seed"])

    def make_loader(split, train):
        dset = ds.PetsMaskDataset(split, m["img_size"], m["patch_size"], train=train)
        return DataLoader(dset, batch_size=t["batch_size"], shuffle=train, num_workers=t["num_workers"])

    train_loader = make_loader(train_s, True)
    val_loader = make_loader(val_s, False)
    test_loader = make_loader(test_s, False)

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg["paths"]["run_root"], run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    print(f"Run directory: {run_dir}")

    baseline, masked = _build_models(cfg, device)

    print("\n--- Training baseline model ---")
    base_history = tr.train_baseline(baseline, train_loader, val_loader, device,
                                      t["epochs"], t["lr"], t["weight_decay"], run_dir)

    print("\n--- Training dual-head (masked) model ---")
    masked_history = tr.train_dual_head(masked, train_loader, val_loader, device,
                                         t["epochs"], t["lr"], t["weight_decay"],
                                         t["mask_loss_weight"], run_dir)

    ckpt_dir = os.path.join(run_dir, cfg["paths"]["checkpoint_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(baseline.state_dict(), os.path.join(ckpt_dir, "baseline.pt"))
    torch.save(masked.state_dict(), os.path.join(ckpt_dir, "masked.pt"))
    print(f"Checkpoints saved under {ckpt_dir}")

    import json
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump({"baseline": base_history, "masked": masked_history}, f, indent=2)

    # pinned test images for later visualization -- fixed by sorting the
    # test split, so re-running visualize.py on this run_dir reuses the
    # same images deterministically.
    pinned = sorted(test_s, key=lambda t: t[0])[:cfg["evaluation"]["num_pinned_images"]]
    with open(os.path.join(run_dir, "pinned_images.json"), "w") as f:
        json.dump(pinned, f, indent=2)

    print(f"\nRun complete. Next:\n"
          f"  python -m phase1.masking.cli evaluate  --config {args.config} --run_dir {run_dir}\n"
          f"  python -m phase1.masking.cli visualize --config {args.config} --run_dir {run_dir}")


def cmd_evaluate(args):
    from .phase1_analysis import run_analysis
    run_analysis(args.run_dir, args.config, args.run_dir, args.images_dir, args.trimaps_dir)


def cmd_visualize(args):
    from . import visualize as vz
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = cfg["model"]

    import json
    with open(os.path.join(args.run_dir, "pinned_images.json")) as f:
        pinned = json.load(f)

    baseline, masked = _build_models(cfg, device)
    ckpt_dir = os.path.join(args.run_dir, cfg["paths"]["checkpoint_dir"])
    baseline.load_state_dict(torch.load(os.path.join(ckpt_dir, "baseline.pt"), map_location=device))
    masked.load_state_dict(torch.load(os.path.join(ckpt_dir, "masked.pt"), map_location=device))

    out_dir = os.path.join(args.run_dir, "visualizations")
    written = vz.compare_pinned_images(pinned, baseline, masked, m["img_size"], m["patch_size"],
                                        device, out_dir)
    print(f"Wrote {len(written)} comparison figures to {out_dir}")


def cmd_visualize_epochs(args):
    from . import visualize as vz
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import json
    with open(os.path.join(args.run_dir, "pinned_images.json"), encoding="utf-8") as f:
        pinned = json.load(f)

    checkpoint_dir = os.path.join(args.run_dir, cfg["paths"]["checkpoint_dir"])
    epoch_models = []
    for epoch in (5, 10, 15, 20):
        baseline_path = os.path.join(checkpoint_dir, f"baseline_epoch_{epoch:02d}.pt")
        masked_path = os.path.join(checkpoint_dir, f"masked_epoch_{epoch:02d}.pt")
        if not os.path.isfile(baseline_path) or not os.path.isfile(masked_path):
            raise FileNotFoundError(f"Missing baseline or masked checkpoint for epoch {epoch}.")
        baseline, masked = _build_models(cfg, device)
        baseline.load_state_dict(torch.load(baseline_path, map_location=device))
        masked.load_state_dict(torch.load(masked_path, map_location=device))
        baseline.eval()
        masked.eval()
        epoch_models.append((epoch, baseline, masked))

    out_dir = os.path.join(args.run_dir, "gradcam_progression")
    written = vz.compare_epoch_gradcams(
        pinned, epoch_models, cfg["model"]["img_size"], cfg["model"]["patch_size"],
        device, out_dir,
    )
    print(f"Wrote {len(written)} epoch Grad-CAM grids to {out_dir}")


def cmd_full(args):
    cmd_train(args)


def build_parser():
    p = argparse.ArgumentParser(description="Phase 1 masking-mechanism experiment CLI")
    p.add_argument("--config", default=None)
    p.add_argument("--images_dir", default=None)
    p.add_argument("--trimaps_dir", default=None)
    sub = p.add_subparsers(dest="command", required=True)

    def add_common_options(parser):
        parser.add_argument("--config", default=None)
        parser.add_argument("--images_dir", default=None)
        parser.add_argument("--trimaps_dir", default=None)

    smoke = sub.add_parser("smoke-test")
    add_common_options(smoke)
    smoke.set_defaults(func=cmd_smoke_test)
    train = sub.add_parser("train")
    add_common_options(train)
    train.set_defaults(func=cmd_train)
    full = sub.add_parser("full")
    add_common_options(full)
    full.set_defaults(func=cmd_full)

    p_eval = sub.add_parser("evaluate")
    add_common_options(p_eval)
    p_eval.add_argument("--run_dir", required=True)
    p_eval.set_defaults(func=cmd_evaluate)

    p_viz = sub.add_parser("visualize")
    add_common_options(p_viz)
    p_viz.add_argument("--run_dir", required=True)
    p_viz.set_defaults(func=cmd_visualize)

    p_viz_epochs = sub.add_parser("visualize-epochs")
    add_common_options(p_viz_epochs)
    p_viz_epochs.add_argument("--run_dir", required=True)
    p_viz_epochs.set_defaults(func=cmd_visualize_epochs)

    return p


def main():
    args = build_parser().parse_args()
    if args.config is None:
        args.config = "experiments/configs/phase1_masking.yaml"
    args.func(args)


if __name__ == "__main__":
    main()
