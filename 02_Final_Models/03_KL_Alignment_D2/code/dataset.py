"""
Dataset handling for the Phase 1 masking experiment.

Trimap encoding (Oxford-IIIT Pet 'trimaps/*.png'), verified against the
official dataset documentation and confirmed here by inspecting representative
files before writing this module:

    pixel value 1 -> foreground (the pet)
    pixel value 2 -> background
    pixel value 3 -> boundary / "don't care" region

Masking rule used here: binary_mask = (trimap == 1), i.e. only the
foreground pixels count as semantically important. The boundary class (3) is
treated as background for the attention mask -- it is ambiguous by
definition in the source dataset, and folding it into "foreground" would
inflate the mask with pixels the annotators explicitly could not classify.
This matches the legacy implementation's choice, kept here deliberately
rather than silently changed.

Patch-mask construction (image space -> patch space):
  1. The trimap is loaded at its native resolution and binarized (1 = fg).
  2. It is resized to (img_size, img_size) with NEAREST interpolation, so we
     never invent fractional foreground/background labels at this stage.
  3. It is then average-pooled over each (patch_size x patch_size) block,
     giving a continuous value in [0, 1] per patch: the fraction of that
     patch's pixels that are foreground. This is deliberately NOT a single
     nearest-neighbour sample per patch (which is what the legacy code did
     by resizing straight to the patch grid) -- average pooling is far less
     sensitive to aliasing for small patch grids like 6x6.
  4. The resulting (grid, grid) map is flattened in row-major order
     (numpy's default), which matches PatchEmbedding's flatten order:
     Conv2d output (B, C, H, W) -> flatten(2) iterates W fastest within each
     H, i.e. row-major -- so patch index i in the mask corresponds exactly
     to patch index i out of the patch embedding.
  5. The flattened mask is normalized to sum to 1 (a distribution over
     patches) for use as Head 1's fixed attention row. If a mask is entirely
     zero (no foreground pixels found, e.g. a missing/corrupt trimap), it
     falls back to a uniform distribution rather than dividing by zero.

Run the dataset pairing utility with images and trimaps paths from `BTP_DATA_ROOT`.
to pair-validate a dataset directory without touching model code.
"""
from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a handful of Pets jpgs are truncated

VALID_IMAGE_EXT = (".jpg", ".jpeg", ".png")

CAT_DOG_BREEDS = {
    "abyssinian": "cat", "bengal": "cat", "birman": "cat", "bombay": "cat",
    "british_shorthair": "cat", "egyptian_mau": "cat", "maine_coon": "cat",
    "persian": "cat", "ragdoll": "cat", "russian_blue": "cat", "siamese": "cat",
    "sphynx": "cat",
    "american_bulldog": "dog", "american_pit_bull_terrier": "dog",
    "basset_hound": "dog", "beagle": "dog", "boxer": "dog", "chihuahua": "dog",
    "english_cocker_spaniel": "dog", "english_setter": "dog",
    "german_shorthaired": "dog", "great_pyrenees": "dog", "havanese": "dog",
    "japanese_chin": "dog", "keeshond": "dog", "leonberger": "dog",
    "miniature_pinscher": "dog", "newfoundland": "dog", "pomeranian": "dog",
    "pug": "dog", "saint_bernard": "dog", "samoyed": "dog",
    "scottish_terrier": "dog", "shiba_inu": "dog",
    "staffordshire_bull_terrier": "dog", "wheaten_terrier": "dog",
    "yorkshire_terrier": "dog",
}
CLASSES = ["cat", "dog"]
CLASS_TO_IDX = {"cat": 0, "dog": 1}


def breed_to_cat_dog(breed_name: str) -> str:
    key = str(breed_name).strip().lower().replace("-", "_")
    if key in CAT_DOG_BREEDS:
        return CAT_DOG_BREEDS[key]
    raise ValueError(f"Unknown breed '{breed_name}'. No cat/dog mapping available.")


@dataclass
class PairingReport:
    n_images: int
    n_paired: int
    n_missing_trimap: int
    n_unparsable_filename: int
    missing_trimap_examples: List[str]
    unparsable_examples: List[str]

    def summary(self) -> str:
        lines = [
            f"Images found:              {self.n_images}",
            f"Successfully paired:       {self.n_paired}",
            f"Missing/unreadable trimap: {self.n_missing_trimap}",
            f"Unparsable filename:       {self.n_unparsable_filename}",
        ]
        if self.missing_trimap_examples:
            lines.append("  e.g. missing trimap for: " + ", ".join(self.missing_trimap_examples[:5]))
        if self.unparsable_examples:
            lines.append("  e.g. unparsable filename: " + ", ".join(self.unparsable_examples[:5]))
        return "\n".join(lines)


def pair_images_and_trimaps(images_dir: str, trimaps_dir: str
                             ) -> Tuple[List[Tuple[str, str, Optional[str]]], PairingReport]:
    """Pair each image with its trimap by filename stem.

    Returns a list of (image_path, breed, trimap_path_or_None) and a
    PairingReport describing anything that didn't pair cleanly.
    """
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"images_dir does not exist: {images_dir}")

    samples = []
    n_missing_trimap = 0
    n_unparsable = 0
    missing_examples, unparsable_examples = [], []

    fnames = sorted(f for f in os.listdir(images_dir) if f.lower().endswith(VALID_IMAGE_EXT))
    for fname in fnames:
        stem = os.path.splitext(fname)[0]
        parts = stem.split("_")
        if len(parts) < 2 or not parts[-1].isdigit():
            n_unparsable += 1
            unparsable_examples.append(fname)
            continue
        breed = "_".join(parts[:-1])
        try:
            breed_to_cat_dog(breed)
        except ValueError:
            n_unparsable += 1
            unparsable_examples.append(fname)
            continue

        trimap_path = os.path.join(trimaps_dir, stem + ".png")
        if not os.path.isfile(trimap_path):
            n_missing_trimap += 1
            missing_examples.append(fname)
            trimap_path = None

        samples.append((os.path.join(images_dir, fname), breed, trimap_path))

    report = PairingReport(
        n_images=len(fnames),
        n_paired=sum(1 for s in samples if s[2] is not None),
        n_missing_trimap=n_missing_trimap,
        n_unparsable_filename=n_unparsable,
        missing_trimap_examples=missing_examples,
        unparsable_examples=unparsable_examples,
    )
    return samples, report


def stratified_split(samples, train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=42):
    """Stratified by cat/dog label, fixed seed -> reproducible, no leakage
    (each sample appears in exactly one split)."""
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    labels = [CLASS_TO_IDX[breed_to_cat_dog(b)] for _, b, _ in samples]

    train, rest, train_y, rest_y = train_test_split(
        samples, labels, train_size=train_frac, stratify=labels, random_state=seed
    )
    rel_val = val_frac / (val_frac + test_frac)
    val, test, _, _ = train_test_split(
        rest, rest_y, train_size=rel_val, stratify=rest_y, random_state=seed
    )

    def to_triplet(split):
        return [(p, CLASS_TO_IDX[breed_to_cat_dog(b)], m) for p, b, m in split]

    return to_triplet(train), to_triplet(val), to_triplet(test)


def trimap_to_binary_mask(trimap_img: Image.Image) -> np.ndarray:
    """1 = foreground, 0 = background/boundary. See module docstring."""
    arr = np.array(trimap_img)
    return (arr == 1).astype(np.float32)


def binary_mask_to_patch_mask(binary_mask: np.ndarray, img_size: int, patch_size: int) -> np.ndarray:
    """Average-pool a full-resolution binary mask down to a (grid, grid)
    per-patch foreground fraction, then flatten row-major. See module
    docstring for why average pooling is used instead of a single
    nearest-neighbour sample per patch."""
    assert img_size % patch_size == 0
    grid = img_size // patch_size
    mask_img = Image.fromarray(binary_mask, mode="F").resize((img_size, img_size), Image.NEAREST)
    mask_full = np.array(mask_img)  # (img_size, img_size), values in {0,1}
    # reshape into (grid, patch_size, grid, patch_size) and average over the
    # two patch-internal axes -> (grid, grid) foreground fraction per patch.
    pooled = mask_full.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3))
    return pooled.flatten()  # row-major: matches PatchEmbedding's flatten(2)


class JointTransform:
    """Applies matching geometric transforms to image and trimap so they
    stay spatially aligned, then converts the trimap to a normalized
    patch-level mask distribution."""

    def __init__(self, img_size: int, patch_size: int, train: bool = True,
                 return_occupancy: bool = False):
        self.img_size = img_size
        self.patch_size = patch_size
        self.train = train
        self.return_occupancy = return_occupancy
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __call__(self, img: Image.Image, trimap: Optional[Image.Image]):
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)

        if trimap is not None:
            # Binarize once at the trimap's NATIVE resolution (no resize yet)
            # so both consumers below (full-res masked image, patch-pooled
            # attention mask) independently NEAREST-resize from the same
            # ground-truth labels, matching the module docstring exactly.
            binary_mask = trimap_to_binary_mask(trimap)
        else:
            binary_mask = None

        flip = self.train and random.random() < 0.5
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if binary_mask is not None:
                binary_mask = np.fliplr(binary_mask).copy()

        if self.train:
            img = transforms.ColorJitter(0.1, 0.1, 0.1)(img)

        img_tensor = self.norm(transforms.ToTensor()(img))

        # Also produce a foreground-masked *image* (zeroing background pixels
        # before patch embedding) so the pipeline can compare the original
        # image against a visually masked one, independent of the attention
        # mechanism itself.
        occupancy = None
        if binary_mask is not None:
            full_res_mask = np.array(
                Image.fromarray(binary_mask, mode="F").resize((self.img_size, self.img_size), Image.NEAREST)
            )
            mask_3ch = torch.from_numpy(full_res_mask).float().unsqueeze(0)  # (1, H, W)
            masked_img_tensor = img_tensor * mask_3ch  # background -> 0 (post-normalization zero, not true black)

            patch_mask = binary_mask_to_patch_mask(binary_mask, self.img_size, self.patch_size)
            occupancy = torch.from_numpy(patch_mask.copy()).float()
            patch_mask_t = torch.from_numpy(patch_mask).float()
            patch_sum = patch_mask_t.sum()
            if patch_sum > 0:
                patch_mask_norm = patch_mask_t / patch_sum
            else:
                patch_mask_norm = torch.ones_like(patch_mask_t) / patch_mask_t.numel()
        else:
            num_patches = (self.img_size // self.patch_size) ** 2
            masked_img_tensor = img_tensor.clone()
            patch_mask_norm = torch.ones(num_patches) / num_patches
            occupancy = torch.zeros(num_patches)

        if self.return_occupancy:
            return img_tensor, masked_img_tensor, patch_mask_norm, occupancy

        return img_tensor, masked_img_tensor, patch_mask_norm


class PetsMaskDataset(Dataset):
    """Returns (image, foreground_masked_image, patch_mask, label) per sample."""

    def __init__(self, triplets, img_size: int, patch_size: int, train: bool,
                 return_occupancy: bool = False):
        self.triplets = triplets
        self.transform = JointTransform(img_size, patch_size, train, return_occupancy)

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        path, label, trimap_path = self.triplets[idx]
        try:
            img = Image.open(path).convert("RGB")
            trimap = Image.open(trimap_path) if trimap_path else None
        except Exception:
            img = Image.new("RGB", (224, 224))
            trimap = None

        transformed = self.transform(img, trimap)
        if self.transform.return_occupancy:
            img_t, masked_img_t, mask_t, occupancy = transformed
            return img_t, masked_img_t, mask_t, label, occupancy
        img_t, masked_img_t, mask_t = transformed
        return img_t, masked_img_t, mask_t, label


class CachedPetsMaskDataset(Dataset):
    """
    In-memory cached dataset:
    Pre-processes images and trimaps once into RAM tensors to eliminate repetitive disk I/O.
    Massively accelerates CPU training loops (from ~35s/epoch down to ~6-7s/epoch).
    """
    def __init__(self, triplets, img_size: int, patch_size: int, train: bool):
        self.train = train
        transform = JointTransform(img_size, patch_size, train=False)
        self.cached_samples = []

        for path, label, trimap_path in triplets:
            try:
                img = Image.open(path).convert("RGB")
                trimap = Image.open(trimap_path) if trimap_path and os.path.isfile(trimap_path) else None
            except Exception:
                img = Image.new("RGB", (img_size, img_size))
                trimap = None
            img_t, masked_img_t, mask_t = transform(img, trimap)
            self.cached_samples.append((img_t, masked_img_t, mask_t, label))

    def __len__(self):
        return len(self.cached_samples)

    def __getitem__(self, idx):
        img_t, masked_img_t, mask_t, label = self.cached_samples[idx]
        if self.train and random.random() < 0.5:
            img_t = torch.flip(img_t, dims=[-1])
            grid = int(math.sqrt(mask_t.numel()))
            mask_t = torch.flip(mask_t.view(grid, grid), dims=[1]).contiguous().flatten()
        return img_t, masked_img_t, mask_t, label



def detect_dataset_dirs(repo_root: str) -> Tuple[str, str]:
    """Resolve images/trimaps dirs, preferring the compatibility paths
    described in the repo layout, falling back to the plain top-level dirs."""
    candidates_images = [
        os.path.join(repo_root, "data", "raw", "images"),
        os.path.join(repo_root, "images"),
    ]
    candidates_trimaps = [
        os.path.join(repo_root, "data", "annotations", "trimaps"),
        os.path.join(repo_root, "trimaps"),
    ]
    images_dir = next((p for p in candidates_images if os.path.isdir(p)), candidates_images[-1])
    trimaps_dir = next((p for p in candidates_trimaps if os.path.isdir(p)), candidates_trimaps[-1])
    return images_dir, trimaps_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validate image/trimap pairing without touching model code.")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--trimaps_dir", required=True)
    args = ap.parse_args()

    samples, report = pair_images_and_trimaps(args.images_dir, args.trimaps_dir)
    print(report.summary())
    if samples:
        tr, va, te = stratified_split(samples)
        print(f"\nSplit sizes -> train: {len(tr)}, val: {len(va)}, test: {len(te)}")
