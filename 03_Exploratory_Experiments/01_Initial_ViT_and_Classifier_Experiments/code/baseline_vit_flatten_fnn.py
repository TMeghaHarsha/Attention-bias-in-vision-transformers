"""
V3 — Flatten All Patches -> Single-Layer FNN Head (Oxford-IIIT Pet Dataset)
=====================================================================================
UPGRADE FROM V2 (no-CLS, 2 layers, 2 heads, mean-pooled classification head):
    Only the CLASSIFICATION HEAD changed. The encoder itself (2 layers, 2
    heads, no CLS, patch embedding, positional embeddings) is byte-for-byte
    identical to V2.

        V2 head:  post-encoder tokens (B, N, D) --mean over N--> (B, D) --Linear--> (B, num_classes)
        V3 head:  post-encoder tokens (B, N, D) --flatten N*D--> (B, N*D) --Linear--> (B, num_classes)

    This matches the advisor's exact suggestion from the meeting transcript:
    "all patches into one line -> into 1 layer FNN" instead of pooling them
    down to a single vector first. Concretely, with the default hyperparams
    (36 patches x 128-dim embeddings), the V2 head's Linear layer is
    128 -> num_classes, while the V3 head's Linear layer is 4608 -> num_classes
    -- a much bigger, much more expressive (and much more overfitting-prone)
    classifier on top of the same encoder features.

Why this comparison matters
----------------------------
Mean-pooling throws away *where* on the image each feature came from before
classifying (it's positionally invariant). Flattening keeps every patch's
identity as its own set of input features to the final linear layer, at the
cost of a huge parameter increase in that layer alone. This version is
built specifically so you can hold the encoder fixed and isolate the effect
of the pooling strategy on both accuracy and overfitting.

What this script does
----------------------
1. Parses the raw Oxford-IIIT Pet "images/" folder and infers the 37 breed
   labels directly from the filenames, then maps them to a binary cat/dog
   label. (Unchanged from V1/V2.)
2. Performs a STRATIFIED split into train / validation / test sets. (Unchanged.)
3. Defines a ViT built from scratch with exactly:
      - 2 Transformer encoder layers, 2 attention heads each (same as V2)
      - learnable positional embeddings (NO CLS token, same as V1/V2)
      - NEW: flattens all post-encoder patch tokens into one vector and
        feeds them through a SINGLE linear layer to get class logits
        (replaces V2's mean-pooling head)
4. Trains the model, tracking loss & accuracy every epoch.
5. Opens a Tkinter GUI where you can:
      - point at your dataset folder and set hyperparameters
      - click "Load & Split Data"
      - click "Train" (runs in a background thread, GUI stays responsive)
      - click "Evaluate on Test Set"
   and see, live, in the GUI:
      - a running log, including an explicit V2-vs-V3 parameter count
        comparison AND a train/val loss gap readout each epoch (to watch
        for overfitting from the much bigger flatten+FNN head)
      - loss curve (train vs val)
      - accuracy curve (train vs val)
      - a dedicated "Train/Val Loss Gap" tab
      - confusion matrix heatmap (on test set)
      - full classification report (precision / recall / F1 / support per
        class, plus accuracy, macro avg, weighted avg)

Requirements
------------
    pip install torch torchvision scikit-learn matplotlib pillow numpy

Usage
-----
    python vit_v3_flatten_fnn.py

Then, in the GUI:
    1. Set "Dataset images/ folder" to the path containing the .jpg files.
    2. Adjust hyperparameters if you like.
    3. Click "1) Load & Split Data"
    4. Click "2) Train"
    5. Click "3) Evaluate on Test Set"

Notes
-----
- img_size and patch_size together fix the number of patches (N), which
  directly sets the flatten+FNN head's input width (N * embed_dim). Larger
  img_size or smaller patch_size => more patches => a much bigger head.
  Keep an eye on the parameter count the GUI prints after "2) Train".
- Watch the "train/val loss GAP" line printed every epoch in the log and
  the "Train/Val Loss Gap" tab: a gap that grows over training (train loss
  keeps dropping, val loss stops or rises) is the classic overfitting
  signature this version is expected to be more prone to than V2.
"""

import os
import io
import queue
import threading
import traceback
from collections import Counter

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a couple of Pet-dataset jpgs are truncated

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

CAT_DOG_BREEDS = {
    "abyssinian": "cat",
    "bengal": "cat",
    "birman": "cat",
    "bombay": "cat",
    "british_shorthair": "cat",
    "egyptian_mau": "cat",
    "maine_coon": "cat",
    "persian": "cat",
    "ragdoll": "cat",
    "russian_blue": "cat",
    "siamese": "cat",
    "sphynx": "cat",
    "american_bulldog": "dog",
    "american_pit_bull_terrier": "dog",
    "basset_hound": "dog",
    "beagle": "dog",
    "boxer": "dog",
    "chihuahua": "dog",
    "english_cocker_spaniel": "dog",
    "english_setter": "dog",
    "german_shorthaired": "dog",
    "great_pyrenees": "dog",
    "havanese": "dog",
    "japanese_chin": "dog",
    "keeshond": "dog",
    "leonberger": "dog",
    "miniature_pinscher": "dog",
    "newfoundland": "dog",
    "pomeranian": "dog",
    "pug": "dog",
    "saint_bernard": "dog",
    "samoyed": "dog",
    "scottish_terrier": "dog",
    "shiba_inu": "dog",
    "staffordshire_bull_terrier": "dog",
    "wheaten_terrier": "dog",
    "yorkshire_terrier": "dog",
}


def breed_to_cat_dog(breed_name):
    key = str(breed_name).strip().lower().replace("-", "_")
    if key in CAT_DOG_BREEDS:
        return CAT_DOG_BREEDS[key]
    raise ValueError(f"Unknown breed '{breed_name}'. No cat/dog mapping available.")


def detect_dataset_dir(start_dir=None):
    candidates = []
    base = start_dir or os.getcwd()
    for path in [
        base,
        os.path.join(base, "images"),
        os.path.join(base, "images", "images"),
    ]:
        if os.path.isdir(path):
            candidates.append(path)
    for candidate in candidates:
        if any(fname.lower().endswith((".jpg", ".jpeg", ".png")) for fname in os.listdir(candidate)):
            return candidate
    return candidates[0] if candidates else base


# ---------------------------------------------------------------------------
# 1. Dataset parsing + splitting  (UNCHANGED FROM V1/V2)
# ---------------------------------------------------------------------------

def parse_oxford_pets_folder(images_dir):
    """Scan the raw images/ folder and infer (path, breed_name) pairs.

    Oxford-IIIT Pet filenames look like:
        Abyssinian_100.jpg          -> breed = "Abyssinian"
        yorkshire_terrier_142.jpg   -> breed = "yorkshire_terrier"
    i.e. everything before the final "_<digits>" is the breed name.

    This function also handles the common dataset layout where the selected root
    directory contains a nested "images" folder (or a folder within that).
    """
    valid_ext = (".jpg", ".jpeg", ".png")

    def _has_valid_image_files(folder):
        if not os.path.isdir(folder):
            return False
        for fname in os.listdir(folder):
            if fname.lower().endswith(valid_ext):
                return True
        return False

    candidate_dirs = []
    seen = set()

    for folder in [images_dir, os.path.join(images_dir, "images"), os.path.join(images_dir, "images", "images")]:
        if os.path.isdir(folder) and folder not in seen:
            seen.add(folder)
            candidate_dirs.append(folder)

    if not candidate_dirs:
        raise ValueError(
            f"No valid images folder found under {images_dir}. Expected files like "
            f"'Abyssinian_1.jpg' in the Oxford-IIIT Pet images folder."
        )

    samples = []
    seen_paths = set()
    for folder in candidate_dirs:
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(valid_ext):
                continue
            full_path = os.path.join(folder, fname)
            norm_path = os.path.normcase(os.path.abspath(full_path))
            if norm_path in seen_paths:
                continue
            seen_paths.add(norm_path)
            stem = os.path.splitext(fname)[0]
            parts = stem.split("_")
            if len(parts) < 2 or not parts[-1].isdigit():
                continue
            breed = "_".join(parts[:-1])
            samples.append((full_path, breed))

    if not samples:
        raise ValueError(
            f"No valid images found in {images_dir}. Expected files like "
            f"'Abyssinian_1.jpg'. Point this at the raw Oxford-IIIT Pet "
            f"'images' folder or its parent directory."
        )

    classes = sorted({breed for _, breed in samples})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    return samples, classes, class_to_idx


def stratified_split(samples, class_to_idx, train_frac=0.7, val_frac=0.15,
                      test_frac=0.15, seed=42):
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    paths = [s[0] for s in samples]
    labels = [class_to_idx[s[1]] for s in samples]

    # first split off train, then split remainder into val/test
    train_paths, rest_paths, train_labels, rest_labels = train_test_split(
        paths, labels, train_size=train_frac, stratify=labels, random_state=seed
    )
    rel_val = val_frac / (val_frac + test_frac)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        rest_paths, rest_labels, train_size=rel_val, stratify=rest_labels,
        random_state=seed
    )
    return (
        list(zip(train_paths, train_labels)),
        list(zip(val_paths, val_labels)),
        list(zip(test_paths, test_labels)),
    )


class PetsDataset(Dataset):
    def __init__(self, pairs, transform):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path, label = self.pairs[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            # corrupt file safety net: return a black image rather than crash
            img = Image.new("RGB", (224, 224))
        img = self.transform(img)
        return img, label


def make_transforms(img_size, train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.1, 0.1, 0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# 2. ViT model: 2 encoder layers, 2 heads (same as V2) + NEW flatten+FNN head
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=96, patch_size=16, in_chans=3, embed_dim=128):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size,
                               stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)   # (B, num_patches, embed_dim)
        return x


class FlattenFNNViT(nn.Module):
    """A ViT with TWO transformer encoder layers, TWO attention heads each
    (identical encoder to V2), NO CLS token, and a FLATTEN + SINGLE-LINEAR
    classification head (replaces V2's mean-pooling head).

    Head comparison:
        V2: (B, N, D) --mean(dim=1)--> (B, D)     --Linear(D -> C)-->     (B, C)
        V3: (B, N, D) --flatten------> (B, N*D)   --Linear(N*D -> C)-->   (B, C)

    The flatten+FNN head has N times more input features feeding the final
    linear layer than the mean-pool head, so its parameter count (and
    overfitting risk) is substantially higher for the same encoder.
    """

    NUM_LAYERS = 2
    NUM_HEADS = 2

    def __init__(self, img_size=96, patch_size=16, in_chans=3, num_classes=37,
                 embed_dim=128, mlp_dim=256, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.embed_dim = embed_dim

        # positional embeddings sized for patch tokens only (no +1 for CLS)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # encoder unchanged from V2: 2 layers, 2 heads per layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=self.NUM_HEADS,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.NUM_LAYERS)

        self.norm = nn.LayerNorm(embed_dim)

        # NEW head: flatten all patch tokens into one vector, then ONE
        # linear layer straight to class logits (no hidden layer -- matches
        # the advisor's "1 layer FNN" instruction literally).
        flat_dim = self.num_patches * embed_dim
        self.head_dropout = nn.Dropout(dropout)
        self.head = nn.Linear(flat_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x, return_attn=False):
        B = x.shape[0]
        x = self.patch_embed(x)          # (B, N, D)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        x = self.encoder(x)              # (B, N, D)
        x = self.norm(x)                 # (B, N, D)

        flat = x.reshape(B, self.num_patches * self.embed_dim)  # (B, N*D)
        flat = self.head_dropout(flat)
        logits = self.head(flat)         # (B, num_classes)
        return logits


def count_v2_equivalent_params(img_size, patch_size, embed_dim, mlp_dim, num_classes):
    """Builds a throwaway V2 (2 layer / 2 head, MEAN-POOL head) model with
    the SAME hyperparameters just to report its parameter count alongside
    V3's, so the GUI log can show a direct, apples-to-apples V2-vs-V3
    comparison without you needing to run V2 separately. The encoder here
    is identical to V3's -- only the head differs.
    """
    patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
    num_patches = patch_embed.num_patches
    pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=embed_dim, nhead=2, dim_feedforward=mlp_dim,
        dropout=0.1, batch_first=True, activation="gelu",
    )
    encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
    norm = nn.LayerNorm(embed_dim)
    mean_pool_head = nn.Linear(embed_dim, num_classes)  # V2's small head

    total = 0
    for module in (patch_embed, encoder, norm, mean_pool_head):
        total += sum(p.numel() for p in module.parameters())
    total += pos_embed.numel()
    return total


# ---------------------------------------------------------------------------
# 3. Training / evaluation helpers
#    (training loop now also logs the train/val loss GAP for overfitting)
# ---------------------------------------------------------------------------

def run_training(model, train_loader, val_loader, epochs, lr, device, log_q,
                  stop_flag):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "loss_gap": []}

    for epoch in range(1, epochs + 1):
        if stop_flag["stop"]:
            log_q.put(("log", "Training stopped by user."))
            break

        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        val_loss, val_acc, _, _ = evaluate(model, val_loader, device, criterion)
        scheduler.step()

        loss_gap = val_loss - train_loss  # growing gap over epochs => overfitting signature

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["loss_gap"].append(loss_gap)

        log_q.put((
            "epoch",
            {
                "epoch": epoch,
                "epochs": epochs,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "loss_gap": loss_gap,
                "history": dict(history),
            },
        ))

    log_q.put(("done", history))


def evaluate(model, loader, device, criterion=None):
    model.eval()
    all_preds, all_labels = [], []
    running_loss, total = 0.0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            if criterion is not None:
                loss = criterion(logits, labels)
                running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            total += labels.size(0)

    acc = accuracy_score(all_labels, all_preds)
    avg_loss = running_loss / total if criterion is not None else 0.0
    return avg_loss, acc, all_labels, all_preds


# ---------------------------------------------------------------------------
# 4. Tkinter GUI
# ---------------------------------------------------------------------------

class ViTPetsApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ViT Cat/Dog Classifier — V3: Flatten + FNN Head (No CLS) — Oxford-IIIT Pet")
        self.geometry("1180x850")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # state
        self.classes = ["cat", "dog"]
        self.class_to_idx = {"cat": 0, "dog": 1}
        self.train_pairs = self.val_pairs = self.test_pairs = None
        self.train_loader = self.val_loader = self.test_loader = None
        self.model = None
        self.log_q = queue.Queue()
        self.stop_flag = {"stop": False}
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
                         "loss_gap": []}
        self.auto_run = False
        self.auto_eval_done = False

        self._build_layout()
        detected_dir = detect_dataset_dir(os.getcwd())
        self.path_var.set(detected_dir)
        self.after(150, self._poll_queue)
        self.after(250, self._auto_run_pipeline)

    # ---------------- layout ----------------
    def _build_layout(self):
        top = ttk.Frame(self, padding=8)
        top.pack(side="top", fill="x")

        # dataset path
        ttk.Label(top, text="Dataset images/ folder:").grid(row=0, column=0, sticky="w")
        self.path_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.path_var, width=55).grid(row=0, column=1, padx=4)
        ttk.Button(top, text="Browse", command=self._browse).grid(row=0, column=2, padx=4)

        # hyperparams
        hp = ttk.Frame(self, padding=(8, 0))
        hp.pack(side="top", fill="x")

        def labeled_entry(parent, label, default, col):
            ttk.Label(parent, text=label).grid(row=0, column=col * 2, sticky="e", padx=(10, 2))
            var = tk.StringVar(value=str(default))
            ttk.Entry(parent, textvariable=var, width=7).grid(row=0, column=col * 2 + 1)
            return var

        self.img_size_var = labeled_entry(hp, "Img size", 96, 0)
        self.patch_size_var = labeled_entry(hp, "Patch size", 16, 1)
        self.embed_dim_var = labeled_entry(hp, "Embed dim", 128, 2)
        self.mlp_dim_var = labeled_entry(hp, "MLP dim", 256, 3)
        self.batch_var = labeled_entry(hp, "Batch size", 32, 4)
        self.epochs_var = labeled_entry(hp, "Epochs", 15, 5)
        self.lr_var = labeled_entry(hp, "LR", "3e-4", 6)

        # buttons
        btns = ttk.Frame(self, padding=8)
        btns.pack(side="top", fill="x")
        ttk.Button(btns, text="1) Load & Split Data", command=self._load_data).pack(side="left", padx=4)
        self.train_btn = ttk.Button(btns, text="2) Train", command=self._start_training)
        self.train_btn.pack(side="left", padx=4)
        ttk.Button(btns, text="Stop Training", command=self._stop_training).pack(side="left", padx=4)
        ttk.Button(btns, text="3) Evaluate on Test Set", command=self._evaluate_test).pack(side="left", padx=4)
        ttk.Label(btns, text=f"Device: {self.device}").pack(side="right", padx=8)

        # main body: left = log + metrics text, right = plots (tabs)
        body = ttk.Frame(self)
        body.pack(side="top", fill="both", expand=True, padx=8, pady=6)

        left = ttk.Frame(body, width=380)
        left.pack(side="left", fill="both", padx=(0, 6))

        ttk.Label(left, text="Log / Metrics").pack(anchor="w")
        self.log_text = tk.Text(left, width=46, height=44, wrap="word")
        self.log_text.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(left, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)

        self.curve_tab = ttk.Frame(self.tabs)
        self.gap_tab = ttk.Frame(self.tabs)
        self.cm_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.curve_tab, text="Loss / Accuracy Curves")
        self.tabs.add(self.gap_tab, text="Train/Val Loss Gap")
        self.tabs.add(self.cm_tab, text="Confusion Matrix")

        # curves figure
        self.fig_curves, (self.ax_loss, self.ax_acc) = plt.subplots(1, 2, figsize=(9, 4))
        self.canvas_curves = FigureCanvasTkAgg(self.fig_curves, master=self.curve_tab)
        self.canvas_curves.get_tk_widget().pack(fill="both", expand=True)

        # overfitting-gap figure
        self.fig_gap, self.ax_gap = plt.subplots(figsize=(9, 4))
        self.canvas_gap = FigureCanvasTkAgg(self.fig_gap, master=self.gap_tab)
        self.canvas_gap.get_tk_widget().pack(fill="both", expand=True)

        # confusion matrix figure
        self.fig_cm, self.ax_cm = plt.subplots(figsize=(9, 8))
        self.canvas_cm = FigureCanvasTkAgg(self.fig_cm, master=self.cm_tab)
        self.canvas_cm.get_tk_widget().pack(fill="both", expand=True)

    # ---------------- helpers ----------------
    def _log(self, msg):
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")

    def _browse(self):
        d = filedialog.askdirectory()
        if d:
            self.path_var.set(d)

    # ---------------- step 1: load data ----------------
    def _load_data(self):
        try:
            images_dir = self.path_var.get().strip()
            if not images_dir or not os.path.isdir(images_dir):
                messagebox.showerror("Error", "Please choose a valid images/ folder.")
                return

            self._log(f"Scanning {images_dir} ...")
            samples, _, _ = parse_oxford_pets_folder(images_dir)
            binary_samples = [(path, breed_to_cat_dog(breed)) for path, breed in samples]
            self.classes = ["cat", "dog"]
            self.class_to_idx = {"cat": 0, "dog": 1}

            counts = Counter(label for _, label in binary_samples)
            self._log(f"Found {len(binary_samples)} images across 2 classes: {dict(counts)}")

            train_pairs, val_pairs, test_pairs = stratified_split(
                binary_samples, self.class_to_idx, train_frac=0.7, val_frac=0.15, test_frac=0.15
            )
            self.train_pairs, self.val_pairs, self.test_pairs = train_pairs, val_pairs, test_pairs
            self._log(f"Split -> train: {len(train_pairs)}, val: {len(val_pairs)}, "
                       f"test: {len(test_pairs)}")

            img_size = int(self.img_size_var.get())
            batch_size = int(self.batch_var.get())

            train_ds = PetsDataset(train_pairs, make_transforms(img_size, train=True))
            val_ds = PetsDataset(val_pairs, make_transforms(img_size, train=False))
            test_ds = PetsDataset(test_pairs, make_transforms(img_size, train=False))

            self.train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                            num_workers=0)
            self.val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                          num_workers=0)
            self.test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                           num_workers=0)

            self._log("Data ready. Binary cat/dog labels prepared.")
            if self.auto_run:
                self._log("Auto-run started: training will begin now.")
        except Exception as e:
            self._log("ERROR during data loading:\n" + traceback.format_exc())
            messagebox.showerror("Error loading data", str(e))

    # ---------------- step 2: train ----------------
    def _start_training(self):
        if self.train_loader is None:
            messagebox.showwarning("No data", "Load & split the data first (step 1).")
            return
        try:
            img_size = int(self.img_size_var.get())
            patch_size = int(self.patch_size_var.get())
            embed_dim = int(self.embed_dim_var.get())
            mlp_dim = int(self.mlp_dim_var.get())
            epochs = int(self.epochs_var.get())
            lr = float(self.lr_var.get())
        except ValueError:
            messagebox.showerror("Error", "Check your hyperparameter values.")
            return

        self.model = FlattenFNNViT(
            img_size=img_size, patch_size=patch_size, in_chans=3,
            num_classes=len(self.classes), embed_dim=embed_dim, mlp_dim=mlp_dim,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        v2_params = count_v2_equivalent_params(
            img_size, patch_size, embed_dim, mlp_dim, len(self.classes)
        )
        delta = n_params - v2_params
        pct = (delta / v2_params) * 100 if v2_params else 0.0
        num_patches = self.model.num_patches
        flat_dim = num_patches * embed_dim

        self._log(f"Model created: binary cat/dog ViT V3 (2 layers, 2 heads, no CLS, "
                   f"FLATTEN + single-linear head), {n_params:,} parameters.")
        self._log(f"  Flatten head input width: {num_patches} patches x {embed_dim} dims "
                   f"= {flat_dim:,} -> {len(self.classes)} classes.")
        self._log(f"  V2 equivalent (same encoder, MEAN-POOL head) at same hyperparams: "
                   f"{v2_params:,} parameters.")
        self._log(f"  V3 has {delta:,} more parameters than V2 ({pct:+.1f}%), almost "
                   f"entirely in the classification head. Watch the 'Train/Val Loss Gap' "
                   f"tab during training -- a widening gap is the overfitting signature "
                   f"this much bigger head is prone to.")
        self._log(f"Starting training for {epochs} epochs...")

        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
                         "loss_gap": []}
        self.stop_flag["stop"] = False
        self.train_btn.config(state="disabled")

        t = threading.Thread(
            target=run_training,
            args=(self.model, self.train_loader, self.val_loader, epochs, lr,
                  self.device, self.log_q, self.stop_flag),
            daemon=True,
        )
        t.start()

    def _stop_training(self):
        self.stop_flag["stop"] = True

    # ---------------- step 3: evaluate ----------------
    def _evaluate_test(self):
        if self.model is None:
            messagebox.showwarning("No model", "Train a model first (step 2).")
            return
        if self.test_loader is None:
            messagebox.showwarning("No data", "Load & split the data first (step 1).")
            return

        self._log("Evaluating on the held-out test set...")
        criterion = nn.CrossEntropyLoss()
        _, test_acc, y_true, y_pred = evaluate(self.model, self.test_loader, self.device,
                                                 criterion)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        report = classification_report(
            y_true, y_pred, target_names=self.classes, zero_division=0
        )

        self._log("=" * 44)
        self._log(f"TEST ACCURACY:        {test_acc:.4f}")
        self._log(f"TEST PRECISION (macro): {precision:.4f}")
        self._log(f"TEST RECALL (macro):    {recall:.4f}")
        self._log(f"TEST F1 (macro):        {f1:.4f}")
        if self.history["loss_gap"]:
            final_gap = self.history["loss_gap"][-1]
            first_gap = self.history["loss_gap"][0]
            self._log(f"Final train/val loss gap: {final_gap:+.4f} "
                       f"(was {first_gap:+.4f} at epoch 1)")
        self._log("=" * 44)
        self._log("Full classification report:\n" + report)

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(self.classes))))
        self._plot_confusion_matrix(cm)
        self.tabs.select(self.cm_tab)

    # ---------------- plotting ----------------
    def _plot_curves(self, history):
        self.ax_loss.clear()
        self.ax_acc.clear()

        epochs_range = range(1, len(history["train_loss"]) + 1)
        self.ax_loss.plot(epochs_range, history["train_loss"], label="Train Loss")
        self.ax_loss.plot(epochs_range, history["val_loss"], label="Val Loss")
        self.ax_loss.set_xlabel("Epoch")
        self.ax_loss.set_ylabel("Loss")
        self.ax_loss.set_title("Loss")
        self.ax_loss.legend()

        self.ax_acc.plot(epochs_range, history["train_acc"], label="Train Acc")
        self.ax_acc.plot(epochs_range, history["val_acc"], label="Val Acc")
        self.ax_acc.set_xlabel("Epoch")
        self.ax_acc.set_ylabel("Accuracy")
        self.ax_acc.set_title("Accuracy")
        self.ax_acc.legend()

        self.fig_curves.tight_layout()
        self.canvas_curves.draw()

        self.ax_gap.clear()
        self.ax_gap.axhline(0, color="gray", linewidth=0.8)
        self.ax_gap.plot(epochs_range, history["loss_gap"], label="Val Loss - Train Loss",
                          color="tab:red")
        self.ax_gap.set_xlabel("Epoch")
        self.ax_gap.set_ylabel("Loss Gap (Val - Train)")
        self.ax_gap.set_title("Overfitting Watch: Train/Val Loss Gap")
        self.ax_gap.legend()
        self.fig_gap.tight_layout()
        self.canvas_gap.draw()

    def _plot_confusion_matrix(self, cm):
        self.ax_cm.clear()
        im = self.ax_cm.imshow(cm, cmap="Blues")
        self.ax_cm.set_title("Confusion Matrix (Test Set)")
        self.ax_cm.set_xlabel("Predicted")
        self.ax_cm.set_ylabel("True")

        n = len(self.classes)
        step = max(1, n // 20)  # avoid unreadable overlap for many classes
        tick_positions = list(range(0, n, step))
        tick_labels = [self.classes[i] for i in tick_positions]
        self.ax_cm.set_xticks(tick_positions)
        self.ax_cm.set_xticklabels(tick_labels, rotation=90, fontsize=6)
        self.ax_cm.set_yticks(tick_positions)
        self.ax_cm.set_yticklabels(tick_labels, fontsize=6)

        self.fig_cm.colorbar(im, ax=self.ax_cm, fraction=0.046, pad=0.04)
        self.fig_cm.tight_layout()
        self.canvas_cm.draw()

    # ---------------- queue polling (main thread) ----------------
    def _auto_run_pipeline(self):
        if self.train_loader is not None:
            self._start_training()
            return
        self.auto_run = True
        self._load_data()
        if self.train_loader is not None:
            self._start_training()

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.log_q.get_nowait()
                if kind == "epoch":
                    d = payload
                    self._log(
                        f"Epoch {d['epoch']}/{d['epochs']} - "
                        f"train_loss: {d['train_loss']:.4f}, train_acc: {d['train_acc']:.4f}, "
                        f"val_loss: {d['val_loss']:.4f}, val_acc: {d['val_acc']:.4f}, "
                        f"loss_gap: {d['loss_gap']:+.4f}"
                    )
                    self.history = d["history"]
                    self._plot_curves(self.history)
                elif kind == "log":
                    self._log(payload)
                elif kind == "done":
                    self._log("Training finished.")
                    self.train_btn.config(state="normal")
                    if self.auto_run and not self.auto_eval_done:
                        self.auto_eval_done = True
                        self._evaluate_test()
        except queue.Empty:
            pass
        self.after(150, self._poll_queue)


if __name__ == "__main__":
    app = ViTPetsApp()
    app.mainloop()