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
    ]:
        if os.path.isdir(path):
            candidates.append(path)
    for candidate in candidates:
        if any(fname.lower().endswith((".jpg", ".jpeg", ".png")) for fname in os.listdir(candidate)):
            return candidate
    return candidates[0] if candidates else base


# ---------------------------------------------------------------------------
# 1. Dataset parsing + splitting
# ---------------------------------------------------------------------------

def parse_oxford_pets_folder(images_dir):
    """Scan the raw images/ folder and infer (path, breed_name) pairs.

    Oxford-IIIT Pet filenames look like:
        Abyssinian_100.jpg          -> breed = "Abyssinian"
        yorkshire_terrier_142.jpg   -> breed = "yorkshire_terrier"
    i.e. everything before the final "_<digits>" is the breed name.

    The selected directory may be the project root or the directory containing
    the image files directly.
    """
    valid_ext = (".jpg", ".jpeg", ".png")

    candidate_dirs = []
    seen = set()

    for folder in [images_dir, os.path.join(images_dir, "images")]:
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
            f"'images' folder or its project root directory."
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
# 2. ViT model: 1 encoder layer, 1 attention head
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=96, patch_size=16, in_chans=3, embed_dim=128):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size,
                               stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class SingleLayerViT(nn.Module):
    """A ViT with exactly ONE transformer encoder layer and ONE attention head."""

    def __init__(self, img_size=96, patch_size=16, in_chans=3, num_classes=37,
                 embed_dim=128, mlp_dim=256, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=1,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                       # (B, N, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        x = torch.cat((cls_tokens, x), dim=1)          # (B, N+1, D)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        x = self.encoder(x)                            # (B, N+1, D)
        cls_out = self.norm(x[:, 0])                    # (B, D)
        logits = self.head(cls_out)                     # (B, num_classes)
        return logits


# ---------------------------------------------------------------------------
# 3. Training / evaluation helpers (run on a background thread from the GUI)
# ---------------------------------------------------------------------------

def run_training(model, train_loader, val_loader, epochs, lr, device, log_q,
                  stop_flag):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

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

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        log_q.put((
            "epoch",
            {
                "epoch": epoch,
                "epochs": epochs,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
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
        self.title("ViT Cat/Dog Classifier — Oxford-IIIT Pet Dataset")
        self.geometry("1180x820")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # state
        self.classes = ["cat", "dog"]
        self.class_to_idx = {"cat": 0, "dog": 1}
        self.train_pairs = self.val_pairs = self.test_pairs = None
        self.train_loader = self.val_loader = self.test_loader = None
        self.model = None
        self.log_q = queue.Queue()
        self.stop_flag = {"stop": False}
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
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
        self.log_text = tk.Text(left, width=46, height=42, wrap="word")
        self.log_text.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(left, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)

        self.curve_tab = ttk.Frame(self.tabs)
        self.cm_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.curve_tab, text="Loss / Accuracy Curves")
        self.tabs.add(self.cm_tab, text="Confusion Matrix")

        # curves figure
        self.fig_curves, (self.ax_loss, self.ax_acc) = plt.subplots(1, 2, figsize=(9, 4))
        self.canvas_curves = FigureCanvasTkAgg(self.fig_curves, master=self.curve_tab)
        self.canvas_curves.get_tk_widget().pack(fill="both", expand=True)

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

        self.model = SingleLayerViT(
            img_size=img_size, patch_size=patch_size, in_chans=3,
            num_classes=len(self.classes), embed_dim=embed_dim, mlp_dim=mlp_dim,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        self._log(f"Model created: binary cat/dog ViT, {n_params:,} parameters.")
        self._log(f"Starting training for {epochs} epochs...")

        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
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

    def _plot_confusion_matrix(self, cm):
        self.ax_cm.clear()
        im = self.ax_cm.imshow(cm, cmap="Blues")
        self.ax_cm.set_title("Confusion Matrix (Test Set)")
        self.ax_cm.set_xlabel("Predicted")
        self.ax_cm.set_ylabel("True")

        n = len(self.classes)
        step = max(1, n // 20)  # avoid unreadable overlap for 37 classes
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
                        f"val_loss: {d['val_loss']:.4f}, val_acc: {d['val_acc']:.4f}"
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