import os
import io
import json
import glob
import queue
import threading
import traceback
import random
import datetime
from collections import Counter

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a couple of Pet-dataset jpgs are truncated

import torch
import torch.nn as nn
import torch.nn.functional as F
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


# 1. Dataset parsing + splitting 

def parse_oxford_pets_folder(images_dir):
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

    # Support both the official archive layout
    #   <dataset>/images + <dataset>/annotations/trimaps
    # and the compact project layout
    #   <dataset>/images + <dataset>/trimaps.
    mask_dirs = []
    seen_mask_dirs = set()
    for start_dir in [images_dir, *candidate_dirs]:
        root = os.path.abspath(start_dir)
        for _ in range(3):
            for relative_dir in ("trimaps", os.path.join("annotations", "trimaps")):
                candidate = os.path.join(root, relative_dir)
                normalized = os.path.normcase(os.path.abspath(candidate))
                if normalized not in seen_mask_dirs:
                    seen_mask_dirs.add(normalized)
                    mask_dirs.append(candidate)
            parent = os.path.dirname(root)
            if parent == root:
                break
            root = parent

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
            
            mask_fname = stem + ".png"
            mask_path = next(
                (os.path.join(mask_dir, mask_fname)
                 for mask_dir in mask_dirs
                 if os.path.isfile(os.path.join(mask_dir, mask_fname))),
                None,
            )
            
            samples.append((full_path, breed, mask_path))

    if not samples:
        raise ValueError(
            f"No valid images found in {images_dir}. Expected files like "
            f"'Abyssinian_1.jpg'. Point this at the raw Oxford-IIIT Pet "
            f"'images' folder or its parent directory."
        )

    classes = sorted({breed for _, breed, _ in samples})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    return samples, classes, class_to_idx


def stratified_split(samples, class_to_idx, train_frac=0.7, val_frac=0.15,
                      test_frac=0.15, seed=42):
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    labels = [class_to_idx[s[1]] for s in samples]

    train_samples, rest_samples, train_labels, rest_labels = train_test_split(
        samples, labels, train_size=train_frac, stratify=labels, random_state=seed
    )
    rel_val = val_frac / (val_frac + test_frac)
    val_samples, test_samples, val_labels, test_labels = train_test_split(
        rest_samples, rest_labels, train_size=rel_val, stratify=rest_labels,
        random_state=seed
    )
    return (
        [(s[0], class_to_idx[s[1]], s[2]) for s in train_samples],
        [(s[0], class_to_idx[s[1]], s[2]) for s in val_samples],
        [(s[0], class_to_idx[s[1]], s[2]) for s in test_samples],
    )


class PetsDataset(Dataset):
    def __init__(self, triplets, transform):
        self.triplets = triplets
        self.transform = transform

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        path, label, mask_path = self.triplets[idx]
        try:
            img = Image.open(path).convert("RGB")
            if mask_path and os.path.exists(mask_path):
                mask_img = Image.open(mask_path)
                mask_arr = np.array(mask_img)
                # 1=foreground, 2=background, 3=border. Treat 1 as foreground.
                binary_mask = (mask_arr == 1).astype(np.float32)
                mask = Image.fromarray(binary_mask)
            else:
                # Images-only dataset: use a neutral, uniform attention mask.
                mask = Image.new("F", img.size, color=1.0)
        except Exception:
            # corrupt file safety net: return a black image and empty mask
            img = Image.new("RGB", (224, 224))
            mask = Image.new("F", (224, 224))
        
        img, mask_tensor = self.transform(img, mask)
        return img, label, mask_tensor


class JointTransform:
    def __init__(self, img_size, patch_size, train=True):
        self.img_size = img_size
        self.patch_grid = img_size // patch_size
        self.train = train
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __call__(self, img, mask):
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        # Resize mask to patch grid directly
        mask = mask.resize((self.patch_grid, self.patch_grid), Image.NEAREST)
        
        if self.train:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            img = transforms.ColorJitter(0.1, 0.1, 0.1)(img)
            
        img_tensor = transforms.ToTensor()(img)
        img_tensor = self.norm(img_tensor)
        
        mask_tensor = torch.from_numpy(np.array(mask)).float()
        mask_tensor = mask_tensor.flatten() # Shape: (N,)
        
        # Normalize the mask so it sums to 1 (probability distribution over patches)
        mask_sum = mask_tensor.sum()
        if mask_sum > 0:
            mask_tensor = mask_tensor / mask_sum
        else:
            mask_tensor = torch.ones_like(mask_tensor) / mask_tensor.numel()
            
        return img_tensor, mask_tensor


def make_transforms(img_size, patch_size, train=True):
    return JointTransform(img_size, patch_size, train)



# 2. ViT model: 2 encoder layers, 2 heads NEW flatten+FNN head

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


class DualHeadAttention(nn.Module):
    def __init__(self, embed_dim, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // 2
        assert self.head_dim * 2 == embed_dim, "embed_dim must be divisible by 2"

        # --- HEAD 1 (Cheat Sheet) Projections ---
        # Only the Value (V) projection is needed. Q and K are bypassed since 
        # the attention weights are explicitly provided by the dataset mask.
        self.v_proj_h1 = nn.Linear(embed_dim, self.head_dim)
        # This projection remains trainable: the mask supplies spatial priors,
        # while the values should still learn useful pet features.

        # --- HEAD 2 (Collaborative) Projections ---
        # Fully trainable standard attention
        self.q_proj_h2 = nn.Linear(embed_dim, self.head_dim)
        self.k_proj_h2 = nn.Linear(embed_dim, self.head_dim)
        self.v_proj_h2 = nn.Linear(embed_dim, self.head_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, mask=None, return_attn=False):
        B, N, C = x.shape
        
        # --- HEAD 1 FORWARD ---
        v1 = self.v_proj_h1(x)  # (B, N, head_dim)
        if mask is not None:
            # Expand the 1D patch mask to an (N, N) attention matrix
            attn1 = mask.unsqueeze(1).expand(B, N, N)
        else:
            # Fallback if no mask is provided
            attn1 = torch.ones(B, N, N, device=x.device) / N
            
        out1 = attn1 @ v1  # (B, N, head_dim)

        # --- HEAD 2 FORWARD ---
        q2 = self.q_proj_h2(x)
        k2 = self.k_proj_h2(x)
        v2 = self.v_proj_h2(x)
        
        attn2_logits = (q2 @ k2.transpose(-2, -1)) * self.scale
        attn2 = F.softmax(attn2_logits, dim=-1)  # (B, N, N)
        out2 = attn2 @ v2  # (B, N, head_dim)
        
        # --- CONCATENATE HEADS ---
        out = torch.cat([out1, out2], dim=-1)  # (B, N, embed_dim)
        out = self.out_proj(out)
        out = self.dropout(out)
        
        if return_attn:
            # Stack attentions to shape (B, 2, N, N)
            return out, torch.stack([attn1, attn2], dim=1)
        return out, None


class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, dim_feedforward=256, dropout=0.1):
        super().__init__()
        # Replace nn.MultiheadAttention with our DualHeadAttention
        self.self_attn = DualHeadAttention(d_model, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.gelu

    def forward(self, src, mask=None, return_attn=False):
        src2, attn_weights = self.self_attn(src, mask=mask, return_attn=return_attn)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        
        if return_attn:
            return src, attn_weights
        return src, None


class FlattenFNNViT(nn.Module):
    NUM_LAYERS = 2
    NUM_HEADS = 2

    def __init__(self, img_size=96, patch_size=16, in_chans=3, num_classes=37,
                 embed_dim=128, mlp_dim=256, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.embed_dim = embed_dim

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList([
            CustomTransformerEncoderLayer(
                d_model=embed_dim,
                dim_feedforward=mlp_dim,
                dropout=dropout
            ) for _ in range(self.NUM_LAYERS)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        flat_dim = self.num_patches * embed_dim
        self.head_dropout = nn.Dropout(0.3)
        self.head = nn.Linear(flat_dim, num_classes)

        self.gradcam_activation = None

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x, mask=None, return_attn=False):
        B = x.shape[0]
        x = self.patch_embed(x)          # (B, N, D)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        last_attn_weights = None
        for layer in self.encoder_layers:
            # Pass the mask sequentially through the encoders
            x, last_attn_weights = layer(x, mask=mask, return_attn=return_attn)

        x = self.norm(x)                 # (B, N, D)

        self.gradcam_activation = x
        if x.requires_grad:
            x.retain_grad()

        flat = x.reshape(B, self.num_patches * self.embed_dim)  # (B, N*D)
        flat = self.head_dropout(flat)
        logits = self.head(flat)         # (B, num_classes)
        
        if return_attn:
            return logits, last_attn_weights
        return logits


# 3. Training / evaluation helpers

def run_training(model, train_loader, val_loader, epochs, lr, mask_loss_weight,
                 device, log_q, stop_flag):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "train_loss": [], "train_cls_loss": [], "train_mask_loss": [], "train_acc": [],
        "val_loss": [], "val_cls_loss": [], "val_mask_loss": [], "val_acc": [],
        "val_deployment_acc": [], "loss_gap": [],
    }

    for epoch in range(1, epochs + 1):
        if stop_flag["stop"]:
            log_q.put(("log", "Training stopped by user."))
            break

        model.train()
        running_loss, running_cls_loss, running_mask_loss, correct, total = 0.0, 0.0, 0.0, 0, 0
        for imgs, labels, masks in train_loader:
            imgs, labels, masks = imgs.to(device), labels.to(device), masks.to(device)
            optimizer.zero_grad()
            
            # Pass the dataset mask to the model for Head 1
            logits, attn_weights = model(imgs, mask=masks, return_attn=True)
            cls_loss = criterion(logits, labels)
            
            # Extract Head 2's attention (index 1) and synchronize it with the dataset masks.
            # Head 1 gives every query row the SAME distribution (the mask itself), so to make
            # Head 2 truly collaborate we push every one of its query rows toward that same
            # mask, not just the query-averaged attention. This is what makes Head 2 learn to
            # "output high weights for the exact same important patches" the mask highlights.
            head2_attn = attn_weights[:, 1, :, :]  # (B, N, N)
            mask_expanded = masks.unsqueeze(1).expand_as(head2_attn)  # (B, N, N)
            mask_loss = F.mse_loss(head2_attn, mask_expanded)
            
            loss = cls_loss + mask_loss_weight * mask_loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            running_cls_loss += cls_loss.item() * imgs.size(0)
            running_mask_loss += mask_loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_cls_loss = running_cls_loss / total
        train_mask_loss = running_mask_loss / total
        train_acc = correct / total

        # Use real masks here so train/validation loss and the overfitting gap
        # represent the same training objective.  Deployment accuracy is logged
        # separately under the intended uniform-mask test-time condition.
        val_loss, val_acc, _, _, val_cls_loss, val_mask_loss = evaluate(
            model, val_loader, device, criterion, use_uniform_mask=False,
            mask_loss_weight=mask_loss_weight,
        )
        _, val_deployment_acc, _, _, _, _ = evaluate(
            model, val_loader, device, use_uniform_mask=True,
            mask_loss_weight=mask_loss_weight,
        )
        scheduler.step()

        loss_gap = val_loss - train_loss
        history["train_loss"].append(train_loss)
        history["train_cls_loss"].append(train_cls_loss)
        history["train_mask_loss"].append(train_mask_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_cls_loss"].append(val_cls_loss)
        history["val_mask_loss"].append(val_mask_loss)
        history["val_acc"].append(val_acc)
        history["val_deployment_acc"].append(val_deployment_acc)
        history["loss_gap"].append(loss_gap)

        log_q.put(("epoch", {"epoch": epoch, "epochs": epochs, "train_loss": train_loss, 
                             "train_cls_loss": train_cls_loss, "train_mask_loss": train_mask_loss,
                             "train_acc": train_acc, "val_loss": val_loss,
                             "val_cls_loss": val_cls_loss, "val_mask_loss": val_mask_loss,
                             "val_acc": val_acc, "val_deployment_acc": val_deployment_acc,
                             "loss_gap": loss_gap, "history": dict(history)}))

    log_q.put(("done", history))


def evaluate(model, loader, device, criterion=None, use_uniform_mask=True,
             mask_loss_weight=1.0):
    model.eval()
    all_preds, all_labels = [], []
    running_loss, running_cls_loss, running_mask_loss, total = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for imgs, labels, masks in loader:
            imgs, labels, masks = imgs.to(device), labels.to(device), masks.to(device)
            
            model_mask = (torch.ones_like(masks) / masks.size(1)
                          if use_uniform_mask else masks)
            logits, attn_weights = model(imgs, mask=model_mask, return_attn=True)
            
            if criterion is not None:
                cls_loss = criterion(logits, labels)
                head2_attn = attn_weights[:, 1, :, :]
                mask_expanded = masks.unsqueeze(1).expand_as(head2_attn)
                mask_loss = F.mse_loss(head2_attn, mask_expanded)
                loss = cls_loss + mask_loss_weight * mask_loss
                running_loss += loss.item() * imgs.size(0)
                running_cls_loss += cls_loss.item() * imgs.size(0)
                running_mask_loss += mask_loss.item() * imgs.size(0)
                
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            total += labels.size(0)

    acc = accuracy_score(all_labels, all_preds)
    avg_loss = running_loss / total if criterion is not None else 0.0
    avg_cls_loss = running_cls_loss / total if criterion is not None else 0.0
    avg_mask_loss = running_mask_loss / total if criterion is not None else 0.0
    return avg_loss, acc, all_labels, all_preds, avg_cls_loss, avg_mask_loss


def generate_gradcam(model, image, target_class_idx, device):
    model.eval()
    model.zero_grad()
    
    image = image.to(device)
    image.requires_grad_()
    
    # Generate the testing condition array of ones
    num_patches = model.num_patches
    ones_mask = torch.ones((1, num_patches), device=device) / num_patches
    
    logits = model(image, mask=ones_mask)
    target_score = logits[0, target_class_idx]
    
    target_score.backward()
    
    activation = model.gradcam_activation
    gradient = activation.grad
    
    cam = (activation * gradient).sum(dim=2)  # (1, num_patches)
    cam = F.relu(cam)
    
    import math
    grid_size = int(math.sqrt(cam.shape[1]))
    cam = cam.reshape(1, 1, grid_size, grid_size)
    
    cam_min, cam_max = cam.min(), cam.max()
    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
        
    cam_resized = F.interpolate(cam, size=(image.shape[2], image.shape[3]), mode='bilinear', align_corners=False)
    heatmap = cam_resized[0, 0].detach().cpu().numpy()
    
    predicted_class_idx = logits.argmax(dim=1).item()
    return heatmap, predicted_class_idx


# ---------------------------------------------------------------------------
# 4. Tkinter GUI
# ---------------------------------------------------------------------------

class ViTPetsApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ViT Cat/Dog Classifier — Dual-Head V2 — Oxford-IIIT Pet")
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
        self.history = {"train_loss": [], "train_cls_loss": [], "train_mask_loss": [],
                        "train_acc": [], "val_loss": [], "val_cls_loss": [],
                        "val_mask_loss": [], "val_acc": [], "val_deployment_acc": [],
                        "loss_gap": []}
        self.auto_run = False
        self.auto_eval_done = False
        # Fixed set of test images used for every Grad-CAM comparison run. Chosen
        # deterministically (sorted by path) from the test split, which itself is
        # reproducible (fixed random_state in stratified_split) — so a "baseline"
        # run and this "dual-head" run land on the exact same images as long as
        # they're pointed at the same dataset folder.
        self.compare_image_paths = []
        self.results_dir = os.path.join(os.getcwd(), "results")
        os.makedirs(self.results_dir, exist_ok=True)

        self._build_layout()
        self._set_training_ui(False)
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
        self.browse_btn = ttk.Button(top, text="Browse", command=self._browse)
        self.browse_btn.grid(row=0, column=2, padx=4)

        ttk.Label(top, text="Run label:").grid(row=0, column=3, sticky="e", padx=(12, 2))
        self.run_label_var = tk.StringVar(value="dual_head")
        ttk.Entry(top, textvariable=self.run_label_var, width=16).grid(row=0, column=4)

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
        self.batch_var = labeled_entry(hp, "Batch size", 64, 4)
        self.epochs_var = labeled_entry(hp, "Epochs", 10, 5)
        self.lr_var = labeled_entry(hp, "LR", "1e-4", 6)
        self.mask_weight_var = labeled_entry(hp, "Mask loss wt", "1.0", 7)

        # buttons
        btns = ttk.Frame(self, padding=8)
        btns.pack(side="top", fill="x")
        self.load_btn = ttk.Button(btns, text="1) Load & Split Data", command=self._load_data)
        self.load_btn.pack(side="left", padx=4)
        self.train_btn = ttk.Button(btns, text="2) Train", command=self._start_training)
        self.train_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(btns, text="Stop Training", command=self._stop_training)
        self.stop_btn.pack(side="left", padx=4)
        self.eval_btn = ttk.Button(btns, text="3) Evaluate on Test Set", command=self._evaluate_test)
        self.eval_btn.pack(side="left", padx=4)
        self.gradcam_btn = ttk.Button(btns, text="4) Generate Grad-CAM", command=self._generate_gradcam_ui)
        self.gradcam_btn.pack(side="left", padx=4)
        self.save_btn = ttk.Button(btns, text="5) Save Run for Comparison", command=self._save_run_artifacts)
        self.save_btn.pack(side="left", padx=4)
        self.compare_btn = ttk.Button(btns, text="6) Compare vs Baseline", command=self._compare_with_baseline)
        self.compare_btn.pack(side="left", padx=4)
        ttk.Label(btns, text=f"Device: {self.device}").pack(side="right", padx=8)

        # main body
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
        self.compare_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.curve_tab, text="Loss / Accuracy Curves")
        self.tabs.add(self.gap_tab, text="Train/Val Loss Gap")
        self.tabs.add(self.cm_tab, text="Confusion Matrix")
        self.tabs.add(self.compare_tab, text="Baseline Comparison")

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

        # baseline-vs-new comparison figure (populated by _compare_with_baseline)
        self.fig_compare = plt.figure(figsize=(9, 10))
        self.canvas_compare = FigureCanvasTkAgg(self.fig_compare, master=self.compare_tab)
        self.canvas_compare.get_tk_widget().pack(fill="both", expand=True)

    # ---------------- helpers ----------------
    def _log(self, msg):
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")

    def _browse(self):
        d = filedialog.askdirectory()
        if d:
            self.path_var.set(d)

    def _set_training_ui(self, is_training):
        """Avoid reading model parameters while the worker thread updates them."""
        state = "disabled" if is_training else "normal"
        for button in (self.browse_btn, self.load_btn, self.train_btn, self.eval_btn,
                       self.gradcam_btn, self.save_btn, self.compare_btn):
            button.config(state=state)
        self.stop_btn.config(state="normal" if is_training else "disabled")

    # ---------------- step 1: load data ----------------
    def _load_data(self):
        try:
            images_dir = self.path_var.get().strip()
            if not images_dir or not os.path.isdir(images_dir):
                messagebox.showerror("Error", "Please choose a valid images/ folder.")
                return

            self._log(f"Scanning {images_dir} ...")
            samples, _, _ = parse_oxford_pets_folder(images_dir)
            mask_count = sum(mask_path is not None for _, _, mask_path in samples)
            if mask_count != len(samples):
                raise ValueError(
                    f"Found trimaps for {mask_count}/{len(samples)} images. Dual-head training "
                    "requires a trimap for every image; expected either annotations/trimaps "
                    "(official layout) or trimaps beside images/."
                )
            binary_samples = [(path, breed_to_cat_dog(breed), mask_path) for path, breed, mask_path in samples]
            self.classes = ["cat", "dog"]
            self.class_to_idx = {"cat": 0, "dog": 1}

            counts = Counter(label for _, label, _ in binary_samples)
            self._log(f"Found {len(binary_samples)} images across 2 classes: {dict(counts)}")
            self._log(f"Verified matched segmentation trimaps: {mask_count}/{len(samples)}")

            train_pairs, val_pairs, test_pairs = stratified_split(
                binary_samples, self.class_to_idx, train_frac=0.7, val_frac=0.15, test_frac=0.15
            )
            self.train_pairs, self.val_pairs, self.test_pairs = train_pairs, val_pairs, test_pairs
            self._log(f"Split -> train: {len(train_pairs)}, val: {len(val_pairs)}, "
                       f"test: {len(test_pairs)}")

            img_size = int(self.img_size_var.get())
            batch_size = int(self.batch_var.get())
            patch_size = int(self.patch_size_var.get())

            train_ds = PetsDataset(train_pairs, make_transforms(img_size, patch_size, train=True))
            val_ds = PetsDataset(val_pairs, make_transforms(img_size, patch_size, train=False))
            test_ds = PetsDataset(test_pairs, make_transforms(img_size, patch_size, train=False))

            self.train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                            num_workers=0)
            self.val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                          num_workers=0)
            self.test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                           num_workers=0)

            n_compare = min(5, len(test_pairs))
            self.compare_image_paths = [p for p, _, _ in sorted(test_pairs, key=lambda t: t[0])[:n_compare]]
            self._log(f"Pinned {len(self.compare_image_paths)} test images for baseline comparisons "
                      f"(same images every run, as long as the dataset folder is unchanged).")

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
            mask_loss_weight = float(self.mask_weight_var.get())
            if mask_loss_weight < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Check your hyperparameter values.")
            return

        self.model = FlattenFNNViT(
            img_size=img_size, patch_size=patch_size, in_chans=3,
            num_classes=len(self.classes), embed_dim=embed_dim, mlp_dim=mlp_dim,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        num_patches = self.model.num_patches
        flat_dim = num_patches * embed_dim

        self._log(f"Model created: Dual-Head Architecture, {n_params:,} parameters.")
        self._log(f"Starting training for {epochs} epochs (mask-loss weight: {mask_loss_weight:g})...")

        self.history = {"train_loss": [], "train_cls_loss": [], "train_mask_loss": [],
                        "train_acc": [], "val_loss": [], "val_cls_loss": [],
                        "val_mask_loss": [], "val_acc": [], "val_deployment_acc": [],
                        "loss_gap": []}
        self.stop_flag["stop"] = False
        self._set_training_ui(True)

        t = threading.Thread(
            target=run_training,
            args=(self.model, self.train_loader, self.val_loader, epochs, lr, mask_loss_weight,
                  self.device, self.log_q, self.stop_flag),
            daemon=True,
        )
        t.start()

    def _stop_training(self):
        self.stop_flag["stop"] = True

    def _gradcam_for_path(self, file_path, img_size, patch_size):
        """Run the (ones-mask) test-time Grad-CAM pipeline on a single image path.
        Pure computation, no plotting/UI — reused by the single-image button,
        the 'save run' snapshot, and the baseline comparison view."""
        orig_img = Image.open(file_path).convert("RGB")

        transform = make_transforms(img_size, patch_size=patch_size, train=False)
        img_tensor, _ = transform(orig_img, Image.new("F", (img_size, img_size)))
        img_tensor = img_tensor.unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            num_patches = self.model.num_patches
            ones_mask = torch.ones((1, num_patches), device=self.device) / num_patches
            logits = self.model(img_tensor.to(self.device), mask=ones_mask)
            pred_idx = logits.argmax(dim=1).item()

        heatmap, _ = generate_gradcam(self.model, img_tensor, pred_idx, self.device)
        orig_arr = np.array(orig_img.resize((img_size, img_size)))
        return heatmap, pred_idx, orig_arr

    def _generate_gradcam_ui(self):
        if self.model is None:
            messagebox.showwarning("No model", "Train a model first.")
            return

        file_path = filedialog.askopenfilename(
            title="Select Image for Grad-CAM",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
        )
        if not file_path:
            return

        try:
            img_size = int(self.img_size_var.get())
            patch_size = int(self.patch_size_var.get())
            heatmap, pred_idx, orig_arr = self._gradcam_for_path(file_path, img_size, patch_size)
            pred_class_name = self.classes[pred_idx]

            cmap = matplotlib.colormaps['jet'] if hasattr(matplotlib, 'colormaps') else matplotlib.cm.get_cmap('jet')
            heatmap_colored = (cmap(heatmap)[..., :3] * 255.0).astype(np.uint8)
            overlay = (0.5 * orig_arr + 0.5 * heatmap_colored).astype(np.uint8)

            top = tk.Toplevel(self)
            top.title(f"Grad-CAM - Pred: {pred_class_name}")

            fig, axs = plt.subplots(1, 3, figsize=(12, 4))
            axs[0].imshow(orig_arr)
            axs[0].set_title("Original Image")
            axs[0].axis("off")

            axs[1].imshow(heatmap, cmap='jet')
            axs[1].set_title("Grad-CAM Heatmap")
            axs[1].axis("off")

            axs[2].imshow(overlay)
            axs[2].set_title("Overlay")
            axs[2].axis("off")

            canvas = FigureCanvasTkAgg(fig, master=top)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas.draw()

            self._log(f"Generated Grad-CAM for {os.path.basename(file_path)} (Pred: {pred_class_name})")

        except Exception as e:
            self._log("ERROR during Grad-CAM:\n" + traceback.format_exc())
            messagebox.showerror("Error", str(e))

    # ---------------- step 5/6: baseline comparison ----------------
    def _save_run_artifacts(self):
        """Save this run's test metrics + Grad-CAM heatmaps for the pinned comparison
        images, so a later run (e.g. this week's dual-head model, or last week's
        single-head baseline) can be compared against it via _compare_with_baseline."""
        if self.model is None:
            messagebox.showwarning("No model", "Train a model first.")
            return
        if not self.compare_image_paths:
            messagebox.showwarning("No data", "Load & split the data first (step 1).")
            return

        try:
            img_size = int(self.img_size_var.get())
            patch_size = int(self.patch_size_var.get())

            # Test-set metrics, computed the same way _evaluate_test does.
            criterion = nn.CrossEntropyLoss()
            test_loss, test_acc, y_true, y_pred, _, _ = evaluate(
                self.model, self.test_loader, self.device, criterion,
                use_uniform_mask=True, mask_loss_weight=float(self.mask_weight_var.get()),
            )
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )

            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = os.path.join(self.results_dir, f"run_{ts}")
            os.makedirs(run_dir, exist_ok=True)

            per_image = {}
            for path in self.compare_image_paths:
                heatmap, pred_idx, _ = self._gradcam_for_path(path, img_size, patch_size)
                key = os.path.basename(path)
                np.save(os.path.join(run_dir, f"{key}.heatmap.npy"), heatmap)
                per_image[key] = {"source_path": path, "pred_idx": pred_idx,
                                   "pred_class": self.classes[pred_idx]}

            metrics = {
                "label": self.run_label_var.get().strip() or "unlabeled_run",
                "timestamp": ts,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "precision_macro": precision,
                "recall_macro": recall,
                "f1_macro": f1,
                "history": self.history,
                "compare_images": per_image,
            }
            with open(os.path.join(run_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)

            self._log(f"Saved run artifacts to {run_dir} "
                      f"(label='{metrics['label']}', test_acc={test_acc:.4f}). "
                      f"Use this folder as the baseline (or new) side in step 6.")
        except Exception as e:
            self._log("ERROR saving run artifacts:\n" + traceback.format_exc())
            messagebox.showerror("Error", str(e))

    def _compare_with_baseline(self):
        """Load a previously saved run (e.g. last week's single-head baseline) and lay
        its Grad-CAM heatmaps + metrics side by side with this run's, for the exact
        same pinned test images."""
        if self.model is None:
            messagebox.showwarning("No model", "Train a model first.")
            return
        if not self.compare_image_paths:
            messagebox.showwarning("No data", "Load & split the data first (step 1).")
            return

        baseline_dir = filedialog.askdirectory(
            title="Select a folder saved earlier via 'Save Run for Comparison' (the baseline run)"
        )
        if not baseline_dir:
            return

        try:
            with open(os.path.join(baseline_dir, "metrics.json")) as f:
                baseline_metrics = json.load(f)

            img_size = int(self.img_size_var.get())
            patch_size = int(self.patch_size_var.get())

            criterion = nn.CrossEntropyLoss()
            new_loss, new_acc, y_true, y_pred, _, _ = evaluate(
                self.model, self.test_loader, self.device, criterion,
                use_uniform_mask=True, mask_loss_weight=float(self.mask_weight_var.get()),
            )
            new_precision, new_recall, new_f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )

            self._log("=" * 44)
            self._log(f"BASELINE ('{baseline_metrics.get('label', 'baseline')}') vs NEW (this run)")
            self._log(f"  test_acc:   {baseline_metrics['test_acc']:.4f}  ->  {new_acc:.4f}")
            self._log(f"  test_loss:  {baseline_metrics['test_loss']:.4f}  ->  {new_loss:.4f}")
            self._log(f"  precision:  {baseline_metrics['precision_macro']:.4f}  ->  {new_precision:.4f}")
            self._log(f"  recall:     {baseline_metrics['recall_macro']:.4f}  ->  {new_recall:.4f}")
            self._log(f"  f1 (macro): {baseline_metrics['f1_macro']:.4f}  ->  {new_f1:.4f}")
            self._log("=" * 44)

            self.fig_compare.clear()
            n = len(self.compare_image_paths)
            axes = self.fig_compare.subplots(n, 3)
            if n == 1:
                axes = axes.reshape(1, 3)

            for row, path in enumerate(self.compare_image_paths):
                key = os.path.basename(path)
                new_heatmap, new_pred, orig_arr = self._gradcam_for_path(path, img_size, patch_size)

                base_hm_path = os.path.join(baseline_dir, f"{key}.heatmap.npy")
                base_heatmap = np.load(base_hm_path) if os.path.exists(base_hm_path) else None

                axes[row, 0].imshow(orig_arr)
                axes[row, 0].set_title(key, fontsize=8)
                axes[row, 0].axis("off")

                if base_heatmap is not None:
                    axes[row, 1].imshow(base_heatmap, cmap="jet")
                else:
                    axes[row, 1].text(0.5, 0.5, "no saved\nheatmap", ha="center", va="center")
                axes[row, 1].set_title("Baseline Grad-CAM", fontsize=8)
                axes[row, 1].axis("off")

                axes[row, 2].imshow(new_heatmap, cmap="jet")
                axes[row, 2].set_title("New (Dual-Head) Grad-CAM", fontsize=8)
                axes[row, 2].axis("off")

            self.fig_compare.tight_layout()
            self.canvas_compare.draw()
            self.tabs.select(self.compare_tab)

        except FileNotFoundError:
            messagebox.showerror(
                "Error",
                "That folder doesn't have a metrics.json — pick a folder created by "
                "'Save Run for Comparison'."
            )
        except Exception as e:
            self._log("ERROR during comparison:\n" + traceback.format_exc())
            messagebox.showerror("Error", str(e))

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
        _, test_acc, y_true, y_pred, _, _ = evaluate(
            self.model, self.test_loader, self.device, criterion,
            use_uniform_mask=True, mask_loss_weight=float(self.mask_weight_var.get()),
        )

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
        self.ax_loss.plot(epochs_range, history["train_loss"], label="Train total loss")
        self.ax_loss.plot(epochs_range, history["val_loss"], label="Val total loss (real masks)")
        self.ax_loss.set_xlabel("Epoch")
        self.ax_loss.set_ylabel("Loss")
        self.ax_loss.set_title("Loss")
        self.ax_loss.legend()

        self.ax_acc.plot(epochs_range, history["train_acc"], label="Train acc (real masks)")
        self.ax_acc.plot(epochs_range, history["val_acc"], label="Val acc (real masks)")
        self.ax_acc.plot(epochs_range, history["val_deployment_acc"], linestyle="--",
                         label="Val acc (uniform test mask)")
        self.ax_acc.set_xlabel("Epoch")
        self.ax_acc.set_ylabel("Accuracy")
        self.ax_acc.set_title("Accuracy")
        self.ax_acc.legend()

        self.fig_curves.tight_layout()
        self.canvas_curves.draw()

        self.ax_gap.clear()
        self.ax_gap.axhline(0, color="gray", linewidth=0.8)
        self.ax_gap.plot(epochs_range, history["loss_gap"], label="Masked val loss - train loss",
                          color="tab:red")
        self.ax_gap.set_xlabel("Epoch")
        self.ax_gap.set_ylabel("Loss Gap")
        self.ax_gap.set_title("Overfitting Watch: Matched-Condition Loss Gap")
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
        step = max(1, n // 20)  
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
                        f"train_total: {d['train_loss']:.4f} (cls: {d['train_cls_loss']:.4f}, "
                        f"mask: {d['train_mask_loss']:.6f}), train_acc: {d['train_acc']:.4f}, "
                        f"val_total: {d['val_loss']:.4f} (cls: {d['val_cls_loss']:.4f}, "
                        f"mask: {d['val_mask_loss']:.6f}), val_acc(masked): {d['val_acc']:.4f}, "
                        f"val_acc(uniform): {d['val_deployment_acc']:.4f}, "
                        f"loss_gap: {d['loss_gap']:+.4f}"
                    )
                    self.history = d["history"]
                    self._plot_curves(self.history)
                elif kind == "log":
                    self._log(payload)
                elif kind == "done":
                    self._log("Training finished.")
                    self._set_training_ui(False)
                    if self.auto_run and not self.auto_eval_done:
                        self.auto_eval_done = True
                        self._evaluate_test()
        except queue.Empty:
            pass
        self.after(150, self._poll_queue)


if __name__ == "__main__":
    app = ViTPetsApp()
    app.mainloop()
