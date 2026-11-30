"""Train the ordinary, fixed-mask, or KL-aligned D2 model on the frozen split."""
from pathlib import Path
import argparse, csv, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PACKAGE = Path(__file__).resolve().parents[3]
CODE = PACKAGE / "01_Common_Code" / "code"
sys.path.insert(0, str(CODE))
from dataset.dataset import CLASS_TO_IDX, breed_to_cat_dog, CachedPetsMaskDataset
from shared_models.phase1_model import two_head_baseline, two_head_masked

def triplets(ids, data_root):
    rows = []
    for stem in ids:
        image = next((p for p in (data_root / "images" / f"{stem}.jpg", data_root / "images" / f"{stem}.png") if p.is_file()), None)
        trimap = data_root / "trimaps" / f"{stem}.png"
        if image is None or not trimap.is_file():
            raise FileNotFoundError(f"Missing image/trimap for {stem}; set BTP_DATA_ROOT")
        breed = stem.rsplit("_", 1)[0]
        rows.append((str(image), CLASS_TO_IDX[breed_to_cat_dog(breed)], str(trimap)))
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("baseline", "fixed", "kl"), required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lambda-kl", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    data_root = Path(os.environ.get("BTP_DATA_ROOT", PACKAGE.parent))
    split = json.loads((PACKAGE / "10_Reproducibility" / "split_ids.json").read_text(encoding="utf-8-sig"))
    train_ds = CachedPetsMaskDataset(triplets(split["train"], data_root), 96, 16, train=True)
    val_ds = CachedPetsMaskDataset(triplets(split["validation"], data_root), 96, 16, train=False)
    generator = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
    model = two_head_baseline() if a.model == "baseline" else two_head_masked()
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(a).copy()
    config["output_dir"] = str(a.output_dir)
    best, history = -1.0, []
    for epoch in range(1, a.epochs + 1):
        model.train(); loss_sum = correct = seen = 0
        for x, _, mask, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if a.model == "baseline":
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            elif a.model == "kl":
                logits = model(x, mask=mask, return_attn=True)[0]
                attn = torch.stack(model.layer_attention_maps, dim=1)
                target, learned = attn[:, :, 2:3].detach(), attn[:, :, :2]
                kl = (target * (target.clamp_min(1e-8).log() - learned.clamp_min(1e-8).log())).sum(-1).mean()
                loss = F.cross_entropy(logits, y) + a.lambda_kl * kl
            else:
                logits = model(x, mask=mask)
                loss = F.cross_entropy(logits, y)
            loss.backward(); optimizer.step()
            n = len(y); loss_sum += float(loss.detach()) * n; correct += int((logits.argmax(1) == y).sum()); seen += n
        scheduler.step()
        model.eval(); vcorrect = vseen = 0
        with torch.no_grad():
            for x, _, mask, y in val_loader:
                if a.model == "baseline": logits = model(x)
                else: logits = model(x, mask=torch.full_like(mask, 1.0 / mask.shape[1]))
                vcorrect += int((logits.argmax(1) == y).sum()); vseen += len(y)
        row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1), "train_accuracy": correct / max(seen, 1), "validation_accuracy": vcorrect / max(vseen, 1)}
        history.append(row)
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "config": config}, a.output_dir / f"epoch_{epoch:02d}.pt")
        if row["validation_accuracy"] > best:
            best = row["validation_accuracy"]
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "validation_accuracy": best, "config": config}, a.output_dir / "best_validation.pt")
        print(json.dumps(row), flush=True)
    torch.save({"epoch": a.epochs, "model_state_dict": model.state_dict(), "config": config}, a.output_dir / "final_epoch.pt")
    (a.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

if __name__ == "__main__": main()
