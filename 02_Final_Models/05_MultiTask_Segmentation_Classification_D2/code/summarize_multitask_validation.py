"""Recheck validation segmentation for the selected multi-task checkpoint."""
from pathlib import Path
import json, os, sys
import torch
from torch.utils.data import DataLoader
PACKAGE = Path(__file__).resolve().parents[3]
COMMON = PACKAGE / "01_Common_Code" / "code"
MODEL_CODE = PACKAGE / "02_Final_Models" / "05_MultiTask_Segmentation_Classification_D2" / "code"
sys.path[:0] = [str(COMMON), str(MODEL_CODE)]
from train_d2_experiment import Pets
from shared_models.research_models import multitask_d2

def main():
    split = json.loads((PACKAGE / "10_Reproducibility" / "split_ids.json").read_text(encoding="utf-8-sig"))
    loader = DataLoader(Pets(split["validation"], False, False), batch_size=64, shuffle=False, num_workers=0)
    checkpoint = PACKAGE / "02_Final_Models" / "05_MultiTask_Segmentation_Classification_D2" / "results" / "checkpoints" / "multitask_lam1_seed42_best_validation.pt"
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = multitask_d2().eval()
    model.load_state_dict(data.get("model_state_dict", data), strict=True)
    inter = union = 0
    with torch.inference_mode():
        for x, _, trimap, _ in loader:
            _, logits = model(x)
            pred = logits.sigmoid() >= 0.5
            truth = trimap[:, None] == 1
            inter += int((pred & truth).sum())
            union += int((pred | truth).sum())
    output = {"checkpoint": str(checkpoint.relative_to(PACKAGE)), "split": "validation", "foreground_iou": inter / union if union else 0.0}
    target = PACKAGE / "02_Final_Models" / "05_MultiTask_Segmentation_Classification_D2" / "results" / "evaluation" / "segmentation" / "validation_recheck.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output))

if __name__ == "__main__":
    main()
