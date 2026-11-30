"""Evaluate one final D2 classifier on the frozen test IDs."""
from pathlib import Path
import argparse, csv, json, os, sys
import torch
from torch.utils.data import DataLoader
PACKAGE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PACKAGE/"01_Common_Code"/"code"))
from dataset.dataset import CLASS_TO_IDX,breed_to_cat_dog,CachedPetsMaskDataset
from shared_models.phase1_model import two_head_baseline,two_head_masked

def triplets(ids,root):
 rows=[]
 for stem in ids:
  image=next((p for p in (root/"images"/f"{stem}.jpg",root/"images"/f"{stem}.png") if p.is_file()),None); mask=root/"trimaps"/f"{stem}.png"
  if image is None or not mask.is_file(): raise FileNotFoundError(f"Missing image/trimap for {stem}; set BTP_DATA_ROOT")
  rows.append((str(image),CLASS_TO_IDX[breed_to_cat_dog(stem.rsplit("_",1)[0])],str(mask)))
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument("--model",choices=("baseline","fixed","kl"),required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
 root=Path(os.environ.get("BTP_DATA_ROOT",PACKAGE.parent));ids=json.loads((PACKAGE/"10_Reproducibility"/"split_ids.json").read_text(encoding="utf-8-sig"))["test"]
 data=CachedPetsMaskDataset(triplets(ids,root),96,16,train=False);loader=DataLoader(data,batch_size=64,shuffle=False,num_workers=0)
 model=two_head_baseline() if a.model=="baseline" else two_head_masked();ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True);model.load_state_dict(ck.get("model_state_dict",ck),strict=True);model.eval()
 rows=[]
 with torch.inference_mode():
  for x,_,mask,y in loader:
   logits=model(x) if a.model=="baseline" else model(x,mask=torch.full_like(mask,1.0/mask.shape[1]));pred=logits.argmax(1)
   rows.extend({"true_label":int(t),"predicted_label":int(pr),"correct":bool(t==pr)} for t,pr in zip(y.tolist(),pred.tolist()))
 acc=sum(r["correct"] for r in rows)/len(rows);a.output_dir.mkdir(parents=True,exist_ok=True)
 with (a.output_dir/"test_predictions.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 (a.output_dir/"test_metrics.json").write_text(json.dumps({"model":a.model,"test_n":len(rows),"accuracy":acc,"checkpoint":str(a.checkpoint)},indent=2),encoding="utf-8");print(f"test_n={len(rows)} accuracy={acc:.6f}")
if __name__=="__main__":main()
