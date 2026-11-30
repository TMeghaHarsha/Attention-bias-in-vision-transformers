"""Paired class-stratified image bootstrap for the frozen held-out test set."""
from pathlib import Path
import csv, json
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
src=ROOT/"results/next_research_phase/evaluation/classification/test_predictions.csv"
rows=list(csv.DictReader(src.open(encoding="utf-8-sig")))
by={}
for r in rows:by.setdefault(r["model"],{})[r["image_id"]]=r
ids=json.loads((ROOT/"experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json").read_text(encoding="utf-8-sig"))["test"]
base_name="Ordinary D2 ViT";models=list(by)
labels=np.array([int(by[base_name][i]["true_label"]) for i in ids])
cat=np.flatnonzero(labels==0);dog=np.flatnonzero(labels==1)
def preds(model):return np.array([int(by[model][i]["predicted_label"]) for i in ids])
P={m:preds(m) for m in models}
names=["accuracy","macro_f1","cat_recall","dog_recall"]
rng=np.random.default_rng(42042);B=5000
boot={m:np.empty((B,4)) for m in models};diff={m:np.empty((B,4)) for m in models if m!=base_name}
cat_draw=rng.choice(cat,size=(B,len(cat)),replace=True);dog_draw=rng.choice(dog,size=(B,len(dog)),replace=True)
for m in models:
 pc=P[m][cat_draw];pd=P[m][dog_draw]
 tp_cat=(pc==0).sum(axis=1);fp_cat=(pd==0).sum(axis=1);tp_dog=(pd==1).sum(axis=1);fp_dog=(pc==1).sum(axis=1)
 fn_cat=len(cat)-tp_cat;fn_dog=len(dog)-tp_dog
 f1_cat=2*tp_cat/np.maximum(1,2*tp_cat+fp_cat+fn_cat)
 f1_dog=2*tp_dog/np.maximum(1,2*tp_dog+fp_dog+fn_dog)
 boot[m]=np.column_stack(((tp_cat+tp_dog)/(len(cat)+len(dog)),(f1_cat+f1_dog)/2,tp_cat/len(cat),tp_dog/len(dog)))
for m in diff:diff[m]=boot[m]-boot[base_name]
out=ROOT/"results/next_research_phase/evaluation/statistics";out.mkdir(parents=True,exist_ok=True)
summary=[];point_by={}
for m in models:
 pc=P[m][cat];pd=P[m][dog];tp_cat=(pc==0).sum();fp_cat=(pd==0).sum();tp_dog=(pd==1).sum();fp_dog=(pc==1).sum();fn_cat=len(cat)-tp_cat;fn_dog=len(dog)-tp_dog
 point=np.array([(tp_cat+tp_dog)/len(labels),(2*tp_cat/(2*tp_cat+fp_cat+fn_cat)+2*tp_dog/(2*tp_dog+fp_dog+fn_dog))/2,tp_cat/len(cat),tp_dog/len(dog)])
 point_by[m]=point
 for j,n in enumerate(names):
  summary.append({"comparison":m,"metric":n,"point_estimate":point[j],"ci95_low":np.percentile(boot[m][:,j],2.5),"ci95_high":np.percentile(boot[m][:,j],97.5),"bootstrap_replicates":B,"sampling":"paired, class-stratified image bootstrap"})
  if m!=base_name:
   bp=P[base_name][cat];bd=P[base_name][dog];btpc=(bp==0).sum();bfpc=(bd==0).sum();btpd=(bd==1).sum();bfpd=(bp==1).sum();bfnc=len(cat)-btpc;bfnd=len(dog)-btpd
   baseline=np.array([(btpc+btpd)/len(labels),(2*btpc/(2*btpc+bfpc+bfnc)+2*btpd/(2*btpd+bfpd+bfnd))/2,btpc/len(cat),btpd/len(dog)])
   summary.append({"comparison":f"{m} minus {base_name}","metric":n,"point_estimate":point[j]-baseline[j],"ci95_low":np.percentile(diff[m][:,j],2.5),"ci95_high":np.percentile(diff[m][:,j],97.5),"bootstrap_replicates":B,"sampling":"paired, class-stratified image bootstrap"})
for left,right in [("SM-ViT-inspired D2 adaptation","KL alignment D2 lambda=0.40"),("Additive saliency attention-bias D2 beta=0.5 both layers","KL alignment D2 lambda=0.40"),("Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)","KL alignment D2 lambda=0.40")]:
 d=boot[left]-boot[right]
 for j,n in enumerate(names):summary.append({"comparison":f"{left} minus {right}","metric":n,"point_estimate":point_by[left][j]-point_by[right][j],"ci95_low":np.percentile(d[:,j],2.5),"ci95_high":np.percentile(d[:,j],97.5),"bootstrap_replicates":B,"sampling":"paired, class-stratified image bootstrap"})
with (out/"paired_bootstrap_test_metrics.csv").open("w",newline="",encoding="utf-8") as f:
 w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
print(f"Wrote paired class-stratified 95% bootstrap intervals ({B} draws) for {len(models)} models.")
