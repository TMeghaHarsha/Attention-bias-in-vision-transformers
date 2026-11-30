"""Compile machine-readable comparison tables from completed experiment outputs."""
from pathlib import Path
import csv,json,statistics
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/"results/next_research_phase"
def readcsv(p):return list(csv.DictReader(p.open(encoding="utf-8-sig")))
def writecsv(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with p.open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k,"N/A") for k in fields} for r in rows)
def fnum(v):
 try:return float(v)
 except:return "N/A"

metrics=readcsv(BASE/"evaluation/classification/test_metrics.csv")
pred=readcsv(BASE/"evaluation/classification/test_predictions.csv")
class_rows=[]
for r in metrics:
 class_rows.append({"model":r["model"],"checkpoint_epoch":r["checkpoint_epoch"],"test_n":r["test_n"],**{k:r[k] for k in ("accuracy","balanced_accuracy","macro_precision","macro_recall","macro_f1","weighted_f1","cat_precision","cat_recall","cat_f1","dog_precision","dog_recall","dog_f1","roc_auc","pr_auc","mcc","brier_score","ece_15_bins","confusion_matrix")}})
writecsv(BASE/"comparison_tables/classification.csv",class_rows)

seg_rows=[]
for p in sorted((BASE/"evaluation/segmentation").glob("*_validation_segmentation.json")):
 d=json.loads(p.read_text());seg_rows.append({"run":d["run"],"split":"validation","epoch":d["epoch"],**{k:d[k] for k in ("validation_foreground_iou","validation_background_iou","validation_mean_iou","validation_foreground_dice","validation_precision","validation_recall","validation_pixel_accuracy","boundary_excluded","threshold")}})
for r in metrics:
 if r.get("foreground_iou") not in (None,"N/A",""):
  seg_rows.append({"run":r["model"],"split":"test","epoch":r["checkpoint_epoch"],**{k:r[k] for k in ("foreground_iou","background_iou","mean_iou","foreground_dice","segmentation_precision","segmentation_recall","pixel_accuracy")}})
writecsv(BASE/"comparison_tables/segmentation.csv",seg_rows)

loc=readcsv(BASE/"evaluation/localization/fixed_five_localization_metrics.csv")
groups={}
for r in loc:groups.setdefault((r["model"],r["source"],r["target"]),[]).append(r)
loc_summary=[]
for (m,s,t),rs in groups.items():
 row={"model":m,"source":s,"target":t,"sample_n":len(rs),"split":"fixed five test examples"}
 for field in ("foreground_iou","dice","pointing_accuracy","far","background_attribution_ratio","foreground_coverage"):
  vals=[float(x[field]) for x in rs];row[field+"_mean"]=statistics.mean(vals);row[field+"_sample_sd"]=statistics.stdev(vals) if len(vals)>1 else "N/A"
 loc_summary.append(row)
writecsv(BASE/"comparison_tables/localisation.csv",loc_summary)

faith=readcsv(BASE/"evaluation/faithfulness/fixed_five_faithfulness_metrics.csv")
groups={}
for r in faith:groups.setdefault((r["model"],r["method"],r["target"]),[]).append(r)
faith_summary=[]
for (m,method,target),rs in groups.items():
 row={"model":m,"method":method,"target":target,"sample_n":len(rs),"split":"fixed five test examples","protocol":"normalized-RGB zero baseline; patch order by attribution; 3 random orders"}
 for field in ("insertion_auc","deletion_auc","insertion_deletion_difference","random_insertion_auc","random_deletion_auc"):
  vals=[float(x[field]) for x in rs];row[field+"_mean"]=statistics.mean(vals);row[field+"_sample_sd"]=statistics.stdev(vals) if len(vals)>1 else "N/A"
 faith_summary.append(row)
writecsv(BASE/"comparison_tables/faithfulness.csv",faith_summary)

configs={}
for p in (BASE/"training/configurations").glob("*.json"):
 try:configs[p.stem]=json.loads(p.read_text())
 except:pass
latency=readcsv(BASE/"evaluation/computational_cost/batch1_model_latency.csv")
lat_by={r["model"]:r for r in latency}
cost=json.loads((BASE/"evaluation/computational_cost/benchmark_summary.json").read_text())
comp=[]
model_map={
 "Ordinary D2 ViT":"ordinary",
 "KL alignment D2 lambda=0.40":"kl040",
 "Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)":"multitask_lambda1",
 "SM-ViT-inspired D2 adaptation":"sm_guided_adaptation",
 "Additive saliency attention-bias D2 beta=0.5 both layers":"attention_bias_beta0p5",
}
byname={r["model"]:r for r in metrics}
for display,key in model_map.items():
 r=byname.get(display,{})
 pars=r.get("parameters","N/A")
 cfgname={"multitask_lambda1":"multitask_lam1_seed42","sm_guided_adaptation":"sm_guided_adaptation_seed42","attention_bias_beta0p5":"attention_bias_beta0p5_both_seed42"}.get(key)
 cfg=configs.get(cfgname,{})
 out={"model":display,"architecture":"custom D2 ViT + CNN head","training_seeds":"42 (single seed)","parameter_count":pars,
  "accuracy":r.get("accuracy","N/A"),"balanced_accuracy":r.get("balanced_accuracy","N/A"),"macro_f1":r.get("macro_f1","N/A"),
  "cat_precision":r.get("cat_precision","N/A"),"cat_recall":r.get("cat_recall","N/A"),"cat_f1":r.get("cat_f1","N/A"),"dog_precision":r.get("dog_precision","N/A"),"dog_recall":r.get("dog_recall","N/A"),"dog_f1":r.get("dog_f1","N/A"),"roc_auc":r.get("roc_auc","N/A"),"pr_auc":r.get("pr_auc","N/A"),"mcc":r.get("mcc","N/A"),
  "foreground_iou":r.get("foreground_iou","N/A"),"foreground_dice":r.get("foreground_dice","N/A"),
  "attention_iou_fixed5":"N/A","ss_gradcam_iou_fixed5":"N/A","hirescam_iou_fixed5":"N/A","pointing_accuracy_fixed5":"N/A","far_fixed5":"N/A","coverage_fixed5":"N/A","insertion_auc_fixed5":"N/A","deletion_auc_fixed5":"N/A",
  "training_seconds":cfg.get("training_seconds","N/A"),"batched32_inference_ms_per_image":r.get("inference_ms_per_image","N/A"),"saliency_detector_overhead":"N/A","ss_gradcam_time":"see explanation_runtime_test_samples.csv","hirescam_time":"see explanation_runtime_test_samples.csv"}
 out["batch1_inference_ms_mean"]=lat_by.get(key,{}).get("batch1_ms_mean","N/A")
 out["batch1_inference_ms_sample_sd"]=lat_by.get(key,{}).get("batch1_ms_sample_sd","N/A")
 out["saliency_detector_overhead_ms_mean"]=cost["u2net_forward_320_ms_mean"] if key in ("sm_guided_adaptation","attention_bias_beta0p5") else "N/A"
 for method in ("ss_gradcam","hirescam"):
  v=cost["explanation_ms_by_model_method"].get(key,{}).get(method,{})
  out[method+"_ms_mean"]=v.get("mean","N/A");out[method+"_ms_sample_sd"]=v.get("sample_sd","N/A")
 # Only class-agnostic attention is available; attribution averages both target classes.
 lmap={x["source"]:x for x in loc_summary if x["model"]==key}
 for field,source in (("attention_iou_fixed5","attention_post_bias" if key=="attention_bias_beta0p5" else "attention_mean_layers_heads"),("ss_gradcam_iou_fixed5","ss_gradcam"),("hirescam_iou_fixed5","hirescam")):
  cand=[x for x in loc_summary if x["model"]==key and x["source"]==source]
  if cand:out[field]=statistics.mean(float(x["foreground_iou_mean"]) for x in cand)
 cand=[x for x in loc_summary if x["model"]==key and x["target"]!="class_agnostic"]
 if cand:
  out["pointing_accuracy_fixed5"]=statistics.mean(float(x["pointing_accuracy_mean"]) for x in cand);out["far_fixed5"]=statistics.mean(float(x["far_mean"]) for x in cand);out["coverage_fixed5"]=statistics.mean(float(x["foreground_coverage_mean"]) for x in cand)
 frows=[x for x in faith_summary if x["model"]==key]
 if frows:
  out["insertion_auc_fixed5"]=statistics.mean(float(x["insertion_auc_mean"]) for x in frows);out["deletion_auc_fixed5"]=statistics.mean(float(x["deletion_auc_mean"]) for x in frows)
 comp.append(out)
# Keep historical entries' documented provenance and values intact.
hist=readcsv(BASE/"comparison_tables/master_comparison.csv")[:2]
for r in hist:
 r["attention_iou_fixed5"]="N/A";r["ss_gradcam_iou_fixed5"]="N/A";r["hirescam_iou_fixed5"]="N/A"
 r["insertion_auc_fixed5"]="N/A";r["deletion_auc_fixed5"]="N/A"
writecsv(BASE/"comparison_tables/master_comparison.csv",hist+comp)

# Metric-level ablation table, with the pilot reused and never retrained.
abl=[]
for r in seg_rows:
 if r["split"]=="validation":abl.append({"ablation":"multi-task lambda sweep","setting":r["run"],"validation_foreground_iou":r.get("validation_foreground_iou","N/A"),"validation_mean_iou":r.get("validation_mean_iou","N/A"),"note":"seed 42; validation only; historical .5 pilot preserved"})
writecsv(BASE/"comparison_tables/ablations.csv",abl)
costrows=[]
for r in comp:costrows.append({"model":r["model"],"parameters":r["parameter_count"],"training_seconds":r["training_seconds"],"batch1_inference_ms_mean":r["batch1_inference_ms_mean"],"batch1_inference_ms_sample_sd":r["batch1_inference_ms_sample_sd"],"batched32_inference_ms_per_image":r["batched32_inference_ms_per_image"],"u2net_overhead_ms_mean":r["saliency_detector_overhead_ms_mean"],"ss_gradcam_ms_mean":r["ss_gradcam_ms_mean"],"hirescam_ms_mean":r["hirescam_ms_mean"],"device":"CPU"})
for r in hist:
 costrows.append({"model":r["model"],"parameters":r.get("parameters","N/A"),"training_seconds":"N/A","batch1_inference_ms_mean":"N/A","batch1_inference_ms_sample_sd":"N/A","batched32_inference_ms_per_image":"N/A","u2net_overhead_ms_mean":"N/A","ss_gradcam_ms_mean":"N/A","hirescam_ms_mean":"N/A","device":"historical result; latency not measured in this phase"})
writecsv(BASE/"comparison_tables/complexity.csv",costrows)
print("Compiled classification, segmentation, fixed-five localization/faithfulness, ablation, complexity, and master tables.")
