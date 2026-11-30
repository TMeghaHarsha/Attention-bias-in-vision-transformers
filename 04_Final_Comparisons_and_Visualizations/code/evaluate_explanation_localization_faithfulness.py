"""Localization and insertion/deletion evaluation on the five frozen qualitative IDs.

The fixed-five subset is reported explicitly; it is not a full-test localization estimate.
Perturbations replace 16x16 patches with zero in normalized RGB space. Random-order
baselines average three deterministic random permutations per example/method/target.
"""
from pathlib import Path
import csv,json,sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));torch.set_num_threads(4)
from phase1.masking.model import two_head_baseline,two_head_masked
from results.next_research_phase.models.research_models import multitask_d2,salient_guided_d2,attention_bias_d2
OUT=ROOT/"results/next_research_phase/evaluation";LOC=OUT/"localization";FAITH=OUT/"faithfulness"
LOC.mkdir(parents=True,exist_ok=True);FAITH.mkdir(parents=True,exist_ok=True)
SAMPLES=json.loads((ROOT/"results/next_research_phase/qualitative_comparisons/five_test_sample_ids.json").read_text())["ids"]
norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
spec={
 "ordinary":(two_head_baseline,"experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt",False),
 "kl040":(two_head_masked,"results/experiment_G_lambda_final_confirmation_20261029_01/checkpoints/lambda_0p40_seed45/best_validation.pt",False),
 "multitask_lambda1":(multitask_d2,"results/next_research_phase/checkpoints/multitask_vit/multitask_lam1_seed42/best_validation.pt",False),
 "sm_guided_adaptation":(salient_guided_d2,"results/next_research_phase/checkpoints/sm_vit/sm_guided_adaptation_seed42/best_validation.pt",True),
 "attention_bias_beta0p5":(attention_bias_d2,"results/next_research_phase/checkpoints/mask_attention_bias_vit/attention_bias_beta0p5_both_seed42/best_validation.pt",True),
}
def load_input(stem,need_sal):
 p=ROOT/"images"/f"{stem}.jpg"
 if not p.exists():p=ROOT/"images"/f"{stem}.png"
 im=Image.open(p).convert("RGB").resize((96,96),Image.Resampling.BILINEAR)
 x=norm(transforms.ToTensor()(im)).unsqueeze(0)
 trim=np.asarray(Image.open(ROOT/"trimaps"/f"{stem}.png").resize((96,96),Image.Resampling.NEAREST))
 sal=None
 if need_sal:
  with np.load(ROOT/"results/next_research_phase/saliency_maps/cache"/f"{stem}.npz") as z:sal=torch.from_numpy(np.asarray(z["normalized"],dtype=np.float32)).unsqueeze(0)
 return x,trim,sal
def logits(model,key,x,sal):
 if key=="ordinary":r=model(x)
 elif key=="kl040":r=model(x,mask=torch.full((len(x),36),1/36))
 elif key=="multitask_lambda1":r=model(x)
 else:r=model(x,saliency=sal)
 return r[0] if isinstance(r,tuple) else r
def map_metrics(m,trim):
 valid=trim!=3;gt=trim==1;binary=(m>=.5)&valid
 tp=np.logical_and(binary,gt).sum();fp=np.logical_and(binary,trim==2).sum();fn=np.logical_and(~binary,np.logical_and(gt,valid)).sum()
 union=tp+fp+fn;den=2*tp+fp+fn
 total=float(np.asarray(m)[valid].sum())
 return {"foreground_iou":float(tp/union) if union else 1.,"dice":float(2*tp/den) if den else 1.,
  "pointing_accuracy":float(gt[np.unravel_index(np.asarray(m).argmax(),m.shape)]),
  "far":float(fp/(tp+fp)) if tp+fp else 0.,"background_attribution_ratio":float(np.asarray(m)[trim==2].sum()/total) if total else 0.,
  "foreground_coverage":float((binary&gt).sum()/gt.sum()) if gt.sum() else 0.}
def attn_map(model,key,x,sal,which="post"):
 with torch.no_grad():
  if key=="ordinary":model(x,return_attn=True)
  elif key=="kl040":model(x,mask=torch.full((1,36),1/36),return_attn=True)
  elif key=="multitask_lambda1":model(x,return_aux=True)
  else:model(x,saliency=sal,return_aux=True)
 maps=(model.pre_bias_attention_maps if which=="pre" else model.post_bias_attention_maps) if key=="attention_bias_beta0p5" else model.layer_attention_maps
 if not maps:return None
 vec=np.stack([a[0].detach().cpu().numpy().mean(axis=(0,1)) for a in maps]).mean(axis=0)
 grid=torch.from_numpy(vec.astype(np.float32)).reshape(1,1,6,6)
 resized=F.interpolate(grid,size=(96,96),mode="bilinear",align_corners=False)[0,0].numpy()
 lo,hi=resized.min(),resized.max()
 return (resized-lo)/(hi-lo) if hi>lo else np.zeros_like(resized)
def auc(y):return float(np.trapezoid(np.asarray(y),dx=1/(len(y)-1)))
def curve_probs(model,key,images,sal,target):
 vals=[]
 with torch.inference_mode():
  for i in range(0,len(images),8):
   xb=torch.stack(images[i:i+8])
   sb=sal.expand(len(xb),-1,-1) if sal is not None else None
   vals.extend(logits(model,key,xb,sb).softmax(1)[:,target].cpu().numpy().tolist())
 return np.asarray(vals)

locrows=[];faithrows=[];curverows=[]
for key,(factory,rel,need_sal) in spec.items():
 model=factory().eval();ck=torch.load(ROOT/rel,map_location="cpu",weights_only=False);model.load_state_dict(ck.get("model_state_dict",ck),strict=True)
 for stem in SAMPLES:
  x,trim,sal=load_input(stem,need_sal)
  pre=attn_map(model,key,x,sal,"pre") if key=="attention_bias_beta0p5" else None
  att=attn_map(model,key,x,sal,"post")
  if att is not None:locrows.append({"model":key,"image_id":stem,"source":"attention_post_bias" if key=="attention_bias_beta0p5" else "attention_mean_layers_heads","target":"class_agnostic",**map_metrics(att,trim)})
  if pre is not None:locrows.append({"model":key,"image_id":stem,"source":"attention_pre_bias","target":"class_agnostic",**map_metrics(pre,trim)})
  for method in ("ss_gradcam","hirescam"):
   for target,cls in ((0,"Cat"),(1,"Dog")):
    p=ROOT/f"results/next_research_phase/explanations/attribution_arrays/{key}_{stem}_{method}_{'cat' if target==0 else 'dog'}.npz"
    with np.load(p) as z:m=np.asarray(z["normalized"][0,0],dtype=np.float32)
    locrows.append({"model":key,"image_id":stem,"source":method,"target":cls,**map_metrics(m,trim)})
    # Rank 6x6 patches by average normalized attribution and evaluate both target classes.
    patch=m.reshape(6,16,6,16).mean(axis=(1,3)).reshape(-1);order=np.argsort(-patch)
    orig=x[0];zero=torch.zeros_like(orig);ins=[];dele=[]
    for k in range(37):
     a=zero.clone();d=orig.clone()
     for idx in order[:k]:
      row,col=divmod(int(idx),6);sl=(slice(None),slice(row*16,(row+1)*16),slice(col*16,(col+1)*16));a[sl]=orig[sl];d[sl]=0
     ins.append(a);dele.append(d)
    ip=curve_probs(model,key,ins,sal,target);dp=curve_probs(model,key,dele,sal,target)
    rand_i=[];rand_d=[];rng=np.random.default_rng(42)
    for rep in range(3):
     ro=rng.permutation(36);ri=[];rd=[]
     for k in range(37):
      a=zero.clone();d=orig.clone()
      for idx in ro[:k]:
       row,col=divmod(int(idx),6);sl=(slice(None),slice(row*16,(row+1)*16),slice(col*16,(col+1)*16));a[sl]=orig[sl];d[sl]=0
      ri.append(a);rd.append(d)
     rand_i.append(curve_probs(model,key,ri,sal,target));rand_d.append(curve_probs(model,key,rd,sal,target))
    ri=np.mean(rand_i,axis=0);rd=np.mean(rand_d,axis=0)
    fa={"model":key,"image_id":stem,"method":method,"target":cls,"insertion_auc":auc(ip),"deletion_auc":auc(dp),"insertion_deletion_difference":auc(ip)-auc(dp),"random_insertion_auc":auc(ri),"random_deletion_auc":auc(rd),"random_replicates":3,"baseline":"zero in normalized RGB input","steps":36}
    faithrows.append(fa)
    for step,(a,d,ar,dr) in enumerate(zip(ip,dp,ri,rd)):
     curverows.append({"model":key,"image_id":stem,"method":method,"target":cls,"step":step,"fraction":step/36,"insertion_probability":a,"deletion_probability":d,"random_insertion_probability":ar,"random_deletion_probability":dr})
with (LOC/"fixed_five_localization_metrics.csv").open("w",newline="",encoding="utf-8") as f:
 w=csv.DictWriter(f,fieldnames=locrows[0].keys());w.writeheader();w.writerows(locrows)
with (FAITH/"fixed_five_faithfulness_metrics.csv").open("w",newline="",encoding="utf-8") as f:
 w=csv.DictWriter(f,fieldnames=faithrows[0].keys());w.writeheader();w.writerows(faithrows)
with (FAITH/"fixed_five_faithfulness_curves.csv").open("w",newline="",encoding="utf-8") as f:
 w=csv.DictWriter(f,fieldnames=curverows[0].keys());w.writeheader();w.writerows(curverows)
print(json.dumps({"localization_rows":len(locrows),"faithfulness_curves":len(faithrows),"curve_points":len(curverows)}))
