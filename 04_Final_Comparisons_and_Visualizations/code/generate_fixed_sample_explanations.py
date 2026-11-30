"""Generate fixed-ID SS-Grad-CAM/HiResCAM panels and transformer attention maps."""
from pathlib import Path
import csv, json, sys, time
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"experiment_C_explainability_comparison/src"))
from phase1.masking.model import two_head_baseline,two_head_masked
from results.next_research_phase.models.research_models import multitask_d2,salient_guided_d2,attention_bias_d2
from explainers import ss_gradcam,hirescam

torch.set_num_threads(4)
OUT=ROOT/"results/next_research_phase/explanations";OUT.mkdir(parents=True,exist_ok=True)
PANEL=OUT/"fixed_five_sample_panels";PANEL.mkdir(parents=True,exist_ok=True)
RAW=OUT/"attribution_arrays";RAW.mkdir(parents=True,exist_ok=True)
SAMPLES=json.loads((ROOT/"results/next_research_phase/qualitative_comparisons/five_test_sample_ids.json").read_text())["ids"]
norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
spec={
 "ordinary":(two_head_baseline,"experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt",False),
 "kl040":(two_head_masked,"results/experiment_G_lambda_final_confirmation_20261029_01/checkpoints/lambda_0p40_seed45/best_validation.pt",False),
 "multitask_lambda1":(multitask_d2,"results/next_research_phase/checkpoints/multitask_vit/multitask_lam1_seed42/best_validation.pt",False),
 "sm_guided_adaptation":(salient_guided_d2,"results/next_research_phase/checkpoints/sm_vit/sm_guided_adaptation_seed42/best_validation.pt",True),
 "attention_bias_beta0p5":(attention_bias_d2,"results/next_research_phase/checkpoints/mask_attention_bias_vit/attention_bias_beta0p5_both_seed42/best_validation.pt",True),
}
CAT_BREEDS={"abyssinian","bengal","birman","bombay","british_shorthair","egyptian_mau","maine_coon","persian","ragdoll","russian_blue","siamese","sphynx"}

def load_sample(stem,needs_sal):
 p=ROOT/"images"/f"{stem}.jpg"
 if not p.exists():p=ROOT/"images"/f"{stem}.png"
 orig=Image.open(p).convert("RGB").resize((96,96),Image.Resampling.BILINEAR)
 x=norm(transforms.ToTensor()(orig)).unsqueeze(0)
 trim=np.asarray(Image.open(ROOT/"trimaps"/f"{stem}.png").resize((96,96),Image.Resampling.NEAREST))
 sal=None
 if needs_sal:
  with np.load(ROOT/"results/next_research_phase/saliency_maps/cache"/f"{stem}.npz") as z:sal=torch.from_numpy(np.asarray(z["normalized"],dtype=np.float32)).unsqueeze(0)
 return np.asarray(orig),x,trim,sal

def prep_model(key,factory,ckpath):
 model=factory()
 ck=torch.load(ROOT/ckpath,map_location="cpu",weights_only=False)
 model.load_state_dict(ck.get("model_state_dict",ck),strict=True);model.eval()
 return model,ck

def model_forward(model,key,x,sal):
 if key=="ordinary":out=model(x)
 elif key=="kl040":out=model(x,mask=torch.full((1,36),1/36))
 elif key=="multitask_lambda1":out=model(x,return_aux=True)
 else:out=model(x,saliency=sal,return_aux=True)
 if isinstance(out,dict):return out["logits"],out.get("segmentation_logits"),out.get("attention")
 if isinstance(out,tuple):return out[0],out[1],None
 return out,None,None

def get_attn(model,key,x,sal):
 with torch.no_grad():
  if key=="ordinary":model(x,return_attn=True)
  elif key=="kl040":model(x,mask=torch.full((1,36),1/36),return_attn=True)
  elif key=="multitask_lambda1":model(x,return_aux=True)
  else:model(x,saliency=sal,return_aux=True)
 if key=="attention_bias_beta0p5":
  return model.pre_bias_attention_maps,model.post_bias_attention_maps
 return None,model.layer_attention_maps

def heat(rgb,map2d,alpha=.45):
 cm=plt.get_cmap("jet")(np.asarray(map2d,dtype=np.float32))[...,:3]
 return np.uint8(np.clip((1-alpha)*(rgb/255.)+alpha*cm,0,1)*255)

summary=[]
for key,(factory,ckpath,needs_sal) in spec.items():
 model,ck=prep_model(key,factory,ckpath)
 model_dir=PANEL/key;model_dir.mkdir(parents=True,exist_ok=True)
 attn_dir=OUT/"attention_maps"/key;attn_dir.mkdir(parents=True,exist_ok=True)
 for stem in SAMPLES:
  rgb,x,trim,sal=load_sample(stem,needs_sal)
  true_label=0 if "_".join(stem.split("_")[:-1]).lower() in CAT_BREEDS else 1
  logits,seg,_=model_forward(model,key,x,sal)
  prob=logits.softmax(1)[0].detach().numpy();pred=int(prob.argmax());confidence=float(prob[pred])
  masks=([torch.full((1,36),1/36)] if key=="kl040" else [None])
  mask=masks[0]
  explanations={}
  for cls in (0,1):
   for fn,name in ((ss_gradcam,"ss_gradcam"),(hirescam,"hirescam")):
    t0=time.perf_counter();exp=fn(model,x,cls,mask=mask,saliency=sal);runtime=time.perf_counter()-t0
    explanations[(name,cls)]=exp
    np.savez_compressed(RAW/f"{key}_{stem}_{name}_{'cat' if cls==0 else 'dog'}.npz",
      raw=exp.raw.cpu().numpy(),positive=exp.positive.cpu().numpy(),negative=exp.negative.cpu().numpy(),
      normalized=exp.normalized.cpu().numpy(),negative_normalized=exp.negative_normalized.cpu().numpy(),
      target_class=cls,runtime_seconds=runtime,config=json.dumps(exp.config))
    summary.append({"model":key,"image_id":stem,"method":name,"target_class":cls,"runtime_seconds":runtime,"target_logit":float(logits[0,cls].detach())})
  # Capture map after all gradient calls (attention is deterministic in eval).
  pre,post=get_attn(model,key,x,sal)
  if key=="attention_bias_beta0p5":
   for tag,maps in (("pre_bias",pre),("post_bias",post)):
    for li,m in enumerate(maps or []):
     for hi,amap in enumerate(m[0].detach().cpu().numpy()):
      fig,ax=plt.subplots(figsize=(3,3));ax.imshow(amap,cmap="viridis");ax.set_title(f"{tag} L{li+1} H{hi+1}");ax.axis("off");fig.savefig(attn_dir/f"{stem}_{tag}_L{li+1}_H{hi+1}.png",dpi=200);plt.close(fig)
  else:
   for li,m in enumerate(post or []):
    for hi,amap in enumerate(m[0].detach().cpu().numpy()):
     fig,ax=plt.subplots(figsize=(3,3));ax.imshow(amap,cmap="viridis");ax.set_title(f"L{li+1} H{hi+1}");ax.axis("off");fig.savefig(attn_dir/f"{stem}_L{li+1}_H{hi+1}.png",dpi=200);plt.close(fig)
  nrows=4 if key=="attention_bias_beta0p5" else 3
  fig,axes=plt.subplots(nrows,4,figsize=(16,4*nrows),constrained_layout=True,squeeze=False)
  axes[0,0].imshow(rgb);axes[0,0].set_title(f"RGB | {stem}")
  trim_rgb=np.zeros((*trim.shape,3),dtype=np.uint8);trim_rgb[trim==1]=[60,190,90];trim_rgb[trim==2]=[55,60,70];trim_rgb[trim==3]=[255,190,40]
  axes[0,1].imshow(trim_rgb);axes[0,1].set_title("Ground-truth trimap")
  if sal is not None:axes[0,2].imshow(sal[0].numpy(),cmap="magma");axes[0,2].set_title("RGB-only U2-Net saliency")
  else:axes[0,2].text(.5,.5,"N/A",ha="center",va="center");axes[0,2].set_title("Image-derived saliency")
  if seg is not None:axes[0,3].imshow((seg[0,0].sigmoid().detach().numpy()>=.5),cmap="gray");axes[0,3].set_title("Predicted segmentation")
  else:axes[0,3].text(.5,.5,"N/A",ha="center",va="center");axes[0,3].set_title("Predicted segmentation")
  for col,(name,cls) in enumerate((("ss_gradcam",0),("ss_gradcam",1),("hirescam",0),("hirescam",1))):
   exp=explanations[(name,cls)];hm=exp.normalized[0,0].cpu().numpy();axes[1,col].imshow(heat(rgb,hm));axes[1,col].set_title(f"{name} | {'Cat' if cls==0 else 'Dog'} target")
  for col in range(4):
   axes[2,col].imshow((post or [])[col//2][0, col%2].detach().cpu().numpy(),cmap="viridis")
   axes[2,col].set_title(f"Post-bias attention L{col//2+1} H{col%2+1}" if key=="attention_bias_beta0p5" else f"Attention L{col//2+1} H{col%2+1}")
  if key=="attention_bias_beta0p5":
   for col in range(4):
    axes[3,col].imshow((pre or [])[col//2][0, col%2].detach().cpu().numpy(),cmap="viridis")
    axes[3,col].set_title(f"Pre-bias attention L{col//2+1} H{col%2+1}")
  for ax in axes.flat:ax.axis("off")
  status="correct" if pred==true_label else "incorrect"
  fig.suptitle(f"{key} | true: {'Cat' if true_label==0 else 'Dog'} | predicted: {'Cat' if pred==0 else 'Dog'} {confidence:.3f} ({status})",fontweight="bold")
  fig.savefig(model_dir/f"{stem}_explanations.png",dpi=250);plt.close(fig)
  (model_dir/f"{stem}_prediction.json").write_text(json.dumps({"model":key,"image_id":stem,"true_label":"Cat" if true_label==0 else "Dog","prediction":"Cat" if pred==0 else "Dog","confidence":confidence,"cat_probability":float(prob[0]),"dog_probability":float(prob[1]),"correct":bool(pred==true_label),"checkpoint_epoch":ck.get("epoch")},indent=2))

with (OUT/"explanation_runtime_test_samples.csv").open("w",newline="",encoding="utf-8") as f:
 fields=list(summary[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summary)
