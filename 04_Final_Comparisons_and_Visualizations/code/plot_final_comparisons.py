"""300-DPI comparison plots for completed held-out and fixed-five analyses."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];B=ROOT/"results/next_research_phase";OUT=B/"plots/comparison";OUT.mkdir(parents=True,exist_ok=True)
def rd(path):return pd.read_csv(path,keep_default_na=False)
cls=rd(B/"evaluation/classification/test_metrics.csv")
labels=["Ordinary","KL .40","Multi-task\nλ=1","SM-guided\nD2","Attention\nbias β=.5"]
short={r:l for r,l in zip(cls.model,labels)}
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":120})

def bars(fields,title,ylabel,name,ylim=None):
 fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(cls));w=.8/len(fields)
 for i,(field,label) in enumerate(fields):ax.bar(x+(i-(len(fields)-1)/2)*w,cls[field].astype(float),w,label=label)
 ax.set_xticks(x,labels);ax.set_title(title,fontweight="bold");ax.set_ylabel(ylabel);ax.set_ylim(*(ylim or (0,1)));ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,ncol=len(fields));fig.tight_layout();fig.savefig(OUT/f"{name}.png",dpi=300);plt.close(fig)
bars([("accuracy","Accuracy"),("macro_f1","Macro-F1")],"Held-out classification performance","Score","accuracy_macro_f1")
bars([("cat_recall","Cat recall"),("dog_recall","Dog recall")],"Held-out recall by class","Recall","class_recall")

seg=rd(B/"comparison_tables/segmentation.csv")
v=seg[seg.split=="validation"].copy();v["lambda"]=v.run.str.extract("lam(0p[0-9]+|1)")[0].str.replace("p",".",regex=False).astype(float);v=v.dropna(subset=["lambda"])
fig,ax=plt.subplots(figsize=(7,5));v=v.sort_values("lambda");ax.plot(v["lambda"],v.validation_foreground_iou.astype(float),"o-",label="Validation foreground IoU")
test=seg[(seg.split=="test") & (seg.run.str.contains("Multi-task"))]
if len(test):ax.scatter([1],[float(test.iloc[0].foreground_iou)],marker="D",s=70,label="Selected λ=1 test IoU")
ax.set(xlabel="Segmentation loss weight λ",ylabel="Foreground IoU",title="Multi-task segmentation sweep");ax.set_xticks(sorted(v["lambda"].unique()));ax.set_ylim(0,1);ax.grid(alpha=.2);ax.legend(frameon=False);fig.tight_layout();fig.savefig(OUT/"multitask_segmentation_sweep.png",dpi=300);plt.close(fig)

loc=rd(B/"evaluation/localization/fixed_five_localization_metrics.csv")
models=list(dict.fromkeys(loc.model));sources=[("attention_mean_layers_heads","Attention"),("attention_post_bias","Attention bias (post)"),("ss_gradcam","SS-Grad-CAM"),("hirescam","HiResCAM")]
fig,ax=plt.subplots(figsize=(11,5));x=np.arange(len(labels));fields=[]
for source,name in sources:
 d=loc[loc.source==source]
 if len(d):
  vals=[]
  for m in ["ordinary","kl040","multitask_lambda1","sm_guided_adaptation","attention_bias_beta0p5"]:
   rr=d[d.model==m];vals.append(rr.foreground_iou.astype(float).mean() if len(rr) else np.nan)
  ax.bar(x+(len(fields)-1.5)*.18,vals,.18,label=name);fields.append(name)
ax.set_xticks(x,labels);ax.set_ylim(0,1);ax.set_ylabel("Foreground IoU");ax.set_title("Localization overlap on five fixed test examples",fontweight="bold");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,ncol=2);fig.tight_layout();fig.savefig(OUT/"fixed_five_localization_iou.png",dpi=300);plt.close(fig)

cur=rd(B/"evaluation/faithfulness/fixed_five_faithfulness_curves.csv")
fig,ax=plt.subplots(1,2,figsize=(13,5),sharey=True)
colors=plt.cm.tab10(np.linspace(0,1,5))
for mi,m in enumerate(["ordinary","kl040","multitask_lambda1","sm_guided_adaptation","attention_bias_beta0p5"]):
 for ai,(method,title) in enumerate([("ss_gradcam","SS-Grad-CAM"),("hirescam","HiResCAM")]):
  d=cur[(cur.model==m)&(cur.method==method)]
  if not len(d):continue
  mean=d.groupby("fraction")[["insertion_probability","deletion_probability","random_insertion_probability","random_deletion_probability"]].mean()
  ax[ai].plot(mean.index,mean.insertion_probability,color=colors[mi],label=short.get(m,m))
  ax[ai].plot(mean.index,mean.deletion_probability,color=colors[mi],linestyle="--",alpha=.8)
  if ai==0:ax[ai].plot(mean.index,mean.random_insertion_probability,color=colors[mi],linestyle=":",alpha=.6)
 ax[ai].set(title=title,xlabel="Fraction of patches perturbed",ylabel="Target-class probability",ylim=(0,1));ax[ai].grid(alpha=.2)
ax[0].legend(frameon=False,fontsize=8,ncol=2);fig.suptitle("Insertion (solid), deletion (dashed), random insertion (dotted) - five fixed examples",fontweight="bold");fig.tight_layout();fig.savefig(OUT/"faithfulness_insertion_deletion_curves.png",dpi=300);plt.close(fig)

master=rd(B/"comparison_tables/master_comparison.csv");m=master[master.model.isin(["Ordinary D2 ViT","KL alignment D2 lambda=0.40","Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)","SM-ViT-inspired D2 adaptation","Additive saliency attention-bias D2 beta=0.5 both layers"])]
fig,ax=plt.subplots(1,2,figsize=(12,5));m=m.reset_index(drop=True);x=np.arange(len(m));p=m.parameter_count.astype(float)/1e3
ax[0].bar(x,p,color="#376996");ax[0].set_xticks(x,labels);ax[0].set_ylabel("Trainable parameters (thousands)");ax[0].set_title("Model size");ax[0].grid(axis="y",alpha=.2)
t=m.training_seconds.replace("N/A",np.nan).astype(float);ax[1].bar(x,t,color="#8e6c8a");ax[1].set_xticks(x,labels);ax[1].set_ylabel("Training time (seconds)");ax[1].set_title("Training time (single seed)");ax[1].grid(axis="y",alpha=.2)
fig.tight_layout();fig.savefig(OUT/"model_size_training_time.png",dpi=300);plt.close(fig)
print("Wrote final comparison plots to",OUT)
