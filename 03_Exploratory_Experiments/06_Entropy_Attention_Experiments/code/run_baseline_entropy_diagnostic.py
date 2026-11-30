from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from torchvision import transforms
from scipy.stats import spearmanr,pointbiserialr
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from phase1.masking.model import two_head_baseline

BASE=ROOT/'results/next_research_phase';OUT=BASE/'entropy_attention/entropy_diagnostics';OUT.mkdir(parents=True,exist_ok=True)
SPLIT=ROOT/'experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json'
CKPT=ROOT/'experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt'
class Val(Dataset):
 def __init__(self,ids):self.ids=ids;self.norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  stem=self.ids[i];p=ROOT/'images'/f'{stem}.jpg'
  if not p.exists():p=ROOT/'images'/f'{stem}.png'
  x=Image.open(p).convert('RGB').resize((96,96),Image.Resampling.BILINEAR)
  m=Image.open(ROOT/'trimaps'/f'{stem}.png').resize((96,96),Image.Resampling.NEAREST)
  y=torch.from_numpy(np.asarray(m).copy().astype(np.uint8))
  return self.norm(transforms.ToTensor()(x)),stem,y

def main():
 torch.set_num_threads(4);ids=json.loads(SPLIT.read_text(encoding='utf-8-sig'))['validation']
 model=two_head_baseline();ck=torch.load(CKPT,map_location='cpu',weights_only=True);model.load_state_dict(ck.get('model_state_dict',ck),strict=True);model.eval()
 per={};maps={};entropy_dist={};entropy_maps={};rows=[]
 loader=DataLoader(Val(ids),batch_size=32,shuffle=False,num_workers=0)
 with torch.no_grad():
  for x,stems,trimaps in loader:
   model(x,return_attn=True)
   for li,attn in enumerate(model.layer_attention_maps):
    # B, H, Q, K; entropy per image, head, query.
    ent=-(attn*torch.log(attn+1e-8)).sum(-1).cpu().numpy()
    if li not in entropy_dist:entropy_dist[li]=[[] for _ in range(2)]
    occ=(trimaps==1).float();known=((trimaps==1)|(trimaps==2)).float()
    known_count=known.reshape(len(x),6,16,6,16).permute(0,1,3,2,4).sum((3,4)).numpy().reshape(len(x),36)
    occ=occ.reshape(len(x),6,16,6,16).permute(0,1,3,2,4).sum((3,4))
    known=known.reshape(len(x),6,16,6,16).permute(0,1,3,2,4).sum((3,4))
    occ=(occ/known.clamp_min(1)).numpy().reshape(len(x),36);known=known.numpy().reshape(len(x),36)
    for bi,stem in enumerate(stems):
     for hi in range(2):
      entropy_dist[li][hi].extend(ent[bi,hi].tolist())
      entropy_maps.setdefault((li,hi),[]).append(ent[bi,hi])
      per.setdefault((li,hi),[[],[],[],[],[],[]])
      for qi in range(36):
       per[(li,hi)][0].append(float(ent[bi,hi,qi]));per[(li,hi)][1].append(float(occ[bi,qi]));
       per[(li,hi)][2].append(bool(known[bi,qi]>0));per[(li,hi)][3].append(bool(occ[bi,qi]>=.5 and known[bi,qi]>0));per[(li,hi)][4].append((stem,qi));per[(li,hi)][5].append(int(known_count[bi,qi]))
      # Query-averaged incoming key mass, split by layer/head.
      maps.setdefault((li,hi),[]).append(attn[bi,hi].mean(0).cpu().numpy())
 # Save one row per layer/head/query observation, preserving source and labels.
 with (OUT/'query_entropy.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['layer','head','image_id','query_patch','entropy_nats','foreground_occupancy_known_pixels','known_pixel_count','binary_patch_label'])
  for (li,hi),vals in per.items():
   for en,oc,knownflag,fg,(stem,q),count in zip(*vals):
    w.writerow([li+1,hi+1,stem,q,en,oc,count,('foreground' if fg else 'background/uncertain')])
 metrics=[];all_known=[]
 for (li,hi),vals in sorted(per.items()):
  en=np.asarray(vals[0]);occ=np.asarray(vals[1]);known=np.asarray(vals[2],bool);fg=np.asarray(vals[3],bool)&known;bg=(~np.asarray(vals[3],bool))&known
  spe=spearmanr(occ[known],en[known]);pbr=pointbiserialr(fg[known].astype(int),en[known]) if fg[known].min()!=fg[known].max() else (np.nan,np.nan)
  auc=roc_auc_score(fg[known].astype(int),-en[known]) if fg[known].min()!=fg[known].max() else np.nan
  row={'layer':li+1,'head':hi+1,'entropy_mean':float(en.mean()),'entropy_sd':float(en.std()),'foreground_entropy_mean':float(en[fg].mean()),'background_entropy_mean':float(en[bg].mean()),'foreground_minus_background':float(en[fg].mean()-en[bg].mean()),'spearman_occupancy_entropy':float(spe.statistic),'spearman_p':float(spe.pvalue),'point_biserial_fg_entropy':float(pbr[0]),'point_biserial_p':float(pbr[1]),'inverse_entropy_fg_auc':float(auc),'n_known_queries':int(known.sum()),'n_fg':int(fg.sum()),'n_bg':int(bg.sum())}
  metrics.append(row);all_known.append((en,occ,fg,li,hi))
 with (OUT/'baseline_entropy_summary.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
 plt.style.use('seaborn-v0_8-whitegrid')
 fig,axs=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
 for (li,hi),vals in per.items():axs[li,hi].hist(vals[0],bins=35,color='#246a8d',alpha=.82);axs[li,hi].set(title=f'Layer {li+1}, head {hi+1}',xlabel='Query entropy (nats)',ylabel='Query count')
 fig.savefig(OUT/'entropy_histograms_by_layer_head.png',dpi=300);plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(8,7),constrained_layout=True)
 for (li,hi),arr in sorted(entropy_maps.items()):axs[li,hi].imshow(np.asarray(arr).mean(0).reshape(6,6),cmap='viridis');axs[li,hi].set(title=f'Layer {li+1}, head {hi+1} mean query entropy',xticks=[],yticks=[])
 fig.savefig(OUT/'query_entropy_heatmaps_by_layer_head.png',dpi=300);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,5));groups=[];labels=[]
 for (li,hi),vals in sorted(per.items()):
  en=np.asarray(vals[0]);fg=np.asarray(vals[3]);known=np.asarray(vals[2],bool);groups.extend([en[fg&known],en[(~fg)&known]]);labels.extend([f'L{li+1}H{hi+1}\nFG',f'L{li+1}H{hi+1}\nBG'])
 ax.boxplot(groups,tick_labels=labels,showfliers=False);ax.set(ylabel='Query entropy (nats)',title='Foreground vs background query entropy (validation)');fig.tight_layout();fig.savefig(OUT/'foreground_background_entropy_boxplots.png',dpi=300);plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
 for (li,hi),vals in sorted(per.items()):
  ax=axs[li,hi];occ=np.asarray(vals[1]);en=np.asarray(vals[0]);known=np.asarray(vals[2],bool);ax.hexbin(occ[known],en[known],gridsize=30,mincnt=1,cmap='viridis');ax.set(title=f'Layer {li+1}, head {hi+1}',xlabel='Patch foreground occupancy among known pixels',ylabel='Entropy (nats)')
 fig.savefig(OUT/'entropy_vs_foreground_occupancy.png',dpi=300);plt.close(fig)
 # Query-average incoming attention maps, averaged over validation images.
 fig,axs=plt.subplots(2,2,figsize=(8,7),constrained_layout=True)
 for (li,hi),arr in sorted(maps.items()):axs[li,hi].imshow(np.asarray(arr).mean(0).reshape(6,6),cmap='magma');axs[li,hi].set(title=f'Layer {li+1}, head {hi+1} mean key mass',xticks=[],yticks=[])
 fig.savefig(OUT/'baseline_attention_keymass_heatmaps.png',dpi=300);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,4));layer_mean=[np.mean([metrics[z]['entropy_mean'] for z in range(4) if metrics[z]['layer']==li]) for li in (1,2)];ax.bar(['Layer 1','Layer 2'],layer_mean,color=['#287271','#da7c30']);ax.set(ylabel='Mean query entropy (nats)',title='Layer-wise attention entropy');fig.tight_layout();fig.savefig(OUT/'layerwise_entropy_comparison.png',dpi=300);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,4));head_mean=[np.mean([metrics[z]['entropy_mean'] for z in range(4) if metrics[z]['head']==hi]) for hi in (1,2)];ax.bar(['Head 1','Head 2'],head_mean,color=['#287271','#da7c30']);ax.set(ylabel='Mean query entropy (nats)',title='Head-wise attention entropy');fig.tight_layout();fig.savefig(OUT/'headwise_entropy_comparison.png',dpi=300);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,4));allh=np.concatenate([np.asarray(v[0]) for v in per.values()]);ax.hist(1/(allh+1e-8),bins=40,color='#8856a7',alpha=.85);ax.set(xlabel='Inverse entropy 1/(H + epsilon)',ylabel='Query count',title='Baseline inverse-entropy scale values');fig.tight_layout();fig.savefig(OUT/'baseline_inverse_entropy_scales.png',dpi=300);plt.close(fig)
 summary={'checkpoint':str(CKPT.relative_to(ROOT)),'checkpoint_sha256':hashlib.sha256(CKPT.read_bytes()).hexdigest(),'validation_n':len(ids),'queries_per_layer_head':len(ids)*36,'trimap_used_only_for_diagnostic':True,'known_pixels':{'foreground':1,'background':2,'uncertain_excluded':3},'summary':metrics}
 (OUT/'diagnostic_manifest.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
