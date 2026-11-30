from __future__ import annotations
import csv,json,random,os
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score
from . import dataset as ds
from . import experiment_a_matrix_alignment as exp
from . import train_experiment_b as train
from .gradcam import attention_rollout,generate_gradcam_comparison,integrated_gradients

ROOT=Path(os.environ.get('EXPERIMENT_B_ROOT','results/experiment_B_validation_faithfulness_20261028_02'));SEED=2718;DEVICE=torch.device('cpu')
MODELS=[('reference_baseline_seed42','reference_baseline',None,ROOT/'checkpoints/reference_baseline_seed42/best_validation.pt'),('lambda_0p00_seed42','two_head_masked',0.,ROOT/'checkpoints/lambda_0p00_seed42/best_validation.pt')]
METHODS=['learned_attention','attention_rollout','pre_value_gradcam','post_attention_gradcam','integrated_gradients_positive','integrated_gradients_absolute']
FAITH_METHODS=['learned_attention','attention_rollout','pre_value_gradcam','post_attention_gradcam','integrated_gradients_positive']

def csvout(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def rows_for(ids,samples,labels):
 byid={Path(p).stem:(p,ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)],m) for p,b,m in samples}
 return [byid[x] for x in ids]
def select_ids(ids,labels_by_id,n,seed,forced=()):
 rng=random.Random(seed);out=list(x for x in forced if x in ids);remaining=[x for x in ids if x not in set(out)]
 for y in (0,1):
  have=sum(labels_by_id[x]==y for x in out);pool=[x for x in remaining if labels_by_id[x]==y];rng.shuffle(pool);out+=pool[:max(0,n//2-have)]
 return out
def normalize(a):
 a=np.nan_to_num(np.asarray(a,dtype=np.float32));lo=float(a.min());hi=float(a.max())
 return np.zeros_like(a) if hi<=lo else (a-lo)/(hi-lo)
def upsample_patch(a):return F.interpolate(torch.tensor(a,dtype=torch.float32).reshape(1,1,6,6),size=(96,96),mode='bilinear',align_corners=False)[0,0].numpy()
def safe_metrics(h,g,thr):
 p=h>=thr;g=np.asarray(g,dtype=bool);tp=np.logical_and(p,g).sum();fp=np.logical_and(p,~g).sum();fn=np.logical_and(~p,g).sum();u=tp+fp+fn
 mass=np.clip(h,0,None);sm=mass.sum()+1e-12
 return {'iou':float(tp/u) if u else 0.,'precision':float(tp/(tp+fp)) if tp+fp else 0.,'recall':float(tp/(tp+fn)) if tp+fn else 0.,'dice':float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.,'foreground_mass':float(mass[g].sum()/sm),'background_mass':float(mass[~g].sum()/sm)}
def mean_ci(v):
 a=np.asarray(v,float);rng=np.random.default_rng(1781);boot=np.array([rng.choice(a,len(a),replace=True).mean() for _ in range(2000)])
 return float(a.mean()),float(a.std(ddof=1)),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))
def main():
 global DEVICE
 torch.set_num_threads(min(4,torch.get_num_threads()));DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train.DEVICE=DEVICE
 image_dir,trimap_dir=ds.detect_dataset_dirs(str(Path(__file__).resolve().parents[2]));samples,_=ds.pair_images_and_trimaps(image_dir,trimap_dir)
 split=json.loads((ROOT/'config/experiment_b_split_ids.json').read_text(encoding='utf-8'));all_rows=rows_for(split['train']+split['validation']+split['test'],samples,{})
 # Identity and label lookup from the verified Oxford-IIIT Pets file pairs.
 byid={Path(p).stem:(p,ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)],m) for p,b,m in samples};labels={k:v[1] for k,v in byid.items()}
 keep=['keeshond_101','British_Shorthair_114','yorkshire_terrier_115','wheaten_terrier_49','boxer_65'];
 # Resolve continuity IDs case-insensitively against the split.
 testids=split['test'];case={x.lower():x for x in testids};forced=[case[k.lower()] for k in keep if k.lower() in case]
 if len(forced)<5: print('Continuity IDs present:',forced,flush=True)
 testids=select_ids(testids,labels,100,SEED,forced);validids=select_ids(split['validation'],labels,40,SEED+1)
 testds=exp.CachedMatrixDataset(rows_for(testids,samples,labels),False);valds=exp.CachedMatrixDataset(rows_for(validids,samples,labels),False)
 out=ROOT/'tables'; maps_store={}; rows=[];faith=[];curve=[];curves_by={};completeness=[];signed_rows=[]
 for model_id,kind,lam,path in MODELS:
  model=train.make_model(kind);cp=torch.load(path,map_location=DEVICE,weights_only=False);model.load_state_dict(cp['model_state_dict']);model.to(DEVICE);model.eval();print('explanations',model_id,flush=True)
  # Per-image maps and class-gradient explanations; the target is always ground truth.
  def make_maps(dataset,subset):
   mapped=[]
   for i,(x,m,y,pix,_) in enumerate(dataset):
    xx=x[None].to(DEVICE);mm=m[None].to(DEVICE);mask=torch.full_like(mm,1/36);target=int(y)
    with torch.no_grad(): logits,att=model(xx,mask=mask,return_attn=True) if kind=='two_head_masked' else model(xx,return_attn=True)
    learned=att[:,:2].mean((1,2,3)).reshape(6,6)[0].cpu().numpy() if False else None
    if kind=='two_head_masked':
     attn=model.layer_attention_maps
     stack=torch.stack(attn,dim=1)[:,:,:2]
    else: stack=torch.stack(model.layer_attention_maps,dim=1)
    amap=normalize(stack.mean((1,2,3))[0].detach().cpu().numpy().reshape(6,6))
    roll=attention_rollout(model,xx,mask=mask if kind=='two_head_masked' else None,learned_only=True)
    cms,_,_=generate_gradcam_comparison(model,xx,target,DEVICE,'uniform',mask=mask if kind=='two_head_masked' else None)
    ig=integrated_gradients(model,xx,target,mask=mask if kind=='two_head_masked' else None,num_steps=15)
    d={'learned_attention':normalize(upsample_patch(amap)),'attention_rollout':normalize(roll.heatmap),'pre_value_gradcam':normalize(cms['pre_value'].heatmap),'post_attention_gradcam':normalize(cms['post_attention'].heatmap),'integrated_gradients_positive':normalize(ig.positive_map),'integrated_gradients_absolute':normalize(ig.absolute_map),'integrated_gradients_signed':ig.signed_map,'integrated_gradients_negative':np.clip(-ig.signed_map,0,None)}
    completeness.append({'model':model_id,'split':subset,'sample_id':testids[i] if subset=='test' else validids[i],'target_class':target,'target_score':ig.target_score,'baseline_score':ig.baseline_score,'completeness_error':ig.completeness_error,'steps':15})
    mapped.append({'id':testids[i] if subset=='test' else validids[i],'x':x.numpy(),'gt':pix.numpy().astype(bool),'y':target,'pred':int(logits.argmax(-1).item()),'prob_dog':float(logits.softmax(-1)[0,1]),'maps':d})
   return mapped
  val=make_maps(valds,'validation');test=make_maps(testds,'test')
  np.savez_compressed(ROOT/'predictions'/f'{model_id}_explanation_maps.npz',sample_ids=np.array([z['id'] for z in test]),labels=np.array([z['y'] for z in test]),predictions=np.array([z['pred'] for z in test]),images=np.stack([z['x'] for z in test]),ground_truth=np.stack([z['gt'] for z in test]),**{f'map_{m}':np.stack([z['maps'][m] for z in test]) for m in METHODS},integrated_gradients_signed=np.stack([z['maps']['integrated_gradients_signed'] for z in test]),integrated_gradients_negative=np.stack([z['maps']['integrated_gradients_negative'] for z in test]))
  thresholds={}
  for method in METHODS:
   best=(-1.,.5)
   for t in np.linspace(.05,.95,19):
    score=np.mean([safe_metrics(normalize(v['maps'][method]),v['gt'],t)['iou'] for v in val])
    if score>best[0]:best=(score,float(t))
   thresholds[method]=best[1]
  (ROOT/'predictions'/f'{model_id}_explanation_thresholds.json').write_text(json.dumps({'thresholds':thresholds,'validation_n':len(val),'split':'validation subset only'},indent=2),encoding='utf-8')
  for z in test:
   for method in METHODS:
    h=normalize(z['maps'][method]);mm=safe_metrics(h,z['gt'],thresholds[method]);rows.append({'model':model_id,'sample_id':z['id'],'class':z['y'],'prediction':z['pred'],'correct':int(z['y']==z['pred']),'method':method,'threshold':thresholds[method],**mm})
   sg=z['maps']['integrated_gradients_signed'];pos=np.clip(sg,0,None);neg=np.clip(-sg,0,None);fg=z['gt'];den=np.abs(sg).sum()+1e-12
   signed_rows.append({'model':model_id,'sample_id':z['id'],'class':z['y'],'positive_fg_abs_fraction':float(pos[fg].sum()/den),'positive_bg_abs_fraction':float(pos[~fg].sum()/den),'negative_fg_abs_fraction':float(neg[fg].sum()/den),'negative_bg_abs_fraction':float(neg[~fg].sum()/den),'signed_sum':float(sg.sum()),'absolute_sum':float(np.abs(sg).sum())})
   # Store method maps so faithfulness uses the same images/configurations.
  curves_by[model_id]=(model,kind,test)
  # Qualitative continuity examples and error cases.
  from matplotlib import pyplot as plt
  chosen=[z for z in test if z['id'] in forced][:5]
  if chosen:
   fig,axs=plt.subplots(len(chosen),4,figsize=(12,3*len(chosen)),squeeze=False)
   for rr,z in enumerate(chosen):
    im=np.clip((z['x'].transpose(1,2,0)*np.array([.229,.224,.225])+np.array([.485,.456,.406])),0,1)
    axs[rr,0].imshow(im);axs[rr,0].set_title(f"{z['id']} GT {z['y']} Pred {z['pred']}")
    axs[rr,1].imshow(im);axs[rr,1].imshow(z['gt'],alpha=.3,cmap='Greens');axs[rr,1].set_title('Ground-truth foreground')
    axs[rr,2].imshow(im);axs[rr,2].imshow(z['maps']['pre_value_gradcam'],alpha=.45,cmap='jet');axs[rr,2].set_title('Pre-value Grad-CAM')
    axs[rr,3].imshow(im);axs[rr,3].imshow(z['maps']['integrated_gradients_positive'],alpha=.45,cmap='jet');axs[rr,3].set_title('IG positive')
    for ax in axs[rr]:ax.axis('off')
   fig.tight_layout();p=ROOT/'figures/explanation_overlays'/f'{model_id}_continuity_examples.png';p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p,dpi=160);plt.close(fig)
 csvout(out/'gradcam_ig_metrics.csv',rows);csvout(out/'integrated_gradients_signed_mass.csv',signed_rows);csvout(out/'explanation_completeness.csv',completeness)
 # Patch-level deletion/insertion using zero normalized pixels as the common replacement/baseline.
 for model_id,(model,kind,test) in curves_by.items():
  print('faithfulness',model_id,flush=True)
  for z in test:
   x=torch.tensor(z['x'][None],device=DEVICE);m=torch.tensor([[]],device=DEVICE) if kind=='reference_baseline' else torch.full((1,36),1/36,device=DEVICE);target=z['y'];orig=x.clone()
   for method in FAITH_METHODS+['random_control']:
    if method=='random_control':order=np.random.default_rng(SEED+sum(ord(c) for c in z['id'])).permutation(36)
    else:
     patch=F.adaptive_avg_pool2d(torch.tensor(z['maps'][method])[None,None],(6,6))[0,0].numpy().reshape(-1);order=np.argsort(-patch)
    scores_del=[];scores_ins=[]
    step_counts=[round(i*36/10) for i in range(11)]
    for n in step_counts:
     selected=order[:n];keep=torch.ones((1,36),device=DEVICE);keep[:,selected]=0
     delx=orig.clone();insx=torch.zeros_like(orig)
     for j in range(36):
      yy,xx=divmod(j,6);sl=(slice(None),slice(None),slice(yy*16,(yy+1)*16),slice(xx*16,(xx+1)*16));delx[sl]*=keep[:,j,None,None,None];insx[sl]=orig[sl]*(1-keep[:,j,None,None,None])
     with torch.no_grad():
      dl=model(delx,mask=m) if kind=='two_head_masked' else model(delx);il=model(insx,mask=m) if kind=='two_head_masked' else model(insx)
      scores_del.append(float(dl.softmax(-1)[0,target]));scores_ins.append(float(il.softmax(-1)[0,target]))
    fr=np.linspace(0,1,len(scores_del));da=float(np.trapz(scores_del,fr));ia=float(np.trapz(scores_ins,fr));faith.append({'model':model_id,'sample_id':z['id'],'class':target,'correct':int(z['pred']==target),'method':method,'deletion_auc':da,'insertion_auc':ia,'replacement':'zero in normalized image space (ImageNet mean color)','score':'target-class softmax probability','ranking':'seeded random 6x6 patch ordering' if method=='random_control' else 'mean attribution in 6x6 patches','steps':len(fr)-1})
    for step,(a,b) in enumerate(zip(scores_del,scores_ins)):curve.append({'model':model_id,'sample_id':z['id'],'method':method,'step':step,'fraction':float(fr[step]),'deletion_probability':a,'insertion_probability':b})
 csvout(out/'deletion_insertion_metrics.csv',faith);csvout(ROOT/'tables'/'deletion_insertion_curves.csv',curve)
 # Image-resampled bootstrap intervals; image, not pixel, is the unit.
 summary=[]
 for (mod,meth),grp in __import__('itertools').groupby(sorted(faith,key=lambda q:(q['model'],q['method'])),key=lambda q:(q['model'],q['method'])):
  g=list(grp)
  for metric in ('deletion_auc','insertion_auc'):
   mu,sd,lo,hi=mean_ci([q[metric] for q in g]);summary.append({'model':mod,'method':meth,'metric':metric,'n_images':len(g),'mean':mu,'sd':sd,'bootstrap95_low':lo,'bootstrap95_high':hi,'bootstrap_unit':'image'})
 csvout(out/'faithfulness_summary.csv',summary)
 print('Explanation and faithfulness evaluation complete.',flush=True)
if __name__=='__main__':main()
