from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from . import dataset as ds
from . import evaluate_complete_experiment_a as ev
from .model import ViTWithCNNClassifier
from .gradcam import generate_gradcam_comparison, attention_rollout, integrated_gradients
ROOT=Path('results/experiment_A_complete_comparison_20261028_1430')
DEPTH=Path('results/phase1/runs/depth_experiment_20261018_123005_0db09034')
DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEL=['keeshond_101','British_Shorthair_114','yorkshire_terrier_115','wheaten_terrier_49','boxer_65']
LAM=[0.,.05,.10,.20];NAMES={0.:'lambda_0p00',.05:'lambda_0p05',.10:'lambda_0p10',.20:'lambda_0p20'};LBL={0:'Cat',1:'Dog'}
def readcsv(p):
 with open(p,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def writecsv(p,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with open(p,'w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def denorm(x):
 mean=np.array([.485,.456,.406])[:,None,None];std=np.array([.229,.224,.225])[:,None,None]
 return np.clip((x*std+mean).transpose(1,2,0),0,1)
def overlay(ax,img,h,title,cmap='jet',alpha=.42,vmin=0,vmax=1):
 ax.imshow(img);ax.imshow(h,cmap=cmap,alpha=alpha,vmin=vmin,vmax=vmax);ax.set_title(title,fontsize=8);ax.axis('off')
def main():
 torch.set_num_threads(min(4,torch.get_num_threads()))
 for f in ['attention_maps','explanation_heatmaps','explanation_overlays','gradcam','classification_comparisons','localization_comparisons','confusion_matrices','training_histories']:(ROOT/'figures'/f).mkdir(parents=True,exist_ok=True)
 imgs,tris=ds.detect_dataset_dirs(str(Path(__file__).resolve().parents[2]));samples,_=ds.pair_images_and_trimaps(imgs,tris);_,_,test=ds.stratified_split(samples,seed=42);byid={Path(r[0]).stem:(i,r) for i,r in enumerate(test)}
 transform=ds.JointTransform(96,16,train=False)
 models=[]
 base=ev.make_model(False);bp=DEPTH/'experiments/depth2_baseline/checkpoints/best_validation.pt';base.load_state_dict(ev.ckpt(bp)['model_state_dict']);models.append(('reference_baseline',None,base,False,bp))
 for l in LAM:
  p=ROOT/'checkpoints'/NAMES[l]/'best_validation.pt';m=ev.make_model(True);m.load_state_dict(ev.ckpt(p)['model_state_dict']);models.append((NAMES[l],l,m,True,p))
 metricrows=[]
 for sid in SEL:
  if sid not in byid:raise RuntimeError(f'Selected reference image is absent from current fixed test split: {sid}')
  i,trip=byid[sid];im=Image.open(trip[0]).convert('RGB');tri_im=Image.open(trip[2]).convert('L');x,_,mask=transform(im,tri_im);tri=np.asarray(tri_im.resize((96,96),Image.Resampling.NEAREST));gt=tri==1;image=ev.denorm(x.numpy());target=int(trip[1]);xb=x[None].to(DEV)
  conditions=[]
  for mid,l,m,masked,path in models:
   m.load_state_dict(ev.ckpt(path)['model_state_dict']);m.eval()
   for cond in (['uniform','trimap'] if masked else ['reference']):
    mm=torch.full_like(mask,1/36) if cond=='uniform' else mask;mb=mm[None].to(DEV) if masked else None
    with torch.no_grad():
     if masked:logits,att=m(xb,mask=mb,return_attn=True)
     else:logits,att=m(xb,return_attn=True)
     maps=m.layer_attention_maps
    pred=int(logits.argmax(1).item());probs=logits.softmax(1)[0].cpu().numpy()
    raw={}
    for li,la in enumerate(maps):
     for hi in range(la.shape[1]):raw[f'layer{li+1}_head{hi+1}']=la[0,hi].mean(0).reshape(6,6).detach().cpu().numpy()
    learn=np.stack([raw[f'layer{li+1}_head{hi+1}'] for li in range(2) for hi in range(2)]).mean(0)
    cams,logits2,_=generate_gradcam_comparison(m,xb,target,DEV,cond,mask=mb)
    roll=attention_rollout(m,xb,mask=mb,learned_only=True)
    ig=integrated_gradients(m,xb,target,mask=mb,num_steps=15,positive_only=False)
    methods={'raw_learned_attention':learn,'attention_rollout_learned':roll.heatmap,'pre_value_gradcam':cams['pre_value'].heatmap,'post_attention_gradcam':cams['post_attention'].heatmap,'integrated_gradients_signed':ig.signed_map,'integrated_gradients_positive':ig.positive_map,'integrated_gradients_absolute':ig.absolute_map}
    condrow={'model_id':mid,'lambda':l,'condition':cond,'raw':raw,'methods':methods,'pred':pred,'probs':probs,'path':str(path),'epoch':int(ev.ckpt(path)['epoch']),'ig_error':ig.completeness_error}
    conditions.append(condrow)
    save=ROOT/'predictions'/f'{sid}_{mid}_{cond}'
    np.savez_compressed(str(save)+'_attributions.npz',**{k:v for k,v in methods.items() if isinstance(v,np.ndarray)})
    (Path(str(save)+'_explanations.json')).write_text(json.dumps({'sample_id':sid,'ground_truth':LBL[target],'prediction':LBL[pred],'correct':pred==target,'target_class':LBL[target],'condition':cond,'checkpoint':str(path),'checkpoint_epoch':condrow['epoch'],'ig_completeness_error':ig.completeness_error,'pre_value_activation':cams['pre_value'].activation_name,'post_attention_activation':cams['post_attention'].activation_name,'rollout_interpretation':'attention propagation only; not class-gradient attribution'},indent=2))
    for method in ['pre_value_gradcam','post_attention_gradcam','integrated_gradients_positive']:
     h=np.maximum(methods[method],0);h=h/max(float(h.max()),1e-12);pp=h>=.5;u=(pp|gt).sum();metricrows.append({'sample_id':sid,'model_id':mid,'condition':cond,'method':method,'target_class':LBL[target],'prediction':LBL[pred],'correct':pred==target,'iou_at_fixed_0p5':float((pp & gt).sum()/u) if u else 0.,'foreground_mass':float(h[gt].sum()/max(h.sum(),1e-12))})
  # 6x6 attention matrices, with a shared fixed scale/colorbar
  fig,axs=plt.subplots(9,8,figsize=(16,19));heads=['layer1_head1','layer1_head2','layer1_head3','layer2_head1','layer2_head2','layer2_head3'];titles=['Original','Ground-truth trimap','Layer 1 learned head 1','Layer 1 learned head 2','Layer 1 fixed mask head','Layer 2 learned head 1','Layer 2 learned head 2','Layer 2 fixed mask head']
  for c,t in enumerate(titles):axs[0,c].set_title(t,fontsize=8)
  imlast=None
  for r,row in enumerate(conditions):
   axs[r,0].imshow(image);axs[r,1].imshow(tri,cmap='viridis',vmin=1,vmax=3);axs[r,0].set_ylabel(f"{row['model_id'].replace('lambda_','λ=')}\n{row['condition']}\npred={LBL[row['pred']]} {row['probs'].max():.2f}",fontsize=7)
   for j,key in enumerate(heads,2):
    ax=axs[r,j]
    if key not in row['raw']:ax.set_facecolor('#eee');ax.text(.5,.5,'N/A\n(no fixed head)',ha='center',va='center',fontsize=7)
    else:
     h=row['raw'][key];h=h/max(float(h.max()),1e-12);imlast=ax.imshow(h,cmap='magma',vmin=0,vmax=1,interpolation='nearest');ax.set_xticks(np.arange(-.5,6,1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True);ax.grid(which='minor',color='white',linewidth=.4);ax.tick_params(which='both',bottom=False,left=False,labelbottom=False,labelleft=False)
   for ax in axs[r]:ax.axis('off')
  fig.colorbar(imlast,ax=axs[:,2:].ravel().tolist(),shrink=.65,label='query-mean attention (per-map max normalized)');fig.suptitle(f'{sid} | 6×6 attention-map comparison | GT {LBL[target]}',fontsize=12);fig.tight_layout(rect=[0,0,1,.98]);fig.savefig(ROOT/'figures/attention_maps'/f'{sid}_attention_comparison.png',dpi=150);plt.close(fig)
  # methods + overlays: original, actual categorical trimap, then five method maps
  fig,a=plt.subplots(9,7,figsize=(16,20));fig2,b=plt.subplots(9,7,figsize=(16,20));labels=['Original','Ground-truth trimap','Raw learned attention','Attention rollout (learned)','Pre-value Grad-CAM','Post-attention Grad-CAM','Integrated Gradients (positive)']
  for c,t in enumerate(labels):a[0,c].set_title(t,fontsize=8);b[0,c].set_title(t,fontsize=8)
  for r,row in enumerate(conditions):
   a[r,0].imshow(image);a[r,1].imshow(tri,cmap='viridis',vmin=1,vmax=3);b[r,0].imshow(image);b[r,1].imshow(tri,cmap='viridis',vmin=1,vmax=3);a[r,0].set_ylabel(f"{row['model_id'].replace('lambda_','λ=')}\n{row['condition']}\npred={LBL[row['pred']]}",fontsize=7);b[r,0].set_ylabel(f"{row['model_id'].replace('lambda_','λ=')}\n{row['condition']}",fontsize=7)
   hmkeys=['raw_learned_attention','attention_rollout_learned','pre_value_gradcam','post_attention_gradcam','integrated_gradients_positive']
   for j,k in enumerate(hmkeys,2):
    h=np.asarray(row['methods'][k],dtype=np.float32)
    if h.shape==(6,6):h=F.interpolate(torch.tensor(h).reshape(1,1,6,6),size=(96,96),mode='bilinear',align_corners=False)[0,0].numpy()
    if k=='raw_learned_attention' or k=='integrated_gradients_positive':h=h/max(float(h.max()),1e-12)
    a[r,j].imshow(h,cmap='coolwarm' if k.startswith('integrated') else 'magma',vmin=-1 if k.startswith('integrated') else 0,vmax=1)
    b[r,j].imshow(image);b[r,j].imshow(h,cmap='coolwarm' if k.startswith('integrated') else 'jet',vmin=-1 if k.startswith('integrated') else 0,vmax=1,alpha=.42)
   for ax in a[r]:ax.axis('off')
   for ax in b[r]:ax.axis('off')
  fig.suptitle(f'{sid} | GT target {LBL[target]} | rollout is attention propagation, not a class-gradient explanation',fontsize=12);fig.tight_layout(rect=[0,0,1,.98]);fig.savefig(ROOT/'figures/explanation_heatmaps'/f'{sid}_methods.png',dpi=150);plt.close(fig)
  fig2.suptitle(f'{sid} | same-image 0.42 overlays | GT target {LBL[target]}',fontsize=12);fig2.tight_layout(rect=[0,0,1,.98]);fig2.savefig(ROOT/'figures/explanation_overlays'/f'{sid}_overlays.png',dpi=150);plt.close(fig2)
  fig,ax=plt.subplots(9,3,figsize=(10,20))
  for r,row in enumerate(conditions):
   ax[r,0].imshow(image);ax[r,0].set_ylabel(f"{row['model_id'].replace('lambda_','λ=')}\n{row['condition']}\nGT {LBL[target]}\npred {LBL[row['pred']]}",fontsize=7);ax[r,1].imshow(image);ax[r,1].imshow(row['methods']['pre_value_gradcam'],cmap='jet',alpha=.42,vmin=0,vmax=1);ax[r,1].set_title('Pre-value Grad-CAM',fontsize=8);ax[r,2].imshow(image);ax[r,2].imshow(row['methods']['post_attention_gradcam'],cmap='jet',alpha=.42,vmin=0,vmax=1);ax[r,2].set_title('Post-attention Grad-CAM',fontsize=8)
   for q in range(3):ax[r,q].axis('off')
  fig.suptitle(f'{sid} | attribution target fixed to ground-truth {LBL[target]}',fontsize=12);fig.tight_layout(rect=[0,0,1,.98]);fig.savefig(ROOT/'figures/gradcam'/f'{sid}_gradcam_comparison.png',dpi=150);plt.close(fig)
 writecsv(ROOT/'tables/selected_explanation_localization.csv',metricrows)
 # Confusions from stored predictions
 cls=readcsv(ROOT/'tables/classification_long.csv');fig,axs=plt.subplots(3,3,figsize=(13,12))
 for ax,r in zip(axs.flat,cls):
  cm=np.asarray(json.loads(r['confusion_matrix_cat_dog']));ax.imshow(cm,cmap='Blues');ax.set_title(f"{r['model_id']} | {r['condition']}",fontsize=8);ax.set_xticks([0,1],['Cat','Dog']);ax.set_yticks([0,1],['Cat','Dog']);ax.set_xlabel('Predicted');ax.set_ylabel('True')
  for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center')
 for ax in axs.flat[len(cls):]:ax.axis('off')
 fig.tight_layout();fig.savefig(ROOT/'figures/confusion_matrices/confusion_matrices_all_conditions.png',dpi=180);plt.close(fig)
 # classification comparison
 wide=readcsv(ROOT/'tables/classification_all_lambda.csv');fig,axs=plt.subplots(1,2,figsize=(13,5));x=np.arange(4);width=.24
 for j,cond in enumerate(['uniform','trimap']):
  axs[0].bar(x+(j-.5)*width,[float(r[f'{cond}_accuracy']) for r in wide],width,label='Masked + '+cond.title());axs[1].bar(x+(j-.5)*width,[float(r[f'{cond}_macro_f1']) for r in wide],width,label='Masked + '+cond.title())
 axs[0].axhline(float(wide[0]['reference_accuracy']),color='black',ls='--',label='Reference baseline');axs[1].axhline(float(wide[0]['reference_macro_f1']),color='black',ls='--',label='Reference baseline')
 for ax,t in zip(axs,['Test accuracy','Test macro-F1']):ax.set_xticks(x,[f"λ={r['lambda']}" for r in wide]);ax.set_ylim(0,1);ax.set_title(t);ax.legend(fontsize=8)
 fig.tight_layout();fig.savefig(ROOT/'figures/classification_comparisons/classification_all_lambda.png',dpi=180);plt.close(fig)
 # localization comparison
 loc=readcsv(ROOT/'tables/localization_long.csv');fig,axs=plt.subplots(2,2,figsize=(14,9))
 for ax,key,title,field in [(axs[0,0],'learned_mean','Learned attention IoU','mean_iou'),(axs[0,1],'combined_all_heads','Combined all-head analysis IoU','mean_iou'),(axs[1,0],'learned_mean','Learned attention foreground mass','mean_foreground_mass'),(axs[1,1],'combined_all_heads','Combined all-head foreground mass','mean_foreground_mass')]:
  ref=next(z for z in loc if z['model_id']=='reference_baseline' and z['map_type']==key);ax.axhline(float(ref[field]),color='black',ls='--',label='Reference baseline')
  for cond in ['uniform','trimap']:
   vals=[]
   for l in LAM: vals.append(float(next(z for z in loc if z['model_id']==NAMES[l] and z['condition']==cond and z['map_type']==key)[field]))
   ax.plot(LAM,vals,marker='o',label='Masked + '+cond.title())
  ax.set_title(title);ax.set_xlabel('Training λ');ax.set_ylabel(field);ax.legend(fontsize=8)
 fig.tight_layout();fig.savefig(ROOT/'figures/localization_comparisons/localization_all_lambda.png',dpi=180);plt.close(fig)
 # Training history: full train CE/accuracy and validation accuracy; validation CE only where saved snapshots exist.
 import pandas as pd
 hb=pd.read_csv(DEPTH/'experiments/depth2_baseline/training_history.csv');fig,axs=plt.subplots(1,2,figsize=(13,5));axs[0].plot(hb.epoch,hb.train_loss,label='Reference train CE');axs[0].plot(hb.epoch,hb.validation_loss,label='Reference val CE');axs[1].plot(hb.epoch,hb.train_accuracy,label='Reference train accuracy');axs[1].plot(hb.epoch,hb.validation_accuracy,label='Reference val accuracy')
 for l in LAM:
  h=pd.read_csv(ROOT/'logs'/NAMES[l]/'training.csv');axs[0].plot(h.epoch,h.train_ce,label=f'λ={l:g} train CE');axs[1].plot(h.epoch,h.train_accuracy,label=f'λ={l:g} train accuracy');axs[1].plot(h.epoch,h.validation_accuracy,ls='--',label=f'λ={l:g} val accuracy')
  if l>0:axs[0].plot(h.epoch,h.train_alignment,ls=':',label=f'λ={l:g} alignment KL')
 axs[0].set_title('Training CE and alignment KL');axs[1].set_title('Training and validation accuracy')
 for ax in axs:ax.set_xlabel('Epoch');ax.legend(fontsize=7,ncol=2)
 fig.tight_layout();fig.savefig(ROOT/'figures/training_histories/training_histories.png',dpi=180);plt.close(fig)
 print('Selected explanations and aggregate figures rendered')
if __name__=='__main__':main()
