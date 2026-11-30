from __future__ import annotations
import csv,json,math,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support
from torch.utils.data import DataLoader
from . import dataset as ds
from . import experiment_a_matrix_alignment as exp
from . import train_experiment_b as train
ROOT=Path(os.environ.get('EXPERIMENT_B_ROOT','results/experiment_B_validation_faithfulness_20261028_02'));DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LAM=(0.,.05,.10,.20);SEEDS=(42,43,44);NAMES={l:f'lambda_{l:0.2f}'.replace('.','p') for l in LAM}
class EvalDS(exp.CachedMatrixDataset):
 def __getitem__(self,i):
  x,m,y,pix,occ=self.rows[i];return x,m,y,pix,occ,i

def writecsv(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def savej(p,o):p.write_text(json.dumps(o,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x) if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def cls_metrics(y,p):
 pr,re,f1,_=precision_recall_fscore_support(y,p,labels=[0,1],average=None,zero_division=0);mp,mr,mf,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
 return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(mf),'macro_precision':float(mp),'macro_recall':float(mr),'cat_precision':float(pr[0]),'cat_recall':float(re[0]),'cat_f1':float(f1[0]),'dog_precision':float(pr[1]),'dog_recall':float(re[1]),'dog_f1':float(f1[1]),'confusion_matrix_cat_dog':confusion_matrix(y,p,labels=[0,1]).tolist(),'n':len(y)}
def model_id(kind,lam,seed):return f'reference_baseline_seed{seed}' if kind=='reference_baseline' else f'{NAMES[lam]}_seed{seed}'
def construct(kind):return train.make_model(kind)
def get_att_maps(layers,masked):
 a=torch.stack(layers,dim=1) # B,L,H,Q,K
 b,L,H,Q,K=a.shape
 maps={}
 for l in range(L):
  for h in range(2):maps[f'layer{l+1}_head{h+1}']=a[:,l,h].mean(-2).reshape(b,6,6).detach().cpu().numpy()
 maps['learned_mean']=a[:,:,:2].mean((1,2,3)).reshape(b,6,6).detach().cpu().numpy()
 maps['combined_all_heads']=a.mean((1,2,3)).reshape(b,6,6).detach().cpu().numpy()
 return maps
def infer(model,masked,loader,triplets,condition):
 model.eval();out=[];ys=[];ps=[]
 with torch.no_grad():
  for x,m,y,pix,occ,idx in loader:
   xx=x.to(DEVICE);mm=m.to(DEVICE);used=torch.full_like(mm,1/36) if condition=='uniform' else mm
   if masked:logits,_=model(xx,mask=used,return_attn=True)
   else:logits,_=model(xx,return_attn=True)
   probs=logits.softmax(-1).cpu().numpy();pred=logits.argmax(-1).cpu().numpy();maps=get_att_maps(model.layer_attention_maps,masked)
   for b in range(len(y)):
    patches={k:v[b].astype(np.float32) for k,v in maps.items()};ident=Path(triplets[int(idx[b])][0]).stem
    out.append({'sample_id':ident,'label':int(y[b]),'prediction':int(pred[b]),'prob_cat':float(probs[b,0]),'prob_dog':float(probs[b,1]),'confidence':float(probs[b].max()),'gt':pix[b].numpy().astype(bool),'maps':patches})
   ys.extend(y.tolist());ps.extend(pred.tolist())
 return cls_metrics(ys,ps),out
def upsample(patch):
 x=torch.tensor(patch,dtype=torch.float32).reshape(1,1,6,6);x=F.interpolate(x,size=(96,96),mode='bilinear',align_corners=False)[0,0].numpy();return x/max(float(x.max()),1e-12)
def tune_thresholds(rows):
 keys=rows[0]['maps'].keys();ts=np.linspace(.05,.95,19);result={}
 for k in keys:
  hs=[upsample(r['maps'][k]) for r in rows];best=(-1.,.5)
  for t in ts:
   scores=[]
   for r,h in zip(rows,hs):
    g=r['gt'];m=h>=t;u=np.logical_or(m,g).sum();scores.append(float(np.logical_and(m,g).sum()/u) if u else 0.)
   v=float(np.mean(scores))
   if v>best[0]:best=(v,float(t))
  result[k]=best[1]
 return result
def loc_metrics(rows,thresholds,mid,condition,split):
 records=[];per=[]
 for k,t in thresholds.items():
  ious=[];masses=[]
  for r in rows:
   h=upsample(r['maps'][k]);g=r['gt'];p=h>=t;u=np.logical_or(p,g).sum();iou=float(np.logical_and(p,g).sum()/u) if u else 0.;mass=float(h[g].sum()/max(float(h.sum()),1e-12));ious.append(iou);masses.append(mass)
   if k=='learned_mean':per.append({'model_id':mid,'condition':condition,'split':split,'sample_id':r['sample_id'],'ground_truth':int(r['label']),'prediction':int(r['prediction']),'prob_cat':r['prob_cat'],'prob_dog':r['prob_dog'],'confidence':r['confidence'],'correct':r['label']==r['prediction'],'learned_mean_iou':iou,'learned_mean_foreground_mass':mass})
  records.append({'model_id':mid,'condition':condition,'split':split,'map_type':k,'threshold_from_validation':t,'mean_iou':float(np.mean(ious)),'std_iou':float(np.std(ious)),'foreground_mass_mean':float(np.mean(masses)),'foreground_mass_std':float(np.std(masses)),'n':len(rows)})
 return records,per
def summarize_cls(images,model,condition):
 byseed=[]
 for seed in SEEDS:
  r=[x for x in images if x['seed']==seed and x['model']==model and x['condition']==condition];byseed.append(cls_metrics([x['label'] for x in r],[x['prediction'] for x in r]))
 out={'model':model,'condition':condition}
 for k in ['accuracy','macro_f1','cat_precision','cat_recall','cat_f1','dog_precision','dog_recall','dog_f1']:
  v=[x[k] for x in byseed];out[k+'_mean']=float(np.mean(v));out[k+'_sd_across_seeds']=float(np.std(v,ddof=1))
 return out
def main():
 torch.set_num_threads(min(4,torch.get_num_threads()));global DEVICE;DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train.DEVICE=DEVICE
 images,trimaps=ds.detect_dataset_dirs(str(Path(__file__).resolve().parents[2]));samples,pair=ds.pair_images_and_trimaps(images,trimaps);split=json.loads((ROOT/'config/experiment_b_split_ids.json').read_text(encoding='utf-8'));byid={Path(p).stem:(p,ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)],m) for p,b,m in samples};val= [byid[s] for s in split['validation']];test=[byid[s] for s in split['test']]
 print('Caching corrected validation/test split...',flush=True);vds=EvalDS(val,False);tds=EvalDS(test,False);vl=DataLoader(vds,batch_size=64,shuffle=False,num_workers=0);tl=DataLoader(tds,batch_size=64,shuffle=False,num_workers=0)
 classrows=[];locrows=[];per=[];perclass=[];thresholds={};test_images=[];val_summary=[]
 arms=[('reference_baseline',None,False)]+[(NAMES[l],l,True) for l in LAM]
 for name,lam,masked in arms:
  for seed in SEEDS:
   mid=model_id('reference_baseline' if not masked else 'two_head_masked',lam,seed);p=ROOT/'checkpoints'/mid/'best_validation.pt';model=construct('reference_baseline' if not masked else 'two_head_masked');cp=torch.load(p,map_location=DEVICE,weights_only=False);model.load_state_dict(cp['model_state_dict'])
   conditions=['reference'] if not masked else ['uniform','trimap']
   for condition in conditions:
    vc,vr=infer(model,masked,vl,val,'uniform' if condition=='reference' else condition);tc,tr=infer(model,masked,tl,test,'uniform' if condition=='reference' else condition)
    th=tune_thresholds(vr);thresholds[f'{mid}::{condition}']=th;lr,pr=loc_metrics(tr,th,mid,condition,'test');locrows+=lr;per+=pr
    cls=tc;classrow={'model_id':mid,'model':name,'lambda':('reference' if lam is None else lam),'seed':seed,'condition':condition,'checkpoint':str(p),'checkpoint_epoch':int(cp['epoch']),**cls};classrows.append(classrow)
    vrow={'model_id':mid,'model':name,'seed':seed,'condition':condition,'checkpoint_epoch':int(cp['epoch']),**vc};val_summary.append(vrow)
    yall=[r['label'] for r in tr];pall=[r['prediction'] for r in tr]
    for c,label in [(0,'Cat'),(1,'Dog')]:
     idx=[i for i,y in enumerate(yall) if y==c];predc=[pall[i] for i in idx];perclass.append({'model_id':mid,'model':name,'seed':seed,'condition':condition,'class':label,'support':len(idx),'recall':float(np.mean(np.array(predc)==c)),'predicted_as_cat':sum(v==0 for v in predc),'predicted_as_dog':sum(v==1 for v in predc)})
    for r in tr:test_images.append({'seed':seed,'model':name,'model_id':mid,'condition':condition,'sample_id':r['sample_id'],'label':r['label'],'prediction':r['prediction'],'prob_cat':r['prob_cat'],'prob_dog':r['prob_dog'],'confidence':r['confidence']})
   print(f'Evaluated {mid}',flush=True)
 writecsv(ROOT/'tables/classification_metrics.csv',classrows);writecsv(ROOT/'tables/localization_metrics.csv',locrows);writecsv(ROOT/'tables/per_image_results.csv',per);writecsv(ROOT/'tables/per_class_predictions.csv',perclass);writecsv(ROOT/'tables/validation_metrics.csv',val_summary);writecsv(ROOT/'tables/test_probabilities.csv',test_images);savej(ROOT/'predictions/localization_thresholds.json',thresholds)
 # Per-seed matched comparisons against fresh baseline in same seed.
 matched=[]
 for seed in SEEDS:
  baseline=next(x for x in classrows if x['model']=='reference_baseline' and x['seed']==seed and x['condition']=='reference')
  baseloc=next(x for x in locrows if x['model_id']==model_id('reference_baseline',None,seed) and x['condition']=='reference' and x['map_type']=='learned_mean')
  for lam in LAM:
   for cond in ['uniform','trimap']:
    masked_id=model_id('two_head_masked',lam,seed);r=next(x for x in classrows if x['model_id']==masked_id and x['condition']==cond);l=next(x for x in locrows if x['model_id']==masked_id and x['condition']==cond and x['map_type']=='learned_mean')
    matched.append({'seed':seed,'lambda':lam,'condition':cond,'baseline_accuracy':baseline['accuracy'],'masked_accuracy':r['accuracy'],'accuracy_delta_pp':100*(r['accuracy']-baseline['accuracy']),'baseline_macro_f1':baseline['macro_f1'],'masked_macro_f1':r['macro_f1'],'macro_f1_delta_pp':100*(r['macro_f1']-baseline['macro_f1']),'baseline_learned_iou':baseloc['mean_iou'],'masked_learned_iou':l['mean_iou'],'learned_iou_delta_pp':100*(l['mean_iou']-baseloc['mean_iou']),'baseline_fg_mass':baseloc['foreground_mass_mean'],'masked_fg_mass':l['foreground_mass_mean']})
 writecsv(ROOT/'tables/matched_seed_results.csv',matched)
 print('Sweep evaluation complete.',flush=True)
if __name__=='__main__':main()
