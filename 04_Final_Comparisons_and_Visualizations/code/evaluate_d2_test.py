"""Held-out D2 classification/segmentation inference. Never feeds test trimaps to model inputs."""
from pathlib import Path
import sys,json,csv,time,hashlib,argparse,os
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from torchvision import transforms
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,precision_recall_fscore_support,
 roc_auc_score,average_precision_score,matthews_corrcoef,confusion_matrix,brier_score_loss)
ROOT=Path(__file__).resolve().parents[2]
COMMON=ROOT/'01_Common_Code'/'code'
sys.path.insert(0,str(COMMON))
DATA_ROOT=Path(os.environ.get('BTP_DATA_ROOT', ROOT.parent))
SAL_CACHE=Path(os.environ.get('BTP_SALIENCY_CACHE', DATA_ROOT/'saliency_maps'/'cache'))
from shared_models.phase1_model import two_head_baseline,two_head_masked
from shared_models.research_models import multitask_d2,salient_guided_d2,attention_bias_d2

class TestSet(Dataset):
 def __init__(self,ids,need_sal):self.ids=ids;self.need_sal=need_sal;self.norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  stem=self.ids[i];p=DATA_ROOT/'images'/f'{stem}.jpg'
  if not p.exists():p=DATA_ROOT/'images'/f'{stem}.png'
  x=Image.open(p).convert('RGB').resize((96,96),Image.Resampling.BILINEAR)
  m=Image.open(DATA_ROOT/'trimaps'/f'{stem}.png').resize((96,96),Image.Resampling.NEAREST)
  cats={'abyssinian','bengal','birman','bombay','british_shorthair','egyptian_mau','maine_coon','persian','ragdoll','russian_blue','siamese','sphynx'}
  y=0 if '_'.join(stem.split('_')[:-1]).lower() in cats else 1
  s=torch.empty(0)
  if self.need_sal:
   with np.load(SAL_CACHE/f'{stem}.npz') as z:s=torch.tensor(np.asarray(z['normalized'],dtype=np.float32))
  return self.norm(transforms.ToTensor()(x)),y,stem,torch.from_numpy(np.asarray(m).copy().astype(np.uint8)),s

def unwrap(path,model):
 ck=torch.load(path,map_location='cpu',weights_only=True);state=ck.get('model_state_dict',ck);model.load_state_dict(state,strict=True);model.eval();return ck

def ece(y,p,bins=15):
 conf=p.max(1);pred=p.argmax(1);v=0.
 for i in range(bins):
  lo=i/bins;hi=(i+1)/bins;mask=(conf>=lo)&(conf<hi if i<bins-1 else conf<=hi)
  if mask.any():v+=mask.mean()*abs((pred[mask]==y[mask]).mean()-conf[mask].mean())
 return float(v)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--models',nargs='*',default=['ordinary','fixed','kl040','sm_guided','multitask']);a=ap.parse_args()
 torch.set_num_threads(4)
 out=ROOT/'04_Final_Comparisons_and_Visualizations';ids=json.loads((ROOT/'10_Reproducibility/split_ids.json').read_text(encoding='utf-8-sig'))['test']
 spec={
 'ordinary':('Ordinary D2 ViT',two_head_baseline,'02_Final_Models/01_Ordinary_D2_Baseline/results/checkpoints/best_validation.pt',False),
 'fixed':('Fixed mask-guided D2',two_head_masked,'02_Final_Models/02_Fixed_Mask_Guided_D2/results/checkpoints/best_validation.pt',False),
 'kl040':('KL alignment D2 lambda=0.40',two_head_masked,'02_Final_Models/03_KL_Alignment_D2/results/checkpoints/best_validation.pt',False),
 'multitask':('Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)',multitask_d2,'02_Final_Models/05_MultiTask_Segmentation_Classification_D2/results/checkpoints/multitask_lam1_seed42_best_validation.pt',False),
 'sm_guided':('SM-ViT-inspired D2 adaptation',salient_guided_d2,'02_Final_Models/04_SM_ViT_Inspired_D2/results/checkpoints/best_validation.pt',True),
}
 all_pred=[];metric_rows=[];segrows=[]
 for key in a.models:
  name,factory,rel,needs_sal=spec[key];ckp=ROOT/rel
  if not ckp.exists():print('SKIP',key,'checkpoint missing',rel);continue
  model=factory();ck=unwrap(ckp,model);loader=DataLoader(TestSet(ids,needs_sal),batch_size=32,shuffle=False,num_workers=0)
  ys=[];ps=[];seg_inter=seg_fg_union=seg_bg_inter=seg_bg_union=tp=fp=fn=pix_correct=pix_total=0;infer=0.;per=[]
  for x,y,stems,trimap,sal in loader:
   y=torch.as_tensor(y,dtype=torch.long);t=time.perf_counter()
   with torch.inference_mode():
    if key=='ordinary':logits=model(x)
    elif key in ('fixed','kl040'):logits=model(x,mask=torch.full((len(x),36),1/36))
    elif key=='multitask':logits,seg=model(x)
    else:logits=model(x,saliency=sal)
   infer+=time.perf_counter()-t;p=logits.softmax(1).cpu().numpy();pred=p.argmax(1);ys.extend(y.numpy());ps.extend(p)
   for i,stem in enumerate(stems):
    row={'model':name,'image_id':stem,'true_label':int(y[i]),'predicted_label':int(pred[i]),'cat_probability':float(p[i,0]),'dog_probability':float(p[i,1]),'correct':bool(pred[i]==y[i])}
    if key=='multitask':
     pr=(seg[i,0].sigmoid().cpu().numpy()>=.5);gt=(trimap[i].numpy()==1);bg=~gt
     inter=int((pr&gt).sum());union=int((pr|gt).sum());bi=int((~pr&bg).sum());bu=int((~pr|bg).sum())
     seg_inter+=inter;seg_fg_union+=union;seg_bg_inter+=bi;seg_bg_union+=bu;tp+=inter;fp+=int((pr&~gt).sum());fn+=int((~pr&gt).sum());pix_correct+=int((pr==gt).sum());pix_total=pr.size
     row['predicted_segmentation_path']=f"02_Final_Models/05_MultiTask_Segmentation_Classification_D2/results/evaluation/segmentation/predicted_segmentations/{stem}.png"
     Image.fromarray(pr.astype(np.uint8)*255).save(ROOT/row['predicted_segmentation_path'])
    per.append(row)
  all_pred.extend(per)
  y=np.array(ys);p=np.asarray(ps);pred=p.argmax(1);prc=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
  cm=confusion_matrix(y,pred,labels=[0,1]);m={'model':name,'checkpoint':str(ckp.relative_to(ROOT)),'checkpoint_epoch':ck.get('epoch'),'test_n':len(y),'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_precision':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[0],'macro_recall':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[1],'macro_f1':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[2],'weighted_f1':precision_recall_fscore_support(y,pred,average='weighted',zero_division=0)[2],'cat_precision':prc[0][0],'cat_recall':prc[1][0],'cat_f1':prc[2][0],'dog_precision':prc[0][1],'dog_recall':prc[1][1],'dog_f1':prc[2][1],'roc_auc':roc_auc_score(y,p[:,1]),'pr_auc':average_precision_score(y,p[:,1]),'mcc':matthews_corrcoef(y,pred),'brier_score':brier_score_loss(y,p[:,1]),'ece_15_bins':ece(y,p),'confusion_matrix':cm.tolist(),'inference_seconds_total':infer,'inference_ms_per_image':1000*infer/len(y),'parameters':sum(q.numel() for q in model.parameters() if q.requires_grad)}
  if key=='multitask':
   m.update({'foreground_iou':seg_inter/seg_fg_union if seg_fg_union else 1.,'background_iou':seg_bg_inter/seg_bg_union if seg_bg_union else 1.,'mean_iou':((seg_inter/seg_fg_union)+(seg_bg_inter/seg_bg_union))/2,'foreground_dice':2*seg_inter/(2*seg_inter+(seg_fg_union-seg_inter)) if seg_fg_union else 1.,'segmentation_precision':tp/(tp+fp) if tp+fp else 0.,'segmentation_recall':tp/(tp+fn) if tp+fn else 0.,'pixel_accuracy':pix_correct/(len(y)*96*96)})
   segrows.append(m)
  metric_rows.append(m);print(json.dumps(m),flush=True)
 cdir=out/'metrics';cdir.mkdir(parents=True,exist_ok=True)
 if metric_rows:
  metric_fields=list(dict.fromkeys(k for row in metric_rows for k in row))
  with (cdir/'test_metrics.csv').open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=metric_fields);w.writeheader();w.writerows({k:row.get(k,'N/A') for k in metric_fields} for row in metric_rows)
  prediction_fields=list(dict.fromkeys(k for row in all_pred for k in row))
  with (cdir/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=prediction_fields);w.writeheader();w.writerows({k:row.get(k,'N/A') for k in prediction_fields} for row in all_pred)
 if segrows:
  with (out/'metrics/segmentation/test_metrics.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=segrows[0].keys());w.writeheader();w.writerows(segrows)
if __name__=='__main__':main()

 all_pred=[];metric_rows=[];segrows=[]
 for key in a.models:
  name,factory,rel,needs_sal=spec[key];ckp=ROOT/rel
  if not ckp.exists():print('SKIP',key,'checkpoint missing',rel);continue
  model=factory();ck=unwrap(ckp,model);loader=DataLoader(TestSet(ids,needs_sal),batch_size=32,shuffle=False,num_workers=0)
  ys=[];ps=[];seg_inter=seg_fg_union=seg_bg_inter=seg_bg_union=tp=fp=fn=pix_correct=pix_total=0;infer=0.;per=[]
  for x,y,stems,trimap,sal in loader:
   y=torch.as_tensor(y,dtype=torch.long);t=time.perf_counter()
   with torch.inference_mode():
    if key=='ordinary':logits=model(x)
    elif key in ('fixed','kl040'):logits=model(x,mask=torch.full((len(x),36),1/36))
    elif key=='multitask':logits,seg=model(x)
    else:logits=model(x,saliency=sal)
   infer+=time.perf_counter()-t;p=logits.softmax(1).cpu().numpy();pred=p.argmax(1);ys.extend(y.numpy());ps.extend(p)
   for i,stem in enumerate(stems):
    row={'model':name,'image_id':stem,'true_label':int(y[i]),'predicted_label':int(pred[i]),'cat_probability':float(p[i,0]),'dog_probability':float(p[i,1]),'correct':bool(pred[i]==y[i])}
    if key=='multitask':
     pr=(seg[i,0].sigmoid().cpu().numpy()>=.5);gt=(trimap[i].numpy()==1);bg=~gt
     inter=int((pr&gt).sum());union=int((pr|gt).sum());bi=int((~pr&bg).sum());bu=int((~pr|bg).sum())
     seg_inter+=inter;seg_fg_union+=union;seg_bg_inter+=bi;seg_bg_union+=bu;tp+=inter;fp+=int((pr&~gt).sum());fn+=int((~pr&gt).sum());pix_correct+=int((pr==gt).sum());pix_total=pr.size
     row['predicted_segmentation_path']=f"02_Final_Models/05_MultiTask_Segmentation_Classification_D2/results/evaluation/segmentation/predicted_segmentations/{stem}.png"
     Image.fromarray(pr.astype(np.uint8)*255).save(ROOT/row['predicted_segmentation_path'])
    per.append(row)
  all_pred.extend(per)
  y=np.array(ys);p=np.asarray(ps);pred=p.argmax(1);prc=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
  cm=confusion_matrix(y,pred,labels=[0,1]);m={'model':name,'checkpoint':str(ckp.relative_to(ROOT)),'checkpoint_epoch':ck.get('epoch'),'test_n':len(y),'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_precision':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[0],'macro_recall':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[1],'macro_f1':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[2],'weighted_f1':precision_recall_fscore_support(y,pred,average='weighted',zero_division=0)[2],'cat_precision':prc[0][0],'cat_recall':prc[1][0],'cat_f1':prc[2][0],'dog_precision':prc[0][1],'dog_recall':prc[1][1],'dog_f1':prc[2][1],'roc_auc':roc_auc_score(y,p[:,1]),'pr_auc':average_precision_score(y,p[:,1]),'mcc':matthews_corrcoef(y,pred),'brier_score':brier_score_loss(y,p[:,1]),'ece_15_bins':ece(y,p),'confusion_matrix':cm.tolist(),'inference_seconds_total':infer,'inference_ms_per_image':1000*infer/len(y),'parameters':sum(q.numel() for q in model.parameters() if q.requires_grad)}
  if key=='multitask':
   m.update({'foreground_iou':seg_inter/seg_fg_union if seg_fg_union else 1.,'background_iou':seg_bg_inter/seg_bg_union if seg_bg_union else 1.,'mean_iou':((seg_inter/seg_fg_union)+(seg_bg_inter/seg_bg_union))/2,'foreground_dice':2*seg_inter/(2*seg_inter+(seg_fg_union-seg_inter)) if seg_fg_union else 1.,'segmentation_precision':tp/(tp+fp) if tp+fp else 0.,'segmentation_recall':tp/(tp+fn) if tp+fn else 0.,'pixel_accuracy':pix_correct/(len(y)*96*96)})
   segrows.append(m)
  metric_rows.append(m);print(json.dumps(m),flush=True)
 cdir=out/'metrics';cdir.mkdir(parents=True,exist_ok=True)
 if metric_rows:
  metric_fields=list(dict.fromkeys(k for row in metric_rows for k in row))
  with (cdir/'test_metrics.csv').open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=metric_fields);w.writeheader();w.writerows({k:row.get(k,'N/A') for k in metric_fields} for row in metric_rows)
  prediction_fields=list(dict.fromkeys(k for row in all_pred for k in row))
  with (cdir/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=prediction_fields);w.writeheader();w.writerows({k:row.get(k,'N/A') for k in prediction_fields} for row in all_pred)
 if segrows:
  with (out/'metrics/segmentation/test_metrics.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=segrows[0].keys());w.writeheader();w.writerows(segrows)
if __name__=='__main__':main()
