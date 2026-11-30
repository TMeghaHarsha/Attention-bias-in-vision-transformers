"""Common frozen-split training runner for next-phase D2 models (train/validation only)."""
from pathlib import Path
import argparse,json,sys,random,time,hashlib,csv,os
import numpy as np
from PIL import Image,ImageEnhance
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[3]
COMMON=ROOT/'01_Common_Code'/'code'
sys.path.insert(0,str(COMMON))
DATA_ROOT=Path(os.environ.get('BTP_DATA_ROOT', ROOT.parent))
MODEL_DIR=Path(__file__).resolve().parents[1]
SAL_CACHE=Path(os.environ.get('BTP_SALIENCY_CACHE', DATA_ROOT/'saliency_maps'/'cache'))
from dataset.dataset import breed_to_cat_dog,CLASS_TO_IDX
from shared_models.research_models import salient_guided_d2,multitask_d2,attention_bias_d2,multitask_loss

class Pets(Dataset):
 def __init__(self,ids,train,needs_saliency):self.ids=ids;self.train=train;self.needs_saliency=needs_saliency;self.norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  stem=self.ids[i]; ip=DATA_ROOT/'images'/f'{stem}.jpg';mp=DATA_ROOT/'trimaps'/f'{stem}.png'
  if not ip.exists():ip=DATA_ROOT/'images'/f'{stem}.png'
  image=Image.open(ip).convert('RGB').resize((96,96),Image.Resampling.BILINEAR)
  mask=Image.open(mp).resize((96,96),Image.Resampling.NEAREST)
  sal=None
  if self.needs_saliency:
   z=np.load(SAL_CACHE/f'{stem}.npz')
   sal=Image.fromarray(np.uint8(np.asarray(z['normalized'],dtype=np.float32)*255)).resize((96,96),Image.Resampling.BILINEAR)
  if self.train and random.random()<.5:
   image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT);mask=mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
   if sal is not None:sal=sal.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
  if self.train:
   image=ImageEnhance.Brightness(image).enhance(random.uniform(.9,1.1));image=ImageEnhance.Contrast(image).enhance(random.uniform(.9,1.1));image=ImageEnhance.Color(image).enhance(random.uniform(.9,1.1))
  x=self.norm(transforms.ToTensor()(image));a=np.asarray(mask).copy();y=CLASS_TO_IDX[breed_to_cat_dog('_'.join(stem.split('_')[:-1]))]
  t=torch.from_numpy(a.astype(np.int64))
  if sal is None:s=torch.empty(0)
  else:s=transforms.ToTensor()(sal).squeeze(0).float()
  return x,y,t,s

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['multitask','sm_guided','attention_bias'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--lambda-seg',type=float,default=.5);p.add_argument('--ignore-boundary',action='store_true');p.add_argument('--beta',type=float,default=.5);p.add_argument('--bias-layers',type=int,nargs='*',default=[0,1]);p.add_argument('--run-id',required=True);args=p.parse_args()
 random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(4)
 ids=json.loads((ROOT/'10_Reproducibility/split_ids.json').read_text(encoding='utf-8-sig'))
 sal=args.model!='multitask'
 tr=DataLoader(Pets(ids['train'],True,sal),batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(args.seed),num_workers=0)
 va=DataLoader(Pets(ids['validation'],False,sal),batch_size=args.batch_size,shuffle=False,num_workers=0)
 if args.model=='multitask':model=multitask_d2()
 elif args.model=='sm_guided':model=salient_guided_d2(coeff=.3)
 else:model=attention_bias_d2(beta=args.beta,bias_layers=args.bias_layers)
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
 out=MODEL_DIR/'results';ckdir=out/'checkpoints'/({'multitask':'multitask_vit','sm_guided':'sm_vit','attention_bias':'mask_attention_bias_vit'}[args.model])/args.run_id;ckdir.mkdir(parents=True,exist_ok=True)
 hist=[];best=-1;t0=time.perf_counter()
 for ep in range(1,args.epochs+1):
  model.train();ls=correct=n=seg_train=0.
  for x,y,mask,salmap in tr:
   opt.zero_grad(set_to_none=True)
   if args.model=='multitask':
    logits,seg=model(x);loss,parts=multitask_loss(logits,seg,y,mask,args.lambda_seg,args.ignore_boundary);seg_train+=float(parts['segmentation_bce_dice'])*len(y)
   else:
    logits=model(x,saliency=salmap);loss=F.cross_entropy(logits,y)
   loss.backward();opt.step();ls+=float(loss.detach())*len(y);correct+=(logits.argmax(1)==y).sum().item();n+=len(y)
  sch.step();model.eval();vl=vc=vn=inter=union=seg_val=0.
  with torch.no_grad():
   for x,y,mask,salmap in va:
    if args.model=='multitask':
     logits,seg=model(x);loss,parts=multitask_loss(logits,seg,y,mask,args.lambda_seg,args.ignore_boundary);seg_val+=float(parts['segmentation_bce_dice'])*len(y)
     pred=seg.sigmoid()>=.5;truth=mask[:,None]==1
     valid=(mask[:,None]!=3) if args.ignore_boundary else torch.ones_like(truth)
     inter+=((pred&truth)&valid).sum().item();union+=((pred|truth)&valid).sum().item()
    else:logits=model(x,saliency=salmap);loss=F.cross_entropy(logits,y)
    vl+=float(loss)*len(y);vc+=(logits.argmax(1)==y).sum().item();vn+=len(y)
  row={'epoch':ep,'train_loss':ls/n,'train_segmentation_loss':seg_train/n if args.model=='multitask' else None,'train_accuracy':correct/n,'validation_loss':vl/vn,'validation_segmentation_loss':seg_val/vn if args.model=='multitask' else None,'validation_accuracy':vc/vn,'learning_rate':opt.param_groups[0]['lr'],'lambda_seg':args.lambda_seg if args.model=='multitask' else None,'ignore_boundary':args.ignore_boundary if args.model=='multitask' else None,'validation_foreground_iou':inter/union if args.model=='multitask' and union else None,'beta':args.beta if args.model=='attention_bias' else None,'bias_layers':args.bias_layers if args.model=='attention_bias' else None}
  hist.append(row);print(json.dumps(row),flush=True)
  ck={'epoch':ep,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'scheduler_state_dict':sch.state_dict(),'seed':args.seed,'config':vars(args)}
  torch.save(ck,ckdir/f'epoch_{ep:02d}.pt')
  if row['validation_accuracy']>best:best=row['validation_accuracy'];torch.save(ck,ckdir/'best_validation.pt')
 torch.save(ck,ckdir/'final_epoch.pt')
 hdir=out/'training/histories';cdir=out/'training/configurations';hdir.mkdir(parents=True,exist_ok=True);cdir.mkdir(parents=True,exist_ok=True)
 (hdir/f'{args.run_id}_history.json').write_text(json.dumps(hist,indent=2));(cdir/f'{args.run_id}.json').write_text(json.dumps({**vars(args),'optimizer':'AdamW','lr':1e-4,'weight_decay':1e-4,'scheduler':'CosineAnnealingLR','epochs':args.epochs,'training_seconds':time.perf_counter()-t0,'best_epoch':max(hist,key=lambda r:r['validation_accuracy'])['epoch'],'best_validation_accuracy':best,'test_used':False},indent=2))
 print('RUN_DONE',args.run_id,'best_epoch',max(hist,key=lambda r:r['validation_accuracy'])['epoch'],'best_val_acc',best,'seconds',time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
