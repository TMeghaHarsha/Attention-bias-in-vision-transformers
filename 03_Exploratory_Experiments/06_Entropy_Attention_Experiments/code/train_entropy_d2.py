from pathlib import Path
import argparse,sys,json,random,time,hashlib,csv
import numpy as np
from PIL import Image,ImageEnhance
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score,f1_score
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from phase1.masking.dataset import breed_to_cat_dog,CLASS_TO_IDX
from results.next_research_phase.models.entropy_attention_d2 import inverse_entropy_d2

BASE=ROOT/'results/next_research_phase/entropy_attention'
SPLIT=ROOT/'experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json'
class Pets(Dataset):
 def __init__(self,ids,train):self.ids=ids;self.train=train;self.norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  stem=self.ids[i];p=ROOT/'images'/f'{stem}.jpg'
  if not p.exists():p=ROOT/'images'/f'{stem}.png'
  im=Image.open(p).convert('RGB').resize((96,96),Image.Resampling.BILINEAR)
  if self.train and random.random()<.5:im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
  if self.train:
   im=ImageEnhance.Brightness(im).enhance(random.uniform(.9,1.1));im=ImageEnhance.Contrast(im).enhance(random.uniform(.9,1.1));im=ImageEnhance.Color(im).enhance(random.uniform(.9,1.1))
  y=CLASS_TO_IDX[breed_to_cat_dog('_'.join(stem.split('_')[:-1]))]
  m=Image.open(ROOT/'trimaps'/f'{stem}.png').resize((96,96),Image.Resampling.NEAREST)
  return self.norm(transforms.ToTensor()(im)),y,torch.from_numpy(np.asarray(m).copy().astype(np.uint8))

def load_base(model,seed):
 path=ROOT/f'experiment_A_lambda_alignment/checkpoints/reference_baseline_seed{seed}/best_validation.pt'
 if not path.exists():path=ROOT/'experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt'
 ck=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(ck.get('model_state_dict',ck),strict=True)
 return path,hashlib.sha256(path.read_bytes()).hexdigest()

def evaluate(model,loader):
 model.eval();loss_sum=n=correct=0;ys=[];preds=[];probs=[];head_ent=[];head_gate=[];head_clip=[];head_peak=[];layer_maps=[[] for _ in range(4)];layer_maps_pre=[[] for _ in range(4)];occ_rows=[];known_rows=[]
 with torch.inference_mode():
  for x,y,mask in loader:
   logits=model(x);loss=F.cross_entropy(logits,y);loss_sum+=float(loss)*len(y);n+=len(y);correct+=(logits.argmax(1)==y).sum().item();ys.extend(y.tolist());preds.extend(logits.argmax(1).tolist());probs.extend(logits.softmax(1)[:,1].tolist())
   fg=(mask==1).float().reshape(len(x),6,16,6,16).permute(0,1,3,2,4).sum((3,4));known=((mask==1)|(mask==2)).float().reshape(len(x),6,16,6,16).permute(0,1,3,2,4).sum((3,4));occ_rows.extend((fg/known.clamp_min(1)).reshape(len(x),36).cpu().numpy());known_rows.extend((known>0).reshape(len(x),36).cpu().numpy())
   if not head_ent:
    head_ent=[[] for _ in range(4)];head_gate=[[] for _ in range(4)];head_clip=[[] for _ in range(4)];head_peak=[[] for _ in range(4)]
   idx=0
   for li,block in enumerate(model.layers):
    for hi,head in enumerate(block.self_attn.learned_heads):
     z=li*2+hi;h=head.last_entropy.flatten();g=head.last_gate.flatten();a=head.last_attention
     head_ent[z].extend(h.tolist());head_gate[z].extend(g.tolist());head_clip[z].append([float((g<=model.g_min+1e-7).float().mean()),float((g>=model.g_max-1e-7).float().mean())]);head_peak[z].extend(a.amax(-1).flatten().tolist());layer_maps[z].append(a.mean(1).cpu().numpy());layer_maps_pre[z].append(head.last_original_attention.mean(1).cpu().numpy())
 occ=np.asarray(occ_rows);known=np.asarray(known_rows,dtype=bool);target=occ>=.5;valid=known
 def loc_for(map_list):
  loc=[];candidates=np.linspace(0,1,101)
  for z in range(5):
   score=np.mean([np.concatenate(map_list[k],axis=0) for k in (range(4) if z==4 else [z])],axis=0);bestrow=None
   for th in candidates:
    pred=score>=th;inter=np.logical_and(pred,target)&valid;union=np.logical_or(pred,target)&valid;iou=inter.sum()/max(union.sum(),1)
    if bestrow is None or iou>bestrow['foreground_iou']:
     tp=inter.sum();precision=tp/max((pred&valid).sum(),1);recall=tp/max((target&valid).sum(),1)
     bestrow={'foreground_iou':float(iou),'threshold':float(th),'foreground_dice':float(2*tp/max((pred&valid).sum()+(target&valid).sum(),1)),'foreground_attention_mass':float(np.where(target&valid,score,0).sum()/max(score[valid].sum(),1e-12)),'background_attention_mass':float(np.where((~target)&valid,score,0).sum()/max(score[valid].sum(),1e-12)),'pointing_accuracy':float(np.mean([target[i,np.argmax(score[i])] for i in range(len(target)) if valid[i].any()])),'coverage':float(((pred&target)&valid).sum()/max((target&valid).sum(),1)),'precision':float(precision),'recall':float(recall)}
   loc.append(bestrow)
  return loc
 loc=loc_for(layer_maps);loc_pre=loc_for(layer_maps_pre)
 model.train()
 return {'validation_loss':loss_sum/n,'validation_accuracy':correct/n,'validation_macro_f1':f1_score(ys,preds,average='macro',zero_division=0),'validation_n':n,'entropy_head':head_ent,'gate_head':head_gate,'clip_head':head_clip,'peak_head':head_peak,'maps_head':layer_maps,'localization':loc,'localization_pre':loc_pre}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=42);ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--batch-size',type=int,default=64);ap.add_argument('--g-max',type=float,default=4.0);ap.add_argument('--detach',action=argparse.BooleanOptionalAction,default=True);ap.add_argument('--strength',type=float,default=1.0);ap.add_argument('--run-id',required=True);ap.add_argument('--lr',type=float,default=1e-4);a=ap.parse_args()
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4)
 split=json.loads(SPLIT.read_text(encoding='utf-8-sig'));train=DataLoader(Pets(split['train'],True),batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed),num_workers=0);val=DataLoader(Pets(split['validation'],False),batch_size=a.batch_size,shuffle=False,num_workers=0)
 model=inverse_entropy_d2(g_min=.25,g_max=a.g_max,detach_gate=a.detach,strength=a.strength);base,base_sha=load_base(model,a.seed)
 opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
 out=BASE/'checkpoints'/a.run_id;out.mkdir(parents=True,exist_ok=True);hist=[];best=-1;t0=time.perf_counter()
 for ep in range(1,a.epochs+1):
  model.train();tl=tn=tc=0.;epoch_ent=[[] for _ in range(4)];epoch_gate=[[] for _ in range(4)];epoch_clip=[[] for _ in range(4)];epoch_peak=[[] for _ in range(4)]
  for x,y,_mask in train:
   opt.zero_grad(set_to_none=True);logits=model(x);loss=F.cross_entropy(logits,y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);opt.step();tl+=float(loss.detach())*len(y);tn+=len(y);tc+=(logits.argmax(1)==y).sum().item()
   for li,b in enumerate(model.layers):
    for hi,h in enumerate(b.self_attn.learned_heads):
     z=li*2+hi;epoch_ent[z].extend(h.last_entropy.detach().flatten().tolist());epoch_gate[z].extend(h.last_gate.detach().flatten().tolist());g=h.last_gate.detach();epoch_clip[z].append([float((g<=model.g_min+1e-7).float().mean()),float((g>=a.g_max-1e-7).float().mean())]);epoch_peak[z].extend(h.last_attention.detach().amax(-1).flatten().tolist())
  sch.step();v=evaluate(model,val)
  row={'epoch':ep,'train_loss':tl/tn,'train_accuracy':tc/tn,'validation_loss':v['validation_loss'],'validation_accuracy':v['validation_accuracy'],'validation_macro_f1':v['validation_macro_f1'],'learning_rate':opt.param_groups[0]['lr'],'training_n':tn,'validation_n':v['validation_n']}
  for z,loc in enumerate(v['localization']):
   nm=f'layer{z//2+1}_head{z%2+1}' if z<4 else 'all_heads';row[f'{nm}_val_fg_iou']=loc['foreground_iou'];row[f'{nm}_val_fg_dice']=loc['foreground_dice'];row[f'{nm}_val_threshold']=loc['threshold'];row[f'{nm}_val_fg_attention_mass']=loc['foreground_attention_mass'];row[f'{nm}_val_bg_attention_mass']=loc['background_attention_mass'];row[f'{nm}_val_pointing_accuracy']=loc['pointing_accuracy'];row[f'{nm}_val_coverage']=loc['coverage']
   row[f'{nm}_val_pre_fg_iou']=v['localization_pre'][z]['foreground_iou'];row[f'{nm}_val_pre_threshold']=v['localization_pre'][z]['threshold'];row[f'{nm}_val_pre_fg_attention_mass']=v['localization_pre'][z]['foreground_attention_mass'];row[f'{nm}_val_pre_bg_attention_mass']=v['localization_pre'][z]['background_attention_mass']
  for z in range(4):
   row[f'layer{z//2+1}_head{z%2+1}_train_entropy_mean']=float(np.mean(epoch_ent[z]));row[f'layer{z//2+1}_head{z%2+1}_train_gate_mean']=float(np.mean(epoch_gate[z]));row[f'layer{z//2+1}_head{z%2+1}_train_gate_min_fraction']=float(np.mean([q[0] for q in epoch_clip[z]]));row[f'layer{z//2+1}_head{z%2+1}_train_gate_max_fraction']=float(np.mean([q[1] for q in epoch_clip[z]]));row[f'layer{z//2+1}_head{z%2+1}_train_attention_peak_mean']=float(np.mean(epoch_peak[z]))
   row[f'layer{z//2+1}_head{z%2+1}_val_entropy_mean']=float(np.mean(v['entropy_head'][z]));row[f'layer{z//2+1}_head{z%2+1}_val_gate_mean']=float(np.mean(v['gate_head'][z]));row[f'layer{z//2+1}_head{z%2+1}_val_gate_min_fraction']=float(np.mean([q[0] for q in v['clip_head'][z]]));row[f'layer{z//2+1}_head{z%2+1}_val_gate_max_fraction']=float(np.mean([q[1] for q in v['clip_head'][z]]));row[f'layer{z//2+1}_head{z%2+1}_val_attention_peak_mean']=float(np.mean(v['peak_head'][z]))
  hist.append(row);ck={'epoch':ep,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'scheduler_state_dict':sch.state_dict(),'seed':a.seed,'config':vars(a),'base_checkpoint':str(base.relative_to(ROOT)),'base_checkpoint_sha256':base_sha}
  torch.save(ck,out/f'epoch_{ep:02d}.pt')
  if row['validation_macro_f1']>best:best=row['validation_macro_f1'];torch.save(ck,out/'best_validation.pt')
  print(json.dumps({'run':a.run_id,**row}),flush=True)
 torch.save(ck,out/'final_epoch.pt');hdir=BASE/'histories';hdir.mkdir(exist_ok=True);(hdir/f'{a.run_id}.json').write_text(json.dumps(hist,indent=2));
 with (hdir/f'{a.run_id}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
 conf={'run_id':a.run_id,**vars(a),'g_min':.25,'epsilon':1e-8,'optimizer':'AdamW','weight_decay':1e-4,'scheduler':'CosineAnnealingLR','epochs':a.epochs,'training_seconds':time.perf_counter()-t0,'best_epoch':max(hist,key=lambda q:q['validation_macro_f1'])['epoch'],'best_validation_macro_f1':best,'initialization_checkpoint':str(base.relative_to(ROOT)),'initialization_sha256':base_sha,'split_manifest':str(SPLIT.relative_to(ROOT)),'split_counts':{k:len(split[k]) for k in ('train','validation','test')},'test_used':False}
 (BASE/'configs'/f'{a.run_id}.json').parent.mkdir(exist_ok=True);(BASE/'configs'/f'{a.run_id}.json').write_text(json.dumps(conf,indent=2));print('RUN_DONE',json.dumps(conf),flush=True)
if __name__=='__main__':main()
