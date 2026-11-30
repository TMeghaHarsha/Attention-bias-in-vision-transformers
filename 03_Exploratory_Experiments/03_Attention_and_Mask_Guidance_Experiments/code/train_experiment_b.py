from __future__ import annotations
import csv,hashlib,json,random,time,os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from . import dataset as ds
from . import experiment_a_matrix_alignment as exp
from .model import two_head_baseline,two_head_masked

ROOT=Path(os.environ.get('EXPERIMENT_B_ROOT','results/experiment_B_validation_faithfulness_20261028_02'))
EPOCHS=20;BATCH=64;LR=1e-4;WD=1e-4;IMG=96;PATCH=16;SEEDS=(42,43,44);LAMS=(0.,.05,.10,.20)

def sha_tensor(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def writecsv(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def savej(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,default=lambda x:float(x) if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def make_model(kind):
 kw=dict(img_size=96,patch_size=16,embed_dim=128,num_layers=2,head_dim=64,mlp_dim=256,dropout=.1,cnn_hidden_dim=64)
 return (two_head_baseline(**kw) if kind=='reference_baseline' else two_head_masked(**kw)).to(DEVICE)
def seedall(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def make_seeded_model(kind,seed):
 seedall(seed);model=make_model(kind)
 if kind=='reference_baseline':
  seedall(seed);return model,{'shared_tensor_count':0,'projection_mapping':'ordinary baseline initialization; training RNG reset after initialization'}
 # Initialize the masked model's shared tensors from a freshly constructed
 # baseline with the same seed, then preserve the masked model's architecture.
 seedall(seed);base=make_model('reference_baseline');bs=base.state_dict();ms=model.state_dict();copied=[]
 for key,value in bs.items():
  if key in ms and ms[key].shape==value.shape:
   ms[key]=value.detach().clone();copied.append(key)
  elif key.endswith('self_attn.out_proj.weight') and key in ms and ms[key].ndim==2 and value.ndim==2 and ms[key].shape[0]==value.shape[0] and ms[key].shape[1]>value.shape[1]:
   ms[key].zero_();ms[key][:,:value.shape[1]]=value.detach();copied.append(key+'[baseline columns; mask columns zero]')
 model.load_state_dict(ms)
 seedall(seed)
 return model,{'shared_tensor_count':len(copied),'shared_tensors':copied,'projection_mapping':'baseline columns copied; additional mask-head columns zero initialized'}

def train_one(kind,lam,seed,trds,vads):
 name='reference_baseline' if kind=='reference_baseline' else f'lambda_{lam:0.2f}'.replace('.','p')
 name=f'{name}_seed{seed}'
 model,init_record=make_seeded_model(kind,seed);init=sha_tensor(model.patch_embed.proj.weight)
 loader=DataLoader(trds,batch_size=BATCH,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
 val_loader=DataLoader(vads,batch_size=BATCH,shuffle=False,num_workers=0)
 opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS);ce=nn.CrossEntropyLoss()
 ck=ROOT/'checkpoints'/name;lg=ROOT/'logs'/name;ck.mkdir(parents=True,exist_ok=True);lg.mkdir(parents=True,exist_ok=True)
 hist=[];best=-1.;best_ep=0;start=time.time()
 maskbuf={k:v.clone() for k,v in model.mask_head_buffers().items()} if kind!='reference_baseline' else {}
 for ep in range(1,EPOCHS+1):
  model.train();sumce=sumal=0.;correct=n=0
  for x,m,y,_,_ in loader:
   x,m,y=x.to(DEVICE),m.to(DEVICE),y.to(DEVICE);opt.zero_grad(set_to_none=True)
   if kind=='reference_baseline':logits=model(x);al=logits.new_zeros(())
   elif lam==0:logits=model(x,mask=m);al=logits.new_zeros(())
   else:
    logits,_=model(x,mask=m,return_attn=True);att=torch.stack(model.layer_attention_maps,dim=1);al=exp.matrix_alignment_loss(att)
   lce=ce(logits,y);loss=lce+(lam*al if kind!='reference_baseline' else 0.)
   if not torch.isfinite(loss):raise FloatingPointError(f'{name} epoch {ep}')
   loss.backward();opt.step();bs=len(y);sumce+=float(lce.item())*bs;sumal+=float(al.item())*bs;correct+=int((logits.argmax(1)==y).sum());n+=bs
  sched.step();v=evaluate_baseline(model,val_loader,masked=(kind!='reference_baseline'))
  hist.append({'epoch':ep,'train_ce':sumce/n,'train_alignment':sumal/n,'weighted_alignment':(lam*sumal/n if kind!='reference_baseline' else 0.),'train_total':sumce/n+(lam*sumal/n if kind!='reference_baseline' else 0.),'train_accuracy':correct/n,'validation_ce':v['cross_entropy'],'validation_accuracy':v['accuracy'],'validation_macro_f1':v['macro_f1'],'validation_cat_recall':v['cat_recall'],'learning_rate':opt.param_groups[0]['lr']})
  state={'epoch':ep,'model_state_dict':model.state_dict(),'seed':seed,'lambda':lam,'architecture':kind,'config':{'epochs':EPOCHS,'batch_size':BATCH,'optimizer':'AdamW','lr':LR,'weight_decay':WD,'scheduler':'cosine','split':'experiment_b_split_ids.json'}}
  if ep in (5,10,15,20):torch.save(state,ck/f'epoch_{ep:02d}.pt')
  torch.save(state,ck/'final_epoch.pt')
  if v['accuracy']>best:
   best=v['accuracy'];best_ep=ep;torch.save({**state,'validation_accuracy':best},ck/'best_validation.pt')
  writecsv(lg/'training.csv',hist)
  print(f'{name} epoch {ep:02d}/20 ce={sumce/n:.4f} val_acc={v["accuracy"]:.4f} val_f1={v["macro_f1"]:.4f}',flush=True)
 if kind!='reference_baseline':
  for k,v in model.mask_head_buffers().items():
   if not torch.equal(v,maskbuf[k]):raise RuntimeError(f'mask head buffer changed: {k}')
 meta={'run':name,'architecture':kind,'lambda':lam,'seed':seed,'best_epoch':best_ep,'best_validation_accuracy':best,'epochs':EPOCHS,'training_seconds':time.time()-start,'initial_patch_embedding_sha256':init,'matched_initialization':init_record,'mask_head_buffers_unchanged':True if kind!='reference_baseline' else None,'checkpoint_selection':'highest validation accuracy under primary Uniform inference'}
 savej(lg/'run_metadata.json',meta);return meta

def evaluate_baseline(model,loader,masked=False):
 from sklearn.metrics import accuracy_score,precision_recall_fscore_support
 model.eval();ys=[];ps=[];ce=nn.CrossEntropyLoss(reduction='sum');loss=n=0
 with torch.no_grad():
  for x,m,y,_,_ in loader:
   xx=x.to(DEVICE);mm=m.to(DEVICE);yy=y.to(DEVICE);lg=model(xx,mask=torch.full_like(mm,1/36)) if masked else model(xx);loss+=float(ce(lg,yy));n+=len(y);ys.extend(y.tolist());ps.extend(lg.argmax(1).cpu().tolist())
  pr,re,f1,_=precision_recall_fscore_support(ys,ps,labels=[0,1],average=None,zero_division=0);mp,mr,mf,_=precision_recall_fscore_support(ys,ps,average='macro',zero_division=0)
  return {'cross_entropy':loss/n,'accuracy':float(accuracy_score(ys,ps)),'macro_f1':float(mf),'cat_precision':float(pr[0]),'cat_recall':float(re[0]),'dog_precision':float(pr[1]),'dog_recall':float(re[1])}

def main():
 global DEVICE
 torch.set_num_threads(min(4,torch.get_num_threads()));DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 images,trimaps=ds.detect_dataset_dirs(str(Path(__file__).resolve().parents[2]));samples,pair=ds.pair_images_and_trimaps(images,trimaps);ids=json.loads((ROOT/'config/experiment_b_split_ids.json').read_text(encoding='utf-8'));byid={Path(p).stem:(p,ds.CLASS_TO_IDX[ds.breed_to_cat_dog(b)],m) for p,b,m in samples};splits={s:[byid[k] for k in ids[s]] for s in ids}
 print('Caching corrected grouped split once...',flush=True);trds=exp.CachedMatrixDataset(splits['train'],True);vads=exp.CachedMatrixDataset(splits['validation'],False)
 allmeta=[];digests={}
 for seed in SEEDS:
  arms=[('reference_baseline',None)]+[('two_head_masked',lam) for lam in LAMS]
  for kind,lam in arms:
   meta=train_one(kind,lam,seed,trds,vads);allmeta.append(meta);digests.setdefault(str(seed),{})[meta['run']]=meta['initial_patch_embedding_sha256']
 (ROOT/'config'/'training_runs.json').write_text(json.dumps({'runs':allmeta,'device':str(DEVICE),'initialization_hashes':digests},indent=2),encoding='utf-8')
 # Per-seed initialization comparability: patch-embedding initialization is the same across architectures/weights at each seed.
 for seed,arms in digests.items():
  if len(set(arms.values()))!=1:raise RuntimeError(f'Initial patch embeddings not matched for seed {seed}: {arms}')
 print('Matched-seed training complete; initial patch embedding hashes agree.',flush=True)
if __name__=='__main__':main()

