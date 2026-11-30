"""Controlled D2 experiment: two learned heads, with and without mask alignment."""
from __future__ import annotations
import argparse, csv, json, random, time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from . import dataset as ds
from .model import two_head_baseline

def alignment_loss(attention, occupancy, eps=1e-8):
    """attention (B,L,H,N,N), occupancy (B,N) containing patch foreground fractions."""
    if attention.ndim != 5 or occupancy.ndim != 2 or attention.shape[0] != occupancy.shape[0] or attention.shape[-1] != occupancy.shape[-1]:
        raise ValueError('Expected compatible attention (B,L,H,N,N) and occupancy (B,N)')
    q = torch.einsum('blhij,bj->blhi', attention, occupancy)
    return -torch.log(q + eps).mean()

def get_attn(model, images):
    model(images, return_attn=True)
    return torch.stack(model.layer_attention_maps, dim=1)

def make_loader(samples, cfg, train, shuffle=False):
    d=CachedAlignmentDataset(samples,train)
    return DataLoader(d,batch_size=cfg['training']['batch_size'],shuffle=shuffle,num_workers=0,
                      generator=torch.Generator().manual_seed(cfg['seed']))

class CachedAlignmentDataset(Dataset):
    """Cache decoded/transformed records once; share the exact tensors in both runs."""
    def __init__(self, samples, train):
        from PIL import ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES=True
        self.rows=[]
        transform=ds.JointTransform(96,16,train=train,return_occupancy=True)
        for path,label,mask_path in samples:
            try:
                image=Image.open(path).convert('RGB')
                mask=Image.open(mask_path) if mask_path else None
                item=transform(image,mask)
            except Exception:
                item=transform(Image.new('RGB',(96,96)),None)
            self.rows.append((item[0],item[1],item[2],label,item[3]))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]

def localize(attn, occupancy):
    # Mean incoming attention per key, aggregated over queries, heads and layers.
    r=attn.mean((1,2,3)); r=r/r.amax(1,keepdim=True).clamp_min(1e-12)
    return [(a.cpu().numpy(),(m>.5).cpu().numpy(),float(((a*m).sum()/a.sum().clamp_min(1e-12)).cpu())) for a,m in zip(r,occupancy)]

def iou_scores(loc, threshold):
    ans=[]
    for h,g,_ in loc:
        p=h>=threshold; u=np.logical_or(p,g).sum(); ans.append(float(np.logical_and(p,g).sum()/u) if u else 0.)
    return ans

def metrics(y,p):
    pr,re,f1,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
    return {'accuracy':float(accuracy_score(y,p)),'precision_macro':float(pr),'recall_macro':float(re),'f1_macro':float(f1),'confusion_matrix':confusion_matrix(y,p,labels=[0,1]).tolist(),'n':len(y)}

def write_csv(path,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def train(name,lam,cfg,tr,va,out,device):
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    model=two_head_baseline(**cfg['model']).to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg['training']['lr'],weight_decay=cfg['training']['weight_decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['training']['epochs']);ce=nn.CrossEntropyLoss();hist=[];best=-1
    cp=out/'checkpoints'/name;cp.mkdir(parents=True,exist_ok=True); start=time.time()
    for ep in range(1,cfg['training']['epochs']+1):
        model.train();s_ce=s_al=correct=n=0
        for x,_,_,y,m in tr:
            x,y,m=x.to(device),y.to(device),m.to(device);opt.zero_grad(set_to_none=True)
            if lam:
                logits=model(x,return_attn=True)[0];lc=ce(logits,y)
                a=torch.stack(model.layer_attention_maps,dim=1)
                la=alignment_loss(a,m)
            else:
                logits=model(x);lc=ce(logits,y);la=lc.new_zeros(())
            (lc+lam*la).backward();opt.step();b=len(y);s_ce+=lc.item()*b;s_al+=la.item()*b;correct+=(logits.argmax(1)==y).sum().item();n+=b
        sched.step();model.eval();vy=[];vp=[]
        with torch.no_grad():
            for x,_,_,y,_ in va: vp.extend(model(x.to(device)).argmax(1).cpu().tolist());vy.extend(y.tolist())
        va_acc=accuracy_score(vy,vp);hist.append({'epoch':ep,'train_ce':s_ce/n,'train_alignment':s_al/n,'train_total':(s_ce+lam*s_al)/n,'train_accuracy':correct/n,'validation_accuracy':float(va_acc),'learning_rate':opt.param_groups[0]['lr']})
        write_csv(out/'logs'/name/'training.csv',hist)
        torch.save({'model':model.state_dict(),'epoch':ep},cp/f'epoch_{ep:02d}.pt')
        torch.save({'model':model.state_dict(),'epoch':ep},cp/'final_epoch.pt')
        if va_acc>best: best=va_acc;torch.save({'model':model.state_dict(),'epoch':ep},cp/'best_validation.pt')
        print(f'{name} epoch {ep}/{cfg["training"]["epochs"]} CE={s_ce/n:.4f} align={s_al/n:.4f} val_acc={va_acc:.4f}',flush=True)
    return {'best_validation_accuracy':float(best),'seconds':time.time()-start,'history':hist}

def evaluate(model,checkpoint,loader,device):
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=False)['model']);model.eval();ys=[];ps=[];loc=[]
    with torch.no_grad():
        for x,_,_,y,m in loader:
            x=x.to(device);logits=model(x,return_attn=True)[0];a=torch.stack(model.layer_attention_maps,dim=1);ys.extend(y.tolist());ps.extend(logits.argmax(1).cpu().tolist());loc.extend(localize(a,m.to(device)))
    return metrics(ys,ps),loc,ys,ps

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--lambda',dest='lam',type=float,default=.1);ap.add_argument('--seed',type=int,default=42);a=ap.parse_args()
    out=Path(a.out);cfg={'seed':a.seed,'split':{'train':0.70,'validation':0.15,'test':0.15,'seed':42},'preprocessing':{'image_size':96,'patch_size':16,'rgb_normalization_mean':[0.485,0.456,0.406],'rgb_normalization_std':[0.229,0.224,0.225],'mask_foreground_value':1,'mask_boundary_values_treated_as_background':[2,3],'patch_occupancy':'mean foreground pixels per 16x16 patch','training_augmentation':'one cached random horizontal flip and color jitter per training image; validation/test resize only'},'model':{'img_size':96,'patch_size':16,'in_chans':3,'num_classes':2,'embed_dim':128,'num_layers':2,'head_dim':64,'mlp_dim':256,'dropout':.1,'cnn_hidden_dim':64,'learned_heads_per_layer':2,'mask_guided_heads':0},'training':{'epochs':a.epochs,'batch_size':64,'optimizer':'AdamW','lr':1e-4,'weight_decay':1e-4,'scheduler':'CosineAnnealingLR','num_workers':0,'selection':'highest validation accuracy'}}
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');root=Path(__file__).resolve().parents[2];im,tm=ds.detect_dataset_dirs(str(root));samples,pr=ds.pair_images_and_trimaps(im,tm);tr_s,va_s,te_s=ds.stratified_split(samples,seed=42)
    for p in ['config','logs/baseline','logs/alignment','checkpoints/baseline','checkpoints/alignment','tables','figures/training_curves','figures/attention_overlays','predictions']:(out/p).mkdir(parents=True,exist_ok=True)
    with open(out/'config/baseline_config.yaml','w') as f:yaml.safe_dump(cfg,f)
    acfg={**cfg,'lambda':a.lam};
    with open(out/'config/alignment_config.yaml','w') as f:yaml.safe_dump(acfg,f)
    with open(out/'config/experiment_metadata.json','w') as f:json.dump({'seed':a.seed,'split_seed':42,'device':str(device),'torch':torch.__version__,'pairing':pr.__dict__,'images_dir':im,'trimaps_dir':tm,'train':[Path(x[0]).stem for x in tr_s],'validation':[Path(x[0]).stem for x in va_s],'test':[Path(x[0]).stem for x in te_s]},f,indent=2)
    print('Caching fixed augmented training, validation, and test tensors...',flush=True)
    va=make_loader(va_s,cfg,False);te=make_loader(te_s,cfg,False)
    run={}
    for n,l in [('baseline',0.),('alignment',a.lam)]:
        tr=make_loader(tr_s,cfg,True,True)
        run[n]=train(n,l,cfg,tr,va,out,device)
    model=two_head_baseline(**cfg['model']).to(device);ev={}
    for name in ['baseline','alignment']:
        valc,vloc,_,_=evaluate(model,out/'checkpoints'/name/'best_validation.pt',va,device)
        testc,tloc,y,p=evaluate(model,out/'checkpoints'/name/'best_validation.pt',te,device)
        ts=np.linspace(.05,.95,19);scores=[np.mean(iou_scores(vloc,t)) for t in ts]
        ev[name]={'classification':testc,'threshold':float(ts[int(np.argmax(scores))]),'val_iou':float(max(scores)),'loc':tloc,'y':y,'p':p}
    threshold=float(np.mean([ev[n]['threshold'] for n in ev])); cls=[];locrows=[];per=[]
    for n in ev:
        z=ev[n];iv=iou_scores(z['loc'],threshold);cls.append({'model':n,**z['classification']});locrows.append({'model':n,'threshold':threshold,'mean_iou':float(np.mean(iv)),'std_iou':float(np.std(iv)),'median_iou':float(np.median(iv)),'mean_foreground_mass':float(np.mean([q[2] for q in z['loc']])),'std_foreground_mass':float(np.std([q[2] for q in z['loc']])),'n':len(iv)})
        for i,(q,m) in enumerate(zip(iv,z['loc'])):per.append({'model':n,'test_index':i,'image':Path(te_s[i][0]).name,'label':z['y'][i],'prediction':z['p'][i],'correct':int(z['y'][i]==z['p'][i]),'foreground_attention_mass':m[2],'attention_iou':q})
    write_csv(out/'tables/classification_metrics.csv',cls);write_csv(out/'tables/localization_metrics.csv',locrows);write_csv(out/'tables/per_image_results.csv',per);write_csv(out/'tables/per_seed_results.csv',[{'seed':a.seed,'model':r['model'],'accuracy':r['accuracy'],'f1_macro':r['f1_macro'],'mean_iou':locrows[i]['mean_iou'],'mean_foreground_mass':locrows[i]['mean_foreground_mass']} for i,r in enumerate(cls)])
    # Loss curves; test-selected examples: fixed first five plus min/max supervised IoU.
    fig,ax=plt.subplots(figsize=(7,4))
    for n in run:ax.plot([h['epoch'] for h in run[n]['history']],[h['train_total'] for h in run[n]['history']],label=n)
    ax.set(xlabel='Epoch',ylabel='Training objective',title='Training objectives');ax.legend();fig.tight_layout();fig.savefig(out/'figures/training_curves/loss_curves.png',dpi=200);fig.savefig(out/'figures/training_curves/loss_curves.svg');plt.close(fig)
    scores=iou_scores(ev['alignment']['loc'],threshold);chosen=list(range(min(5,len(scores))));rest=[i for i in range(len(scores)) if i not in chosen]
    if rest:chosen += [min(rest,key=lambda i:scores[i]),max(rest,key=lambda i:scores[i])]
    qrows=[]
    for i in chosen:
        image=Image.open(te_s[i][0]).convert('RGB').resize((96,96));mp=te_s[i][2];raw=np.array(Image.open(mp).resize((96,96),Image.NEAREST)) if mp else np.zeros((96,96));mask=raw==1
        fig,axs=plt.subplots(1,4,figsize=(12,3));axs[0].imshow(image);axs[0].set_title('Image');axs[1].imshow(mask,cmap='gray');axs[1].set_title('GT foreground')
        for j,n in enumerate(['baseline','alignment'],2):
            h=ev[n]['loc'][i][0].reshape(6,6);h=np.array(Image.fromarray(h.astype('float32')).resize((96,96),Image.BILINEAR));axs[j].imshow(image);axs[j].imshow(h,cmap='jet',alpha=.45,vmin=0,vmax=1);axs[j].set_title(f'{n}: IoU {iou_scores([ev[n]["loc"][i]],threshold)[0]:.2f}')
            axs[j].axis('off')
        for ax in axs[:2]:ax.axis('off')
        fig.tight_layout();fig.savefig(out/f'figures/attention_overlays/test_{i:04d}.png',dpi=180);plt.close(fig)
        qrows.append({'test_index':i,'image':Path(te_s[i][0]).name,'baseline_iou':iou_scores([ev['baseline']['loc'][i]],threshold)[0],'alignment_iou':scores[i],'rule':'first five split-order examples' if i<5 else ('lowest supervised IoU' if scores[i]==min(scores[j] for j in rest) else 'highest supervised IoU')})
    write_csv(out/'tables/qualitative_examples.csv',qrows)
    with open(out/'predictions/evaluation_metadata.json','w') as f:json.dump({'threshold':threshold,'threshold_rule':'mean validation IoU; average of two model-specific selected thresholds','best_checkpoints':{n:str(out/'checkpoints'/n/'best_validation.pt') for n in ev},'mask_free_inference':True},f,indent=2)
    with open(out/'predictions/raw_metrics.json','w') as f:json.dump({'runs':run,'evaluation':{n:{'classification':ev[n]['classification'],'threshold':ev[n]['threshold'],'validation_iou':ev[n]['val_iou']} for n in ev}},f,indent=2)
    print(f'Completed on {device}: {out}',flush=True)
if __name__=='__main__':main()
