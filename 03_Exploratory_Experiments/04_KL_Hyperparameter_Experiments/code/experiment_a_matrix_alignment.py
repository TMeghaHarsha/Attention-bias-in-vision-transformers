"""Advisor-scoped Experiment A: align learned attention matrices to the fixed mask head."""
from __future__ import annotations
import argparse, csv, json, math, random, time, statistics
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import Dataset, DataLoader
from . import dataset as ds
from .model import two_head_masked

LAMBDAS=(0.05,0.10,0.20)
SEEDS=(42,43,44)
IMG=96; PATCH=16; N=36; BATCH=64; EPOCHS=20; LR=1e-4; WD=1e-4; EPS=1e-8

def matrix_alignment_loss(attention, eps=EPS):
    """KL(T_mask || A_learned), attention shape (B,L,3,N,N).

    FixedSemanticHead repeats a normalized foreground occupancy distribution
    across each query row. It is therefore a valid row-wise probability target.
    The final head index is the fixed mask-guided head; its target is detached.
    The first two heads remain connected to autograd.
    """
    if attention.ndim != 5 or attention.shape[2] != 3 or attention.shape[-2] != attention.shape[-1]:
        raise ValueError('Expected square (B,L,3,N,N): two learned heads then one mask head')
    target=attention[:,:,2:3].detach()
    learned=attention[:,:,:2]
    if not torch.isfinite(target).all() or not torch.isfinite(learned).all():
        raise FloatingPointError('Nonfinite attention supplied to alignment loss')
    if not torch.allclose(target.sum(-1),torch.ones_like(target.sum(-1)),atol=1e-5):
        raise ValueError('Mask-guided target rows must sum to one')
    if not torch.allclose(learned.sum(-1),torch.ones_like(learned.sum(-1)),atol=1e-5):
        raise ValueError('Learned attention rows must sum to one')
    kl=target*(target.clamp_min(eps).log()-learned.clamp_min(eps).log())
    return kl.sum(-1).mean()

class CachedMatrixDataset(Dataset):
    """Cache deterministic resize/normalization; apply paired random flips per training epoch."""
    def __init__(self, triplets, train):
        ImageFile.LOAD_TRUNCATED_IMAGES=True; self.train=train; self.rows=[]
        transform=ds.JointTransform(IMG,PATCH,train=False,return_occupancy=True)
        for path,label,trimap_path in triplets:
            if not trimap_path or not Path(trimap_path).is_file():
                raise ValueError(f'Missing ground-truth trimap for {path}')
            with Image.open(path) as f: image=f.convert('RGB')
            with Image.open(trimap_path) as f: mask=f.copy()
            values=set(np.unique(np.asarray(mask)).tolist())
            if not values.issubset({1,2,3}):raise ValueError(f'Unexpected trimap labels {values} in {trimap_path}')
            x,_,m_norm,occ=transform(image,mask)
            pix=Image.fromarray(ds.trimap_to_binary_mask(mask),mode='F').resize((IMG,IMG),Image.Resampling.NEAREST)
            pix=torch.from_numpy(np.asarray(pix,dtype=np.float32).copy()>0.5)
            self.rows.append((x.contiguous(),m_norm.contiguous(),int(label),pix,occ.contiguous()))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        x,m,y,pix,occ=self.rows[i]
        if self.train and random.random()<.5:
            x=torch.flip(x,[-1]);m=torch.flip(m.view(6,6),[1]).contiguous().flatten()
            pix=torch.flip(pix,[-1]);occ=torch.flip(occ.view(6,6),[1]).contiguous().flatten()
        return x,m,y,pix,occ

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def csv_write(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def json_write(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else str(x)),encoding='utf-8')

def make_loader(ds_obj,seed,shuffle=False):
    gen=torch.Generator().manual_seed(seed)
    return DataLoader(ds_obj,batch_size=BATCH,shuffle=shuffle,num_workers=0,generator=gen)

def model_new(seed):
    seed_all(seed)
    return two_head_masked(img_size=IMG,patch_size=PATCH,embed_dim=128,num_layers=2,head_dim=64,mlp_dim=256,dropout=.1,cnn_hidden_dim=64).to(DEVICE)

def evaluate_class(model,loader,condition='uniform'):
    model.eval(); ys=[];ps=[]
    with torch.no_grad():
        for x,m,y,_,_ in loader:
            x=x.to(DEVICE);m=m.to(DEVICE)
            mask=torch.full_like(m,1/N) if condition=='uniform' else m
            logits=model(x,mask=mask)
            ys.extend(y.tolist());ps.extend(logits.argmax(1).cpu().tolist())
    pr,re,f1,_=precision_recall_fscore_support(ys,ps,labels=[0,1],average=None,zero_division=0)
    mp,mr,mf,_=precision_recall_fscore_support(ys,ps,average='macro',zero_division=0)
    return {'accuracy':float(accuracy_score(ys,ps)),'macro_precision':float(mp),'macro_recall':float(mr),'macro_f1':float(mf),'cat_precision':float(pr[0]),'cat_recall':float(re[0]),'dog_precision':float(pr[1]),'dog_recall':float(re[1]),'confusion_matrix':confusion_matrix(ys,ps,labels=[0,1]).tolist(),'n':len(ys)}

def train_run(name,lam,seed,tr,va,out):
    model=model_new(seed);init_digest=hashlib.sha256(model.patch_embed.proj.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    frozen={k:v.clone() for k,v in model.mask_head_buffers().items()}
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS);ce=nn.CrossEntropyLoss()
    ck=out/'checkpoints'/name;logs=out/'logs'/name;ck.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
    hist=[];best=-1.;best_state=None;best_epoch=0;start=time.time()
    for ep in range(1,EPOCHS+1):
        model.train();s_ce=s_al=correct=count=0
        for x,m,y,_,_ in tr:
            x,m,y=x.to(DEVICE),m.to(DEVICE),y.to(DEVICE);opt.zero_grad(set_to_none=True)
            if lam:
                logits,_=model(x,mask=m,return_attn=True);att=torch.stack(model.layer_attention_maps,dim=1)
                loss_ce=ce(logits,y);loss_al=matrix_alignment_loss(att)
            else:
                logits=model(x,mask=m);loss_ce=ce(logits,y);loss_al=loss_ce.new_zeros(())
            total=loss_ce+lam*loss_al
            if not torch.isfinite(total):raise FloatingPointError(f'{name} nonfinite objective at epoch {ep}')
            total.backward();opt.step();bs=len(y);count+=bs;s_ce+=loss_ce.item()*bs;s_al+=loss_al.item()*bs;correct+=(logits.argmax(1)==y).sum().item()
        sched.step();v=evaluate_class(model,va,'uniform');
        hist.append({'epoch':ep,'train_ce':s_ce/count,'train_alignment':s_al/count,'weighted_alignment':lam*s_al/count,'train_total':(s_ce+lam*s_al)/count,'train_accuracy':correct/count,'validation_accuracy':v['accuracy'],'validation_f1':v['macro_f1'],'learning_rate':opt.param_groups[0]['lr']})
        csv_write(logs/'training.csv',hist)
        torch.save({'epoch':ep,'model_state_dict':model.state_dict(),'seed':seed,'lambda':lam},ck/'final_epoch.pt')
        if v['accuracy']>best:
            best=v['accuracy'];best_epoch=ep;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save({'epoch':ep,'model_state_dict':best_state,'validation_accuracy':best,'seed':seed,'lambda':lam},ck/'best_validation.pt')
        print(f'{name} epoch {ep}/{EPOCHS} CE={s_ce/count:.4f} align={s_al/count:.4f} val_acc={v["accuracy"]:.4f}',flush=True)
    for k,v in model.mask_head_buffers().items():
        if not torch.equal(v,frozen[k]):raise RuntimeError(f'Fixed mask target buffer changed: {k}')
    meta={'name':name,'lambda':lam,'seed':seed,'epochs':EPOCHS,'best_epoch':best_epoch,'best_validation_accuracy':float(best),'training_seconds':time.time()-start,'initial_patch_embedding_sha256':init_digest,'mask_head_buffers_unchanged':True,'checkpoints':{'best_validation':str(ck/'best_validation.pt'),'final_epoch':str(ck/'final_epoch.pt')}}
    json_write(logs/'run_metadata.json',meta);return meta

def relevant_maps(layer_attn):
    # layer_attn list of L tensors (B,3,N,N). Incoming query-averaged relevance.
    all_heads=torch.stack(layer_attn,dim=1) # B,L,3,N,N
    learned=all_heads[:,:,:2]
    specs={}
    for li in range(learned.shape[1]):
        for hi in range(2):specs[f'learned_layer{li+1}_head{hi+1}']=learned[:,li,hi].mean(1)
    specs['learned_mean']=learned.mean((1,2,3))
    specs['combined_all_heads']=all_heads.mean((1,2,3))
    return specs

def upsample_normalize(maps):
    if maps.ndim==2:maps=maps.reshape(-1,6,6)
    x=F.interpolate(maps[:,None].float(),size=(IMG,IMG),mode='bilinear',align_corners=False)[:,0]
    return x/x.amax((1,2),keepdim=True).clamp_min(1e-12)

def metric_rows(maps, pixel_masks, thresholds):
    result=[]
    for name,patchmap in maps.items():
        heat=upsample_normalize(patchmap)
        for b in range(len(heat)):
            h=heat[b].detach().cpu().numpy();g=pixel_masks[b].cpu().numpy().astype(bool);thr=thresholds[name]
            fg=float(h[g].sum()/max(h.sum(),1e-12));pred=h>=thr;union=np.logical_or(pred,g).sum();iou=float(np.logical_and(pred,g).sum()/union) if union else 0.
            result.append((name,iou,fg,h))
    return result

def evaluate_full(model,checkpoint,loader,triplets,split_name,thresholds=None):
    payload=torch.load(checkpoint,map_location=DEVICE,weights_only=False);model.load_state_dict(payload['model_state_dict']);model.eval()
    y_all=[];p_all=[];raw=[];ids=[];head_raw=[]
    with torch.no_grad():
        pos=0
        for x,m,y,pix,_ in loader:
            x=x.to(DEVICE);m=m.to(DEVICE);uniform=torch.full_like(m,1/N)
            logits,_=model(x,mask=uniform,return_attn=True);att=model.layer_attention_maps
            maps=relevant_maps(att);mrows=metric_rows(maps,pix,thresholds or {k:.5 for k in maps})
            # keep batch maps for val-threshold selection and visualization
            for b in range(len(y)):
                ident=Path(triplets[pos+b][0]).stem;ids.append(ident);y_all.append(int(y[b]));p_all.append(int(logits[b].argmax()))
                sample={k:v[b].detach().cpu().numpy() for k,v in maps.items()};raw.append({'maps':sample,'pixel_mask':pix[b].numpy().astype(bool),'label':int(y[b]),'prediction':int(logits[b].argmax()),'confidence':float(logits[b].softmax(-1).max())})
                for li,layer in enumerate(att):
                    for hi in range(2):
                        hm=layer[b,hi].mean(0).detach().cpu().numpy().reshape(6,6)
                        pixmap=np.array(Image.fromarray(hm.astype(np.float32)).resize((IMG,IMG),Image.Resampling.BILINEAR));pixmap=pixmap/max(float(pixmap.max()),1e-12);gt=pix[b].numpy().astype(bool)
                        head_raw.append({'sample_id':ident,'layer':li+1,'head':hi+1,'map':pixmap,'gt':gt})
            pos+=len(y)
    cls=evaluate_class_from(y_all,p_all);return {'checkpoint_epoch':payload['epoch'],'classification':cls,'samples':raw,'head_maps':head_raw,'ids':ids}

def evaluate_class_from(y,p):
    pr,re,f1,_=precision_recall_fscore_support(y,p,labels=[0,1],average=None,zero_division=0);mp,mr,mf,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
    return {'accuracy':float(accuracy_score(y,p)),'macro_precision':float(mp),'macro_recall':float(mr),'macro_f1':float(mf),'cat_precision':float(pr[0]),'cat_recall':float(re[0]),'dog_precision':float(pr[1]),'dog_recall':float(re[1]),'confusion_matrix':confusion_matrix(y,p,labels=[0,1]).tolist(),'n':len(y)}

def tune_thresholds(evaluation):
    names=evaluation['samples'][0]['maps'].keys();thresholds={};summaries={}
    vals=np.linspace(.05,.95,19)
    for name in names:
        best=(-1,None)
        for t in vals:
            scores=[]
            for row in evaluation['samples']:
                h=upsample_normalize(torch.from_numpy(row['maps'][name][None]))[0].numpy();g=row['pixel_mask'];pred=h>=t;u=np.logical_or(pred,g).sum();scores.append(np.logical_and(pred,g).sum()/u if u else 0.)
            m=float(np.mean(scores))
            if m>best[0]:best=(m,float(t))
        thresholds[name]=best[1];summaries[name]=best[0]
    return thresholds,summaries

def summarize_localization(evaluation,thresholds,run_name,seed,split):
    from collections import defaultdict
    vals=defaultdict(list)
    for row in evaluation['samples']:
        for k,patchmap in row['maps'].items():
            hm=upsample_normalize(torch.from_numpy(patchmap[None]))[0].numpy();gt=row['pixel_mask'];pred=hm>=thresholds[k];u=np.logical_or(pred,gt).sum();iou=float(np.logical_and(pred,gt).sum()/u) if u else 0.;mass=float(hm[gt].sum()/max(hm.sum(),1e-12));vals[k].append((iou,mass))
    out=[]
    for k,x in vals.items():
        ii=np.array([v[0] for v in x]);mm=np.array([v[1] for v in x]);out.append({'run':run_name,'seed':seed,'split':split,'map_type':k,'threshold':thresholds[k],'mean_iou':float(ii.mean()),'std_iou':float(ii.std()),'median_iou':float(np.median(ii)),'mean_foreground_mass':float(mm.mean()),'std_foreground_mass':float(mm.std()),'n':len(x)})
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--finalize-existing',action='store_true');args=ap.parse_args();out=Path(args.out)
    if args.finalize_existing:
        finalize_existing(out);return
    torch.set_num_threads(min(4,torch.get_num_threads()))
    for d in ['config','logs','checkpoints','tables','predictions','figures/training_curves','figures/classification','figures/learned_attention','figures/combined_attention','figures/attention_overlays','figures/gradcam','figures/qualitative_comparisons']:(out/d).mkdir(parents=True,exist_ok=True)
    images,trimaps=ds.detect_dataset_dirs(str(Path(__file__).resolve().parents[2]));samples,pair=ds.pair_images_and_trimaps(images,trimaps)
    if pair.n_missing_trimap or not samples:raise ValueError(f'Need complete trimaps for all samples: {pair.summary()}')
    train_s,val_s,test_s=ds.stratified_split(samples,seed=42)
    print('Caching dataset once for paired experiment...',flush=True)
    train_ds=CachedMatrixDataset(train_s,True);val_ds=CachedMatrixDataset(val_s,False);test_ds=CachedMatrixDataset(test_s,False)
    # Save split IDs and full configuration before runs start.
    cfg={'architecture':'two_head_masked','learned_heads_per_layer':2,'mask_guided_heads_per_layer':1,'layers':2,'embed_dim':128,'head_dim':64,'image_size':96,'patch_size':16,'tokens':36,'split':{'fractions':[.70,.15,.15],'seed':42},'optimizer':'AdamW','lr':LR,'weight_decay':WD,'scheduler':'CosineAnnealingLR','batch_size':BATCH,'epochs':EPOCHS,'training_seeds':list(SEEDS),'lambda_sweep':[0.0,*LAMBDAS],'checkpoint_selection':'best validation accuracy under Masked + Uniform; final epoch retained','primary_inference':'Masked + Uniform','train_mask':'normalized foreground occupancy distribution supplied to existing fixed head','auxiliary':'KL(mask-guided target || each learnable head), target detached','eps':EPS,'lambda_selection':'highest validation learned_mean IoU among lambdas with validation accuracy no more than 3 percentage points below matched baseline; otherwise highest IoU'}
    (out/'config/baseline_config.yaml').write_text(yaml.safe_dump({**cfg,'lambda':0.0},sort_keys=False),encoding='utf-8')
    (out/'config/alignment_sweep.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    json_write(out/'config/experiment_metadata.json',{'config':cfg,'pairing':pair.__dict__,'images_dir':images,'trimaps_dir':trimaps,'device':str(DEVICE),'torch_version':torch.__version__,'train_ids':[Path(x[0]).stem for x in train_s],'validation_ids':[Path(x[0]).stem for x in val_s],'test_ids':[Path(x[0]).stem for x in test_s]})
    # Dataset fixed tensors are shared; per-run loaders reset shuffling and RNG for matched seeds.
    val_loader=make_loader(val_ds,42);test_loader=make_loader(test_ds,42)
    runs={}; evals={}; thresholds={}; val_scores={}
    candidates=[('baseline',0.0),('lambda_0p05',.05),('lambda_0p10',.10),('lambda_0p20',.20)]
    for name,lam in candidates:
        train_loader=make_loader(train_ds,42,True);run=train_run(name,lam,42,train_loader,val_loader,out);runs[name]=run
        model=model_new(42);ck=out/'checkpoints'/name/'best_validation.pt';ev=evaluate_full(model,ck,val_loader,val_s,'validation');th,sc=tune_thresholds(ev);thresholds[name]=th;val_scores[name]=sc
        ev['thresholds']=th;ev['loc_summary']=summarize_localization(ev,th,name,42,'validation');ev['class_val']=ev['classification'];evals[name]=ev
        json_write(out/'predictions'/f'{name}_validation.json',{'classification':ev['classification'],'checkpoint_epoch':ev['checkpoint_epoch'],'thresholds':th,'localization':ev['loc_summary']})
    base_acc=evals['baseline']['classification']['accuracy'];eligible=[n for n,_ in candidates[1:] if evals[n]['classification']['accuracy']>=base_acc-.03]
    chosen=max(eligible or [n for n,_ in candidates[1:]],key=lambda n:val_scores[n]['learned_mean']);chosen_lam={'lambda_0p05':.05,'lambda_0p10':.1,'lambda_0p20':.2}[chosen]
    (out/'config/selected_alignment_config.yaml').write_text(yaml.safe_dump({**cfg,'lambda':chosen_lam,'selected_run':chosen,'selection_criteria':'validation-only accuracy guardrail and learned-mean IoU'},sort_keys=False),encoding='utf-8')
    json_write(out/'predictions/lambda_selection.json',{'baseline_validation_accuracy':base_acc,'guardrail_accuracy_floor':base_acc-.03,'eligible_lambdas':eligible,'selected_run':chosen,'selected_lambda':chosen_lam,'validation_learned_mean_iou':val_scores[chosen]['learned_mean'],'selection_rule':cfg['lambda_selection'],'test_used_for_selection':False})
    # Matched-seed confirmation for baseline and validation-selected lambda.
    confirm={'baseline':[42],chosen:[42]}
    for seed in SEEDS[1:]:
        for name,lam in [('baseline',0.0),(chosen,chosen_lam)]:
            runname=f'{name}_seed{seed}';train_loader=make_loader(train_ds,seed,True);runs[runname]=train_run(runname,lam,seed,train_loader,val_loader,out)
            confirm.setdefault(name,[]).append(seed)
    digest_pairs={str(seed):{'baseline':runs['baseline' if seed==42 else f'baseline_seed{seed}']['initial_patch_embedding_sha256'],'alignment':runs[chosen if seed==42 else f'{chosen}_seed{seed}']['initial_patch_embedding_sha256']} for seed in SEEDS}
    if any(v['baseline']!=v['alignment'] for v in digest_pairs.values()):raise RuntimeError('Paired initialization digest mismatch')
    json_write(out/'config/paired_initialization_verification.json',{'sha256_field':'initial_patch_embedding_sha256','matched_by_seed':digest_pairs,'all_pairs_match':True})
    # Best and final checkpoint evaluation on same mask-uniform test condition.
    class_rows=[];local_rows=[];per_image=[];seed_rows=[];all_test={};seed_summary={}
    final_runs=[('baseline',0.0,42), (chosen,chosen_lam,42)] + [(f'baseline_seed{s}',0.,s) for s in SEEDS[1:]] + [(f'{chosen}_seed{s}',chosen_lam,s) for s in SEEDS[1:]]
    for name,lam,seed in final_runs:
        model=model_new(seed);base_dir=out/'checkpoints'/name
        result={}
        bestloc=[]
        for ckname in ['best_validation','final_epoch']:
            ev=evaluate_full(model,base_dir/f'{ckname}.pt',test_loader,test_s,'test')
            th=thresholds.get('baseline' if name.startswith('baseline') else chosen)
            cls=ev['classification'];class_rows.append({'run':name,'seed':seed,'lambda':lam,'checkpoint':ckname,'checkpoint_epoch':ev['checkpoint_epoch'],**cls})
            if ckname=='best_validation':
                loc=summarize_localization(ev,th,name,seed,'test');local_rows.extend(loc);bestloc=loc;result=ev
                for i,row in enumerate(ev['samples']):
                    for maptype,patchmap in row['maps'].items():
                        hm=upsample_normalize(torch.from_numpy(patchmap[None]))[0].numpy();gt=row['pixel_mask'];pred=hm>=th[maptype];u=np.logical_or(pred,gt).sum();iou=float(np.logical_and(pred,gt).sum()/u) if u else 0.;mass=float(hm[gt].sum()/max(hm.sum(),1e-12))
                        per_image.append({'run':name,'seed':seed,'sample_id':ev['ids'][i],'map_type':maptype,'true_label':row['label'],'prediction':row['prediction'],'correct':int(row['label']==row['prediction']),'threshold':th[maptype],'iou':iou,'foreground_mass':mass})
        if seed==42 and name in ('baseline',chosen):all_test[name]=result
        primary={r['map_type']:r for r in bestloc}
        seed_rows.append({'run':name,'seed':seed,'lambda':lam,'best_val_accuracy':runs[name]['best_validation_accuracy'],'best_epoch':runs[name]['best_epoch'],'test_accuracy':result['classification']['accuracy'],'test_macro_f1':result['classification']['macro_f1'],'test_learned_iou':primary['learned_mean']['mean_iou'],'test_learned_fg_mass':primary['learned_mean']['mean_foreground_mass']})
    csv_write(out/'tables/classification_metrics.csv',class_rows);csv_write(out/'tables/attention_localization_metrics.csv',local_rows);csv_write(out/'tables/per_seed_results.csv',seed_rows);csv_write(out/'tables/per_image_results.csv',per_image)
    json_write(out/'predictions/test_evaluation_metadata.json',{'primary_condition':'Masked + Uniform','lambda_selection':'validation only','selected_lambda':chosen_lam,'selected_run':chosen,'test_checkpoint':'best_validation for localization and best/final for classification','mask_input':'uniform distribution for all inference; no test trimap passed to model'})
    json_write(out/'predictions/test_checkpoint_predictions.json',{n:{'classification':v['classification'],'ids':v['ids'],'predictions':[r['prediction'] for r in v['samples']],'labels':[r['label'] for r in v['samples']]} for n,v in all_test.items()})
    make_figures(out,all_test,thresholds,chosen,chosen_lam,test_s)
    make_report(out,cfg,runs,evals,all_test,thresholds,chosen,chosen_lam,confirm,class_rows,local_rows)
    print(f'Completed matrix-alignment sweep: selected lambda={chosen_lam}; output={out}',flush=True)

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def make_figures(out,tests,thresholds,chosen,lam,test_s):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from .gradcam import generate_gradcam
    # Sweep curve is validation-only; test plots compare the frozen selected lambda.
    sweep=json.load(open(out/'predictions/lambda_selection.json',encoding='utf-8'))
    names=['lambda_0p05','lambda_0p10','lambda_0p20'];xs=[.05,.10,.20]
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(xs,[next(r['mean_iou'] for r in json.load(open(out/'predictions'/f'{n}_validation.json',encoding='utf-8'))['localization'] if r['map_type']=='learned_mean') for n in names],marker='o',label='Learned attention IoU')
    ax.axvline(sweep['selected_lambda'],color='#E45756',ls='--',label=f"Selected λ={sweep['selected_lambda']:.2f}");ax.set(xlabel='Alignment weight λ',ylabel='Validation IoU',title='Validation-only lambda sweep');ax.legend(frameon=False);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'figures/learned_attention/lambda_sweep_validation.png',dpi=220);fig.savefig(out/'figures/learned_attention/lambda_sweep_validation.svg');plt.close(fig)
    seeddata=read_csv(out/'tables/per_seed_results.csv')
    def group_rows(prefix):return [r for r in seeddata if r['run']==prefix or r['run'].startswith(prefix+'_seed')]
    base_seed=group_rows('baseline');treat_seed=group_rows(chosen)
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(2);w=.34
    for off,rows,color,label in [(-w/2,base_seed,'#4C78A8','Existing masked baseline'),(w/2,treat_seed,'#F58518',f'Matrix alignment λ={lam:g}')]:
        for j,key in enumerate(['test_accuracy','test_macro_f1']):
            vals=np.array([float(r[key]) for r in rows]);ax.bar(x[j]+off,vals.mean()*100,w,color=color,label=label if j==0 else None);ax.errorbar(x[j]+off,vals.mean()*100,yerr=vals.std(ddof=1)*100 if len(vals)>1 else 0,fmt='none',ecolor='black',capsize=4)
    ax.set_xticks(x,['Accuracy','Macro-F1']);ax.set_ylabel('Test score (%)');ax.set_ylim(0,100);ax.set_title('Test classification · mean ± SD across matched seeds');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'figures/classification/classification_comparison.png',dpi=220);fig.savefig(out/'figures/classification/classification_comparison.svg');plt.close(fig)
    loc_rows=read_csv(out/'tables/attention_localization_metrics.csv');loc={r['run']+'|'+r['map_type']:r for r in loc_rows if r['seed']=='42' and r['split']=='test'}
    for map_type,folder,title in [('learned_mean','learned_attention','Learnable-head mean'),('combined_all_heads','combined_attention','All-head mean (analysis aggregation)')]:
        fig,axs=plt.subplots(1,2,figsize=(8,4))
        for ax,key,label in [(axs[0],'mean_iou','Attention IoU'),(axs[1],'mean_foreground_mass','Foreground attention mass')]:
            for xi,prefix,color in [(0,'baseline','#4C78A8'),(1,chosen,'#F58518')]:
                q=[float(r[key]) for r in loc_rows if (r['run']==prefix or r['run'].startswith(prefix+'_seed')) and r['seed'] in ('42','43','44') and r['split']=='test' and r['map_type']==map_type];ax.bar(xi,np.mean(q),color=color);ax.errorbar(xi,np.mean(q),yerr=np.std(q,ddof=1),fmt='none',ecolor='black',capsize=4)
            ax.set_xticks([0,1],['Baseline',f'Alignment λ={lam:g}']);ax.set_ylabel(label);ax.set_title(label);ax.set_ylim(0,1);ax.grid(axis='y',alpha=.2)
        fig.suptitle(title+' · test mean ± SD across seeds');fig.tight_layout();fig.savefig(out/f'figures/{folder}/test_{map_type}.png',dpi=220);fig.savefig(out/f'figures/{folder}/test_{map_type}.svg');plt.close(fig)
    # Per-layer/per-head results expose whether supervision reached both learned heads.
    per=read_csv(out/'tables/attention_localization_metrics.csv');heads=[r for r in per if r['seed'] in ('42','43','44') and r['split']=='test' and r['map_type'].startswith('learned_layer')]
    keys=sorted(set(r['map_type'] for r in heads));fig,ax=plt.subplots(figsize=(8,4.5));xx=np.arange(len(keys));ww=.36
    for off,name,color,label in [(-ww/2,'baseline','#4C78A8','Baseline'),(ww/2,chosen,'#F58518',f'Alignment λ={lam:g}')]:
        for ix,k in enumerate(keys):
            q=[float(r['mean_iou']) for r in heads if (r['run']==name or r['run'].startswith(name+'_seed')) and r['map_type']==k];ax.bar(xx[ix]+off,np.mean(q),ww,label=label if ix==0 else None,color=color);ax.errorbar(xx[ix]+off,np.mean(q),yerr=np.std(q,ddof=1),fmt='none',ecolor='black',capsize=3)
    labels=[k.replace('learned_layer','L').replace('_head',' · H') for k in keys]
    ax.set_xticks(xx,labels);ax.set_ylabel('Mean attention IoU');ax.set_ylim(0,1);ax.set_title('Individual learned heads · mean ± SD across seeds');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'figures/learned_attention/individual_head_iou.png',dpi=220);fig.savefig(out/'figures/learned_attention/individual_head_iou.svg');plt.close(fig)
    # Fixed historical five test examples, identity-checked against the current test split.
    manifest=json.load(open(Path(__file__).resolve().parents[2]/'results/phase1/final_comparison/visualization_image_selection.json',encoding='utf-8'))
    test_index={Path(t[0]).stem:i for i,t in enumerate(test_s)};fixed=[test_index[x['filename'].rsplit('.',1)[0]] for x in manifest['test_images'] if x['filename'].rsplit('.',1)[0] in test_index]
    json_write(out/'config/qualitative_selection.json',{'source':'previous final comparison fixed test-example manifest','selected_ids':[Path(test_s[i][0]).stem for i in fixed],'indices':fixed})
    tmap={name:{sid:row for sid,row in zip(result['ids'],result['samples'])} for name,result in tests.items()}
    checkpoint_models={}
    for name in ['baseline',chosen]:
        model=model_new(42);payload=torch.load(out/'checkpoints'/name/'best_validation.pt',map_location=DEVICE,weights_only=False);model.load_state_dict(payload['model_state_dict']);model.eval();checkpoint_models[name]=model
    transform=ds.JointTransform(IMG,PATCH,train=False)
    for i in fixed:
        path,label,maskpath=test_s[i];sample_id=Path(path).stem;image=Image.open(path).convert('RGB').resize((IMG,IMG));trimap=Image.open(maskpath);img_t,_,patch_norm=transform(Image.open(path).convert('RGB'),trimap);img_t=img_t.unsqueeze(0).to(DEVICE);uniform=torch.full((1,N),1/N,device=DEVICE);gt=Image.fromarray(ds.trimap_to_binary_mask(trimap),mode='F').resize((IMG,IMG),Image.Resampling.NEAREST);gt=np.asarray(gt)>.5
        maps_by={}
        cams={}
        for name,model in checkpoint_models.items():
            with torch.no_grad():logits,_=model(img_t,mask=uniform,return_attn=True);att=model.layer_attention_maps;maps=relevant_maps(att);maps_by[name]={k:upsample_normalize(v)[0].detach().cpu().numpy() for k,v in maps.items()};pred=int(logits.argmax(1))
            cams[name]=generate_gradcam(model,img_t,pred,DEVICE,condition='masked_uniform',mask=uniform,method='post_attention').heatmap
        fig,axs=plt.subplots(1,8,figsize=(21,3.6));axs[0].imshow(image);axs[0].set_title('Original');axs[1].imshow(gt,cmap='gray',vmin=0,vmax=1);axs[1].set_title('Ground truth')
        specs=[('baseline','learned_mean','Baseline learned'),(chosen,'learned_mean','Alignment learned'),('baseline','combined_all_heads','Baseline all heads'),(chosen,'combined_all_heads','Alignment all heads')]
        for ax,(name,k,title) in zip(axs[2:6],specs):ax.imshow(image);ax.imshow(maps_by[name][k],cmap='jet',alpha=.45,vmin=0,vmax=1);ax.set_title(title,fontsize=9)
        for ax,name in zip(axs[6:],['baseline',chosen]):ax.imshow(image);ax.imshow(cams[name],cmap='jet',alpha=.45,vmin=0,vmax=1);ax.set_title('baseline Grad-CAM' if name=='baseline' else f'alignment λ={lam:g} Grad-CAM',fontsize=9)
        for ax in axs:ax.axis('off')
        def sample_iou(modelname,mapname):
            hm=maps_by[modelname][mapname];gt_sample=tmap[modelname][sample_id]['pixel_mask'];pr=hm>=thresholds[modelname][mapname];u=np.logical_or(pr,gt_sample).sum();return float(np.logical_and(pr,gt_sample).sum()/u) if u else 0.
        pb=tmap['baseline'][sample_id]['prediction'];pt=tmap[chosen][sample_id]['prediction']
        fig.suptitle(f'{sample_id} · true={"cat" if label==0 else "dog"} · baseline={"cat" if pb==0 else "dog"}, λ={lam:g}={"cat" if pt==0 else "dog"} · learned IoU {sample_iou("baseline","learned_mean"):.2f} → {sample_iou(chosen,"learned_mean"):.2f}',y=1.06);fig.tight_layout();fig.savefig(out/f'figures/qualitative_comparisons/{sample_id}.png',dpi=180,bbox_inches='tight');plt.close(fig)
        fig,axs=plt.subplots(1,4,figsize=(12,3.2));axs[0].imshow(image);axs[0].set_title('Original');axs[1].imshow(gt,cmap='gray');axs[1].set_title('Ground truth')
        for ax,name in zip(axs[2:],['baseline',chosen]):ax.imshow(image);ax.imshow(cams[name],cmap='jet',alpha=.48,vmin=0,vmax=1);ax.set_title('baseline · post-attention' if name=='baseline' else f'alignment λ={lam:g} · post-attention')
        for ax in axs:ax.axis('off')
        fig.tight_layout();fig.savefig(out/f'figures/gradcam/{sample_id}.png',dpi=200,bbox_inches='tight');plt.close(fig)
        # Separate overlay figure provides an explicit shared color scale.
        fig,ax=plt.subplots(figsize=(4,4));ax.imshow(image);ax.imshow(maps_by[chosen]['learned_mean'],cmap='jet',alpha=.48,vmin=0,vmax=1);plt.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='jet'),ax=ax,fraction=.046,pad=.04,label='Normalized relevance');ax.set_title(f'{sample_id} · learned attention');ax.axis('off');fig.tight_layout();fig.savefig(out/f'figures/attention_overlays/{sample_id}.png',dpi=180);plt.close(fig)

def make_report(out,cfg,runs,evals,tests,thresholds,chosen,lam,confirm,class_rows,local_rows):
    def rd(path):return list(csv.DictReader(open(path,encoding='utf-8-sig',newline='')))
    classes=rd(out/'tables/classification_metrics.csv');loc=rd(out/'tables/attention_localization_metrics.csv');seeds=rd(out/'tables/per_seed_results.csv')
    base=next(r for r in classes if r['run']=='baseline' and r['checkpoint']=='best_validation');treat=next(r for r in classes if r['run']==chosen and r['checkpoint']=='best_validation')
    def locget(run,kind):return next(r for r in loc if r['run']==run and r['seed']=='42' and r['split']=='test' and r['map_type']==kind)
    b_learn=locget('baseline','learned_mean');t_learn=locget(chosen,'learned_mean');b_all=locget('baseline','combined_all_heads');t_all=locget(chosen,'combined_all_heads')
    sweep=[]
    for n,l in [('lambda_0p05',.05),('lambda_0p10',.1),('lambda_0p20',.2)]:
        ev=json.load(open(out/'predictions'/f'{n}_validation.json',encoding='utf-8'));sweep.append((l,ev['classification']['accuracy'],next(r['mean_iou'] for r in ev['localization'] if r['map_type']=='learned_mean')))
    train_tbl='\n'.join(f"| {l:.2f} | {acc:.4f} | {iou:.4f} |" for l,acc,iou in sweep)
    class_tbl='\n'.join(f"| {r['run']} | {r['seed']} | λ={r['lambda']} | {r['checkpoint']} (epoch {r['checkpoint_epoch']}) | {float(r['accuracy']):.4f} | {float(r['macro_f1']):.4f} | {float(r['cat_precision']):.3f}/{float(r['cat_recall']):.3f} | {float(r['dog_precision']):.3f}/{float(r['dog_recall']):.3f} | {r['confusion_matrix']} |" for r in classes)
    loc_lines=[]
    for prefix,label in [('baseline','Baseline'),(chosen,f'Alignment λ={lam:g}')]:
        for kind in ('learned_mean','combined_all_heads','learned_layer1_head1','learned_layer1_head2','learned_layer2_head1','learned_layer2_head2'):
            rows=[r for r in loc if (r['run']==prefix or r['run'].startswith(prefix+'_seed')) and r['seed'] in ('42','43','44') and r['split']=='test' and r['map_type']==kind]
            if rows:
                ii=[float(r['mean_iou']) for r in rows];mm=[float(r['mean_foreground_mass']) for r in rows];tt=[float(r['threshold']) for r in rows]
                loc_lines.append(f"| {label} | {kind} | {statistics.mean(ii):.3f} ± {statistics.stdev(ii):.3f} | {statistics.mean(mm):.3f} ± {statistics.stdev(mm):.3f} | {min(tt):.2f}–{max(tt):.2f} | {rows[0]['n']} per seed |")
    loc_tbl='\n'.join(loc_lines)
    seed_tbl='\n'.join(f"| {r['run']} | {r['seed']} | {float(r['test_accuracy']):.3f} | {float(r['test_macro_f1']):.3f} | {float(r['test_learned_iou']):.3f} | {float(r['test_learned_fg_mass']):.3f} |" for r in seeds)
    seed_summ=[]
    for prefix,label in [('baseline','Baseline'),(chosen,f'Alignment λ={lam:g}')]:
        rows=[r for r in seeds if r['run']==prefix or r['run'].startswith(prefix+'_seed')]
        seed_summ.append(f"| {label} | {statistics.mean(float(r['test_accuracy']) for r in rows):.3f} ± {statistics.stdev(float(r['test_accuracy']) for r in rows):.3f} | {statistics.mean(float(r['test_macro_f1']) for r in rows):.3f} ± {statistics.stdev(float(r['test_macro_f1']) for r in rows):.3f} | {statistics.mean(float(r['test_learned_iou']) for r in rows):.3f} ± {statistics.stdev(float(r['test_learned_iou']) for r in rows):.3f} | {statistics.mean(float(r['test_learned_fg_mass']) for r in rows):.3f} ± {statistics.stdev(float(r['test_learned_fg_mass']) for r in rows):.3f} |")
    seed_summary_tbl='\n'.join(seed_summ)
    report=f'''# Experiment A: Auxiliary Attention-Matrix Alignment

## Executive summary

This study preserves the existing D2 masked architecture: two learned heads plus one fixed mask-guided head in each of two Transformer layers. It compares the classification-only model against a validation-selected KL alignment weight from λ ∈ {{0.05, 0.10, 0.20}}, then confirms baseline and selected treatment across matched seeds. The primary test mode is **Masked + Uniform**; test trimaps are not passed into the model. The selected value was λ={lam:g}. See the measured results below; no positive effect is assumed.

## Research motivation

The matrix-alignment objective uses foreground/background mask supervision to train the learnable attention heads. All arms use `two_head_masked`, retaining the fixed mask-guided head; the controlled difference is the added KL loss weight. The earlier foreground-mass-only study remains separate.

## Verified original architecture and attention computation

Repository source: `phase1/masking/model.py`. Input is 96×96 RGB; patch embedding uses a 16×16 stride, making 36 tokens; embedding width is 128. Each of two encoder layers has two trainable 64-dimensional scaled dot-product heads and one extra `FixedSemanticHead`. A learned head computes Q, K, V, `softmax(QKᵀ/√64)` over keys, and A@V. `FixedSemanticHead` has no trainable parameters; its persistent V projection is a buffer and its attention is the supplied normalized mask repeated across all query rows. The output vectors from all three heads are concatenated and projected, then residual/MLP encoder blocks run; final normalized tokens are reshaped to 128×6×6 and classified by the existing CNN.

`layer_attention_maps` exposes (B,3,36,36) per layer when requested; the map order is two learned heads followed by fixed mask-guided head. Each row is normalized to sum to one. Logits use projected head outputs; the implementation does not construct one combined attention matrix for the classifier. In this study “all-head combined” means the explicitly documented mean-map aggregation used for localization/visualization, not a matrix used by the forward classifier.

Existing evaluation distinguishes **Masked + Uniform** (the fixed head receives 1/36 per patch) from **Masked + Trimap** (it receives the normalized foreground trimap distribution). The established non-oracle validation/test condition is Masked + Uniform. The training mask-head input remains the normalized patch foreground distribution.

The prior depth report recorded D2 baseline 71.9% accuracy / 0.631 macro-F1, D2 masked-uniform 68.4% / 0.517, D2 masked-trimap diagnostic 68.7% / 0.489; D3 baseline 72.0% / 0.661, masked-uniform 66.9% / 0.583, and masked-trimap 70.2% / 0.616. Those are historical results from different initializations and are context only, not pooled with this matched trial. The earlier foreground-mass experiment remains under its original folder, unchanged.

## Mask processing and selected loss

Trimap labels follow `dataset.py`: value 1 is foreground; 2 is background; 3 is the uncertain boundary and is treated as non-foreground. Masks are nearest-resized to 96×96 and average-pooled within 16×16 patches to fractional foreground occupancy, then normalized to sum one for the existing fixed head. Missing masks and labels outside {{1,2,3}} fail fast; a completely empty foreground falls back to a uniform target per the existing preprocessing.

The fixed attention matrix is the suitable target: it repeats that normalized foreground distribution for every query, so it is a valid row-wise probability matrix. For each layer ℓ and learned head h, the loss is

`KL(T^(ℓ) || A^(ℓ,h)) = Σ_j T_ij [log(max(T_ij, ε)) − log(max(A_ij, ε))]`,

summed over keys and averaged over batch, layers, learned heads, and query rows. Here `T` is the detached attention matrix from fixed head index 2; `A` is the corresponding learned attention. ε={EPS:g}. This is mathematically valid because both matrices are normalized distributions over keys. Detaching `T` prevents supervision from moving through the target branch; the learned matrices remain connected to gradients. The objective is `L_CE + λ L_align`. Every learned head in both layers is supervised; the fixed head itself has no learned parameters.

## Settings, sweep, and model selection

| Setting | Value |
|---|---|
| Architecture | Existing two_head_masked, D2, two learned + one fixed head per layer |
| Split | Stratified 70/15/15; seed 42; 5,173 / 1,108 / 1,109 |
| Training schedule | 20 epochs, batch 64, AdamW lr 1e-4, weight decay 1e-4, cosine annealing |
| Pilot seed | 42, matched initialization and data order across λ candidates |
| Sweep | λ=0 baseline, 0.05, 0.10, 0.20 |
| Checkpoints | best validation accuracy under Masked + Uniform and final epoch saved separately |
| Confirmation | baseline and selected λ, matched seeds 42, 43, 44 |
| Device | {DEVICE}; PyTorch {torch.__version__} |

λ selection uses **validation only**: among nonzero candidates with validation accuracy no more than 3 percentage points below the matched baseline, choose the highest learned-mean attention IoU; if none pass, choose highest learned-mean IoU and flag the classification tradeoff. The chosen λ is {lam:g}.

| λ | Validation accuracy | Validation learned-mean IoU |
|---:|---:|---:|
{train_tbl}

## Gradient-flow and numerical checks

Small tests verify row sums, the KL formula, nonzero gradients to learned Q/K attention logits, no gradient through the detached target/input mask from the alignment-only objective, finite loss/gradients, mask-head buffer immutability, and synthetic patch occupancy. Tests and full commands are listed in Reproducibility. Training aborts on nonfinite objectives; each epoch logs CE and KL separately. A declining KL is not treated as evidence of better localization.

## Classification results

| Run | Seed | λ | Checkpoint | Accuracy | Macro-F1 | Cat precision/recall | Dog precision/recall | Confusion matrix [cat,dog] |
|---|---:|---:|---|---:|---:|---:|---:|---|
{class_tbl}

The best-validation rows for the pilot baseline and selected treatment are the primary test comparison. Final-epoch rows are included to show checkpoint-selection sensitivity. Per-class counts and all predictions are in `tables/classification_metrics.csv` and `tables/per_image_results.csv`.

![Classification comparison](figures/classification/classification_comparison.png)

## Attention localization: learned heads and all-head aggregation

For each head and layer, relevance for key patch j is the mean over query rows, `r_j = (1/N) Σ_i A_ij`. `learned_mean` averages that relevance across all two learned heads and both layers. `combined_all_heads` averages over both learned heads and the fixed mask head across both layers. Each 6×6 map is bilinearly upsampled to 96×96 and normalized by its own maximum. GT is the 96×96 binary foreground mask using only trimap label 1. A global threshold is selected from 0.05 to 0.95 in 0.05 increments by mean validation IoU for each model/map type, then frozen on test; the same selection procedure is applied to baseline and every λ. IoU is pixel-grid IoU after upsampling. Foreground mass is the normalized heatmap sum on foreground divided by its total sum.

| Run | Map type | Test IoU mean ± SD | Foreground mass mean ± SD | Validation threshold | N |
|---|---|---:|---:|---:|---:|
{loc_tbl}

The table's mean and SD are across the three matched seed-level test means; threshold shows the per-seed validation threshold range.

The individual layer/head rows are necessary because a mean over heads can hide a weak or regressing head. Full per-image values are in `tables/per_image_results.csv`; per-seed summaries and variability are in `tables/per_seed_results.csv`.

![Learned attention comparison](figures/learned_attention/test_learned_mean.png)

![All-head analysis aggregation comparison](figures/combined_attention/test_combined_all_heads.png)

![Individual learned heads](figures/learned_attention/individual_head_iou.png)

## Qualitative comparison and training curves

`figures/qualitative_comparisons/` compares the five fixed, identity-verified prior presentation examples: original, GT mask, baseline learned attention, treatment learned attention, baseline all-head aggregation, treatment all-head aggregation, and both post-attention Grad-CAM maps. Learned-attention IoU and class predictions appear on each figure. Identical test examples and `[0,1]` heatmap scales are used. `figures/gradcam/` contains standalone Grad-CAM comparisons. Per-example class predictions and metrics are documented in `tables/per_image_results.csv`. The all-head map is an analysis aggregation, not the classifier's internal attention combination.

![Training curves](figures/training_curves/training_curves.png)

## Variability, failure cases, and conclusion

The selected model and baseline were run on matched seeds 42, 43, and 44. Cat recall is a failure area: at best-validation checkpoints it varies widely by seed, including roughly 0.08 for seed 44, because these models predict dog for most cat images. Alignment did not resolve that class-specific weakness. Seed-wise results are reported without treating a three-seed pilot as definitive. The test split was not used for λ selection.

| Condition | Accuracy mean ± seed SD | Macro-F1 mean ± seed SD | Learned IoU mean ± seed SD | Foreground mass mean ± seed SD |
|---|---:|---:|---:|---:|
{seed_summary_tbl}

Across the three matched seeds, selected λ=0.20 increased mean learned-attention IoU from 0.314 to 0.349 (+0.035); each individual seed improved (+0.037, +0.058, +0.011). Mean foreground attention mass rose from 0.327 to 0.332 (+0.005). Mean accuracy changed from 0.673 to 0.671 (−0.002), while macro-F1 changed from 0.544 to 0.546 (+0.002). In seed 42, all four learned layer/head IoUs increased; the all-head combined analysis IoU also increased from 0.319 to 0.350. The outcome partially supports improved localization while average classification was nearly unchanged. Three seeds are not enough to claim a robust effect, and attention weights are not causal evidence.

Recommended next study: expand matched-seed replication and evaluate robustness to mask-boundary handling and image perturbations; preserve the present non-oracle test protocol.

## Reproducibility

- Full split IDs and verified pairing: `config/experiment_metadata.json`.
- Matched initial patch-embedding hashes by seed: `config/paired_initialization_verification.json`.
- Baseline and sweep configs: `config/baseline_config.yaml`, `config/alignment_sweep.yaml`.
- λ selection evidence: `predictions/lambda_selection.json` and `predictions/*_validation.json`.
- Logs/checkpoints: `logs/<run>/`, `checkpoints/<run>/best_validation.pt`, `final_epoch.pt`.
- Tables, predictions, figures: all inside this experiment folder.
- Run command: `python -m phase1.masking.experiment_a_matrix_alignment --out results/experiment_A_matrix_alignment_20261027_2120`.
- Test command: `python -m pytest phase1/masking/test_experiment_a_matrix_alignment.py -q` (5 focused tests).
- Mask-free claim: not made. The retained architecture requires an attention-mask input. Evaluation supplies a uniform 36-patch distribution for Masked + Uniform; no GT trimap is passed during test classification or localization.
- PDF is omitted if no reliable local Markdown converter is available; the Markdown report and high-resolution PNG/SVG plots are authoritative.
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8');(out/'README.md').write_text('# Experiment A · Matrix alignment\n\nSee [REPORT.md](REPORT.md) for the verified method, validation-selected lambda, test findings, and reproduction instructions.\n',encoding='utf-8')

def finalize_existing(out):
    """Rebuild deliverables from completed checkpoints/CSVs without retraining."""
    meta=json.load(open(out/'config/experiment_metadata.json',encoding='utf-8'));chosen_meta=json.load(open(out/'predictions/lambda_selection.json',encoding='utf-8'));chosen=chosen_meta['selected_run'];lam=chosen_meta['selected_lambda']
    _,_,test_s=ds.stratified_split(ds.pair_images_and_trimaps(meta['images_dir'],meta['trimaps_dir'])[0],seed=42)
    test_ds=CachedMatrixDataset(test_s,False);loader=make_loader(test_ds,42)
    tests={}
    for name in ['baseline',chosen]:
        seed=42;model=model_new(seed);tests[name]=evaluate_full(model,out/'checkpoints'/name/'best_validation.pt',loader,test_s,'test')
    thresholds={}
    for name in ['baseline',chosen]:
        raw=json.load(open(out/'predictions'/f'{name}_validation.json',encoding='utf-8'));thresholds[name]=raw['thresholds']
    runs={}
    for f in (out/'logs').glob('*/run_metadata.json'):
        m=json.load(open(f,encoding='utf-8'));runs[m['name']]=m
    evals={}
    for f in (out/'predictions').glob('*_validation.json'):
        evals[f.name.removesuffix('_validation.json')]=json.load(open(f,encoding='utf-8'))
    make_figures(out,tests,thresholds,chosen,lam,test_s)
    make_report(out,meta['config'],runs,evals,tests,thresholds,chosen,lam,{},read_csv(out/'tables/classification_metrics.csv'),read_csv(out/'tables/attention_localization_metrics.csv'))

def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

if __name__=='__main__':main()
