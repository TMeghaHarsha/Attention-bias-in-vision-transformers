from __future__ import annotations
import csv,json,math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from . import dataset as ds
from . import experiment_a_matrix_alignment as exp
from .model import ViTWithCNNClassifier
from .gradcam import generate_gradcam_comparison, attention_rollout, integrated_gradients

ROOT=Path('results/experiment_A_complete_comparison_20261028_1430')
PREV=Path('results/experiment_A_matrix_alignment_20261027_2120')
DEPTH=Path('results/phase1/runs/depth_experiment_20261018_123005_0db09034')
DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LAMBDAS=[0.0,.05,.10,.20]
NAMES={0.0:'lambda_0p00',.05:'lambda_0p05',.10:'lambda_0p10',.20:'lambda_0p20'}
SELECTED=['keeshond_101','British_Shorthair_114','yorkshire_terrier_115','wheaten_terrier_49','boxer_65']
LABELS={0:'Cat',1:'Dog'}

class EvalDataset(exp.CachedMatrixDataset):
    def __getitem__(self,i):
        x,m,y,pix,occ=self.rows[i]
        return x,m,y,pix,occ,i

def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def save_json(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x) if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def make_model(masked):
    return ViTWithCNNClassifier(num_learned_heads=2,num_mask_heads=1 if masked else 0,img_size=96,patch_size=16,embed_dim=128,num_layers=2,head_dim=64,mlp_dim=256,dropout=.1,cnn_hidden_dim=64,arch_name='two_head_masked' if masked else 'two_head_baseline').to(DEV)
def ckpt(path):return torch.load(path,map_location=DEV,weights_only=False)
def threshold_map(rows,key):
    best=(-1,None)
    for t in np.linspace(.05,.95,19):
        v=[]
        for r in rows:
            h=r['maps'][key];g=r['gt'];p=h>=t;u=(p|g).sum();v.append(float((p&g).sum()/u) if u else 0.)
        m=float(np.mean(v))
        if m>best[0]:best=(m,float(t))
    return best[1]
def cls_metrics(ys,ps,probs):
    pr,re,f1,_=precision_recall_fscore_support(ys,ps,labels=[0,1],average=None,zero_division=0)
    mp,mr,mf,_=precision_recall_fscore_support(ys,ps,average='macro',zero_division=0)
    return {'accuracy':float(accuracy_score(ys,ps)),'macro_f1':float(mf),'macro_precision':float(mp),'macro_recall':float(mr),'cat_precision':float(pr[0]),'cat_recall':float(re[0]),'cat_f1':float(f1[0]),'dog_precision':float(pr[1]),'dog_recall':float(re[1]),'dog_f1':float(f1[1]),'confusion_matrix_cat_dog':confusion_matrix(ys,ps,labels=[0,1]).tolist(),'n':len(ys)}
def get_maps(model,masked,x,mask):
    inp=mask if masked else None
    logits,_=model(x,mask=inp,return_attn=True) if masked else model(x,return_attn=True)
    layers=model.layer_attention_maps
    a=torch.stack(layers,dim=1) # B,L,H,Nquery,Nkey
    maps={}
    for l in range(2):
        for h in range(2):maps[f'learned_layer{l+1}_head{h+1}']=a[:,l,h].mean(1).reshape(-1,6,6).detach().cpu().numpy()
    maps['learned_mean']=a[:,:,:2].mean((1,2,3)).reshape(-1,6,6).detach().cpu().numpy()
    maps['combined_all_heads']=a.mean((1,2,3)).reshape(-1,6,6).detach().cpu().numpy()
    return logits,layers,maps

def process_split(model,masked,loader,triplets,condition):
    model.eval();ys=[];ps=[];probs=[];rows=[]
    with torch.no_grad():
        for x,m,y,pix,occ,idx in loader:
            x=x.to(DEV);m=m.to(DEV)
            used=torch.full_like(m,1/36) if condition=='uniform' else m
            logits,layers,maps=get_maps(model,masked,x,used)
            probs_batch=logits.softmax(-1).cpu().numpy();preds=logits.argmax(-1).cpu().tolist()
            for b in range(len(y)):
                sample_maps={}
                for k,v in maps.items():
                    z=torch.tensor(v[b],dtype=torch.float32).reshape(1,1,6,6)
                    up=F.interpolate(z,size=(96,96),mode='bilinear',align_corners=False)[0,0].numpy();mx=up.max();sample_maps[k]=(up/max(float(mx),1e-12)).astype(np.float16)
                ident=Path(triplets[int(idx[b])][0]).stem
                rows.append({'sample_id':ident,'label':int(y[b]),'prediction':int(preds[b]),'confidence':float(probs_batch[b].max()),'prob_cat':float(probs_batch[b,0]),'prob_dog':float(probs_batch[b,1]),'gt':pix[b].numpy().astype(bool),'maps':sample_maps})
                ys.append(int(y[b]));ps.append(int(preds[b]));probs.append(probs_batch[b].tolist())
    return cls_metrics(ys,ps,probs),rows

def local_metrics(rows,thresholds,model_id,condition,split):
    out=[]
    for key,t in thresholds.items():
        ious=[];masses=[]
        for r in rows:
            h=r['maps'][key];g=r['gt'];p=h>=t;u=(p|g).sum();ious.append(float((p&g).sum()/u) if u else 0.);masses.append(float(h[g].sum()/max(h.sum(),1e-12)))
        out.append({'model_id':model_id,'condition':condition,'split':split,'map_type':key,'threshold_from_validation':t,'mean_iou':float(np.mean(ious)),'std_iou':float(np.std(ious)),'mean_foreground_mass':float(np.mean(masses)),'std_foreground_mass':float(np.std(masses)),'n':len(rows)})
    return out

def denorm(x):
    mean=np.array([.485,.456,.406])[:,None,None];std=np.array([.229,.224,.225])[:,None,None]
    return np.clip((x*std+mean).transpose(1,2,0),0,1)
def overlay(ax,img,h,title,alpha=.45):
    ax.imshow(img);ax.imshow(h,cmap='jet',vmin=0,vmax=1,alpha=alpha);ax.set_title(title,fontsize=8);ax.axis('off')
def gtmask(ax,g,title='GT foreground'):ax.imshow(g,cmap='gray',vmin=0,vmax=1);ax.set_title(title,fontsize=8);ax.axis('off')
def method_maps(model,masked,image,mask,target,condition):
    inp=mask.to(DEV) if masked else None
    methods,logits,att=generate_gradcam_comparison(model,image.to(DEV),target,DEV,condition,mask=inp)
    cam_pre=methods['pre_value'];cam_post=methods['post_attention']
    rollout=attention_rollout(model,image.to(DEV),mask=inp,learned_only=True)
    ig=integrated_gradients(model,image.to(DEV),target,mask=inp,num_steps=15,positive_only=False)
    with torch.no_grad():
        lg=model(image.to(DEV),mask=inp) if masked else model(image.to(DEV));pred=int(lg.argmax(1).item());prob=lg.softmax(1)[0].cpu().numpy()
    return {'raw_learned_attention':None,'attention_rollout_learned':rollout.heatmap,'pre_value_gradcam':cam_pre.heatmap,'post_attention_gradcam':cam_post.heatmap,'integrated_gradients_signed':ig.signed_map,'integrated_gradients_positive':ig.positive_map,'integrated_gradients_absolute':ig.absolute_map,'ig_completeness_error':ig.completeness_error,'pre_value_activation':cam_pre.activation_name,'post_attention_activation':cam_post.activation_name,'prediction':pred,'probability':prob.tolist(),'methods':methods}

def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    for d in ['tables','predictions','figures/attention_maps','figures/checkpoint_progression_gradcam','figures/explanation_heatmaps','figures/explanation_overlays','figures/gradcam','figures/training_histories','figures/confusion_matrices','figures/classification_comparisons','figures/localization_comparisons']:(ROOT/d).mkdir(parents=True,exist_ok=True)
    images,trimaps=ds.detect_dataset_dirs(str(Path(__file__).resolve().parents[2]));samples,pair=ds.pair_images_and_trimaps(images,trimaps)
    tr,va,te=ds.stratified_split(samples,seed=42); valds=EvalDataset(va,False);testds=EvalDataset(te,False)
    vl=DataLoader(valds,batch_size=32,shuffle=False,num_workers=0);tl=DataLoader(testds,batch_size=32,shuffle=False,num_workers=0)
    models=[]
    basepath=DEPTH/'experiments/depth2_baseline/checkpoints/best_validation.pt'
    base=make_model(False);payload=ckpt(basepath);base.load_state_dict(payload['model_state_dict']);models.append(('reference_baseline',None,base,False,basepath))
    for lam in LAMBDAS:
        name=NAMES[lam];path=ROOT/'checkpoints'/name/'best_validation.pt'
        model=make_model(True);pp=ckpt(path);model.load_state_dict(pp['model_state_dict']);models.append((name,lam,model,True,path))
    thresholds={}; clsrows=[];locrows=[];perimage=[]; confmat={}
    for mid,lam,model,masked,path in models:
        conditions=['uniform','trimap'] if masked else ['reference']
        for cond in conditions:
            evcond='uniform' if cond=='reference' else cond
            key=f'{mid}::{cond}'
            vc,vr=process_split(model,masked,vl,va,evcond);tc,trr=process_split(model,masked,tl,te,evcond)
            th={k:threshold_map(vr,k) for k in vr[0]['maps']}
            thresholds[key]=th
            epoch=int(ckpt(path)['epoch'])
            clsrows.append({'model_id':mid,'lambda':('reference' if lam is None else lam),'condition':cond,'checkpoint':str(path),'checkpoint_epoch':epoch,**tc})
            locrows+=local_metrics(trr,th,mid,cond,'test')
            confmat[key]=tc['confusion_matrix_cat_dog']
            for r in trr:
                d={'model_id':mid,'lambda':('reference' if lam is None else lam),'condition':cond,'sample_id':r['sample_id'],'ground_truth':LABELS[r['label']],'prediction':LABELS[r['prediction']],'correct':r['label']==r['prediction'],'confidence':r['confidence'],'prob_cat':r['prob_cat'],'prob_dog':r['prob_dog'],'learned_mean_iou':None,'learned_mean_foreground_mass':None}
                lm=next((x for x in locrows if x['model_id']==mid and x['condition']==cond and x['map_type']=='learned_mean' and x['split']=='test'),None)
                # per-image localization values computed directly with frozen validation threshold
                h=r['maps']['learned_mean'];g=r['gt'];p=h>=th['learned_mean'];u=(p|g).sum();d['learned_mean_iou']=float((p&g).sum()/u) if u else 0.;d['learned_mean_foreground_mass']=float(h[g].sum()/max(h.sum(),1e-12));
                perimage.append(d)
            save_json(ROOT/'predictions'/f'{mid}_{cond}_validation.json',{'metrics':vc,'checkpoint_epoch':epoch,'thresholds':th})
            save_json(ROOT/'predictions'/f'{mid}_{cond}_test.json',{'metrics':tc,'checkpoint_epoch':epoch,'thresholds_frozen_from_validation':th,'sample_ids':[r['sample_id'] for r in trr],'predictions':[r['prediction'] for r in trr],'probabilities':[[r['prob_cat'],r['prob_dog']] for r in trr]})
    write_csv(ROOT/'tables/classification_all_lambda.csv',clsrows);write_csv(ROOT/'tables/localization_all_lambda.csv',locrows);write_csv(ROOT/'tables/per_image_results.csv',perimage)
    # required comparison table rows for reference plus each lambda/condition with percentage points
    ref=next(r for r in clsrows if r['model_id']=='reference_baseline')
    refloc={r['map_type']:r for r in locrows if r['model_id']=='reference_baseline' and r['condition']=='reference'}
    comp=[]
    for lam in LAMBDAS:
        for cond in ['uniform','trimap']:
            cm=next(r for r in clsrows if r['model_id']==NAMES[lam] and r['condition']==cond)
            lm={r['map_type']:r for r in locrows if r['model_id']==NAMES[lam] and r['condition']==cond}
            row={'lambda':lam,'condition':cond,'reference_accuracy':ref['accuracy'],'masked_accuracy':cm['accuracy'],'accuracy_delta_pp':100*(cm['accuracy']-ref['accuracy']),'reference_macro_f1':ref['macro_f1'],'masked_macro_f1':cm['macro_f1'],'macro_f1_delta_pp':100*(cm['macro_f1']-ref['macro_f1'])}
            for metric in ['learned_mean','combined_all_heads']:
                row[f'reference_{metric}_iou']=refloc[metric]['mean_iou'];row[f'masked_{metric}_iou']=lm[metric]['mean_iou'];row[f'{metric}_iou_delta_pp']=100*(lm[metric]['mean_iou']-refloc[metric]['mean_iou'])
                row[f'reference_{metric}_foreground_mass']=refloc[metric]['mean_foreground_mass'];row[f'masked_{metric}_foreground_mass']=lm[metric]['mean_foreground_mass'];row[f'{metric}_foreground_mass_delta_pp']=100*(lm[metric]['mean_foreground_mass']-refloc[metric]['mean_foreground_mass'])
            comp.append(row)
    write_csv(ROOT/'tables/improvement_over_reference.csv',comp)
    # Wide Table A/B layouts repeat the shared reference values per lambda row.
    wide_cls=[];wide_loc=[]
    for lam in LAMBDAS:
        rb=ref;row={'lambda':lam,'reference_checkpoint':ref['checkpoint'],'reference_checkpoint_epoch':ref['checkpoint_epoch']}
        for metric in ['accuracy','macro_f1','macro_precision','macro_recall','cat_precision','cat_recall','dog_precision','dog_recall']:
            row[f'reference_{metric}']=rb[metric]
        row['reference_confusion_matrix_cat_dog']=json.dumps(rb['confusion_matrix_cat_dog'])
        for cond in ['uniform','trimap']:
            r=next(r for r in clsrows if r['model_id']==NAMES[lam] and r['condition']==cond)
            row[f'{cond}_checkpoint']=r['checkpoint'];row[f'{cond}_checkpoint_epoch']=r['checkpoint_epoch']
            for metric in ['accuracy','macro_f1','macro_precision','macro_recall','cat_precision','cat_recall','dog_precision','dog_recall']:
                row[f'{cond}_{metric}']=r[metric]
            row[f'{cond}_confusion_matrix_cat_dog']=json.dumps(r['confusion_matrix_cat_dog'])
        wide_cls.append(row)
        lr={'lambda':lam}
        for cond,mid in [('reference','reference_baseline'),('uniform',NAMES[lam]),('trimap',NAMES[lam])]:
            cnd='reference' if cond=='reference' else cond
            for metric in ['learned_mean','combined_all_heads','learned_layer1_head1','learned_layer1_head2','learned_layer2_head1','learned_layer2_head2']:
                r=next((r for r in locrows if r['model_id']==mid and r['condition']==cnd and r['map_type']==metric),None)
                prefix=f'{cond}_{metric}'
                lr[prefix+'_iou']=r['mean_iou'] if r else ''
                lr[prefix+'_foreground_mass']=r['mean_foreground_mass'] if r else ''
                lr[prefix+'_threshold']=r['threshold_from_validation'] if r else ''
        wide_loc.append(lr)
    write_csv(ROOT/'tables/classification_all_lambda.csv',wide_cls);write_csv(ROOT/'tables/classification_long.csv',clsrows);write_csv(ROOT/'tables/localization_all_lambda.csv',wide_loc);write_csv(ROOT/'tables/localization_long.csv',locrows)
    save_json(ROOT/'predictions/validation_thresholds.json',thresholds);save_json(ROOT/'predictions/confusion_matrices.json',confmat)
    # checkpoint predictions on selected images at every configured checkpoint epoch
    progression=[]
    model_specs=[('reference_baseline',base,False,None,[DEPTH/'experiments/depth2_baseline/checkpoints'/f'epoch_{e:02d}.pt' for e in [5,10,15,20]])]
    for lam in LAMBDAS:
        model_specs.append((NAMES[lam],make_model(True),True,lam,[ROOT/'checkpoints'/NAMES[lam]/f'epoch_{e:02d}.pt' for e in [5,10,15,20]]))
    selected_idx={Path(x[0]).stem:i for i,x in enumerate(te)}
    # create selected imagery loaded from test cache
    selected={sid:selected_idx[sid] for sid in SELECTED if sid in selected_idx}
    for mid,model,masked,lam,paths in model_specs:
        for p in paths:
            if not p.exists():continue
            cp=ckpt(p);model.load_state_dict(cp['model_state_dict']);model.eval()
            ep=int(cp.get('epoch',p.stem[-2:]))
            for sid,i in selected.items():
                x,m,y,pix,occ,_=testds[i];row={'model_id':mid,'lambda':('reference' if lam is None else lam),'checkpoint_epoch':ep,'condition':'reference'}
                for cond in (['uniform','trimap'] if masked else ['reference']):
                    mm=torch.full_like(m,1/36) if cond=='uniform' else m
                    with torch.no_grad():logit=model(x[None].to(DEV),mask=mm[None].to(DEV)) if masked else model(x[None].to(DEV))
                    pr=logit.softmax(-1)[0].cpu().numpy();pred=int(pr.argmax());progression.append({'model_id':mid,'lambda':('reference' if lam is None else lam),'condition':cond,'sample_id':sid,'ground_truth':LABELS[int(y)],'checkpoint_epoch':ep,'prediction':LABELS[pred],'correct':int(y)==pred,'prob_cat':float(pr[0]),'prob_dog':float(pr[1]),'confidence':float(pr.max())})
    write_csv(ROOT/'tables/checkpoint_predictions.csv',progression)
    # make progression Grad-CAM figures (target fixed to each image GT for every condition/epoch)
    for sid,i in selected.items():
        x,m,y,pix,_,_=testds[i];img=denorm(x.numpy());gt=pix.numpy().astype(bool);tri=np.asarray(Image.open(te[i][2]).resize((96,96),Image.Resampling.NEAREST));fig,axes=plt.subplots(9,5,figsize=(13,20));axes[0,0].set_title('Original');axes[0,1].set_title('Epoch 5');axes[0,2].set_title('Epoch 10');axes[0,3].set_title('Epoch 15');axes[0,4].set_title('Epoch 20')
        rownum=0
        for mid,model,masked,lam,paths in model_specs:
            conditions=['uniform','trimap'] if masked else ['reference']
            for cond in conditions:
                axes[rownum,0].imshow(img);axes[rownum,0].axis('off');axes[rownum,0].set_ylabel(f"{mid.replace('lambda_','λ=')}\n{cond}\nGT {LABELS[int(y)]}",fontsize=7)
                for ci,p in enumerate(paths,1):
                    cp=ckpt(p);model.load_state_dict(cp['model_state_dict']);mm=torch.full_like(m,1/36) if cond=='uniform' else m
                    cams,logits,_=generate_gradcam_comparison(model,x[None].to(DEV),int(y),DEV,cond,mask=mm[None].to(DEV) if masked else None)
                    cam=cams['post_attention'].heatmap
                    with torch.no_grad():lg=model(x[None].to(DEV),mask=mm[None].to(DEV)) if masked else model(x[None].to(DEV));pr=lg.softmax(-1)[0].cpu().numpy();pred=int(pr.argmax())
                    overlay(axes[rownum,ci],img,cam,f"E{int(cp['epoch'])}: {LABELS[pred]} ({pr.max():.2f})")
                rownum+=1
        fig.suptitle(f'{sid} | Post-attention Grad-CAM | fixed GT target: {LABELS[int(y)]} | independent [0,1] normalization',fontsize=12);fig.tight_layout(rect=[0,.01,1,.98]);fig.savefig(ROOT/'figures/checkpoint_progression_gradcam'/f'{sid}_progression.png',dpi=160);plt.close(fig)
    # explanation methods, attention maps, overlays and standalone Grad-CAM
    explanation_localization=[]
    for sid,i in selected.items():
        x,m,y,pix,_,_=testds[i];img=denorm(x.numpy());gt=pix.numpy().astype(bool);tri=np.asarray(Image.open(te[i][2]).resize((96,96),Image.Resampling.NEAREST));gt_t=pix[None].to(DEV);image=x[None].to(DEV)
        rows_methods=[];row_attention=[]
        for mid,lam,model,masked,path in models:
            conditions=['uniform','trimap'] if masked else ['reference']
            bestpath=path;cp=ckpt(bestpath);model.load_state_dict(cp['model_state_dict']);model.eval()
            for cond in conditions:
                mm=torch.full_like(m,1/36) if cond=='uniform' else m;maskbatch=mm[None].to(DEV) if masked else None
                with torch.no_grad():logit,layer_attn,maps=get_maps(model,masked,image,maskbatch if masked else None)
                pred=int(logit.argmax(1).item());pr=logit.softmax(-1)[0].cpu().numpy()
                raw={}
                for li in range(2):
                    for hi in range(2 if not masked else 3):
                        name=f'layer{li+1}_head{hi+1}'
                        a=layer_attn[li][0,hi].mean(0).reshape(6,6).detach().cpu().numpy();raw[name]=a
                mres=method_maps(model,masked,image,mm[None] if masked else None,int(y),cond)
                mres['raw_learned_attention']=maps['learned_mean']
                rows_methods.append((mid,lam,cond,mres,raw,pred,pr))
                row_attention.append((mid,lam,cond,raw,pred,pr))
                save_json(ROOT/'predictions'/f'{sid}_{mid}_{cond}_explanations.json',{'sample_id':sid,'ground_truth':LABELS[int(y)],'prediction':LABELS[pred],'target_class_for_attribution':LABELS[int(y)],'condition':cond,'checkpoint':str(bestpath),'checkpoint_epoch':int(cp['epoch']),'methods':{k:v for k,v in mres.items() if k not in ['methods']},'attention_activation_note':'Attention rollout is a propagation aggregation, not a class-gradient method.'})
                np.savez_compressed(ROOT/'predictions'/f'{sid}_{mid}_{cond}_attributions.npz',**{k:v for k,v in mres.items() if isinstance(v,np.ndarray)})
        # Attention maps: 9 condition rows x original+mask+6 maps; unavailable baseline fixed heads are gray.
        fig,axes=plt.subplots(9,8,figsize=(16,18));titles=['Original','GT trimap (1=pet,2=bg,3=boundary)','L1 H1 learned','L1 H2 learned','L1 fixed mask','L2 H1 learned','L2 H2 learned','L2 fixed mask']
        for j,t in enumerate(titles):axes[0,j].set_title(t,fontsize=8)
        for ri,(mid,lam,cond,raw,pred,pr) in enumerate(row_attention):
            axes[ri,0].imshow(img);axes[ri,1].imshow(tri,cmap='viridis',vmin=1,vmax=3)
            axes[ri,0].set_ylabel(f"{mid.replace('lambda_','λ=')}\n{cond}\npred {LABELS[pred]} p={pr.max():.2f}",fontsize=7)
            for col,key in enumerate(['layer1_head1','layer1_head2','layer1_head3','layer2_head1','layer2_head2','layer2_head3'],2):
                ax=axes[ri,col]
                if key in raw:
                    h=raw[key];h=h/max(float(h.max()),1e-12);ax.imshow(h,cmap='magma',vmin=0,vmax=1,interpolation='nearest');ax.set_xticks(np.arange(-.5,6,1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True);ax.grid(which='minor',color='white',linewidth=.45);ax.tick_params(which='both',bottom=False,left=False,labelbottom=False,labelleft=False)
                else:ax.set_facecolor('#eeeeee');ax.text(.5,.5,'N/A\n(no fixed head)',ha='center',va='center',fontsize=7)
            for ax in axes[ri]:ax.axis('off')
        fig.suptitle(f'{sid} | attention query-mean relevance; maps resized from 6×6 | GT={LABELS[int(y)]}',fontsize=12);fig.tight_layout(rect=[0,0,1,.98]);fig.savefig(ROOT/'figures/attention_maps'/f'{sid}_attention_comparison.png',dpi=150);plt.close(fig)
        # explanation heatmap and overlays
        fig,axes=plt.subplots(9,7,figsize=(17,20));titles=['Original','GT foreground','Raw learned attention','Learned-head rollout','Pre-value Grad-CAM','Post-attention Grad-CAM','Integrated Gradients (+)']
        fig2,ax2=plt.subplots(9,7,figsize=(17,20))
        for j,t in enumerate(titles):axes[0,j].set_title(t,fontsize=8);ax2[0,j].set_title(t,fontsize=8)
        for ri,(mid,lam,cond,mres,raw,pred,pr) in enumerate(rows_methods):
            maps=[mres['raw_learned_attention'],mres['attention_rollout_learned'],mres['pre_value_gradcam'],mres['post_attention_gradcam'],mres['integrated_gradients_positive']]
            axes[ri,0].imshow(img);axes[ri,1].imshow(tri,cmap='viridis',vmin=1,vmax=3);ax2[ri,0].imshow(img);ax2[ri,1].imshow(gt,cmap='gray',vmin=0,vmax=1)
            axes[ri,0].set_ylabel(f"{mid.replace('lambda_','λ=')}\n{cond}\npred={LABELS[pred]}",fontsize=7);ax2[ri,0].set_ylabel(f"{mid.replace('lambda_','λ=')}\n{cond}",fontsize=7)
            for ci,h in enumerate(maps,2):
                hm=np.asarray(h,dtype=np.float32)
                if hm.shape==(6,6):hm=F.interpolate(torch.tensor(hm).reshape(1,1,6,6),size=(96,96),mode='bilinear',align_corners=False)[0,0].numpy()
                if ci==6:hm=hm/ max(float(np.max(np.abs(hm))),1e-12)
                axes[ri,ci].imshow(hm,cmap='coolwarm' if ci==6 else 'magma',vmin=-1 if ci==6 else 0,vmax=1);ax2[ri,ci].imshow(img);ax2[ri,ci].imshow(hm,cmap='coolwarm' if ci==6 else 'jet',vmin=-1 if ci==6 else 0,vmax=1,alpha=.4)
            for ax in axes[ri]:ax.axis('off')
            for ax in ax2[ri]:ax.axis('off')
        fig.suptitle(f'{sid} | fixed target: ground-truth {LABELS[int(y)]}; rollout is not gradient attribution',fontsize=12);fig.tight_layout(rect=[0,0,1,.98]);fig.savefig(ROOT/'figures/explanation_heatmaps'/f'{sid}_methods.png',dpi=150);plt.close(fig)
        fig2.suptitle(f'{sid} | consistent 0.4 overlay; fixed GT target {LABELS[int(y)]}',fontsize=12);fig2.tight_layout(rect=[0,0,1,.98]);fig2.savefig(ROOT/'figures/explanation_overlays'/f'{sid}_overlays.png',dpi=150);plt.close(fig2)
        # standalone Grad-CAM comparisons on same image/checkpoint
        fig,axes=plt.subplots(9,5,figsize=(14,19));
        for ri,(mid,lam,cond,mres,raw,pred,pr) in enumerate(rows_methods):
            axes[ri,0].imshow(img);axes[ri,0].set_ylabel(f"{mid.replace('lambda_','λ=')}\n{cond}\nGT={LABELS[int(y)]} pred={LABELS[pred]}",fontsize=7)
            for ci,key in enumerate(['pre_value_gradcam','post_attention_gradcam'],1):overlay(axes[ri,ci],img,mres[key],key.replace('_',' '))
            for ax in axes[ri,3:]:ax.axis('off')
            axes[ri,0].axis('off')
        fig.suptitle(f'{sid} | Grad-CAM methods, class target fixed to ground truth {LABELS[int(y)]}',fontsize=12);fig.tight_layout(rect=[0,0,1,.98]);fig.savefig(ROOT/'figures/gradcam'/f'{sid}_gradcam_comparison.png',dpi=150);plt.close(fig)
        # numerical localization on selected images only; threshold=0.5 is descriptive, not tuned on test
        g=gt.astype(bool);nums=[]
        for mid,lam,cond,mres,raw,pred,pr in rows_methods:
            for key in ['pre_value_gradcam','post_attention_gradcam','integrated_gradients_positive']:
                h=np.asarray(mres[key]);h=np.maximum(h,0);h=h/max(float(h.max()),1e-12);p=h>=.5;u=(p|g).sum();nums.append({'sample_id':sid,'model_id':mid,'condition':cond,'method':key,'target_class':LABELS[int(y)],'prediction':LABELS[pred],'iou_at_0p5':float((p&g).sum()/u) if u else 0.,'foreground_mass':float(h[g].sum()/max(h.sum(),1e-12))})
        write_csv(ROOT/'tables/selected_explanation_localization.csv',nums)
    # Fill validation CE for each retained masked checkpoint; threshold/model selection remains validation-only.
    ce_fn=torch.nn.CrossEntropyLoss(reduction='sum')
    for lam in LAMBDAS:
        hist_path=ROOT/'logs'/NAMES[lam]/'training.csv'
        with hist_path.open(newline='',encoding='utf-8') as f: hist=list(csv.DictReader(f))
        mdl=make_model(True); losses=[]
        for ep in range(1,21):
            cp_path=ROOT/'checkpoints'/NAMES[lam]/f'epoch_{ep:02d}.pt'
            if not cp_path.exists(): losses.append(float('nan'));continue
            mdl.load_state_dict(ckpt(cp_path)['model_state_dict']);mdl.eval();ls=0.;n=0
            with torch.no_grad():
                for xx,mm,yy,_,_,_ in vl:
                    mm=torch.full_like(mm,1/36);lg=mdl(xx.to(DEV),mask=mm.to(DEV));ls+=float(ce_fn(lg,yy.to(DEV)).item());n+=len(yy)
            losses.append(ls/n)
        for r,v in zip(hist,losses):r['validation_ce']=v
        write_csv(hist_path,hist)
    # checkpoint prediction CSV has progression; add comprehensive checkpoint selections best/final on test conditions
    cpreds=[]
    for mid,lam,model,masked,path in models:
        for cpname in ['best_validation.pt','final_epoch.pt']:
            p=path.parent/cpname
            if not p.exists():continue
            payload=ckpt(p);model.load_state_dict(payload['model_state_dict']);model.eval()
            for cond in (['uniform','trimap'] if masked else ['reference']):
                ys=[];ps=[];probs=[]
                with torch.no_grad():
                    for x,m,y,pix,occ,idx in tl:
                        mm=torch.full_like(m,1/36) if cond=='uniform' else m
                        lg=model(x.to(DEV),mask=mm.to(DEV)) if masked else model(x.to(DEV));pr=lg.softmax(-1).cpu().numpy();pred=lg.argmax(-1).cpu().tolist()
                        for b in range(len(y)):
                            cpreds.append({'model_id':mid,'condition':cond,'checkpoint_type':cpname,'checkpoint_epoch':payload['epoch'],'sample_id':Path(te[int(idx[b])][0]).stem,'ground_truth':LABELS[int(y[b])],'prediction':LABELS[pred[b]],'correct':int(y[b])==pred[b],'prob_cat':float(pr[b,0]),'prob_dog':float(pr[b,1])})
    write_csv(ROOT/'tables/checkpoint_predictions.csv',progression+cpreds)
    # confusion matrix dashboard
    keys=list(confmat);fig,axes=plt.subplots(3,3,figsize=(13,12))
    for ax,k in zip(axes.flat,keys):
        cm=np.array(confmat[k]);ax.imshow(cm,cmap='Blues');ax.set_title(k.replace('lambda_','λ=').replace('::','\n'),fontsize=8);ax.set_xticks([0,1],['Cat','Dog']);ax.set_yticks([0,1],['Cat','Dog']);ax.set_xlabel('Predicted');ax.set_ylabel('True')
        for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center')
    for ax in axes.flat[len(keys):]:ax.axis('off')
    fig.tight_layout();fig.savefig(ROOT/'figures/confusion_matrices/confusion_matrices_all_conditions.png',dpi=180);plt.close(fig)
    # classification comparison plots, duplicated baseline as shared reference at each lambda
    fig,axs=plt.subplots(1,2,figsize=(13,5));x=np.arange(4);width=.24
    bacc=ref['accuracy'];bf1=ref['macro_f1']
    for i,cond in enumerate(['uniform','trimap']):
        arr=[next(r for r in clsrows if r['model_id']==NAMES[l] and r['condition']==cond) for l in LAMBDAS]
        axs[0].bar(x+(i-.5)*width,[r['accuracy'] for r in arr],width,label=f'Masked + {cond.title()}')
        axs[1].bar(x+(i-.5)*width,[r['macro_f1'] for r in arr],width,label=f'Masked + {cond.title()}')
    axs[0].axhline(bacc,color='black',linestyle='--',label='Reference baseline');axs[1].axhline(bf1,color='black',linestyle='--',label='Reference baseline')
    for ax,title in zip(axs,['Test accuracy','Test macro-F1']):ax.set_xticks(x,[f'λ={l:g}' for l in LAMBDAS]);ax.set_ylim(0,1);ax.set_title(title);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures/classification_comparisons/classification_all_lambda.png',dpi=180);plt.close(fig)
    # localization plots learned & combined IoU, mass
    fig,axs=plt.subplots(2,2,figsize=(14,9))
    for ax,metric,title in zip(axs.flat,['learned_mean','combined_all_heads','learned_mean','combined_all_heads'],['Learned attention IoU','Combined/all-head analysis IoU','Learned foreground mass','Combined/all-head foreground mass']):
        field='mean_iou' if 'IoU' in title else 'mean_foreground_mass';r0=next(r for r in locrows if r['model_id']=='reference_baseline' and r['map_type']==metric)
        for cond in ['uniform','trimap']:
            vals=[next(r for r in locrows if r['model_id']==NAMES[l] and r['condition']==cond and r['map_type']==metric)[field] for l in LAMBDAS];ax.plot(LAMBDAS,vals,marker='o',label=f'Masked + {cond.title()}')
        ax.axhline(r0[field],color='black',linestyle='--',label='Reference baseline');ax.set_xlabel('Training λ');ax.set_ylabel(field);ax.set_title(title);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures/localization_comparisons/localization_all_lambda.png',dpi=180);plt.close(fig)
    # histories all arms, shared reference baseline history
    fig,axs=plt.subplots(1,2,figsize=(13,5));histbase=DEPTH/'experiments/depth2_baseline/training_history.csv'
    import pandas as pd
    hb=pd.read_csv(histbase);axs[0].plot(hb.epoch,hb.train_loss,label='Reference train CE');axs[0].plot(hb.epoch,hb.validation_loss,label='Reference val CE');axs[1].plot(hb.epoch,hb.train_accuracy,label='Reference train acc');axs[1].plot(hb.epoch,hb.validation_accuracy,label='Reference val acc')
    for lam in LAMBDAS:
        h=pd.read_csv(ROOT/'logs'/NAMES[lam]/'training.csv');axs[0].plot(h.epoch,h.train_ce,label=f'λ={lam:g} train CE');axs[0].plot(h.epoch,h.validation_ce,linestyle='--',marker='o',label=f'λ={lam:g} val CE (saved checkpoints only)')
        # Replay log has validation accuracy but no validation loss; compute/report explicitly unavailable.
        axs[1].plot(h.epoch,h.train_accuracy,label=f'λ={lam:g} train acc');axs[1].plot(h.epoch,h.validation_accuracy,linestyle='--',label=f'λ={lam:g} val acc')
        if lam>0:axs[0].plot(h.epoch,h.train_alignment,linestyle=':',label=f'λ={lam:g} alignment KL')
    axs[0].set_title('Training CE and auxiliary KL (masked replay)');axs[1].set_title('Accuracy histories');
    for ax in axs:ax.set_xlabel('Epoch');ax.legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(ROOT/'figures/training_histories/training_histories.png',dpi=180);plt.close(fig)
    print('Evaluation, explanation figures, tables, and plots complete.',flush=True)

if __name__=='__main__':main()
