"""Full frozen-validation Experiment C Stage 2 evaluation. No model fitting."""
from __future__ import annotations
import csv, hashlib, json, math, os, random, statistics, sys
from pathlib import Path
from time import perf_counter
import copy
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/"experiment_B_random_attention_inversion"/"src"));sys.path.insert(0,str(ROOT))
from shared import dataset as ds
from shared.model import two_head_baseline
from shared.gradcam import generate_gradcam
from src.explainers import gradcam_pp,ss_gradcam,ss_gradcam_pp,integrated_gradients,vx_code_classifier
from src.evaluation import localization_rows

CKPT=PROJECT/'experiment_B_random_attention_inversion/checkpoints/reference_baseline_seed42/best_validation.pt'
SPLIT=PROJECT/'experiment_B_random_attention_inversion/configs/frozen_split_ids.json'
EXPECTED_CK='7754e4dd15d4b4404f5bfb0775e997e4ad7f94955a9651bc3ec85cf1892e20e4'
EXPECTED_SPLIT='97bca0e839aaa5cfc2e20ba7e09718d16eced2722019117bb521df437059dec2'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_csv(p, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with open(p,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def mean_sd(vals):
    return (float(np.mean(vals)),float(np.std(vals,ddof=1)) if len(vals)>1 else 0.,float(np.median(vals)))
def cpu_mem_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss/1024**2
    except Exception:return None
def auc(vals):return float(np.trapz(np.asarray(vals,dtype=float),dx=1/(len(vals)-1)))
def faith_curves(model,x,hm,target,steps=12,baseline=0.):
    h,w=x.shape[-2:];grid=int(model.grid);ph,pw=h//grid,w//grid
    heat=torch.as_tensor(hm,device=x.device,dtype=x.dtype).reshape(1,1,h,w)
    order=torch.argsort(torch.nn.functional.avg_pool2d(heat,(ph,pw),(ph,pw)).flatten(),descending=True).tolist()
    base=torch.full_like(x,baseline);out={}
    for kind in ('logit','probability'):
        curves=[]
        for insert in (True,False):
            vals=[]
            for k in range(steps+1):
                n=round(k*len(order)/steps);active=set(order[:n]);canvas=base.clone() if insert else x.clone()
                for ix in active:
                    r,c=divmod(ix,grid);sl=(slice(None),slice(None),slice(r*ph,(r+1)*ph),slice(c*pw,(c+1)*pw))
                    canvas[sl]=x[sl] if insert else base[sl]
                with torch.no_grad():logits=model(canvas)[0]
                vals.append(float(logits[target] if kind=='logit' else torch.softmax(logits,dim=0)[target]))
            curves.append(auc(vals))
        out[kind]=(curves[0],curves[1])
    return out

def load_data():
    image_dir,mask_dir=ds.detect_dataset_dirs(str(PROJECT));byid={}
    samples,_=ds.pair_images_and_trimaps(image_dir,mask_dir)
    for path,breed,mp in samples:byid[Path(path).stem]=(path,ds.CLASS_TO_IDX[ds.breed_to_cat_dog(breed)],mp)
    return byid,ds.JointTransform(96,16,train=False)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--vx-count',type=int,default=40);p.add_argument('--faith-steps',type=int,default=12);p.add_argument('--benchmark-repeats',type=int,default=3);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    out=(ROOT/a.output).resolve()
    if ROOT.resolve() not in out.parents:raise RuntimeError('output must be inside Experiment C')
    if out.exists():raise FileExistsError(f'refusing existing output: {out}')
    if sha(CKPT)!=EXPECTED_CK or sha(SPLIT)!=EXPECTED_SPLIT:raise RuntimeError('checkpoint or frozen split hash mismatch; stopping')
    split=json.loads(SPLIT.read_text(encoding='utf-8'));all_ids=list(split['validation'])
    if len(all_ids)!=1112 or len(set(all_ids))!=1112:raise RuntimeError(f'expected 1,112 unique validation IDs, got {len(all_ids)}')
    smoke_ids=['Abyssinian_1','american_bulldog_104','Abyssinian_10','american_bulldog_113']
    ids=smoke_ids if a.smoke else all_ids
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    payload=torch.load(CKPT,map_location=device,weights_only=False)
    if payload.get('architecture')!='reference_baseline' or payload.get('seed')!=42 or payload.get('lambda') is not None:raise RuntimeError('checkpoint is not the ordinary seed-42 baseline')
    model=two_head_baseline(img_size=96,patch_size=16,embed_dim=128,num_layers=2,head_dim=64,mlp_dim=256,dropout=.1,cnn_hidden_dim=64).to(device).eval()
    model.load_state_dict(payload['model_state_dict'],strict=True)
    byid,transform=load_data();missing=[i for i in ids if i not in byid]
    if missing:raise RuntimeError(f'{len(missing)} validation IDs missing paired image/trimap, first={missing[:10]}')
    stage_started=perf_counter();out.mkdir(parents=True)
    dirs={k:out/k for k in ('maps','tables','figures','benchmarks','faithfulness','logs','provenance')}
    for d in dirs.values():d.mkdir()
    for d in (dirs['maps']/'raw',dirs['maps']/'display',dirs['figures']/'individual',dirs['figures']/'grids'):d.mkdir()
    # Load validation inputs once, preserve split order, evaluate predictions and masks.
    data={};records=[]
    for n,sid in enumerate(ids,1):
        ip,label,mp=byid[sid]
        with Image.open(ip) as im:rgb=im.convert('RGB').resize((96,96),Image.Resampling.BILINEAR)
        with Image.open(mp) as m:
            mask=ds.trimap_to_binary_mask(m).astype(np.float32)
            fg=np.asarray(Image.fromarray(mask,mode='F').resize((96,96),Image.Resampling.NEAREST))>=.5
            mask_rgb=m.convert('RGB')
        with Image.open(ip) as im,Image.open(mp) as m:tensor,_,_=transform(im.convert('RGB'),m)
        x=tensor.unsqueeze(0).to(device)
        with torch.no_grad():z=model(x);pred=int(z.argmax(1).item())
        data[sid]=(x,np.asarray(rgb),fg,label,pred)
        records.append({'sample_id':sid,'ground_truth_class':label,'prediction':pred,'correct':int(pred==label)})
        if n%100==0:print(f'loaded {n}/{len(ids)} validation images',flush=True)
    write_csv(dirs['tables']/'sample_predictions.csv',records)
    strata={(c,ok):[r['sample_id'] for r in records if r['ground_truth_class']==c and r['correct']==ok] for c in (0,1) for ok in (0,1)}
    if any(not strata[k] for k in strata):raise RuntimeError(f'cannot form four prediction/correctness strata: {[ (k,len(v)) for k,v in strata.items() ]}')
    faith_ids=[strata[(c,ok)][0] for c in (0,1) for ok in (1,0)]
    vx_ids=[]
    for k in ((0,1),(0,0),(1,1),(1,0)):vx_ids.extend(strata[k][:math.ceil(a.vx_count/4)])
    vx_ids=list(dict.fromkeys(vx_ids))[:a.vx_count]
    # Hash code/config/provenance and capture parameters before inference.
    state_before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    (dirs['provenance']/'run_metadata.json').write_text(json.dumps({'stage':'Stage 2 frozen-validation '+('smoke' if a.smoke else 'full comparison')+'; no training or test use','checkpoint':str(CKPT),'checkpoint_sha256':sha(CKPT),'architecture':payload['architecture'],'seed':payload['seed'],'split':str(SPLIT),'split_sha256':sha(SPLIT),'validation_ids_count':len(all_ids),'evaluated_ids_count':len(ids),'evaluated_ids_sha256':hashlib.sha256(('\n'.join(ids)).encode()).hexdigest(),'evaluated_ids':ids,'input_size':[96,96],'patch_size':16,'patch_count':36,'transformer_layers':2,'attention_heads_per_layer':2,'class_mapping':{'cat':0,'dog':1},'normalization':'ImageNet RGB normalization via shared JointTransform(train=False)','targets':[0,1],'methods':['Existing Grad-CAM','Grad-CAM++','SS-Grad-CAM classifier adaptation','SS-Grad-CAM++ classifier adaptation','IG32','IG64'],'trimaps_to_explainers':False,'device':str(device),'torch_version':torch.__version__,'prediction_strata_ids':{str(k):v[:1] for k,v in strata.items()},'faithfulness_subset':faith_ids,'vx_subset':vx_ids,'vx_config':{'r':2,'candidate_limit':4},'thresholds':[.05,.1,.2,.3,.5]},indent=2)+'\n')
    methods=[('Existing Grad-CAM',lambda x,c:None),('Grad-CAM++',lambda x,c:gradcam_pp(model,x,c)),('SS-Grad-CAM adaptation',lambda x,c:ss_gradcam(model,x,c)),('SS-Grad-CAM++ adaptation',lambda x,c:ss_gradcam_pp(model,x,c)),('IG32',lambda x,c:integrated_gradients(model,x,c,steps=32,chunk_size=8)),('IG64',lambda x,c:integrated_gradients(model,x,c,steps=64,chunk_size=8))]
    loc=[];runtime=[];stability=[];faith=[];agreements={};qual_candidates=[];names=[m[0] for m in methods]
    # Full validation primary localization; trimap is only passed to metrics after map generation.
    for n,sid in enumerate(ids,1):
        x,rgb,fg,label,pred=data[sid]
        maps_for_agree={}
        for target in (0,1):
            bundle={};display={}
            for name,fn in methods:
                t=perf_counter()
                if name=='Existing Grad-CAM':
                    res=generate_gradcam(model,x,target,device,'stage2',method='post_attention');hm=np.asarray(res.heatmap);neg=None;raw=np.asarray(res.patch_cam);fwd=bwd=1
                else:
                    res=fn(x,target);hm=res.normalized[0,0].detach().cpu().numpy();neg=res.negative_normalized[0,0].detach().cpu().numpy();raw=res.raw[0].detach().cpu().numpy();fwd=res.forward_passes;bwd=res.backward_passes
                elapsed=perf_counter()-t if name=='Existing Grad-CAM' else res.runtime_seconds
                runtime.append({'sample_id':sid,'ground_truth_class':label,'prediction':pred,'correct':int(label==pred),'target_class':target,'method':name,'runtime_seconds':elapsed,'forward_evaluations':fwd,'backward_evaluations':bwd,'process_rss_after_mb':cpu_mem_mb()})
                bundle[name+'_raw']=raw;bundle[name+'_positive_normalized']=hm
                if neg is not None:bundle[name+'_negative_normalized']=neg
                display[name]=hm
                loc.extend(localization_rows(hm,fg,name,target,sid,label,'positive'))
                if neg is not None and name in ('IG32','IG64'):loc.extend(localization_rows(neg,fg,name,target,sid,label,'negative'))
                if name in ('IG32','IG64'):
                    stability.append({'sample_id':sid,'ground_truth_class':label,'correct':int(label==pred),'target_class':target,'method':'IG32 vs IG64','metric':'positive normalized-map Pearson correlation','value':float(np.corrcoef(bundle.get('IG32_positive_normalized',hm).ravel(),hm.ravel())[0,1]) if name=='IG64' else np.nan,'completeness_error':res.config['completeness_error'],'steps':res.config['steps']})
            np.savez_compressed(dirs['maps']/'raw'/f'{sid}_target{target}.npz',**bundle)
            for name,hm in display.items():np.save(dirs['maps']/'display'/f'{sid}_target{target}_{name.replace(" ","_")}.npy',hm.astype(np.float32))
            maps_for_agree[target]=display
            if sid in faith_ids:
                for name,hm in display.items():
                    f=faith_curves(model,x,hm,target,steps=a.faith_steps)
                    for reward,(ins,dele) in f.items():faith.append({'sample_id':sid,'ground_truth_class':label,'prediction':pred,'correct':int(label==pred),'target_class':target,'method':name,'insertion_auc':ins,'deletion_auc':dele,'reward_type':reward,'subset_size':len(faith_ids),'steps':a.faith_steps,'forward_evaluations':2*(a.faith_steps+1),'baseline':'zero in ImageNet-normalized input space','ordering':'descending positive normalized patch attribution'})
        for name in names:
            corr=float(np.corrcoef(maps_for_agree[0][name].ravel(),maps_for_agree[1][name].ravel())[0,1])
            stability.append({'sample_id':sid,'ground_truth_class':label,'correct':int(label==pred),'target_class':'cat_vs_dog','method':name,'metric':'target-map Pearson correlation','value':corr})
        if n%25==0:print(f'primary localization {n}/{len(ids)} images',flush=True)
    # Per-image cross-method agreement; choose high/low agreement by a fixed correlation rule for matched target maps.
    for sid in ids:
        for target in (0,1):
            dat=np.load(dirs['maps']/'raw'/f'{sid}_target{target}.npz')
            maps=[dat[k+'_positive_normalized'].ravel() for k in names]
            vals=[np.corrcoef(maps[i],maps[j])[0,1] for i in range(len(maps)) for j in range(i+1,len(maps))]
            qual_candidates.append({'sample_id':sid,'target_class':target,'mean_pairwise_method_correlation':float(np.nanmean(vals))})
    # One fixed sample parameter-randomization check on a deep copy only.
    rand_id=faith_ids[0];rx=data[rand_id][0];rand_model=copy.deepcopy(model)
    torch.manual_seed(20261030);torch.nn.init.xavier_uniform_(rand_model.cnn_classifier.fc.weight);torch.nn.init.zeros_(rand_model.cnn_classifier.fc.bias);rand_model.eval()
    randrows=[]
    for target in (0,1):
        original=np.load(dirs['maps']/'raw'/f'{rand_id}_target{target}.npz')
        random_maps={'Existing Grad-CAM':np.asarray(generate_gradcam(rand_model,rx,target,device,'rand',method='post_attention').heatmap),
          'Grad-CAM++':gradcam_pp(rand_model,rx,target).normalized[0,0].detach().cpu().numpy(),
          'SS-Grad-CAM adaptation':ss_gradcam(rand_model,rx,target).normalized[0,0].detach().cpu().numpy(),
          'SS-Grad-CAM++ adaptation':ss_gradcam_pp(rand_model,rx,target).normalized[0,0].detach().cpu().numpy(),
          'IG32':integrated_gradients(rand_model,rx,target,steps=32,chunk_size=8).normalized[0,0].detach().cpu().numpy(),
          'IG64':integrated_gradients(rand_model,rx,target,steps=64,chunk_size=8).normalized[0,0].detach().cpu().numpy()}
        for name,hm in random_maps.items():
            orig=original[name+'_positive_normalized'].ravel();randrows.append({'sample_id':rand_id,'target_class':target,'method':name,'sanity_check':'randomize final classifier linear layer on deep-copied model','map_pearson_original_vs_randomized':float(np.corrcoef(orig,hm.ravel())[0,1]),'checkpoint_model_unchanged':True})
    # Benchmark randomized method order with warmups and repeated representative images/targets.
    rng=random.Random(20261030);bench=[];representative=[faith_ids[0],faith_ids[1],faith_ids[2],faith_ids[3]]
    for sid in representative:
        x=data[sid][0]
        for target in (0,1):
            order=methods.copy();rng.shuffle(order)
            for name,fn in order:
                for _ in range(1):
                    if name=='Existing Grad-CAM':generate_gradcam(model,x,target,device,'bench-warmup',method='post_attention')
                    else:fn(x,target)
                for rep in range(a.benchmark_repeats):
                    if device.type=='cuda':torch.cuda.synchronize(device)
                    t=perf_counter()
                    if name=='Existing Grad-CAM':rr=generate_gradcam(model,x,target,device,'bench',method='post_attention');fwd=bwd=1
                    else:rr=fn(x,target);fwd=rr.forward_passes;bwd=rr.backward_passes
                    if device.type=='cuda':torch.cuda.synchronize(device)
                    bench.append({'sample_id':sid,'target_class':target,'method':name,'repeat':rep+1,'runtime_seconds':perf_counter()-t,'forward_evaluations':fwd,'backward_evaluations':bwd,'process_rss_mb':cpu_mem_mb(),'peak_memory_mb':None})
    # VX-CODE limited 40-image balanced subset, both explicit targets; compare r and candidate budget on the same IDs.
    vxrows=[];vxloc=[];vxstability=[]
    configs=[(2,4),(1,4),(2,2)]
    for n,sid in enumerate(vx_ids,1):
        x,rgb,fg,label,pred=data[sid]
        for target in (0,1):
            for r,m in configs:
                rr=vx_code_classifier(model,x,target,candidate_limit=m,patches_per_step=r);hm=rr.normalized[0,0].detach().cpu().numpy()
                key=f'VX_r{r}_m{m}'
                vxrows.append({'sample_id':sid,'ground_truth_class':label,'prediction':pred,'correct':int(label==pred),'target_class':target,'method':key,'runtime_seconds':rr.runtime_seconds,'forward_evaluations':rr.forward_passes,'backward_evaluations':rr.backward_passes,'candidates':json.dumps(rr.config['candidates']),'selected_order':json.dumps(rr.config['selected_order'])})
                vxloc.extend(localization_rows(hm,fg,key,target,sid,label,'positive'))
                if key=='VX_r2_m4':np.savez_compressed(dirs['maps']/'raw'/f'{sid}_target{target}_VX.npz',raw=rr.raw[0].cpu().numpy(),positive=rr.positive[0].cpu().numpy(),negative=rr.negative[0].cpu().numpy(),display_positive=hm,display_negative=rr.negative_normalized[0,0].cpu().numpy())
            primary=vx_code_classifier(model,x,target,candidate_limit=4,patches_per_step=2);repeat=vx_code_classifier(model,x,target,candidate_limit=4,patches_per_step=2)
            vxstability.append({'sample_id':sid,'target_class':target,'metric':'selected-order exact match (repeat)','value':int(primary.config['selected_order']==repeat.config['selected_order'])})
        if n%10==0:print(f'VX subset {n}/{len(vx_ids)} images',flush=True)
    # Save complete row-level data and descriptive mean/SD/median summaries.
    write_csv(dirs['tables']/'table_A_localization.csv',loc)
    write_csv(dirs['tables']/'table_A_vx_localization.csv',vxloc)
    write_csv(dirs['tables']/'table_C_faithfulness.csv',faith)
    write_csv(dirs['tables']/'table_D_stability_per_image.csv',stability+vxstability)
    write_csv(dirs['tables']/'parameter_randomization_sanity.csv',randrows)
    write_csv(dirs['benchmarks']/'runtime_per_image_target.csv',runtime)
    write_csv(dirs['benchmarks']/'randomized_benchmark_repeats.csv',bench)
    write_csv(dirs['benchmarks']/'vx_runtime_passes.csv',vxrows)
    # Summary rows preserve target and actual image class as separate grouping variables.
    stats=[]
    for method in names:
      for sign in ('positive','negative'):
       for target in (0,1):
        for image_class in (0,1):
         for threshold in (.05,.1,.2,.3,.5):
          part=[q for q in loc if q['method']==method and q['attribution_sign']==sign and q['target_class']==target and q['ground_truth_class']==image_class and q['threshold']==threshold]
          if not part:continue
          row={'method':method,'target_class':target,'image_class':image_class,'attribution_sign':sign,'threshold':threshold,'sample_count':len(part)}
          for metric in ('foreground_iou','pointing_accuracy','FAR','BAR','foreground_pixel_coverage'):
           vals=[float(q[metric]) for q in part];mu,sd,med=mean_sd(vals);row[metric+'_mean']=mu;row[metric+'_sd']=sd;row[metric+'_median']=med
           if method!='Existing Grad-CAM':
            ref=[float(q[metric]) for q in loc if q['method']=='Existing Grad-CAM' and q['attribution_sign']==sign and q['target_class']==target and q['ground_truth_class']==image_class and q['threshold']==threshold]
            row[metric+'_difference_vs_GradCAM']=mu-float(np.mean(ref)) if ref else None
          stats.append(row)
    write_csv(dirs['tables']/'table_A_localization_summary.csv',stats)
    # Method runtime summary and full-validation accumulated generation time.
    efficiency=[]
    for method in names:
      part=[q for q in bench if q['method']==method];times=[q['runtime_seconds'] for q in part];mu,sd,med=mean_sd(times)
      imagepart=[q for q in runtime if q['method']==method]
      efficiency.append({'method':method,'configuration':method,'mean_runtime_seconds':mu,'median_runtime_seconds':med,'sd_runtime_seconds':sd,'forward_evaluations_mean':float(np.mean([q['forward_evaluations'] for q in imagepart])),'backward_evaluations_mean':float(np.mean([q['backward_evaluations'] for q in imagepart])),'peak_memory':'N/A; process RSS after call recorded separately','benchmark_n':len(times),'benchmark_protocol':'4 fixed class/correctness stratum IDs × 2 targets; one warm-up; randomized method order; repeats per image-target','full_validation_total_explanation_seconds':float(sum(q['runtime_seconds'] for q in imagepart))})
    write_csv(dirs['tables']/'table_B_efficiency.csv',efficiency)
    # Aggregate faithfulness scores by target and reward type.
    fstats=[]
    for method in names:
     for target in (0,1):
      for reward in ('logit','probability'):
       part=[q for q in faith if q['method']==method and q['target_class']==target and q['reward_type']==reward]
       if not part:continue
       for key in ('insertion_auc','deletion_auc'):
        vals=[q[key] for q in part];mu,sd,med=mean_sd(vals);fstats.append({'method':method,'target_class':target,'reward_type':reward,'metric':key,'sample_count':len(vals),'mean':mu,'sd':sd,'median':med})
    write_csv(dirs['tables']/'table_C_faithfulness_summary.csv',fstats)
    # Stability summary.
    stabstats=[]
    for method in ('IG32 vs IG64','VX repeat order'):
      rows=[q for q in stability if q.get('method')==method and q.get('metric')=='positive normalized-map Pearson correlation'] if method.startswith('IG') else vxstability
      vals=[q.get('value') for q in rows if isinstance(q.get('value'),(int,float)) and not np.isnan(q['value'])]
      mu,sd,med=mean_sd(vals);stabstats.append({'method':method,'configuration':'IG 32 vs 64 maps' if method.startswith('IG') else 'VX r=2,m=4 repeated','stability_metric':'map Pearson correlation' if method.startswith('IG') else 'selected-order exact match','mean':mu,'sd':sd,'median':med,'n':len(vals)})
    for method in ('IG32 vs IG64','Existing Grad-CAM','Grad-CAM++','SS-Grad-CAM adaptation','SS-Grad-CAM++ adaptation','IG32','IG64'):
      if method=='IG32 vs IG64':continue
      rows=[q for q in stability if q['metric']=='target-map Pearson correlation' and q['method']==method]
      if rows:
       vals=[q['value'] for q in rows];mu,sd,med=mean_sd(vals);stabstats.append({'method':method,'configuration':'cat target versus dog target map','stability_metric':'target sensitivity Pearson correlation','mean':mu,'sd':sd,'median':med,'n':len(vals)})
    for steps in (32,64):
      rows=[q for q in stability if q.get('steps')==steps and isinstance(q.get('completeness_error'),(int,float))]
      if rows:
       vals=[q['completeness_error'] for q in rows];mu,sd,med=mean_sd(vals);stabstats.append({'method':f'IG{steps}','configuration':f'{steps}-step IG','stability_metric':'absolute completeness error in target-logit units','mean':mu,'sd':sd,'median':med,'n':len(vals)})
    write_csv(dirs['tables']/'table_D_stability_summary.csv',stabstats)
    # Compact qualitative grids, fixed balanced prediction-correctness examples + mechanical agreement extrema.
    from matplotlib import pyplot as plt
    qual_ids=set(faith_ids)
    for target in (0,1):
      candidates=[q for q in qual_candidates if q['target_class']==target]
      if candidates:
       qual_ids.add(max(candidates,key=lambda q:q['mean_pairwise_method_correlation'])['sample_id'])
       qual_ids.add(min(candidates,key=lambda q:q['mean_pairwise_method_correlation'])['sample_id'])
    qual_rows=[]
    for sid in sorted(qual_ids):
      x,rgb,fg,label,pred=data[sid]
      for target in (0,1):
       images=[('Input',rgb),('GT foreground',fg)]
       for name in names:
        fn=dict(methods)[name]
        if name=='Existing Grad-CAM':hm=np.asarray(generate_gradcam(model,x,target,device,'qual',method='post_attention').heatmap)
        else:hm=fn(x,target).normalized[0,0].detach().cpu().numpy()
        images.append((name,hm))
       fig,axs=plt.subplots(1,len(images),figsize=(2.4*len(images),3))
       for ax,(title,im) in zip(axs,images):
        if title=='Input':ax.imshow(im)
        elif title=='GT foreground':ax.imshow(im,cmap='gray')
        else:ax.imshow(rgb);ax.imshow(im,cmap='jet',alpha=.42,vmin=0,vmax=1)
        ax.set_title(title,fontsize=8);ax.axis('off')
       fig.suptitle(f'{sid} | GT={label} pred={pred} | target={target}');fig.tight_layout();fig.savefig(dirs['figures']/'grids'/f'{sid}_target{target}.png',dpi=110);plt.close(fig)
       qual_rows.append({'sample_id':sid,'target_class':target,'ground_truth_class':label,'prediction':pred,'correct':int(label==pred),'mean_pairwise_method_correlation':next(q['mean_pairwise_method_correlation'] for q in qual_candidates if q['sample_id']==sid and q['target_class']==target)})
    write_csv(dirs['figures']/'qualitative_selection.csv',qual_rows)
    # Overall evidence matrix: deliberately descriptive; no scalar winner score.
    overall=[]
    for method in names:
      r=[x for x in stats if x['method']==method and x['attribution_sign']=='positive' and x['threshold']==.2]
      fc=[x for x in fstats if x['method']==method and x['reward_type']=='probability']
      eff=next(x for x in efficiency if x['method']==method)
      overall.append({'method':method,'localization':'see threshold- and class-stratified table_A_localization_summary.csv','faithfulness':'see target/reward-stratified table_C_faithfulness_summary.csv','runtime_seconds_mean':eff['mean_runtime_seconds'],'stability':'IG32/64 convergence and repeat order are limited checks; see Table D','compatibility':'ViT classifier feature/logit adapted','limitations':'small fixed faithfulness subset; localization uses validation masks; no test set; no scalar ranking'})
    write_csv(dirs['tables']/'table_E_overall_comparison.csv',overall)
    if any(not torch.equal(v.cpu(),model.state_dict()[k].detach().cpu()) for k,v in state_before.items()):raise RuntimeError('model state changed during explanation generation')
    # Full run metadata and logs.
    with open(dirs['logs']/'progress.txt','w',encoding='utf-8') as f:f.write(f'completed primary IDs={len(ids)}; targets=2; methods=6; VX IDs={len(vx_ids)}; faithfulness IDs={len(faith_ids)}\n')
    summary={'primary_localization_images':len(ids),'primary_method_target_maps':len(ids)*2*len(methods),'vx_images':len(vx_ids),'faithfulness_images':len(faith_ids),'faithfulness_curves':len(faith),'qualitative_grids':len(qual_rows),'model_state_unchanged':True,'output':str(out)}
    (dirs['provenance']/'completion_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
