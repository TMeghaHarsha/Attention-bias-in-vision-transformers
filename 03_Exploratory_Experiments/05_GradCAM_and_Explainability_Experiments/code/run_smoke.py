"""Run the frozen four-image Experiment C smoke comparison (never full split)."""
from __future__ import annotations
import argparse,csv,json,sys,hashlib,statistics
from time import perf_counter
import copy
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/"experiment_B_random_attention_inversion"/"src"))
sys.path.insert(0,str(ROOT))
from shared import dataset as ds
from shared.model import two_head_baseline
from shared.gradcam import generate_gradcam
from src.explainers import gradcam_pp,ss_gradcam,ss_gradcam_pp,integrated_gradients,vx_code_classifier
from src.evaluation import localization_rows,faithfulness_auc

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=16);p.add_argument('--output',default='results/smoke_20261030_09')
 p.add_argument('--ids',default=None,help='comma-separated frozen validation IDs; defaults to the four predefined smoke IDs')
 p.add_argument('--all-validation',action='store_true',help='run every frozen validation ID; use only after reviewing smoke results')
 p.add_argument('--vx-candidate-limit',type=int,default=4);p.add_argument('--timing-repeats',type=int,default=5);a=p.parse_args()
 if a.timing_repeats<1:raise ValueError('--timing-repeats must be positive')
 out=(ROOT/a.output).resolve()
 if ROOT.resolve() not in out.parents: raise RuntimeError('output must be inside the new Experiment C folder')
 if out.exists(): raise FileExistsError(f'refusing existing output: {out}')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 ckpt=PROJECT/'experiment_B_random_attention_inversion/checkpoints/reference_baseline_seed42/best_validation.pt'
 payload=torch.load(ckpt,map_location=device,weights_only=False)
 if payload.get('architecture')!='reference_baseline' or payload.get('seed')!=42 or payload.get('lambda') is not None:
  raise RuntimeError('checkpoint provenance does not match ordinary CE seed-42 baseline')
 model=two_head_baseline(img_size=96,patch_size=16,embed_dim=128,num_layers=2,head_dim=64,mlp_dim=256,dropout=.1,cnn_hidden_dim=64).to(device)
 model.load_state_dict(payload['model_state_dict'],strict=True);model.eval()
 split_path=PROJECT/'experiment_B_random_attention_inversion/configs/frozen_split_ids.json'
 split=json.loads(split_path.read_text(encoding='utf-8'))
 image_dir,mask_dir=ds.detect_dataset_dirs(str(PROJECT));byid={}
 samples,report=ds.pair_images_and_trimaps(image_dir,mask_dir)
 for path,breed,mp in samples:byid[Path(path).stem]=(path,ds.CLASS_TO_IDX[ds.breed_to_cat_dog(breed)],mp)
 transform=ds.JointTransform(96,16,train=False)
 functions={'Grad-CAM++':lambda x,c:gradcam_pp(model,x,c),
  'SS-Grad-CAM (classifier adaptation)':lambda x,c:ss_gradcam(model,x,c),
  'SS-Grad-CAM++ (classifier adaptation)':lambda x,c:ss_gradcam_pp(model,x,c),
  f'Integrated Gradients ({a.steps} steps)':lambda x,c:integrated_gradients(model,x,c,steps=a.steps,chunk_size=8),
  'VX-CODE (classifier adaptation)':lambda x,c:vx_code_classifier(model,x,c,candidate_limit=a.vx_candidate_limit,patches_per_step=2)}
 if a.all_validation and a.ids:raise ValueError('Use --all-validation or --ids, not both')
 ids=list(split['validation']) if a.all_validation else (a.ids.split(',') if a.ids else ['Abyssinian_1','american_bulldog_104','Abyssinian_10','american_bulldog_113'])
 missing=[sid for sid in ids if sid not in split['validation']]
 if missing:raise ValueError(f'IDs are not in the frozen validation set: {missing}')
 faith_ids=[sid for sid in ('Abyssinian_1','american_bulldog_104') if sid in ids]
 if not faith_ids:faith_ids=ids[:2]
 qual_ids=[sid for sid in ('Abyssinian_1','american_bulldog_104','Abyssinian_10','american_bulldog_113') if sid in ids]
 out.mkdir(parents=True)
 allloc=[]; costs=[]; faith=[]; records=[]; convergence=[]; sanity=[];timing_repeats=[]
 for sid in ids:
  ip,label,mp=byid[sid]
  with Image.open(ip) as im,Image.open(mp) as maskim:
   tensor,_,_=transform(im.convert('RGB'),maskim)
   fg=ds.trimap_to_binary_mask(maskim).astype(np.float32)
   fg=np.asarray(Image.fromarray(fg,mode='F').resize((96,96),Image.NEAREST))>=.5
   rgb=np.asarray(Image.open(ip).convert('RGB').resize((96,96),Image.Resampling.BILINEAR))
  x=tensor.unsqueeze(0).to(device)
  with torch.no_grad(): pred=int(model(x).argmax(1).item())
  target_visuals={0:[],1:[]}
  for cls in (0,1):
   raw_bundle={}
   t0=perf_counter();base=generate_gradcam(model,x,cls,device,'smoke',method='post_attention');base_runtime=perf_counter()-t0
   costs.append({'sample_id':sid,'target_class':cls,'method':'Existing Grad-CAM','runtime_seconds':base_runtime,
                 'forward_passes':1,'backward_passes':1,'valid':True,'target_layer':'post_attention'})
   entries=[('Existing Grad-CAM',None,np.asarray(base.heatmap),None)]
   raw_bundle['existing_gradcam_normalized']=np.asarray(base.heatmap)
   raw_bundle['existing_gradcam_patch_cam']=np.asarray(base.patch_cam)
   for name,fn in functions.items():
    res=fn(x,cls); hm=res.normalized[0,0].detach().cpu().numpy()
    entries.append((name,res,hm,res.negative_normalized[0,0].detach().cpu().numpy()))
    key=name.lower().replace(' ','_').replace('+','plus').replace('/','-').replace('(','').replace(')','')
    raw_bundle[f'{key}_raw']=res.raw[0].detach().cpu().numpy()
    raw_bundle[f'{key}_positive']=res.positive[0].detach().cpu().numpy()
    raw_bundle[f'{key}_negative']=res.negative[0].detach().cpu().numpy()
    raw_bundle[f'{key}_normalized_positive']=res.normalized[0,0].detach().cpu().numpy()
    raw_bundle[f'{key}_normalized_negative']=res.negative_normalized[0,0].detach().cpu().numpy()
    costs.append({'sample_id':sid,'target_class':cls,'method':name,'runtime_seconds':res.runtime_seconds,
      'forward_passes':res.forward_passes,'backward_passes':res.backward_passes,'valid':res.valid,**res.config})
    if name.startswith('Integrated Gradients (') or name=='VX-CODE (classifier adaptation)':
     if cls==label and sid in faith_ids:
      f=faithfulness_auc(model,x,hm,cls,steps=12);faith.append({'sample_id':sid,'ground_truth_class':label,'target_class':cls,'method':name,**f})
    if sid==ids[0] and cls==0:
     for wi in range(2):fn(x,cls)
     vals=[]
     for rep in range(a.timing_repeats):
      if device.type=='cuda':torch.cuda.synchronize(device)
      t_start=perf_counter();fn(x,cls)
      if device.type=='cuda':torch.cuda.synchronize(device)
      vals.append(perf_counter()-t_start)
     for rep,seconds in enumerate(vals,1):timing_repeats.append({'method':name,'sample_id':sid,'target_class':cls,'warmups':2,'repeat':rep,'runtime_seconds':seconds})
   if sid==ids[0] and cls==0:
    for wi in range(2):generate_gradcam(model,x,cls,device,'timing-warmup',method='post_attention')
    for rep in range(1,a.timing_repeats+1):
     if device.type=='cuda':torch.cuda.synchronize(device)
     t_start=perf_counter();generate_gradcam(model,x,cls,device,'timing-repeat',method='post_attention')
     if device.type=='cuda':torch.cuda.synchronize(device)
     timing_repeats.append({'method':'Existing Grad-CAM','sample_id':sid,'target_class':cls,'warmups':2,'repeat':rep,'runtime_seconds':perf_counter()-t_start})
   raw_dir=out/'raw_attributions';raw_dir.mkdir(exist_ok=True)
   np.savez_compressed(raw_dir/f'{sid}_target{cls}.npz',**raw_bundle)
   for name,res,hm,negative_hm in entries:
    all_loc=localization_rows(hm,fg,name,cls,sid,label,"positive");allloc.extend(all_loc)
    if res is not None and negative_hm is not None and name.startswith(('Integrated Gradients','VX-CODE')):
     allloc.extend(localization_rows(negative_hm,fg,name,cls,sid,label,"negative"))
    if sid in qual_ids:
     target_visuals[cls].append((name,hm))
     import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
     fig,axs=plt.subplots(1,3,figsize=(9,3));axs[0].imshow(rgb);axs[0].set_title(f'{sid} / GT {label}, pred {pred}')
     axs[1].imshow(fg,cmap='gray');axs[1].set_title('GT foreground')
     axs[2].imshow(rgb);axs[2].imshow(hm,cmap='jet',alpha=.4,vmin=0,vmax=1);axs[2].set_title(name)
     for ax in axs:ax.axis('off')
     fig.tight_layout();fig.savefig(out/f'{sid}_target{cls}_{name.replace(" ","_").replace("/","-")}.png',dpi=120);plt.close(fig)
   # IG convergence: a fixed correctly classified cat, explicit cat target.
   if sid==ids[0] and cls==0:
    igs=[]
    for st in (16,32,64,128):
     rr=integrated_gradients(model,x,cls,steps=st,chunk_size=16)
     flat=rr.normalized.cpu().numpy().ravel();igs.append(flat)
     convergence.append({'sample_id':sid,'target_class':cls,'steps':st,'runtime_seconds':rr.runtime_seconds,
                         'forward_evaluations':rr.forward_passes,'backward_evaluations':rr.backward_passes,
                         'completeness_error':rr.config['completeness_error']})
    for i in range(1,len(igs)):
     a0,b0=igs[i-1],igs[i];corr=float(np.corrcoef(a0,b0)[0,1])
     convergence.append({'sample_id':sid,'target_class':cls,'comparison':f'{(16,32,64,128)[i-1]}_vs_{(16,32,64,128)[i]}_pearson','pearson':corr})
   # Parameter randomization sanity check on a copy; the checkpoint model stays frozen.
   if sid==ids[0] and cls==0:
    randomized=copy.deepcopy(model)
    torch.manual_seed(20261030)
    torch.nn.init.xavier_uniform_(randomized.cnn_classifier.fc.weight);torch.nn.init.zeros_(randomized.cnn_classifier.fc.bias)
    rnd=generate_gradcam(randomized,x,cls,device,'randomized-copy',method='post_attention').heatmap
    orig=np.asarray(base.heatmap);corr=float(np.corrcoef(orig.ravel(),np.asarray(rnd).ravel())[0,1])
    sanity.append({'sample_id':sid,'target_class':cls,'method':'Existing Grad-CAM','sanity_check':'randomize final classifier linear layer on a model copy','map_pearson_original_vs_randomized':corr,'checkpoint_unchanged':True})
  records.append({'sample_id':sid,'ground_truth_class':label,'prediction':pred,'correct':pred==label})
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  for target in (0,1):
   vis=target_visuals[target]
   fig,axs=plt.subplots(1,2+len(vis),figsize=(3*(2+len(vis)),3))
   axs[0].imshow(rgb);axs[0].set_title(f'{sid} / GT {label}, pred {pred} / target {target}')
   axs[1].imshow(fg,cmap='gray');axs[1].set_title('GT foreground')
   for ax,(name,hm) in zip(axs[2:],vis):
    ax.imshow(rgb);ax.imshow(hm,cmap='jet',alpha=.42,vmin=0,vmax=1);ax.set_title(name)
   for ax in axs:ax.axis('off')
   fig.tight_layout();fig.savefig(out/f'{sid}_target{target}_comparison_grid.png',dpi=120);plt.close(fig)
 def write_csv(name,rows):
  if not rows:return
  with (out/name).open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 write_csv('localization.csv',allloc);write_csv('runtime_passes.csv',costs);write_csv('timing_repeats.csv',timing_repeats);write_csv('faithfulness.csv',faith);write_csv('sample_predictions.csv',records);write_csv('ig_convergence.csv',convergence);write_csv('randomization_sanity.csv',sanity)
 # Descriptive method/target aggregates; all target rows stay separately visible.
 summary=[]
 for method in sorted({r['method'] for r in allloc}):
  for cls in (0,1):
   part=[r for r in allloc if r['method']==method and r['target_class']==cls and r['threshold']==.2 and r['attribution_sign']=='positive']
   if part:summary.append({'method':method,'target_class':cls,'sample_count':len(part),**{m:float(np.mean([r[m] for r in part])) for m in ('foreground_iou','pointing_accuracy','FAR','BAR','foreground_pixel_coverage')}})
 write_csv('localization_summary_threshold_0p20.csv',summary)
 meta={'stage':'small predetermined frozen-validation smoke; no test/full evaluation','sample_ids':ids,'validation_count':1112,
  'device':str(device),'checkpoint':str(ckpt),'checkpoint_sha256':sha(ckpt),'checkpoint_architecture':payload['architecture'],
  'split_path':str(split_path),'split_sha256':sha(split_path),'methods':list(functions),'baseline':'existing post_attention Grad-CAM',
  'thresholds':[.05,.1,.2,.3,.5],'faithfulness_subset':faith_ids,'faithfulness_steps':12,
  'IG_steps':a.steps,'vx_candidate_limit':a.vx_candidate_limit,'qualitative_ids':qual_ids,'timing_benchmark':{'warmups_per_method':2,'repeats_per_method':a.timing_repeats,'sample':'first selected image, cat target'},'notes':'CPU timings are smoke-only; SS-CAM and VX-CODE are labeled classifier adaptations. Baseline Grad-CAM maps use existing B implementation.',
  'ig_convergence':'one fixed validation image, 16/32/64/128 steps','randomization_sanity':'randomized final linear classifier layer on a deep-copied model, one image'}
 (out/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'output':str(out),'samples':records,'localization_summary_at_0p20':summary,'faithfulness':faith},indent=2))

if __name__=='__main__':main()
