from pathlib import Path
import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import json

R=Path(os.environ.get('EXPERIMENT_B_ROOT','results/experiment_B_validation_faithfulness_20261028_02'));F=R/'figures'
def save(fig,p):p.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(p,dpi=170,bbox_inches='tight');plt.close(fig)
def denorm(x):return np.clip(x.transpose(1,2,0)*np.array([.229,.224,.225])+np.array([.485,.456,.406]),0,1)
def main():
 c=pd.read_csv(R/'tables/classification_metrics.csv');l=pd.read_csv(R/'tables/localization_metrics.csv');m=pd.read_csv(R/'tables/matched_seed_results.csv');hist=[]
 for d in (R/'logs').glob('*'):
  p=d/'training.csv'
  if p.exists():
   q=pd.read_csv(p);q['model_id']=d.name;hist.append(q)
 # Matched Uniform classification: seed means and standard deviations.
 cu=c[c.condition.eq('uniform')|c.model.eq('reference_baseline')].copy();cu['arm']=cu.apply(lambda r:'baseline' if r.model=='reference_baseline' else f'{float(r["lambda"]):.2f}',axis=1)
 order=['baseline','0.00','0.05','0.10','0.20'];labels=['Baseline','λ=0','λ=.05','λ=.10','λ=.20']
 fig,axs=plt.subplots(1,3,figsize=(14,4))
 for ax,metric,title in zip(axs,['accuracy','macro_f1','cat_recall'],['Test accuracy','Test macro-F1','Cat recall']):
  vals=[cu.loc[cu.arm.eq(k),metric].values for k in order];means=[v.mean() for v in vals];stds=[v.std(ddof=1) if len(v)>1 else 0 for v in vals]
  ax.bar(range(5),means,yerr=stds,capsize=3,color=['#4c78a8','#f58518','#f58518','#f58518','#f58518']);ax.set_xticks(range(5),labels,rotation=25);ax.set_ylim(0,1);ax.set_title(title);ax.set_ylabel('Score (mean ± seed SD)');ax.grid(axis='y',alpha=.25)
 save(fig,F/'classification'/'matched_seed_classification.png')
 # Confusion matrices for all Uniform arms.
 models=['reference_baseline','lambda_0p00','lambda_0p05','lambda_0p10','lambda_0p20'];fig,axs=plt.subplots(1,5,figsize=(15,3.5))
 for ax,mod,title in zip(axs,models,labels):
  q=cu[cu.model.eq(mod)];cms=[np.array(json.loads(x)) if isinstance(x,str) else np.array(x) for x in q.confusion_matrix_cat_dog];cm=np.mean(cms,axis=0);im=ax.imshow(cm,cmap='Blues');ax.set_title(title);ax.set_xticks([0,1],['Cat','Dog']);ax.set_yticks([0,1],['Cat','Dog']);ax.set_xlabel('Predicted');ax.set_ylabel('True')
  for i in range(2):
   for j in range(2):ax.text(j,i,f'{cm[i,j]:.0f}',ha='center',va='center',color='black')
 save(fig,F/'classification'/'confusion_matrices.png')
 # Localization per seed, Uniform and Trimap separated; learned map only for λ comparison.
 q=l[l.map_type.eq('learned_mean')].copy();fig,axs=plt.subplots(1,2,figsize=(11,4))
 for ax,cond in zip(axs,['uniform','trimap']):
  z=q[q.condition.eq(cond)];mods=['reference_baseline_seed42','lambda_0p00_seed42','lambda_0p05_seed42','lambda_0p10_seed42','lambda_0p20_seed42'];vals=[]
  for base in ['reference_baseline','lambda_0p00','lambda_0p05','lambda_0p10','lambda_0p20']:
   w=z[z.model_id.str.startswith(base)];vals.append((w.mean_iou.mean(),w.mean_iou.std(ddof=1)))
  ax.bar(range(5),[v[0] for v in vals],yerr=[v[1] for v in vals],capsize=3,color=['#4c78a8']+['#f58518']*4);ax.set_xticks(range(5),labels,rotation=25);ax.set_ylim(0,1);ax.set_title('Ground-truth Trimap (privileged)' if cond=='trimap' else 'Uniform (primary)');ax.set_ylabel('Learned-attention IoU, mean ± seed SD');ax.grid(axis='y',alpha=.25)
 save(fig,F/'localization'/'learned_attention_iou.png')
 # Head/layer IoU table and plot.
 h=l[l.map_type.str.match(r'layer\d+_head\d+')].copy();h['head']=h.map_type.str.extract(r'(head\d+)');h['layer']=h.map_type.str.extract(r'(layer\d+)');h=h[h.condition.eq('uniform')];g=h.groupby(['model_id','map_type']).mean_iou.mean().reset_index();fig,ax=plt.subplots(figsize=(10,5));pivot=g.pivot(index='map_type',columns='model_id',values='mean_iou');pivot.plot(kind='bar',ax=ax);ax.set_ylabel('Test IoU');ax.set_title('Per-layer, per-head learned attention (Uniform)');ax.legend(fontsize=7,ncol=3);ax.grid(axis='y',alpha=.25);save(fig,F/'localization'/'per_layer_head_iou.png')
 allh=l[l.map_type.eq('combined_all_heads')&l.condition.isin(['uniform','trimap'])].copy();fig,ax=plt.subplots(figsize=(10,4));z=allh.groupby(['model_id','condition']).mean_iou.mean().unstack();z.plot(kind='bar',ax=ax);ax.set_ylabel('Test IoU');ax.set_title('All-head visualization aggregation; Trimap is privileged');ax.grid(axis='y',alpha=.25);save(fig,F/'localization'/'combined_all_head_iou.png')
 # Real training histories, representative seed 42.
 if hist:
  H=pd.concat(hist,ignore_index=True);fig,axs=plt.subplots(1,2,figsize=(12,4))
  for name in ['reference_baseline_seed42','lambda_0p00_seed42','lambda_0p05_seed42','lambda_0p10_seed42','lambda_0p20_seed42']:
   z=H[H.model_id.eq(name)];lab=name.replace('_seed42','').replace('reference_baseline','baseline').replace('lambda_0p','λ=0.');axs[0].plot(z.epoch,z.validation_accuracy,label=lab);axs[1].plot(z.epoch,z.train_ce,label=lab)
  axs[0].set_title('Validation accuracy');axs[1].set_title('Training cross-entropy');
  for ax in axs:ax.set_xlabel('Epoch');ax.grid(alpha=.25);ax.legend(fontsize=8)
  save(fig,F/'training_histories'/'seed42_checkpoint_progression.png')
 # Cat-failure analysis: full corrected test set, baseline and validation-selected λ=.05.
 pi=pd.read_csv(R/'tables/per_image_results.csv');z=pi[(pi.condition.isin(['reference','uniform']))&pi.model_id.isin(['reference_baseline_seed42','lambda_0p00_seed42'])].copy();z['error_type']=np.where((z.ground_truth==0)&(z.prediction==1),'cat_as_dog',np.where((z.ground_truth==1)&(z.prediction==0),'dog_as_cat','correct'));z.to_csv(R/'tables/cat_error_analysis.csv',index=False)
 bs=[]
 for (mid,cond,truth),g in z.groupby(['model_id','condition','ground_truth']):bs.append({'model_id':mid,'condition':cond,'true_class':'Cat' if truth==0 else 'Dog','n':len(g),'predicted_cat_fraction':float((g.prediction==0).mean()),'predicted_dog_fraction':float((g.prediction==1).mean()),'mean_probability_dog':float(g.prob_dog.mean()),'median_probability_dog':float(g.prob_dog.median()),'recall':float((g.prediction==truth).mean())})
 pd.DataFrame(bs).to_csv(R/'tables/prediction_bias_summary.csv',index=False)
 testz=z[z.model_id.str.endswith('seed42')];fig,axs=plt.subplots(1,2,figsize=(11,4))
 for ax,truth,label in zip(axs,[0,1],['True Cats','True Dogs']):
  for mid in ['reference_baseline_seed42','lambda_0p00_seed42']:
   g=testz[(testz.model_id==mid)&(testz.ground_truth==truth)];ax.hist(g.prob_dog,bins=np.linspace(0,1,21),density=True,alpha=.45,label=mid.replace('_seed42','').replace('reference_baseline','baseline').replace('lambda_0p00','masked λ=0'))
  ax.axvline(.5,color='black',linestyle='--',linewidth=1);ax.set_title(label);ax.set_xlabel('Predicted probability of Dog');ax.set_ylabel('Density');ax.grid(alpha=.2);ax.legend(fontsize=8)
 save(fig,F/'cat_error_analysis'/'confidence_by_true_class.png')
 for mid in ['reference_baseline_seed42','lambda_0p00_seed42']:
  p=R/'predictions'/f'{mid}_explanation_maps.npz'
  if not p.exists():continue
  a=np.load(p);ids=a['sample_ids'].astype(str);ys=a['labels'];ps=a['predictions'];imgs=a['images'];gts=a['ground_truth'];pre=a['map_pre_value_gradcam'];att=a['map_learned_attention']
  for et,mask in [('cat_as_dog',(ys==0)&(ps==1)),('dog_as_cat',(ys==1)&(ps==0))]:
   idx=np.where(mask)[0][:6]
   if not len(idx):continue
   fig,axs=plt.subplots(len(idx),4,figsize=(12,3*len(idx)),squeeze=False)
   for r,i in enumerate(idx):
    im=denorm(imgs[i]);axs[r,0].imshow(im);axs[r,0].set_title(f'{ids[i]} true {ys[i]} pred {ps[i]}');axs[r,1].imshow(im);axs[r,1].imshow(gts[i],alpha=.3,cmap='Greens');axs[r,1].set_title('GT foreground');axs[r,2].imshow(im);axs[r,2].imshow(pre[i],alpha=.45,cmap='jet');axs[r,2].set_title('Pre-value Grad-CAM');axs[r,3].imshow(im);axs[r,3].imshow(att[i],alpha=.45,cmap='jet');axs[r,3].set_title('Learned attention')
    for ax in axs[r]:ax.axis('off')
   save(fig,F/'cat_error_analysis'/f'{mid}_{et}_gallery.png')
 # Explanation localization metrics: image-bootstrap CI summaries.
 gm=pd.read_csv(R/'tables/gradcam_ig_metrics.csv');summ=[]
 for (model,method),z in gm.groupby(['model','method']):
  for metric in ['iou','precision','recall','dice','foreground_mass','background_mass']:
   x=z[metric].to_numpy();rng=np.random.default_rng(765);boot=np.array([rng.choice(x,len(x),replace=True).mean() for _ in range(2000)]);summ.append({'model':model,'method':method,'metric':metric,'n_images':len(x),'mean':x.mean(),'sd':x.std(ddof=1),'bootstrap95_low':np.quantile(boot,.025),'bootstrap95_high':np.quantile(boot,.975),'unit':'image'})
 pd.DataFrame(summ).to_csv(R/'tables/gradcam_ig_summary.csv',index=False)
 cls=[]
 for (model,method,label),z in gm.groupby(['model','method','class']):
  for metric in ['iou','precision','recall','dice','foreground_mass','background_mass']:
   x=z[metric].to_numpy();rng=np.random.default_rng(852);boot=np.array([rng.choice(x,len(x),replace=True).mean() for _ in range(2000)]);cls.append({'model':model,'method':method,'class':label,'metric':metric,'n_images':len(x),'mean':x.mean(),'sd':x.std(ddof=1),'bootstrap95_low':np.quantile(boot,.025),'bootstrap95_high':np.quantile(boot,.975),'unit':'image'})
 pd.DataFrame(cls).to_csv(R/'tables/gradcam_ig_class_summary.csv',index=False)
 fig,ax=plt.subplots(figsize=(12,5));u=gm.groupby(['model','method']).iou.agg(['mean','std']).reset_index();u['label']=u.model.str.replace('_seed42','',regex=False)+'\n'+u.method.str.replace('_',' ');ax.bar(range(len(u)),u['mean'],yerr=u['std'],capsize=3);ax.set_xticks(range(len(u)),u.label,rotation=60,ha='right',fontsize=8);ax.set_ylabel('Foreground IoU, mean ± image SD');ax.set_title('Held-out explanation localization (100 stratified images)');ax.grid(axis='y',alpha=.25);save(fig,F/'gradcam'/'integrated_gradients'/'quantitative_explanation_iou.png')
 # Controlled, one-factor Cat-recall remedies on seed 42.
 cr=pd.read_csv(R/'tables/class_remedy_results.csv');cr=cr[cr.decision_rule.isin(['argmax','validation_macro_f1_threshold'])&cr.condition.isin(['reference','uniform'])].copy();cr['label']=cr.model.map({'reference_control':'baseline control','selected_masked_control':'masked λ=0 control','reference_class_weighted':'baseline weighted CE','lambda_0p00_class_weighted':'masked λ=0 weighted CE','reference_balanced_sampler':'baseline balanced sampler'});cr=cr[cr.label.notna()];fig,axs=plt.subplots(1,2,figsize=(12,4))
 for ax,met,title in zip(axs,['cat_recall','macro_f1'],['Cat recall','Macro-F1']):
  for rule,marker in [('argmax','o'),('validation_macro_f1_threshold','s')]:
   w=cr[cr.decision_rule.eq(rule)];ax.scatter(w.label,w[met],label='Argmax' if rule=='argmax' else 'Validation-tuned threshold',marker=marker,s=55)
  ax.set_title(title);ax.set_ylim(0,1);ax.tick_params(axis='x',rotation=55);ax.grid(axis='y',alpha=.25);ax.legend(fontsize=8)
 save(fig,F/'cat_error_analysis'/'remedy_tradeoffs.png')
 # Deletion/insertion curves and method summary.
 dc=pd.read_csv(R/'tables/deletion_insertion_curves.csv');fig,axs=plt.subplots(1,2,figsize=(12,4))
 for ax,metric,title in zip(axs,['deletion_probability','insertion_probability'],['Deletion: lower is better','Insertion: higher is better']):
  for (model,method),z in dc.groupby(['model','method']):
   g=z.groupby('fraction')[metric].mean();ax.plot(g.index,g.values,label=model.replace('_seed42','')+' '+method.replace('_',' '))
  ax.set_title(title);ax.set_xlabel('Fraction of 6×6 patches changed');ax.set_ylabel('Target-class probability');ax.grid(alpha=.25);ax.legend(fontsize=6)
 save(fig,F/'faithfulness'/'deletion_insertion_curves.png')
 fs=pd.read_csv(R/'tables/faithfulness_summary.csv');fig,axs=plt.subplots(1,2,figsize=(12,4))
 for ax,met,title in zip(axs,['deletion_auc','insertion_auc'],['Deletion AUC (lower preferred)','Insertion AUC (higher preferred)']):
  w=fs[fs.metric.eq(met)];labs=w.model.str.replace('_seed42','')+' '+w.method.str.replace('_',' ');ax.bar(range(len(w)),w['mean'],yerr=[w['mean']-w.bootstrap95_low,w.bootstrap95_high-w['mean']],capsize=2);ax.set_xticks(range(len(w)),labs,rotation=70,ha='right',fontsize=7);ax.set_title(title);ax.grid(axis='y',alpha=.25)
 save(fig,F/'faithfulness'/'faithfulness_auc_summary.png')
 print('Figures and summary tables generated.')
if __name__=='__main__':main()
