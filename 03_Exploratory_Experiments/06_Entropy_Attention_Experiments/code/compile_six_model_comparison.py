"""Build a six-model comparison with metric sample counts and seed provenance."""
from pathlib import Path
import csv,statistics
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'results/next_research_phase';ENT=BASE/'entropy_attention';OUT=ENT/'tables';OUT.mkdir(exist_ok=True)
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def num(x):
 try:return float(x)
 except:return None
def fmt(values,d=4):
 a=[num(v) for v in values if num(v) is not None]
 return 'N/A' if not a else f'{statistics.mean(a):.{d}f}' if len(a)==1 else f'{statistics.mean(a):.{d}f} ± {statistics.stdev(a):.{d}f}'
old=read(BASE/'evaluation/classification/test_metrics.csv');by={r['model']:r for r in old};master=read(BASE/'comparison_tables/master_comparison.csv');byold={r['model']:r for r in master if r['model'] in ('Ordinary D2 ViT','KL alignment D2 lambda=0.40','Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)','SM-ViT-inspired D2 adaptation','Additive saliency attention-bias D2 beta=0.5 both layers')}
seg=read(BASE/'evaluation/segmentation/test_metrics.csv');segrow=seg[0] if seg else {}
faithold=read(BASE/'comparison_tables/faithfulness.csv');locold=read(BASE/'comparison_tables/localisation.csv')
newclass_all=read(ENT/'predictions/full_test_classification.csv');newclass=[r for r in newclass_all if r['model'].startswith('iea_')];newloc=read(ENT/'predictions/full_test_attention_localization.csv');newfaith=read(ENT/'faithfulness/fixed_five_faithfulness.csv');newruntime=read(ENT/'explanations/explanation_runtime.csv');cost=read(BASE/'comparison_tables/complexity.csv');cost_by={r['model']:r for r in cost}
metrics=['accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','cat_precision','cat_recall','cat_f1','dog_precision','dog_recall','dog_f1','roc_auc','pr_auc','mcc','brier_score','ece_15_bins']
names=[('Ordinary D2 ViT','Ordinary D2 ViT'),('KL alignment D2 lambda=0.40','KL alignment D2 lambda=0.40'),('Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)','Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)'),('SM-ViT-inspired D2 adaptation','SM-ViT-inspired D2 adaptation'),('Additive saliency attention-bias D2 beta=0.5 both layers','Additive saliency attention-bias D2 beta=0.5 both layers')]
rowlist=[]
for name,oldname in names:
 row=by[oldname];prev=byold[oldname];c=cost_by.get(oldname,{})
 vals={k:row.get(k,'N/A') for k in metrics};att=[r for r in locold if r['model']=={'Ordinary D2 ViT':'ordinary','KL alignment D2 lambda=0.40':'kl040','Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)':'multitask_lambda1','SM-ViT-inspired D2 adaptation':'sm_guided_adaptation','Additive saliency attention-bias D2 beta=0.5 both layers':'attention_bias_beta0p5'}[name] and r['source']==('attention_post_bias' if name.startswith('Additive') else 'attention_mean_layers_heads')]
 def locmetric(key):return fmt([r[key+'_mean'] for r in att]) if att else 'N/A'
 f=[r for r in faithold if r['model']=={'Ordinary D2 ViT':'ordinary','KL alignment D2 lambda=0.40':'kl040','Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)':'multitask_lambda1','SM-ViT-inspired D2 adaptation':'sm_guided_adaptation','Additive saliency attention-bias D2 beta=0.5 both layers':'attention_bias_beta0p5'}[name]]
 v={'model':name,'seed_status':{'Ordinary D2 ViT':'seed42 reference (single evaluated checkpoint)','KL alignment D2 lambda=0.40':'seed45 selected historical checkpoint','Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)':'seed42 single checkpoint','SM-ViT-inspired D2 adaptation':'seed42 single checkpoint','Additive saliency attention-bias D2 beta=0.5 both layers':'seed42 single checkpoint'}[name],'classification_test_n_per_seed':row['test_n'],'classification_seed_count':1}
 v.update(vals);v.update({'segmentation_iou':segrow.get('foreground_iou','N/A') if name.startswith('Multi-task') else 'N/A','segmentation_dice':segrow.get('foreground_dice','N/A') if name.startswith('Multi-task') else 'N/A','segmentation_test_n':segrow.get('test_n','N/A') if name.startswith('Multi-task') else 'N/A','attention_foreground_iou':locmetric('foreground_iou'),'attention_dice':locmetric('dice'),'attention_pointing_accuracy':locmetric('pointing_accuracy'),'attention_far':locmetric('far'),'attention_coverage':locmetric('foreground_coverage'),'attention_eval_n':'5 fixed test images','ss_gradcam_iou':prev.get('ss_gradcam_iou_fixed5','N/A'),'hirescam_iou':prev.get('hirescam_iou_fixed5','N/A'),'explanation_eval_n':'5 fixed test images; Cat/Dog targets','insertion_auc':fmt([r['insertion_auc_mean'] for r in f]),'deletion_auc':fmt([r['deletion_auc_mean'] for r in f]),'insertion_deletion_difference':fmt([r['insertion_deletion_difference_mean'] for r in f]),'faithfulness_eval_n':'5 fixed test images per target/method','parameter_count':c.get('parameters',prev.get('parameter_count','N/A')),'training_seconds':c.get('training_seconds','N/A'),'batch1_inference_ms':c.get('batch1_inference_ms_mean','N/A'),'ss_gradcam_runtime_ms':c.get('ss_gradcam_ms_mean','N/A'),'hirescam_runtime_ms':c.get('hirescam_ms_mean','N/A')})
 rowlist.append(v)
iea={k:[r[k] for r in newclass] for k in metrics};loc=[r for r in newloc if r['model'].startswith('iea_') and r['layer']=='all' and r['stage']=='post_entropy'];
def aggcol(rows,key):return fmt([r[key] for r in rows])
fa=[]
for method in ('ss_gradcam','hirescam'):
 rs=[r for r in newfaith if r['method']==method];fa.append(rs)
params=460770;times=[num(r.get('training_seconds')) for r in read(ENT/'configs'/f'iea_g4_detached_seed{s}.json') for s in ()] if False else []
import json
for s in (42,43,44):
 p=ENT/'configs'/f'iea_g4_detached_seed{s}.json'
 if p.exists():times.append(json.loads(p.read_text())['training_seconds'])
runtime_ss=[r['runtime_seconds'] for r in newruntime if r['method']=='ss_gradcam'];runtime_hi=[r['runtime_seconds'] for r in newruntime if r['method']=='hirescam']
v={'model':'Inverse-Entropy Attention D2 (IEA-D2, detached g_max=4)','seed_status':'3 matched seeds (42,43,44); mean ± SD across trained seeds','classification_test_n_per_seed':1114,'classification_seed_count':len(newclass)}
v['classification_seed_count']=len(newclass)
lat=read(ENT/'predictions/inference_latency.csv');v.update({k:aggcol(newclass,k) for k in metrics});v.update({'segmentation_iou':'N/A','segmentation_dice':'N/A','segmentation_test_n':'N/A','attention_foreground_iou':aggcol(loc,'attention_iou'),'attention_dice':aggcol(loc,'attention_dice'),'attention_pointing_accuracy':aggcol(loc,'pointing_accuracy'),'attention_far':aggcol(loc,'far'),'attention_coverage':aggcol(loc,'foreground_coverage'),'attention_eval_n':'1,114 test images × 3 seeds (mean ± SD)','ss_gradcam_iou':fmt([r['iou'] for r in read(ENT/'localisation/fixed_five_localization.csv') if r['source']=='ss_gradcam']),'hirescam_iou':fmt([r['iou'] for r in read(ENT/'localisation/fixed_five_localization.csv') if r['source']=='hirescam']),'explanation_eval_n':'5 fixed test images; Cat/Dog targets; seed42 checkpoint','insertion_auc':fmt([r['insertion_auc'] for r in newfaith]),'deletion_auc':fmt([r['deletion_auc'] for r in newfaith]),'insertion_deletion_difference':fmt([r['insertion_deletion_difference'] for r in newfaith]),'faithfulness_eval_n':'5 fixed test images per target/method; seed42 checkpoint','parameter_count':params,'training_seconds':fmt(times,1),'batch1_inference_ms':fmt([r['latency_ms_mean'] for r in lat if r['model'].startswith('iea_') and int(r['batch_size'])==1],2),'ss_gradcam_runtime_ms':fmt([num(x)*1000 for x in runtime_ss],2),'hirescam_runtime_ms':fmt([num(x)*1000 for x in runtime_hi],2)})
rowlist.append(v)
fields=list(rowlist[0]);
with (OUT/'six_model_master_comparison.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rowlist)
print('Wrote',OUT/'six_model_master_comparison.csv','rows',len(rowlist))
