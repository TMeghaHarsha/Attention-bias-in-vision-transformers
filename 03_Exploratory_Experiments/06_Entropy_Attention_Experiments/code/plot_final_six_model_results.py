from pathlib import Path
import csv,json
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'results/next_research_phase';ENT=BASE/'entropy_attention';OUT=ENT/'plots';OUT.mkdir(exist_ok=True);plt.style.use('seaborn-v0_8-whitegrid')
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def f(x):
 try:return float(x)
 except:return np.nan
def bars(rows,fields,title,ylabel,name):
 fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(rows));w=.8/len(fields)
 for j,(key,label) in enumerate(fields):ax.bar(x+(j-(len(fields)-1)/2)*w,[f(r.get(key)) for r in rows],w,label=label)
 short={'Ordinary D2 ViT':'Ordinary','KL alignment D2 lambda=0.40':'KL 0.40','Multi-task D2 lambda_seg=1.0 seed 42 (validation-selected)':'Multi-task','SM-ViT-inspired D2 adaptation':'SM-ViT adap.','Additive saliency attention-bias D2 beta=0.5 both layers':'Attention bias','Inverse-Entropy Attention D2 (IEA-D2, detached g_max=4)':'IEA-D2'}
 ax.set_xticks(x,[short.get(r['model'],r['model']) for r in rows],rotation=18,ha='right');ax.set(ylabel=ylabel,title=title);ax.legend();fig.tight_layout();fig.savefig(OUT/name,dpi=300);plt.close(fig)
def main():
 master=read(ENT/'tables/six_model_master_comparison.csv');bars(master,[('accuracy','Accuracy'),('macro_f1','Macro-F1'),('cat_recall','Cat recall')],'Six-model held-out classification comparison','Score','six_model_classification.png')
 fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(master));ax.bar(x,[f(r['attention_foreground_iou'].split(' ±')[0]) for r in master],color='#4c7899');ax.set_xticks(x,['Ordinary','KL 0.40','Multi-task','SM-ViT adap.','Attention bias','IEA-D2'],rotation=18,ha='right');ax.set(ylabel='Foreground attention IoU',title='Attention localization (sample size shown in master table)');fig.tight_layout();fig.savefig(OUT/'six_model_attention_localization.png',dpi=300);plt.close(fig)
 # fixed-five explanation metrics
 bars(master,[('ss_gradcam_iou','SS-Grad-CAM IoU'),('hirescam_iou','HiResCAM IoU')],'Six-model fixed-five explanation localization','IoU','six_model_explanation_iou.png')
 # Entropy-vs-foreground test analysis, plotted per seed/head, pre and post scaling.
 loc=read(ENT/'predictions/full_test_attention_localization.csv');iea=[r for r in loc if r['model'].startswith('iea_') and r['layer']=='all'];base=[r for r in loc if r['model']=='ordinary_baseline' and r['layer']=='all']
 names=['Baseline\npre','IEA 42\npre','IEA 42\npost','IEA 43\npre','IEA 43\npost','IEA 44\npre','IEA 44\npost'];sel=[]
 for model,stage in [('ordinary_baseline','pre_entropy')]+[(f'iea_g4_detached_seed{s}',st) for s in (42,43,44) for st in ('pre_entropy','post_entropy')]:sel.append(next(r for r in loc if r['model']==model and r['stage']==stage and r['layer']=='all'))
 fig,ax=plt.subplots(figsize=(10,5));vals=[f(r['foreground_minus_background_entropy']) for r in sel];ax.bar(range(len(vals)),vals,color=['#777']+['#287271' if 'pre' in s else '#d17b49' for s in names[1:]]);ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(len(vals)),names);ax.set(ylabel='Foreground minus background query entropy (nats)',title='Does query entropy identify foreground? Full-test diagnostic');fig.tight_layout();fig.savefig(OUT/'foreground_background_entropy_difference.png',dpi=300);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5));vals=[f(r['inverse_entropy_fg_auc']) for r in sel];ax.bar(range(len(vals)),vals,color=['#777']+['#287271' if 'pre' in s else '#d17b49' for s in names[1:]]);ax.axhline(.5,color='black',lw=.8,ls='--');ax.set_xticks(range(len(vals)),names);ax.set(ylabel='AUC using inverse entropy',ylim=(.35,.65),title='Inverse entropy discrimination of foreground queries (chance = .5)');fig.tight_layout();fig.savefig(OUT/'inverse_entropy_foreground_auc.png',dpi=300);plt.close(fig)
 # pre/post attention summaries by layer/head across seeds
 metrics=['attention_iou','foreground_attention_mass','background_attention_mass','mean_entropy_nats'];
 for metric in metrics:
  rr=[r for r in loc if r['model'].startswith('iea_') and r['layer']!='all']
  fig,ax=plt.subplots(figsize=(10,5));labels=[f"s{r['seed']} L{r['layer']}H{r['head']} {r['stage'].split('_')[0]}" for r in rr];ax.bar(np.arange(len(rr)),[f(r[metric]) for r in rr],color=['#287271' if r['stage']=='pre_entropy' else '#d17b49' for r in rr]);ax.set_xticks(np.arange(len(rr)),labels,rotation=65,ha='right');ax.set(ylabel=metric.replace('_',' '),title=f'IEA-D2 {metric.replace("_"," ")} by layer and head');fig.tight_layout();fig.savefig(OUT/f'iea_{metric}_layer_head.png',dpi=300);plt.close(fig)
 # Plot selected validation thresholds and attention maps before/after scaling for seed42 fixed samples.
 # (sample panels are separately saved by make_six_model_grids.py)
 # Full-test gate/attention concentration distribution.
 gate=read(ENT/'predictions/full_test_gate_diagnostics.csv');fig,ax=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
 for i,(metric,label) in enumerate([('gate_mean','Mean gate'),('post_attention_peak_mean','Mean max attention')]):
  for s in (42,43,44):rr=[r for r in gate if int(r['seed'])==s];ax[i].plot([f(r[metric]) for r in rr],marker='o',label=f'seed {s}')
  ax[i].set_xticks(range(4),['L1H1','L1H2','L2H1','L2H2']);ax[i].set(ylabel=label,title=label);ax[i].legend()
 fig.savefig(OUT/'inverse_entropy_gates_and_attention_peaks.png',dpi=300);plt.close(fig)
 # Faithfulness fixed-five aggregate curves for both methods/targets
 curves=read(ENT/'faithfulness/fixed_five_faithfulness_curves.csv');fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
 for ax,method in zip(axs,('ss_gradcam','hirescam')):
  for target in ('Cat','Dog'):
   rr=[r for r in curves if r['method']==method and r['target']==target];steps=sorted(set(int(r['step']) for r in rr));
   for col,label,color,style in [('insertion_probability','Insertion','#287271','-'),('deletion_probability','Deletion','#c8553d','-'),('random_insertion_probability','Random insertion','#287271','--'),('random_deletion_probability','Random deletion','#c8553d','--')]:
    means=[np.mean([f(r[col]) for r in rr if int(r['step'])==step]) for step in steps];ax.plot(np.array(steps)/36,means,label=f'{target} {label}',color=color,linestyle=style,alpha=.8 if target=='Cat' else .5)
  ax.set(xlabel='Fraction of patches',ylabel='Target probability',title=method.replace('_',' ').upper());ax.legend()
 fig.savefig(OUT/'iea_insertion_deletion_examples.png',dpi=300);plt.close(fig)
if __name__=='__main__':main()
