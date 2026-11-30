"""Create 300-DPI training/validation diagnostics from immutable histories."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'results/next_research_phase/entropy_attention';OUT=BASE/'plots';OUT.mkdir(exist_ok=True);plt.style.use('seaborn-v0_8-whitegrid')
def load(pattern):
 rows=[]
 for p in sorted((BASE/'histories').glob(pattern)):
  if p.suffix!='.json':continue
  try:r=json.loads(p.read_text())
  except Exception:continue
  if isinstance(r,list) and r:rows.append((p.stem,r))
 return rows
def figline(runs,field,title,ylabel,name):
 fig,ax=plt.subplots(figsize=(8,5))
 for name0,rows in runs:ax.plot([r['epoch'] for r in rows],[r.get(field) for r in rows],marker='o',ms=2,label=name0.replace('iea_g4_detached_',''))
 ax.set(xlabel='Epoch',ylabel=ylabel,title=title);ax.legend(frameon=True);fig.tight_layout();fig.savefig(OUT/name,dpi=300);plt.close(fig)
def main():
 primary=load('iea_g4_detached_seed*.json')
 for field,title,ylabel,name in [('train_loss','IEA-D2 training loss','Cross-entropy','training_loss.png'),('validation_loss','IEA-D2 validation loss','Cross-entropy','validation_loss.png'),('train_accuracy','IEA-D2 training accuracy','Accuracy','training_accuracy.png'),('validation_accuracy','IEA-D2 validation accuracy','Accuracy','validation_accuracy.png'),('validation_macro_f1','IEA-D2 validation Macro-F1','Macro-F1','validation_macro_f1.png')]:figline(primary,field,title,ylabel,name)
 for kind in ('entropy_mean','gate_mean','gate_min_fraction','gate_max_fraction','attention_peak_mean'):
  for prefix in ('train','val'):
   if prefix=='val' and kind in ('gate_min_fraction','gate_max_fraction','attention_peak_mean','entropy_mean','gate_mean'):metric_suffix={'entropy_mean':'entropy_mean','gate_mean':'gate_mean','gate_min_fraction':'gate_min_fraction','gate_max_fraction':'gate_max_fraction','attention_peak_mean':'attention_peak_mean'}[kind]
   else:metric_suffix=kind
   fig,ax=plt.subplots(figsize=(9,5))
   for run,rows in primary:
    for z in range(4):
     k=f'layer{z//2+1}_head{z%2+1}_{prefix}_{metric_suffix}'
     if k in rows[0]:ax.plot([r['epoch'] for r in rows],[r[k] for r in rows],label=f'{run.split("seed")[-1]} L{z//2+1}H{z%2+1}')
   ax.set(xlabel='Epoch',ylabel=f'{prefix} {kind.replace("_"," ")}',title=f'IEA-D2 {prefix} {kind.replace("_"," ")} across epochs');ax.legend(ncol=2,fontsize=7);fig.tight_layout();fig.savefig(OUT/f'{prefix}_{kind}_by_layer_head.png',dpi=300);plt.close(fig)
 for field,title,ylabel,file in [('validation_macro_f1','Pilot comparison: validation Macro-F1','Macro-F1','pilot_macro_f1.png'),('validation_accuracy','Pilot comparison: validation accuracy','Accuracy','pilot_accuracy.png')]:figline(load('pilot_*.json'),field,title,ylabel,file)
 # Pilot table preserves all settings, including the detached/differentiable ablation.
 pilots=[]
 for run,rows in load('pilot_*.json'):
  conf=json.loads((BASE/'configs'/f'{run}.json').read_text())
  r=rows[-1];pilots.append({'run_id':run,'g_min':conf['g_min'],'g_max':conf['g_max'],'detach_gate':conf['detach'],'epochs':conf['epochs'],'last_epoch':r['epoch'],'val_accuracy':r['validation_accuracy'],'val_macro_f1':r['validation_macro_f1'],'all_heads_val_fg_iou':r.get('all_heads_val_fg_iou'),'gate_clip_min_fraction':sum(r.get(f'layer{z//2+1}_head{z%2+1}_val_gate_min_fraction',0) for z in range(4))/4,'gate_clip_max_fraction':sum(r.get(f'layer{z//2+1}_head{z%2+1}_val_gate_max_fraction',0) for z in range(4))/4})
 import csv
 if pilots:
  (BASE/'tables').mkdir(exist_ok=True)
  with (BASE/'tables/pilot_sensitivity.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(pilots[0]));w.writeheader();w.writerows(pilots)
if __name__=='__main__':main()
