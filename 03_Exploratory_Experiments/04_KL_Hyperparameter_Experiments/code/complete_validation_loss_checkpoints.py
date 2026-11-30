import csv
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from . import dataset as ds
from . import evaluate_complete_experiment_a as ev
from .model import ViTWithCNNClassifier
ROOT=Path('results/experiment_A_complete_comparison_20261028_1430');DEPTH=Path('results/phase1/runs/depth_experiment_20261018_123005_0db09034');DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def main():
 torch.set_num_threads(min(4,torch.get_num_threads()));images,trimaps=ds.detect_dataset_dirs(str(Path(__file__).resolve().parents[2]));samples,_=ds.pair_images_and_trimaps(images,trimaps);_,va,_=ds.stratified_split(samples,seed=42);vds=ev.EvalDataset(va,False);vl=DataLoader(vds,batch_size=64,shuffle=False,num_workers=0);criterion=torch.nn.CrossEntropyLoss(reduction='sum');rows=[]
 specs=[('reference_baseline',False,DEPTH/'experiments/depth2_baseline/checkpoints',[5,10,15,20])]+[(f'lambda_{l:0.2f}'.replace('.','p'),True,ROOT/'checkpoints'/f'lambda_{l:0.2f}'.replace('.','p'),[5,10,15,20]) for l in (0,.05,.1,.2)]
 for name,masked,folder,epochs in specs:
  model=ev.make_model(masked)
  for ep in epochs:
   p=folder/(f'epoch_{ep:02d}.pt' if name=='reference_baseline' else f'epoch_{ep:02d}.pt')
   if name=='reference_baseline':p=folder/p.name
   payload=ev.ckpt(p);model.load_state_dict(payload['model_state_dict']);model.eval();total=0;n=0
   with torch.no_grad():
    for x,m,y,pix,occ,idx in vl:
     if masked:m=torch.full_like(m,1/36)
     logits=model(x.to(DEV),mask=m.to(DEV)) if masked else model(x.to(DEV));total+=criterion(logits,y.to(DEV)).item();n+=len(y)
   rows.append({'model_id':name,'checkpoint':str(p),'checkpoint_epoch':ep,'condition':'uniform' if masked else 'reference','validation_cross_entropy':total/n,'n':n});print(name,ep,total/n,flush=True)
 path=ROOT/'tables/validation_loss_at_saved_checkpoints.csv'
 with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Add the sparse, directly evaluated validation losses to each masked training history (blank at uncheckpointed epochs).
 for name in [f'lambda_{l:0.2f}'.replace('.','p') for l in (0,.05,.1,.2)]:
  p=ROOT/'logs'/name/'training.csv'
  with p.open(newline='',encoding='utf-8') as f:hist=list(csv.DictReader(f));fields=list(hist[0])
  if 'validation_ce_at_saved_checkpoint' not in fields:fields.append('validation_ce_at_saved_checkpoint')
  lookup={r['checkpoint_epoch']:r['validation_cross_entropy'] for r in rows if r['model_id']==name}
  for r in hist:r['validation_ce_at_saved_checkpoint']=lookup.get(int(r['epoch']),'')
  with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(hist)
if __name__=='__main__':main()
