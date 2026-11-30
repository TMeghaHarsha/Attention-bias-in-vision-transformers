from pathlib import Path
import sys,csv,time,hashlib
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));torch.set_num_threads(4)
from phase1.masking.model import two_head_baseline
from results.next_research_phase.models.entropy_attention_d2 import inverse_entropy_d2
BASE=ROOT/'results/next_research_phase/entropy_attention'
def main():
 rows=[];torch.manual_seed(1)
 specs=[('ordinary_baseline',two_head_baseline,None)]+[(f'iea_g4_detached_seed{s}',inverse_entropy_d2,s) for s in (42,43,44)]
 for name,factory,seed in specs:
  if name=='ordinary_baseline':m=factory();p=ROOT/'experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt'
  else:m=factory(g_min=.25,g_max=4,detach_gate=True);p=BASE/'checkpoints'/f'iea_g4_detached_seed{seed}'/'best_validation.pt'
  ck=torch.load(p,map_location='cpu',weights_only=True);m.load_state_dict(ck.get('model_state_dict',ck),strict=True);m.eval()
  for b in (1,32):
   x=torch.randn(b,3,96,96)
   with torch.inference_mode():
    for _ in range(20):m(x)
    vals=[]
    for _ in range(100):
     t=time.perf_counter();m(x);vals.append((time.perf_counter()-t)*1000)
   rows.append({'model':name,'seed':seed,'batch_size':b,'warmups':20,'repeats':100,'latency_ms_mean':float(np.mean(vals)),'latency_ms_sample_sd':float(np.std(vals,ddof=1)),'latency_ms_per_image_mean':float(np.mean(vals)/b),'parameters':sum(q.numel() for q in m.parameters()),'checkpoint_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'device':'CPU','torch_threads':torch.get_num_threads()})
 out=BASE/'predictions';out.mkdir(exist_ok=True)
 with (out/'inference_latency.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(rows)
if __name__=='__main__':main()
