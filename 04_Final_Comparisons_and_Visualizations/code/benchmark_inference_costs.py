"""Measure batch-1 model, saliency and explanation latency on CPU."""
from pathlib import Path
import csv,json,sys,time,statistics
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));torch.set_num_threads(4)
from phase1.masking.model import two_head_baseline,two_head_masked
from results.next_research_phase.models.research_models import multitask_d2,salient_guided_d2,attention_bias_d2
sys.path.insert(0,str(ROOT/"experiment_C_explainability_comparison/src"))
from explainers import ss_gradcam,hirescam

spec={"ordinary":(two_head_baseline,"experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt",False),
"kl040":(two_head_masked,"results/experiment_G_lambda_final_confirmation_20261029_01/checkpoints/lambda_0p40_seed45/best_validation.pt",False),
"multitask_lambda1":(multitask_d2,"results/next_research_phase/checkpoints/multitask_vit/multitask_lam1_seed42/best_validation.pt",False),
"sm_guided_adaptation":(salient_guided_d2,"results/next_research_phase/checkpoints/sm_vit/sm_guided_adaptation_seed42/best_validation.pt",True),
"attention_bias_beta0p5":(attention_bias_d2,"results/next_research_phase/checkpoints/mask_attention_bias_vit/attention_bias_beta0p5_both_seed42/best_validation.pt",True)}
ids=json.loads((ROOT/"results/next_research_phase/qualitative_comparisons/five_test_sample_ids.json").read_text())["ids"]
p=ROOT/"images"/f"{ids[0]}.jpg"
if not p.exists():p=ROOT/"images"/f"{ids[0]}.png"
rgb=Image.open(p).convert("RGB").resize((96,96),Image.Resampling.BILINEAR)
x=transforms.Normalize([.485,.456,.406],[.229,.224,.225])(transforms.ToTensor()(rgb)).unsqueeze(0)
with np.load(ROOT/f"results/next_research_phase/saliency_maps/cache/{ids[0]}.npz") as z:sal=torch.from_numpy(np.asarray(z["normalized"],dtype=np.float32)).unsqueeze(0)
rows=[]
for key,(factory,rel,need) in spec.items():
 model=factory().eval();ck=torch.load(ROOT/rel,map_location="cpu",weights_only=False);model.load_state_dict(ck.get("model_state_dict",ck),strict=True)
 def run():
  with torch.inference_mode():
   if key=="ordinary":model(x)
   elif key=="kl040":model(x,mask=torch.full((1,36),1/36))
   elif key=="multitask_lambda1":model(x)
   else:model(x,saliency=sal)
 for _ in range(10):run()
 elapsed=[]
 for _ in range(100):
  t=time.perf_counter();run();elapsed.append((time.perf_counter()-t)*1000)
 rows.append({"model":key,"parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"batch1_ms_mean":statistics.mean(elapsed),"batch1_ms_sample_sd":statistics.stdev(elapsed),"repeats":100,"device":"CPU"})
costdir=ROOT/"results/next_research_phase/evaluation/computational_cost";costdir.mkdir(parents=True,exist_ok=True)
with (costdir/"batch1_model_latency.csv").open("w",newline="",encoding="utf-8") as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

# Detector forward latency: official U2-Net on 320x320, without image I/O.
sys.path.insert(0,str(ROOT/"sm-vit-main/U2Net/model"));from u2net import U2NET as OfficialU2
det=OfficialU2(3,1).eval();state=torch.load(ROOT/"weights/u2net/u2net.pth",map_location="cpu",weights_only=True);det.load_state_dict(state,strict=True)
torch.set_num_threads(8);dx=torch.zeros(1,3,320,320)
with torch.inference_mode():
 for _ in range(2):det(dx)
times=[]
with torch.inference_mode():
 for _ in range(10):
  t=time.perf_counter();det(dx);times.append((time.perf_counter()-t)*1000)

expl=list(csv.DictReader((ROOT/"results/next_research_phase/explanations/explanation_runtime_test_samples.csv").open(encoding="utf-8-sig")))
summary={"device":"CPU only; CUDA unavailable","u2net_forward_320_ms_mean":statistics.mean(times),"u2net_forward_320_ms_sample_sd":statistics.stdev(times),"u2net_repeats":10,
 "explanation_ms_by_model_method":{}}
for key in spec:
 summary["explanation_ms_by_model_method"][key]={}
 for method in ("ss_gradcam","hirescam"):
  vals=[1000*float(r["runtime_seconds"]) for r in expl if r["model"]==key and r["method"]==method]
  summary["explanation_ms_by_model_method"][key][method]={"mean":statistics.mean(vals),"sample_sd":statistics.stdev(vals),"n":len(vals)}
out=costdir
(out/"benchmark_summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary))
