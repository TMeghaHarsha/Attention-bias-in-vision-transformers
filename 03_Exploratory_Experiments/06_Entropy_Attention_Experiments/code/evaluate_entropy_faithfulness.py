"""Fixed-five SS-GradCAM/HiResCAM localization and insertion/deletion."""
from pathlib import Path
import sys,json,csv
import numpy as np,torch,torch.nn.functional as F
from PIL import Image
from torchvision import transforms
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));torch.set_num_threads(4)
from results.next_research_phase.models.entropy_attention_d2 import inverse_entropy_d2
BASE=ROOT/'results/next_research_phase/entropy_attention';IDS=json.loads((ROOT/'results/next_research_phase/qualitative_comparisons/five_test_sample_ids.json').read_text())['ids'];norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
def load(stem):
 p=ROOT/'images'/f'{stem}.jpg'
 if not p.exists():p=ROOT/'images'/f'{stem}.png'
 im=Image.open(p).convert('RGB').resize((96,96),Image.Resampling.BILINEAR);x=norm(transforms.ToTensor()(im));trim=np.asarray(Image.open(ROOT/'trimaps'/f'{stem}.png').resize((96,96),Image.Resampling.NEAREST));return x,trim
def metrics(m,t):
 valid=t!=3;gt=t==1;pr=(m>=.5)&valid;tp=(pr&gt).sum();fp=(pr&(t==2)).sum();fn=((~pr)&gt&valid).sum();tot=m[valid].sum();return {'iou':float(tp/max(tp+fp+fn,1)),'dice':float(2*tp/max(2*tp+fp+fn,1)),'pointing_accuracy':float(gt[np.unravel_index(m.argmax(),m.shape)]),'far':float(fp/max(tp+fp,1)),'background_attribution_ratio':float(m[t==2].sum()/max(tot,1e-12)),'foreground_coverage':float((pr&gt).sum()/max(gt.sum(),1))}
def forward(model,x):return model(x)
def probs(model,imgs,target):
 out=[]
 with torch.inference_mode():
  for i in range(0,len(imgs),8):out.extend(forward(model,torch.stack(imgs[i:i+8])) .softmax(1)[:,target].cpu().numpy())
 return np.asarray(out)
def auc(y):return float(np.trapezoid(np.asarray(y),dx=1/(len(y)-1)))
def main():
 model=inverse_entropy_d2(g_min=.25,g_max=4,detach_gate=True).eval();ck=torch.load(BASE/'checkpoints/iea_g4_detached_seed42/best_validation.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['model_state_dict'],strict=True)
 loc=[];faith=[];curves=[]
 for stem in IDS:
  x,trim=load(stem);orig=x;zero=torch.zeros_like(orig)
  with torch.no_grad():model(x[None]);pre=model.pre_entropy_attention_maps;post=model.post_entropy_attention_maps
  for stage,maps in [('pre_entropy',pre),('post_entropy',post)]:
   allmap=np.mean([maps[l][0,h].mean(0).reshape(6,6).cpu().numpy() for l in range(2) for h in range(2)],axis=0);full=F.interpolate(torch.tensor(allmap)[None,None],size=(96,96),mode='bilinear',align_corners=False)[0,0].numpy();full=(full-full.min())/max(full.max()-full.min(),1e-12);loc.append({'model':'IEA-D2 seed42','image_id':stem,'source':f'attention_{stage}_all_heads','target':'class_agnostic',**metrics(full,trim)})
  for method in ('ss_gradcam','hirescam'):
   for target,cls in ((0,'Cat'),(1,'Dog')):
    f=BASE/'explanations'/method/f'{stem}_{cls.lower()}.npz'
    with np.load(f) as z:heat=z['normalized'][0,0].astype(np.float32)
    loc.append({'model':'IEA-D2 seed42','image_id':stem,'source':method,'target':cls,**metrics(heat,trim)})
    patch=heat.reshape(6,16,6,16).mean((1,3)).reshape(-1);order=np.argsort(-patch);ins=[];dele=[]
    for k in range(37):
     a=zero.clone();d=orig.clone()
     for idx in order[:k]:
      rr,cc=divmod(int(idx),6);sl=(slice(None),slice(rr*16,(rr+1)*16),slice(cc*16,(cc+1)*16));a[sl]=orig[sl];d[sl]=0
     ins.append(a);dele.append(d)
    ip=probs(model,ins,target);dp=probs(model,dele,target);rng=np.random.default_rng(42);ri=[];rd=[]
    for _ in range(3):
     rand_order=rng.permutation(36);ins0=[];del0=[]
     for k in range(37):
      a=zero.clone();d=orig.clone()
      for idx in rand_order[:k]:
       rr,cc=divmod(int(idx),6);sl=(slice(None),slice(rr*16,(rr+1)*16),slice(cc*16,(cc+1)*16));a[sl]=orig[sl];d[sl]=0
      ins0.append(a);del0.append(d)
     ri.append(probs(model,ins0,target));rd.append(probs(model,del0,target))
    r_i=np.mean(ri,axis=0);r_d=np.mean(rd,axis=0);ia=auc(ip);da=auc(dp);faith.append({'model':'IEA-D2 seed42','image_id':stem,'method':method,'target':cls,'n':1,'subset':'five fixed test examples','insertion_auc':ia,'deletion_auc':da,'insertion_deletion_difference':ia-da,'random_insertion_auc':auc(r_i),'random_deletion_auc':auc(r_d),'random_replicates':3,'baseline':'zero in normalized RGB','patch_ranking':'mean positive normalized attribution in 16x16 patches','steps':36})
    for k,(i,d,ir,dr) in enumerate(zip(ip,dp,r_i,r_d)):curves.append({'model':'IEA-D2 seed42','image_id':stem,'method':method,'target':cls,'step':k,'fraction':k/36,'insertion_probability':i,'deletion_probability':d,'random_insertion_probability':ir,'random_deletion_probability':dr})
 for fn,rows in [('fixed_five_localization.csv',loc),('fixed_five_faithfulness.csv',faith),('fixed_five_faithfulness_curves.csv',curves)]:
  p=BASE/'localisation'/fn if 'localization' in fn else BASE/'faithfulness'/fn;p.parent.mkdir(exist_ok=True)
  with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({'localization_rows':len(loc),'faithfulness_rows':len(faith),'curve_points':len(curves)}))
if __name__=='__main__':main()
