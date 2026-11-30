"""Matched fixed-image visual grids for six model families."""
from pathlib import Path
import sys,json
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));torch.set_num_threads(4)
from phase1.masking.model import two_head_baseline,two_head_masked
from results.next_research_phase.models.research_models import multitask_d2,salient_guided_d2,attention_bias_d2
from results.next_research_phase.models.entropy_attention_d2 import inverse_entropy_d2
BASE=ROOT/'results/next_research_phase';ENT=BASE/'entropy_attention';OUT=ENT/'plots';OUT.mkdir(exist_ok=True);IDS=json.loads((BASE/'qualitative_comparisons/five_test_sample_ids.json').read_text())['ids'];NORM=transforms.Normalize([.485,.456,.406],[.229,.224,.225]);CAT={'abyssinian','bengal','birman','bombay','british_shorthair','egyptian_mau','maine_coon','persian','ragdoll','russian_blue','siamese','sphynx'}
spec=[('Ordinary D2','ordinary',two_head_baseline,'experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt'),('KL lambda 0.40','kl040',two_head_masked,'results/experiment_G_lambda_final_confirmation_20261029_01/checkpoints/lambda_0p40_seed45/best_validation.pt'),('Multi-task lambda 1','multitask_lambda1',multitask_d2,'results/next_research_phase/checkpoints/multitask_vit/multitask_lam1_seed42/best_validation.pt'),('SM-ViT adaptation','sm_guided_adaptation',salient_guided_d2,'results/next_research_phase/checkpoints/sm_vit/sm_guided_adaptation_seed42/best_validation.pt'),('Attention bias beta .5','attention_bias_beta0p5',attention_bias_d2,'results/next_research_phase/checkpoints/mask_attention_bias_vit/attention_bias_beta0p5_both_seed42/best_validation.pt'),('IEA-D2 seed 42','iea',inverse_entropy_d2,'results/next_research_phase/entropy_attention/checkpoints/iea_g4_detached_seed42/best_validation.pt')]
def load_model(k,factory,rel):
 m=factory() if k!='iea' else factory(g_min=.25,g_max=4,detach_gate=True)
 ck=torch.load(ROOT/rel,map_location='cpu',weights_only=True);m.load_state_dict(ck.get('model_state_dict',ck),strict=True);m.eval();return m
def main():
 models=[(n,k,load_model(k,f,p)) for n,k,f,p in spec]
 for stem in IDS:
  ip=ROOT/'images'/f'{stem}.jpg'
  if not ip.exists():ip=ROOT/'images'/f'{stem}.png'
  im=Image.open(ip).convert('RGB').resize((96,96),Image.Resampling.BILINEAR);rgb=np.asarray(im);x=NORM(transforms.ToTensor()(im)).unsqueeze(0);true=int('_'.join(stem.split('_')[:-1]).lower() not in CAT)
  rowdata=[]
  for name,key,model in models:
   sal=None
   if key in ('sm_guided_adaptation','attention_bias_beta0p5'):
    with np.load(BASE/'saliency_maps/cache'/f'{stem}.npz') as z:sal=torch.tensor(np.asarray(z['normalized'],dtype=np.float32)).unsqueeze(0)
   with torch.no_grad():
    if key=='ordinary':logits,_=model(x,return_attn=True);maps=model.layer_attention_maps
    elif key=='kl040':logits,_=model(x,mask=torch.full((1,36),1/36),return_attn=True);maps=model.layer_attention_maps
    elif key=='multitask_lambda1':
     r=model(x,return_aux=True);logits=r['logits'];maps=r['attention']
    elif key in ('sm_guided_adaptation','attention_bias_beta0p5'):
     r=model(x,saliency=sal,return_aux=True);logits=r['logits'];maps=model.post_bias_attention_maps if key=='attention_bias_beta0p5' else r['attention']
    else:logits=model(x);maps=model.post_entropy_attention_maps
    pr=logits.softmax(1)[0].numpy();pred=int(pr.argmax());conf=float(pr[pred])
    if key=='iea':amap=np.mean([maps[l][0,h].mean(0).cpu().numpy() for l in range(2) for h in range(2)],axis=0)
    else:amap=np.mean([maps[l][0,h].mean(0).cpu().numpy() for l in range(len(maps)) for h in range(2)],axis=0)
   cls='cat' if true==0 else 'dog'
   if key=='iea':sspath=ENT/'explanations/ss_gradcam'/f'{stem}_{cls}.npz';hipath=ENT/'explanations/hirescam'/f'{stem}_{cls}.npz'
   else:sspath=BASE/'explanations/attribution_arrays'/f'{key}_{stem}_ss_gradcam_{cls}.npz';hipath=BASE/'explanations/attribution_arrays'/f'{key}_{stem}_hirescam_{cls}.npz'
   with np.load(sspath) as z:ss=z['normalized'][0,0]
   with np.load(hipath) as z:hi=z['normalized'][0,0]
   rowdata.append((name,key,pred,conf,amap,ss,hi))
  trim=np.asarray(Image.open(ROOT/'trimaps'/f'{stem}.png').resize((96,96),Image.Resampling.NEAREST));trim_rgb=np.zeros((*trim.shape,3),dtype=np.uint8);trim_rgb[trim==1]=[55,190,90];trim_rgb[trim==2]=[50,55,70];trim_rgb[trim==3]=[255,185,35]
  fig,ax=plt.subplots(5,6,figsize=(18,15),constrained_layout=True)
  for j,(name,key,pred,conf,amap,ss,hi) in enumerate(rowdata):
   ax[0,j].imshow(rgb);ax[0,j].set_title(f'{name}\ntrue {"Cat" if true==0 else "Dog"}; pred {"Cat" if pred==0 else "Dog"} {conf:.3f} | {"correct" if pred==true else "wrong"}',fontsize=8)
   ax[1,j].imshow(trim_rgb);ax[1,j].set_title('Ground-truth trimap (3 uncertain)',fontsize=8)
   ax[2,j].imshow(rgb);ax[2,j].imshow(ss,cmap='jet',alpha=.42,vmin=0,vmax=1);ax[2,j].set_title('SS-Grad-CAM | true class',fontsize=8)
   ax[3,j].imshow(rgb);ax[3,j].imshow(hi,cmap='jet',alpha=.42,vmin=0,vmax=1);ax[3,j].set_title('HiResCAM positive | true class',fontsize=8)
   lo,high=amap.min(),amap.max();show=(amap-lo)/max(high-lo,1e-12);ax[4,j].imshow(show.reshape(6,6),cmap='magma',vmin=0,vmax=1);ax[4,j].set_title('Mean attention key mass',fontsize=8)
  for a in ax.flat:a.axis('off')
  fig.suptitle(f'Matched six-model comparison | {stem} | IEA attention row is post entropy; separate panel includes pre/post maps',fontweight='bold');fig.savefig(OUT/f'six_model_matched_{stem}.png',dpi=300);plt.close(fig)
if __name__=='__main__':main()
