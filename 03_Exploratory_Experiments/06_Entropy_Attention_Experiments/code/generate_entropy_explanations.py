"""Matched five-image SS-Grad-CAM, HiResCAM and attention panels for IEA-D2."""
from pathlib import Path
import sys,json,csv,time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiment_C_explainability_comparison/src'));torch.set_num_threads(4)
from results.next_research_phase.models.entropy_attention_d2 import inverse_entropy_d2
from explainers import ss_gradcam,hirescam
BASE=ROOT/'results/next_research_phase/entropy_attention';IDS=json.loads((ROOT/'results/next_research_phase/qualitative_comparisons/five_test_sample_ids.json').read_text())['ids'];CKPT=BASE/'checkpoints/iea_g4_detached_seed42/best_validation.pt'
CAT={'abyssinian','bengal','birman','bombay','british_shorthair','egyptian_mau','maine_coon','persian','ragdoll','russian_blue','siamese','sphynx'};norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
def overlay(rgb,m,a=.43):return np.uint8(np.clip((1-a)*(rgb/255)+a*plt.get_cmap('jet')(m)[...,:3],0,1)*255)
def main():
 model=inverse_entropy_d2(g_min=.25,g_max=4,detach_gate=True).eval();ck=torch.load(CKPT,map_location='cpu',weights_only=True);model.load_state_dict(ck['model_state_dict'],strict=True)
 paneldir=BASE/'explanations';(paneldir/'ss_gradcam').mkdir(parents=True,exist_ok=True);(paneldir/'hirescam').mkdir(parents=True,exist_ok=True);(BASE/'attention_maps').mkdir(exist_ok=True);rows=[]
 for stem in IDS:
  path=ROOT/'images'/f'{stem}.jpg'
  if not path.exists():path=ROOT/'images'/f'{stem}.png'
  rgb=np.asarray(Image.open(path).convert('RGB').resize((96,96),Image.Resampling.BILINEAR));x=norm(transforms.ToTensor()(Image.fromarray(rgb))).unsqueeze(0);trim=np.asarray(Image.open(ROOT/'trimaps'/f'{stem}.png').resize((96,96),Image.Resampling.NEAREST));true=int('_'.join(stem.split('_')[:-1]).lower() not in CAT)
  with torch.no_grad():logits=model(x)
  prob=logits.softmax(1)[0].numpy();pred=int(prob.argmax());conf=float(prob[pred]);
  for method,fn,outfolder in [('ss_gradcam',ss_gradcam,paneldir/'ss_gradcam'),('hirescam',hirescam,paneldir/'hirescam')]:
   for cls,label in ((0,'cat'),(1,'dog')):
    tic=time.perf_counter();exp=fn(model,x,cls);elapsed=time.perf_counter()-tic;heat=exp.normalized[0,0].numpy();np.savez_compressed(outfolder/f'{stem}_{label}.npz',raw=exp.raw.numpy(),positive=exp.positive.numpy(),negative=exp.negative.numpy(),normalized=exp.normalized.numpy(),negative_normalized=exp.negative_normalized.numpy(),target_class=cls,runtime_seconds=elapsed,config=json.dumps(exp.config));rows.append({'image_id':stem,'method':method,'target':label,'runtime_seconds':elapsed,'target_logit':float(logits[0,cls])})
    fig,ax=plt.subplots(figsize=(4,4));ax.imshow(overlay(rgb,heat));ax.set_title(f'{method} | {label} target');ax.axis('off');fig.tight_layout();fig.savefig(outfolder/f'{stem}_{label}_overlay.png',dpi=300);plt.close(fig)
  with torch.no_grad():logits=model(x);pre=model.pre_entropy_attention_maps;post=model.post_entropy_attention_maps
  attn_dir=BASE/'attention_maps'/stem;attn_dir.mkdir(parents=True,exist_ok=True)
  for tag,maps in [('pre_entropy',pre),('post_entropy',post)]:
   for li,att in enumerate(maps):
    for hi in range(2):
     amap=att[0,hi].cpu().numpy();grid=amap.mean(0).reshape(6,6);np.save(attn_dir/f'{tag}_L{li+1}_H{hi+1}.npy',amap);fig,ax=plt.subplots(figsize=(3,3));ax.imshow(grid,cmap='magma');ax.set_title(f'{tag} L{li+1} H{hi+1} key mass');ax.axis('off');fig.tight_layout();fig.savefig(attn_dir/f'{tag}_L{li+1}_H{hi+1}.png',dpi=300);plt.close(fig)
  # Summary panel: same RGB and trimap, pre/post attention per head, and both methods.
  fig,ax=plt.subplots(3,4,figsize=(15,10),constrained_layout=True);ax[0,0].imshow(rgb);ax[0,0].set_title(f'RGB | {stem}');mask=np.zeros((*trim.shape,3),np.uint8);mask[trim==1]=[55,190,90];mask[trim==2]=[50,55,70];mask[trim==3]=[255,185,35];ax[0,1].imshow(mask);ax[0,1].set_title('Ground truth trimap')
  ax[0,2].text(.5,.5,f'true {"Cat" if true==0 else "Dog"}\npred {"Cat" if pred==0 else "Dog"}\nconfidence {conf:.3f}\n{"correct" if true==pred else "incorrect"}',ha='center',va='center',fontsize=13);ax[0,2].set_title('Prediction');
  for z in range(4):
   li=z//2;hi=z%2;ax[0,3].imshow((post[li][0,hi].mean(0).reshape(6,6)),cmap='magma');ax[0,3].set_title('Post-entropy attention key mass (L2H2)');break
  for z in range(4):
   li=z//2;hi=z%2;ax[1,z].imshow(pre[li][0,hi].mean(0).reshape(6,6),cmap='magma');ax[1,z].set_title(f'Pre entropy L{li+1} H{hi+1}');ax[2,z].imshow(post[li][0,hi].mean(0).reshape(6,6),cmap='magma');ax[2,z].set_title(f'Post entropy L{li+1} H{hi+1}')
  for a in ax.flat:a.axis('off')
  fig.suptitle(f'IEA-D2 seed 42 | true {"Cat" if true==0 else "Dog"} | pred {"Cat" if pred==0 else "Dog"} ({conf:.3f}) | {"correct" if true==pred else "incorrect"}',fontweight='bold');fig.savefig(paneldir/f'{stem}_iea_comparison.png',dpi=300);plt.close(fig)
  (paneldir/f'{stem}_prediction.json').write_text(json.dumps({'model':'IEA-D2','seed':42,'image_id':stem,'true_label':true,'predicted_label':pred,'confidence':conf,'cat_probability':float(prob[0]),'dog_probability':float(prob[1]),'correct':bool(true==pred),'checkpoint_epoch':ck.get('epoch')},indent=2))
 with (BASE/'explanations/explanation_runtime.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
