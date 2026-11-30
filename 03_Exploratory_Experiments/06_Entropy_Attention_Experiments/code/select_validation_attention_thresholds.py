"""Freeze per-head localization thresholds on validation before test access."""
from pathlib import Path
import sys,json
import numpy as np,torch
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from torchvision import transforms
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));torch.set_num_threads(4)
from results.next_research_phase.models.entropy_attention_d2 import inverse_entropy_d2
from phase1.masking.model import two_head_baseline
BASE=ROOT/'results/next_research_phase/entropy_attention';SPLIT=ROOT/'experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json'
class Val(Dataset):
 def __init__(self,ids):self.ids=ids;self.norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  s=self.ids[i];p=ROOT/'images'/f'{s}.jpg'
  if not p.exists():p=ROOT/'images'/f'{s}.png'
  x=Image.open(p).convert('RGB').resize((96,96),Image.Resampling.BILINEAR);m=Image.open(ROOT/'trimaps'/f'{s}.png').resize((96,96),Image.Resampling.NEAREST)
  return self.norm(transforms.ToTensor()(x)),torch.from_numpy(np.asarray(m).copy().astype(np.uint8))
def patch_labels(mask):
 fg=(mask==1).float().reshape(len(mask),6,16,6,16).permute(0,1,3,2,4).sum((3,4));kn=((mask==1)|(mask==2)).float().reshape(len(mask),6,16,6,16).permute(0,1,3,2,4).sum((3,4));return (fg/kn.clamp_min(1)).reshape(len(mask),36).numpy(),(kn>0).reshape(len(mask),36).numpy()
def choose(score,trim):
 grid=torch.as_tensor(score,dtype=torch.float32).reshape(-1,1,6,6);grid=torch.nn.functional.interpolate(grid,size=(96,96),mode='bilinear',align_corners=False)[:,0].numpy();lo=grid.min((1,2),keepdims=True);hi=grid.max((1,2),keepdims=True);grid=(grid-lo)/(hi-lo).clip(1e-12)
 target=trim==1;valid=(trim==1)|(trim==2);flat=grid[valid];bin_idx=np.minimum((flat*100).astype(np.int16),100);isfg=target[valid]
 fg_counts=np.bincount(bin_idx[isfg],minlength=101);bg_counts=np.bincount(bin_idx[~isfg],minlength=101);cumfg=np.cumsum(fg_counts[::-1])[::-1];cumbg=np.cumsum(bg_counts[::-1])[::-1];totalfg=int(fg_counts.sum());thresholds=np.linspace(0,1,101)
 ious=cumfg/np.maximum(cumfg+cumbg+totalfg-cumfg,1);rows=list(zip(ious,thresholds))
 iou,th=max(rows,key=lambda z:(z[0],-z[1]));return {'threshold':float(th),'validation_iou':float(iou)}
def main():
 split=json.loads(SPLIT.read_text(encoding='utf-8-sig'));loader=DataLoader(Val(split['validation']),batch_size=32,shuffle=False,num_workers=0);out={}
 for seed in ('baseline',42,43,44):
  path=ROOT/'experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt' if seed=='baseline' else BASE/'checkpoints'/f'iea_g4_detached_seed{seed}'/'best_validation.pt'
  if not path.exists():continue
  model=two_head_baseline().eval() if seed=='baseline' else inverse_entropy_d2(g_min=.25,g_max=4,detach_gate=True).eval();ck=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(ck.get('model_state_dict',ck),strict=True)
  scorespre=[[] for _ in range(5)];scorespost=[[] for _ in range(5)];occ=[];known=[];trim=[]
  with torch.inference_mode():
   for x,m in loader:
    if seed=='baseline':model(x,return_attn=True)
    else:model(x)
    o,k=patch_labels(m);occ.extend(o);known.extend(k);trim.extend(m.numpy())
    for z in range(4):
     li=z//2;hi=z%2
     if seed=='baseline':a=model.layer_attention_maps[li][:,hi].mean(1).cpu().numpy();scorespre[z].extend(a);scorespost[z].extend(a)
     else:scorespre[z].extend(model.pre_entropy_attention_maps[li][:,hi].mean(1).cpu().numpy());scorespost[z].extend(model.post_entropy_attention_maps[li][:,hi].mean(1).cpu().numpy())
    if seed=='baseline':a=np.mean([model.layer_attention_maps[li][:,hi].mean(1).cpu().numpy() for li in range(2) for hi in range(2)],axis=0);scorespre[4].extend(a);scorespost[4].extend(a)
    else:scorespre[4].extend(np.mean([model.pre_entropy_attention_maps[li][:,hi].mean(1).cpu().numpy() for li in range(2) for hi in range(2)],axis=0));scorespost[4].extend(np.mean([model.post_entropy_attention_maps[li][:,hi].mean(1).cpu().numpy() for li in range(2) for hi in range(2)],axis=0))
  trim=np.asarray(trim);result={'seed':seed,'checkpoint_epoch':ck.get('epoch'),'validation_n':len(split['validation']),'selection_rule':'for each normalized bilinear-upsampled 96x96 key-mass map, choose threshold in 0..1 by maximum pixel foreground IoU over trimap labels 1/2; exclude label 3; ties choose lower threshold','pre_entropy':{},'post_entropy':{}}
  for z in range(5):
   label=f'layer{z//2+1}_head{z%2+1}' if z<4 else 'all_heads_mean'
   result['pre_entropy'][label]=choose(np.asarray(scorespre[z]),trim);result['post_entropy'][label]=choose(np.asarray(scorespost[z]),trim)
  if seed=='baseline':(BASE/'configs'/'validation_thresholds_baseline.json').write_text(json.dumps(result,indent=2))
  else:(BASE/'configs'/f'validation_thresholds_seed{seed}.json').write_text(json.dumps(result,indent=2))
  out[str(seed)]=result
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
