"""Generate an image-only cache with the official full U2-Net model."""
from pathlib import Path
import sys,json,hashlib,random,csv,time,os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import transform
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'sm-vit-main'))
from U2Net.model.u2net import U2NET

IDS=ROOT/'10_Reproducibility/split_ids.json'
CKPT=WEIGHTS
OUT=MODEL_DIR/'results'/'saliency_maps'
CACHE=OUT/'cache'
SIDE=320

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def load_image(stem):
 p=DATA_ROOT/'images'/f'{stem}.jpg'
 if not p.exists():p=DATA_ROOT/'images'/f'{stem}.png'
 with Image.open(p) as im: arr=np.asarray(im.convert('RGB'))
 # Match official RescaleT(320) square warp + ToTensorLab(flag=0).
 arr=transform.resize(arr,(SIDE,SIDE),mode='constant',anti_aliasing=True,preserve_range=False).astype(np.float32)
 x=(arr-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
 return torch.from_numpy(x.transpose(2,0,1).copy()), arr

def main(batch_size=8, threads=8):
 torch.set_num_threads(threads)
 ids=json.loads(IDS.read_text(encoding='utf-8-sig'))
 stems=[s for group in ('train','validation','test') for s in ids[group]]
 model=U2NET(3,1)
 state=torch.load(CKPT,map_location='cpu',weights_only=True)
 model.load_state_dict(state,strict=True);model.eval()
 ck_hash=sha(CKPT); CACHE.mkdir(parents=True,exist_ok=True)
 records=[]; failed=[]; t=time.perf_counter()
 for start in range(0,len(stems),batch_size):
  batch=stems[start:start+batch_size]
  xs=[]; valid_stems=[]
  for stem in batch:
   out=CACHE/f'{stem}.npz'
   if out.exists():
    with np.load(out) as z:prob=np.asarray(z['probability'],dtype=np.float32);norm=np.asarray(z['normalized'],dtype=np.float32);binary=np.asarray(z['binary'],dtype=np.uint8)
    records.append({'image_id':stem,'cache_file':str(out.relative_to(ROOT)),'checkpoint_sha256':ck_hash,'input_size':SIDE,'cache_size':[96,96],
      'probability_min':float(prob.min()),'probability_max':float(prob.max()),'normalized_std':float(norm.std()),
      'binary_foreground_fraction':float(binary.mean()),'empty_binary':bool(binary.sum()==0),'uniform_warning':bool(norm.std()<.02)})
    continue
   try:x,_=load_image(stem);xs.append(x);valid_stems.append(stem)
   except Exception as e:failed.append({'image_id':stem,'error':repr(e)})
  if xs:
   xb=torch.stack(xs)
   with torch.inference_mode():d0,d1,*_=model(xb)
   probs=F.interpolate(d1,size=(96,96),mode='bilinear',align_corners=False)[:,0].clamp(0,1).numpy()
   for j,stem in enumerate(valid_stems):
    prob=probs[j].astype(np.float32);lo,hi=float(prob.min()),float(prob.max())
    norm=(prob-lo)/(hi-lo) if hi-lo>1e-8 else np.zeros_like(prob);binary=(norm>=.5).astype(np.uint8)
    out=CACHE/f'{stem}.npz';np.savez_compressed(out,probability=prob.astype(np.float16),normalized=norm.astype(np.float16),binary=binary)
    Image.fromarray(np.uint8(np.clip(norm*255,0,255))).save(OUT/f'{stem}.png')
    records.append({'image_id':stem,'cache_file':str(out.relative_to(ROOT)),'checkpoint_sha256':ck_hash,'input_size':SIDE,'cache_size':[96,96],
      'probability_min':lo,'probability_max':hi,'normalized_std':float(norm.std()),'binary_foreground_fraction':float(binary.mean()),
      'empty_binary':bool(binary.sum()==0),'uniform_warning':bool(norm.std()<.02)})
  if (start//batch_size)%10==0:print(json.dumps({'processed':min(start+len(batch),len(stems)),'total':len(stems),'seconds':time.perf_counter()-t,'threads':threads,'batch_size':batch_size}),flush=True)
 manifest={'detector':'official U2-Net full','source_checkpoint':'weights/u2net/u2net.pth','checkpoint_sha256':ck_hash,
  'preprocess':'official RescaleT(320) square warp; RGB float [0,1], ImageNet normalization as ToTensorLab(flag=0)',
  'output':'d1 sigmoid output bilinear to 96x96; continuous raw probability and per-image min-max normalized map; binary normalized>=0.5',
  'ground_truth_used':False,'split_sizes':{k:len(v) for k,v in ids.items()},'successful':len(records),'failed':failed,
  'elapsed_seconds':time.perf_counter()-t,'records':records}
 (OUT/'saliency_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps({'done':len(records),'failed':len(failed),'seconds':manifest['elapsed_seconds'],'uniform':sum(r['uniform_warning'] for r in records),'empty':sum(r['empty_binary'] for r in records)}),flush=True)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--threads',type=int,default=8);a=ap.parse_args();main(a.batch_size,a.threads)
