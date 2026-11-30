"""Full held-out classification, entropy/occupancy, and attention localization."""
from pathlib import Path
import sys,json,csv,hashlib,time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from torchvision import transforms
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_recall_fscore_support,roc_auc_score,average_precision_score,matthews_corrcoef,confusion_matrix,brier_score_loss
from scipy.stats import spearmanr,pointbiserialr
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from phase1.masking.dataset import breed_to_cat_dog,CLASS_TO_IDX
from phase1.masking.model import two_head_baseline
from results.next_research_phase.models.entropy_attention_d2 import inverse_entropy_d2
BASE=ROOT/'results/next_research_phase/entropy_attention';SPLIT=ROOT/'experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json'
class Test(Dataset):
 def __init__(self,ids):self.ids=ids;self.norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  s=self.ids[i];p=ROOT/'images'/f'{s}.jpg'
  if not p.exists():p=ROOT/'images'/f'{s}.png'
  x=Image.open(p).convert('RGB').resize((96,96),Image.Resampling.BILINEAR);m=Image.open(ROOT/'trimaps'/f'{s}.png').resize((96,96),Image.Resampling.NEAREST)
  y=CLASS_TO_IDX[breed_to_cat_dog('_'.join(s.split('_')[:-1]))]
  return self.norm(transforms.ToTensor()(x)),y,s,torch.from_numpy(np.asarray(m).copy().astype(np.uint8))
def occ_from_mask(m):
 fg=(m==1).float().reshape(len(m),6,16,6,16).permute(0,1,3,2,4).sum((3,4));known=((m==1)|(m==2)).float().reshape(len(m),6,16,6,16).permute(0,1,3,2,4).sum((3,4));return (fg/known.clamp_min(1)).reshape(len(m),36).numpy(),(known>0).reshape(len(m),36).numpy()
def ece(y,p,bins=15):
 conf=p.max(1);pred=p.argmax(1);z=0.
 for i in range(bins):
  lo=i/bins;hi=(i+1)/bins;sel=(conf>=lo)&(conf<hi if i<bins-1 else conf<=hi)
  if sel.any():z+=sel.mean()*abs((pred[sel]==y[sel]).mean()-conf[sel].mean())
 return float(z)
def pixel_maps(raw_scores):
 g=torch.as_tensor(raw_scores,dtype=torch.float32).reshape(-1,1,6,6)
 m=F.interpolate(g,size=(96,96),mode='bilinear',align_corners=False)
 lo=m.amin((2,3),keepdim=True);hi=m.amax((2,3),keepdim=True)
 return ((m-lo)/(hi-lo).clamp_min(1e-12))[:,0].numpy()
def attention_summary(score_px,raw_scores,ent,occ,known,trim,threshold,model,seed,stage):
 target_patch=occ>=.5;valid_patch=known.astype(bool);binary=target_patch[valid_patch].astype(int);known_entropy=ent[valid_patch]
 valid=trim!=3;target=trim==1;pred=score_px>=threshold;inter=(pred&target)&valid;union=(pred|target)&valid;tp=inter.sum();pp=(pred&valid).sum();fg=(target&valid).sum();fp=np.logical_and(pred,trim==2).sum();fn=np.logical_and(~pred,target&valid).sum()
 patch_mass=raw_scores*valid_patch;denom=patch_mass.sum(1).clip(1e-12);fgm=(patch_mass*occ).sum(1)/denom;bgm=(patch_mass*(1-occ)*valid_patch).sum(1)/denom
 point=[]
 for i in range(len(trim)):
  ij=np.unravel_index(np.argmax(score_px[i]),(96,96));point.append(bool(target[i][ij]))
 sp=spearmanr(occ[valid_patch],ent[valid_patch]);pb=pointbiserialr(binary,known_entropy)
 r={'model':model,'seed':seed,'stage':stage,'n_images':len(target),'n_known_queries':int(valid_patch.sum()),'threshold_validation_selected':threshold,'mean_entropy_nats':float(known_entropy.mean()),'entropy_sd':float(known_entropy.std()),'foreground_entropy_mean':float(ent[target_patch&valid_patch].mean()),'background_entropy_mean':float(ent[(~target_patch)&valid_patch].mean()),'foreground_minus_background_entropy':float(ent[target_patch&valid_patch].mean()-ent[(~target_patch)&valid_patch].mean()),'spearman_occupancy_entropy':float(sp.statistic),'spearman_p':float(sp.pvalue),'point_biserial_fg_entropy':float(pb.statistic),'inverse_entropy_fg_auc':float(roc_auc_score(binary,-known_entropy)),'foreground_attention_ratio':float(fgm.mean()/(fgm.mean()+bgm.mean()+1e-12)),'foreground_attention_mass':float(fgm.mean()),'background_attention_mass':float(bgm.mean()),'attention_iou':float(tp/max(union.sum(),1)),'attention_dice':float(2*tp/max(pp+fg,1)),'pointing_accuracy':float(np.mean(point)),'far':float(fp/max(tp+fp,1)),'foreground_coverage':float(np.logical_and.reduce((pred,target,valid)).sum()/max(fg,1))}
 return r
 return r
def main():
 torch.set_num_threads(4);split=json.loads(SPLIT.read_text(encoding='utf-8-sig'));loader=DataLoader(Test(split['test']),batch_size=32,shuffle=False,num_workers=0)
 valhist={};vthresholds={}
 for f in (BASE/'histories').glob('iea_g4_detached_seed*.json'):
  rows=json.loads(f.read_text());best=max(rows,key=lambda r:r['validation_macro_f1']);seed=int(f.stem.split('seed')[-1].split('_')[0]);valhist[seed]=best
  tf=BASE/'configs'/f'validation_thresholds_seed{seed}.json'
  if tf.exists():vthresholds[seed]=json.loads(tf.read_text())
 classrows=[];locrows=[];predrows=[];gaterows=[]
 specs=[('ordinary_baseline',two_head_baseline,ROOT/'experiment_A_lambda_alignment/checkpoints/reference_baseline_seed42/best_validation.pt',None,42)]
 for seed in sorted(valhist):specs.append((f'iea_g4_detached_seed{seed}',inverse_entropy_d2,BASE/'checkpoints'/f'iea_g4_detached_seed{seed}'/'best_validation.pt',seed,seed))
 for name,factory,ckpath,seed,base_seed in specs:
  if not ckpath.exists():continue
  model=factory() if name=='ordinary_baseline' else factory(g_min=.25,g_max=4,detach_gate=True)
  ck=torch.load(ckpath,map_location='cpu',weights_only=True);model.load_state_dict(ck.get('model_state_dict',ck),strict=True);model.eval()
  ys=[];ps=[];stems=[];occ_all=[];known_all=[];trim_all=[];attn_pre=[[] for _ in range(4)];attn_post=[[] for _ in range(4)];entropy_pre=[[] for _ in range(4)];entropy_post=[[] for _ in range(4)];gate_values=[[] for _ in range(4)];peak_values=[[] for _ in range(4)];infer=0
  with torch.inference_mode():
   for x,y,sids,m in loader:
    t=time.perf_counter()
    if name=='ordinary_baseline':
     logits,_=model(x,return_attn=True);amaps=model.layer_attention_maps;pre=amaps;post=amaps
    else:
     logits=model(x);pre=model.pre_entropy_attention_maps;post=model.post_entropy_attention_maps
    infer+=time.perf_counter()-t;p=logits.softmax(1).numpy();ys.extend(y.numpy());ps.extend(p);stems.extend(sids);occ,known=occ_from_mask(m);occ_all.extend(occ);known_all.extend(known);trim_all.extend(m.numpy())
    for li in range(2):
     for hi in range(2):
      z=li*2+hi;ap=pre[li][:,hi].cpu().numpy();aq=post[li][:,hi].cpu().numpy();attn_pre[z].extend(ap.mean(1));attn_post[z].extend(aq.mean(1));entropy_pre[z].extend((-(ap*np.log(ap+1e-8)).sum(-1)));entropy_post[z].extend((-(aq*np.log(aq+1e-8)).sum(-1)));peak_values[z].extend(aq.max(-1).reshape(-1).tolist())
      if seed is not None:gate_values[z].extend(model.layers[li].self_attn.learned_heads[hi].last_gate.cpu().numpy().reshape(-1).tolist())
  y=np.asarray(ys);p=np.asarray(ps);pred=p.argmax(1);pr=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0);cm=confusion_matrix(y,pred,labels=[0,1]);row={'model':name,'seed':seed if seed is not None else '42 reference','checkpoint':str(ckpath.relative_to(ROOT)),'checkpoint_sha256':hashlib.sha256(ckpath.read_bytes()).hexdigest(),'test_n':len(y),'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_precision':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[0],'macro_recall':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[1],'macro_f1':precision_recall_fscore_support(y,pred,average='macro',zero_division=0)[2],'weighted_f1':precision_recall_fscore_support(y,pred,average='weighted',zero_division=0)[2],'cat_precision':pr[0][0],'cat_recall':pr[1][0],'cat_f1':pr[2][0],'dog_precision':pr[0][1],'dog_recall':pr[1][1],'dog_f1':pr[2][1],'roc_auc':roc_auc_score(y,p[:,1]),'pr_auc':average_precision_score(y,p[:,1]),'mcc':matthews_corrcoef(y,pred),'confusion_matrix':json.dumps(cm.tolist()),'brier_score':brier_score_loss(y,p[:,1]),'ece_15_bins':ece(y,p),'inference_ms_per_image':1000*infer/len(y),'validation_selected_epoch':ck.get('epoch'),'seed_count':1}
  classrows.append(row)
  for z in range(4):
   li=z//2;hi=z%2
   for stage,attns,ents in [('pre_entropy',attn_pre,entropy_pre),('post_entropy',attn_post,entropy_post)]:
    raw_scores=np.asarray(attns[z]);scores=pixel_maps(raw_scores);ent=np.asarray(ents[z]);base_th=json.loads((BASE/'configs/validation_thresholds_baseline.json').read_text())['pre_entropy'][f'layer{li+1}_head{hi+1}']['threshold']
    threshold=float(base_th) if name=='ordinary_baseline' else float(vthresholds[seed]['pre_entropy' if stage=='pre_entropy' else 'post_entropy'][f'layer{li+1}_head{hi+1}']['threshold'])
    locrows.append(attention_summary(scores,raw_scores,ent,np.asarray(occ_all),np.asarray(known_all),np.asarray(trim_all),threshold,name,seed,stage)|{'layer':li+1,'head':hi+1,'map_aggregation':'mean query attention r_j'})
   if seed is not None:
    gv=np.asarray(gate_values[z]);pv=np.asarray(peak_values[z]);gaterows.append({'model':name,'seed':seed,'layer':li+1,'head':hi+1,'n_queries':len(gv),'entropy_mean':float(np.mean(entropy_pre[z])),'entropy_sd':float(np.std(entropy_pre[z])),'gate_mean':float(gv.mean()),'gate_sd':float(gv.std()),'gate_min_fraction':float(np.mean(gv<=.25+1e-7)),'gate_max_fraction':float(np.mean(gv>=4-1e-7)),'post_attention_peak_mean':float(pv.mean()),'post_attention_peak_p95':float(np.quantile(pv,.95)),'effective_key_count_geometric_mean':float(np.exp(np.mean(entropy_pre[z])))})
  raw_scores=np.mean([np.asarray(attn_pre[z]) for z in range(4)],axis=0);scores=pixel_maps(raw_scores);ents=np.mean([np.asarray(entropy_pre[z]) for z in range(4)],axis=0)
  baseline_threshold=json.loads((BASE/'configs/validation_thresholds_baseline.json').read_text())['pre_entropy']['all_heads_mean']['threshold']
  th=float(vthresholds[seed]['pre_entropy']['all_heads_mean']['threshold']) if seed is not None else baseline_threshold
  locrows.append(attention_summary(scores,raw_scores,ents,np.asarray(occ_all),np.asarray(known_all),np.asarray(trim_all),th,name,seed,'pre_entropy')|{'layer':'all','head':'all','map_aggregation':'mean over learned heads (analysis only)'})
  raw_scores=np.mean([np.asarray(attn_post[z]) for z in range(4)],axis=0);scores=pixel_maps(raw_scores);ents=np.mean([np.asarray(entropy_post[z]) for z in range(4)],axis=0)
  th=float(vthresholds[seed]['post_entropy']['all_heads_mean']['threshold']) if seed is not None else baseline_threshold
  locrows.append(attention_summary(scores,raw_scores,ents,np.asarray(occ_all),np.asarray(known_all),np.asarray(trim_all),th,name,seed,'post_entropy')|{'layer':'all','head':'all','map_aggregation':'mean over learned heads (analysis only)'})
  for i,s in enumerate(stems):predrows.append({'model':name,'seed':seed,'image_id':s,'true_label':int(y[i]),'predicted_label':int(pred[i]),'cat_probability':p[i,0],'dog_probability':p[i,1],'correct':bool(y[i]==pred[i])})
  print(json.dumps(row),flush=True)
 out=BASE/'predictions';out.mkdir(exist_ok=True)
 for filename,rows in [('full_test_classification.csv',classrows),('full_test_attention_localization.csv',locrows),('full_test_predictions.csv',predrows),('full_test_gate_diagnostics.csv',gaterows)]:
  if not rows:continue
  with (out/filename).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'test_manifest.json').write_text(json.dumps({'test_n':len(split['test']),'seeds_evaluated':[x[4] for x in specs[1:] if x[2].exists()],'validation_thresholds_frozen_before_test':True,'trimaps_used_only_for_evaluation':True,'ordinary_baseline_reference_sha256':hashlib.sha256(specs[0][2].read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()
