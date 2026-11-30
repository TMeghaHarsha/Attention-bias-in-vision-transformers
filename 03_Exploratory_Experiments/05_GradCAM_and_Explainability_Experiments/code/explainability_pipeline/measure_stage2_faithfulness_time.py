"""Record faithfulness scoring time separately for the four-image subset."""
import csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent;RUN=ROOT/'results/full_validation_comparison/stage2_full_20261030_01'
sys.path.insert(0,str(PROJECT/'experiment_B_random_attention_inversion'/'src'))
sys.path.insert(0,str(ROOT))
from shared import dataset as ds
from shared.model import two_head_baseline

def auc(v):return float(np.trapz(v,dx=1/(len(v)-1)))
def main():
    meta=json.loads((RUN/'provenance/run_metadata.json').read_text(encoding='utf-8'))
    ck=PROJECT/'experiment_B_random_attention_inversion/checkpoints/reference_baseline_seed42/best_validation.pt'
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');payload=torch.load(ck,map_location=device,weights_only=False)
    model=two_head_baseline(img_size=96,patch_size=16,embed_dim=128,num_layers=2,head_dim=64,mlp_dim=256,dropout=.1,cnn_hidden_dim=64).to(device).eval();model.load_state_dict(payload['model_state_dict'],strict=True)
    idir,mdir=ds.detect_dataset_dirs(str(PROJECT));byid={}
    samples,_=ds.pair_images_and_trimaps(idir,mdir)
    for ip,breed,mp in samples:byid[Path(ip).stem]=(ip,mp)
    transform=ds.JointTransform(96,16,train=False)
    path=RUN/'tables/table_C_faithfulness.csv';rows=list(csv.DictReader(open(path,encoding='utf-8')))
    inputs={}
    for sid in meta['faithfulness_subset']:
        ip,mp=byid[sid]
        with Image.open(ip) as im,Image.open(mp) as m:x,_,_=transform(im.convert('RGB'),m)
        inputs[sid]=x.unsqueeze(0).to(device)
    max_diff=0.
    for row in rows:
        sid=row['sample_id'];target=int(row['target_class']);name=row['method'];reward=row['reward_type'];x=inputs[sid]
        z=np.load(RUN/'maps/raw'/f'{sid}_target{target}.npz');hm=z[name+'_positive_normalized']
        h,w=x.shape[-2:];grid=int(model.grid);ph,pw=h//grid,w//grid
        heat=torch.as_tensor(hm,device=device,dtype=x.dtype).reshape(1,1,h,w)
        order=torch.argsort(torch.nn.functional.avg_pool2d(heat,(ph,pw),(ph,pw)).flatten(),descending=True).tolist()
        base=torch.zeros_like(x);start=time.perf_counter();curves=[]
        for insert in (True,False):
            vals=[]
            for k in range(13):
                n=round(k*len(order)/12);active=set(order[:n]);canvas=base.clone() if insert else x.clone()
                for ix in active:
                    r,c=divmod(ix,grid);sl=(slice(None),slice(None),slice(r*ph,(r+1)*ph),slice(c*pw,(c+1)*pw));canvas[sl]=x[sl] if insert else base[sl]
                with torch.no_grad():logit=model(canvas)[0]
                vals.append(float(logit[target] if reward=='logit' else torch.softmax(logit,dim=0)[target]))
            curves.append(auc(vals))
        row['runtime_seconds']=time.perf_counter()-start
        existing=(float(row['insertion_auc']),float(row['deletion_auc']))
        max_diff=max(max_diff,abs(existing[0]-curves[0]),abs(existing[1]-curves[1]))
    with open(path,'w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={}
    for reward in ('logit','probability'):
        vals=[float(r['runtime_seconds']) for r in rows if r['reward_type']==reward];summary[reward]={'curves':len(vals),'mean_seconds':float(np.mean(vals)),'median_seconds':float(np.median(vals)),'total_seconds':float(np.sum(vals))}
    (RUN/'faithfulness/runtime_summary.json').write_text(json.dumps({'reward_type_timing':summary,'max_auc_recalculation_difference':max_diff,'model_evaluations_per_curve':26,'timing_scope':'one reward type, insertion plus deletion; excludes explanation generation and file I/O'},indent=2)+'\n',encoding='utf-8')
    with open(RUN/'faithfulness/faithfulness_per_image.csv','w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({'timing':summary,'max_auc_recalculation_difference':max_diff},indent=2))
if __name__=='__main__':main()
