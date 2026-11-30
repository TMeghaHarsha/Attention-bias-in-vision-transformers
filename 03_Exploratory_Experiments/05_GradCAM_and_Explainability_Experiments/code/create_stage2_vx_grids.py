"""Add matched VX-CODE panels for predetermined Stage 2 examples."""
import csv,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'experiment_B_random_attention_inversion'/'src'))
from shared import dataset as ds

RUN=ROOT/'results/full_validation_comparison/stage2_full_20261030_01'
def read_csv(path):return list(csv.DictReader(open(path,encoding='utf-8')))
def main():
    dest=RUN/'figures/grids_with_vx'
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir()
    meta=json.loads((RUN/'provenance/run_metadata.json').read_text(encoding='utf-8'))
    vx=set(meta['vx_subset']);faith=meta['faithfulness_subset']
    agreement=read_csv(RUN/'figures/qualitative_selection.csv')
    candidates=[r for r in agreement if r['sample_id'] in vx]
    high=max(candidates,key=lambda r:float(r['mean_pairwise_method_correlation']))
    low=min(candidates,key=lambda r:float(r['mean_pairwise_method_correlation']))
    chosen=list(dict.fromkeys(faith+[high['sample_id'],low['sample_id']]))
    image_dir,mask_dir=ds.detect_dataset_dirs(str(PROJECT));byid={}
    samples,_=ds.pair_images_and_trimaps(image_dir,mask_dir)
    for path,breed,mp in samples:byid[Path(path).stem]=(path,ds.CLASS_TO_IDX[ds.breed_to_cat_dog(breed)],mp)
    pred={r['sample_id']:r for r in read_csv(RUN/'tables/sample_predictions.csv')}
    qual=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['Existing Grad-CAM','Grad-CAM++','SS-Grad-CAM adaptation','SS-Grad-CAM++ adaptation','IG32','IG64']
    for sid in chosen:
        ip,label,mp=byid[sid]
        with Image.open(ip) as im:rgb=np.asarray(im.convert('RGB').resize((96,96),Image.Resampling.BILINEAR))
        with Image.open(mp) as m:
            fg=ds.trimap_to_binary_mask(m).astype(np.float32)
            fg=np.asarray(Image.fromarray(fg,mode='F').resize((96,96),Image.Resampling.NEAREST))>=.5
        for target in (0,1):
            a=np.load(RUN/'maps/raw'/f'{sid}_target{target}.npz')
            v=np.load(RUN/'maps/raw'/f'{sid}_target{target}_VX.npz')
            panels=[('Input',rgb),('GT foreground',fg)]+[(n,a[n+'_positive_normalized']) for n in names]+[('VX-CODE r2 m4',v['display_positive'])]
            fig,axs=plt.subplots(1,len(panels),figsize=(2.35*len(panels),3))
            for ax,(title,im) in zip(axs,panels):
                if title=='Input':ax.imshow(im)
                elif title=='GT foreground':ax.imshow(im,cmap='gray')
                else:ax.imshow(rgb);ax.imshow(im,cmap='jet',alpha=.42,vmin=0,vmax=1)
                ax.set_title(title,fontsize=8);ax.axis('off')
            p=pred[sid];fig.suptitle(f'{sid} | GT={label} pred={p["prediction"]} | target={target}');fig.tight_layout()
            fig.savefig(dest/f'{sid}_target{target}.png',dpi=110);plt.close(fig)
            sel=next((q for q in candidates if q['sample_id']==sid and q['target_class']==str(target)),None)
            qual.append({'sample_id':sid,'target_class':target,'ground_truth_class':label,'prediction':p['prediction'],'correct':p['correct'],'mean_pairwise_method_correlation':sel['mean_pairwise_method_correlation'] if sel else None,'selected_for':'fixed correctness stratum' if sid in faith else ('highest agreement in VX subset' if sid==high['sample_id'] else 'lowest agreement in VX subset')})
    with open(dest/'selection.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=qual[0].keys());w.writeheader();w.writerows(qual)
    print(json.dumps({'selected_images':chosen,'targets':2,'grids':len(qual),'output':str(dest)},indent=2))
if __name__=='__main__':main()
