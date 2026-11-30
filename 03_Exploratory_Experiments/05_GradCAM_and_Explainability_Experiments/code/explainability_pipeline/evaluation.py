"""Small-sample metrics; masks are consumed only here, never by explainers."""
from __future__ import annotations
import numpy as np


THRESHOLDS=(0.05,0.10,0.20,0.30,0.50)

def localization_rows(heatmap, mask, method, target, sample_id, ground_truth_class, attribution_sign="positive"):
    h=np.asarray(heatmap,dtype=np.float64); fg=np.asarray(mask,dtype=bool)
    h=np.nan_to_num(h,nan=0.,posinf=0.,neginf=0.)
    if h.shape!=fg.shape: raise ValueError("heatmap and foreground mask must match")
    rows=[]
    for th in THRESHOLDS:
        pred=h>=th; union=np.logical_or(pred,fg).sum()
        rows.append({"sample_id":sample_id,"ground_truth_class":ground_truth_class,"target_class":target,
          "method":method,"attribution_sign":attribution_sign,"threshold":th,"foreground_iou":float(np.logical_and(pred,fg).sum()/union) if union else 0.,
          "pointing_accuracy":float(fg.flat[int(np.argmax(h))]),
          "FAR":float(h[fg].sum()/h.sum()) if h.sum()>0 and fg.any() else 0.,
          "BAR":float(h[~fg].sum()/h.sum()) if h.sum()>0 and (~fg).any() else 0.,
          "foreground_pixel_coverage":float(np.logical_and(pred,fg).sum()/fg.sum()) if fg.any() else 0.})
    return rows

def faithfulness_auc(model, image, heatmap, target_class, *, steps=12, baseline_value=0.0):
    """Patch-level insertion/deletion AUC under a shared normalized-space baseline."""
    import torch
    import torch.nn.functional as F
    if image.shape[0]!=1: raise ValueError("one image at a time")
    x=image.detach(); _,_,h,w=x.shape
    grid=int(getattr(model,"grid",6)); ph,pw=h//grid,w//grid
    hm=torch.as_tensor(heatmap,device=x.device,dtype=x.dtype).reshape(1,1,h,w)
    scores=F.avg_pool2d(hm,(ph,pw),(ph,pw)).flatten()
    order=torch.argsort(scores,descending=True).tolist(); base=torch.full_like(x,baseline_value)
    def measure(seq,insert):
        vals=[]
        for k in range(steps+1):
            count=round(k*len(order)/steps); active=set(seq[:count])
            canvas=base.clone() if insert else x.clone()
            for idx in active:
                r,c=divmod(idx,grid); sl=(slice(None),slice(None),slice(r*ph,(r+1)*ph),slice(c*pw,(c+1)*pw))
                if insert: canvas[sl]=x[sl]
                else: canvas[sl]=base[sl]
            with torch.no_grad(): vals.append(float(model(canvas)[0,target_class]))
        return float(np.trapz(vals,dx=1/steps)),len(vals)
    ins,n1=measure(order,True); dele,n2=measure(order,False)
    return {"insertion_auc":ins,"deletion_auc":dele,"forward_passes":n1+n2,"steps":steps,
            "baseline":"zero in ImageNet-normalized input space","score":"target class logit"}
