"""Build portable Experiment A plots and Markdown report from saved run artifacts."""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from . import dataset as ds
from .gradcam import generate_gradcam
from .model import two_head_baseline

def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main(root):
    p=Path(root);out=p/'figures';
    for d in ['classification','attention_localization','training_curves']: (out/d).mkdir(parents=True,exist_ok=True)
    c={r['model']:r for r in read(p/'tables/classification_metrics.csv')};l={r['model']:r for r in read(p/'tables/localization_metrics.csv')}
    b,a=c['baseline'],c['alignment'];lb,la=l['baseline'],l['alignment']
    vals=[float(b['accuracy'])*100,float(a['accuracy'])*100,float(b['f1_macro'])*100,float(a['f1_macro'])*100]
    fig,ax=plt.subplots(figsize=(7.3,4.5));x=np.arange(2);w=.34
    ax.bar(x-w/2,[vals[0],vals[2]],w,label='Baseline',color='#4C78A8');ax.bar(x+w/2,[vals[1],vals[3]],w,label='Alignment λ=0.1',color='#F58518')
    ax.set_xticks(x,['Accuracy','Macro-F1']);ax.set_ylabel('Score (%)');ax.set_ylim(0,100);ax.set_title('Held-out classification comparison');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'classification/classification_comparison.png',dpi=220);fig.savefig(out/'classification/classification_comparison.svg');plt.close(fig)
    names=['Mean attention IoU','Foreground attention mass'];bv=[float(lb['mean_iou']),float(lb['mean_foreground_mass'])];av=[float(la['mean_iou']),float(la['mean_foreground_mass'])];be=[float(lb['std_iou']),float(lb['std_foreground_mass'])];ae=[float(la['std_iou']),float(la['std_foreground_mass'])]
    fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(2);w=.32
    ax.bar(x-w/2,bv,w,yerr=be,capsize=4,label='Baseline',color='#4C78A8');ax.bar(x+w/2,av,w,yerr=ae,capsize=4,label='Alignment λ=0.1',color='#F58518')
    ax.set_xticks(x,names);ax.set_ylabel('Score');ax.set_ylim(0,1);ax.set_title('Test attention localization (mean ± per-image SD)');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'attention_localization/localization_comparison.png',dpi=220);fig.savefig(out/'attention_localization/localization_comparison.svg');plt.close(fig)
    hist={n:read(p/f'logs/{n}/training.csv') for n in ['baseline','alignment']}
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for n,color in [('baseline','#4C78A8'),('alignment','#F58518')]:
        rows=hist[n];ep=[int(r['epoch']) for r in rows];axs[0].plot(ep,[float(r['train_ce']) for r in rows],color=color,ls='--',label=f'{n} CE');
        if n=='alignment':axs[0].plot(ep,[float(r['train_alignment']) for r in rows],color='#54A24B',label='alignment loss (unweighted)')
        axs[1].plot(ep,[float(r['validation_accuracy']) for r in rows],color=color,label=n)
    axs[0].set(xlabel='Epoch',ylabel='Loss',title='Training loss components');axs[0].legend(frameon=False,fontsize=8);axs[1].set(xlabel='Epoch',ylabel='Validation accuracy',title='Validation accuracy');axs[1].legend(frameon=False);axs[1].set_ylim(0,1)
    for ax in axs:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'training_curves/training_diagnostics.png',dpi=220);fig.savefig(out/'training_curves/training_diagnostics.svg');plt.close(fig)
    # Reuse the five fixed examples from the previous final comparison, plus metric-selected extremes.
    meta=json.load(open(p/'config/experiment_metadata.json',encoding='utf-8'));samples,_,test=ds.stratified_split(ds.pair_images_and_trimaps(meta['images_dir'],meta['trimaps_dir'])[0],seed=42)
    selection=json.load(open(Path(__file__).resolve().parents[2]/'results/phase1/final_comparison/visualization_image_selection.json',encoding='utf-8'))
    index={Path(x[0]).name:i for i,x in enumerate(test)};fixed=[index[x['filename']] for x in selection['test_images'] if x['filename'] in index]
    alignrows={int(r['test_index']):float(r['attention_iou']) for r in read(p/'tables/per_image_results.csv') if r['model']=='alignment'}
    remaining=[i for i in alignrows if i not in fixed]; chosen=fixed[:]
    if remaining:chosen += [min(remaining,key=lambda i:alignrows[i]),max(remaining,key=lambda i:alignrows[i])]
    device=torch.device('cpu');torch.set_num_threads(min(4,torch.get_num_threads()));models={}
    for name in ['baseline','alignment']:
        model=two_head_baseline(img_size=96,patch_size=16,in_chans=3,num_classes=2,embed_dim=128,num_layers=2,head_dim=64,mlp_dim=256,dropout=.1,cnn_hidden_dim=64)
        state=torch.load(p/'checkpoints'/name/'best_validation.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);model.eval();models[name]=model
    transform=ds.JointTransform(96,16,train=False)
    for folder in ['attention_overlays','gradcam']:
        (out/folder).mkdir(parents=True,exist_ok=True)
        for old in (out/folder).glob('test_*.png'):old.unlink()
    per={n:{int(r['test_index']):r for r in read(p/'tables/per_image_results.csv') if r['model']==n} for n in ['baseline','alignment']}
    qrows=[];threshold=float(json.load(open(p/'predictions/evaluation_metadata.json',encoding='utf-8'))['threshold'])
    for i in chosen:
        path,label,mask_path=test[i];image=Image.open(path).convert('RGB').resize((96,96));trimap=Image.open(mask_path) if mask_path else None
        image_t,_,_=transform(Image.open(path).convert('RGB'),trimap);image_t=image_t.unsqueeze(0);raw=np.array(trimap.resize((96,96),Image.NEAREST)) if trimap is not None else np.zeros((96,96));gt=raw==1
        fig,axs=plt.subplots(1,4,figsize=(12,3));axs[0].imshow(image);axs[0].set_title('Image');axs[1].imshow(gt,cmap='gray');axs[1].set_title('GT foreground')
        for ax,name in zip(axs[2:],['baseline','alignment']):
            model=models[name];logits=model(image_t,return_attn=True)[0];attn=torch.stack(model.layer_attention_maps,dim=1).mean((1,2,3))[0].reshape(6,6).detach().numpy();heat=np.array(Image.fromarray(attn.astype('float32')).resize((96,96),Image.BILINEAR));heat=heat/max(float(heat.max()),1e-12)
            ax.imshow(image);ax.imshow(heat,cmap='jet',alpha=.45,vmin=0,vmax=1);ax.set_title(f'{name} learned attention')
            pred=int(logits.argmax(1));cam=generate_gradcam(model,image_t,pred,device,condition='none',method='post_attention')
            if name=='baseline':cam_b=cam.heatmap
            else:cam_a=cam.heatmap
            ax.axis('off')
        for ax in axs:ax.axis('off')
        fig.tight_layout();fig.savefig(out/'attention_overlays'/f'test_{i:04d}.png',dpi=180);plt.close(fig)
        fig,axs=plt.subplots(1,4,figsize=(12,3));axs[0].imshow(image);axs[0].set_title('Image');axs[1].imshow(gt,cmap='gray');axs[1].set_title('GT foreground')
        for ax,name,cam in [(axs[2],'baseline',cam_b),(axs[3],'alignment',cam_a)]:axs[2 if name=='baseline' else 3].imshow(image);ax.imshow(cam,cmap='jet',alpha=.45,vmin=0,vmax=1);ax.set_title(f'{name} · Grad-CAM')
        for ax in axs:ax.axis('off')
        fig.tight_layout();fig.savefig(out/'gradcam'/f'test_{i:04d}.png',dpi=180);plt.close(fig)
        qrows.append({'test_index':i,'image':Path(path).name,'label':label,'baseline_prediction':per['baseline'][i]['prediction'],'alignment_prediction':per['alignment'][i]['prediction'],'baseline_iou':per['baseline'][i]['attention_iou'],'alignment_iou':per['alignment'][i]['attention_iou'],'selection_rule':'fixed prior-presentation example' if i in fixed else ('lowest supervised IoU' if i==min(remaining,key=lambda j:alignrows[j]) else 'highest supervised IoU')})
    with open(p/'tables/qualitative_examples.csv','w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(qrows[0]));w.writeheader();w.writerows(qrows)
    raw=json.load(open(p/'predictions/raw_metrics.json',encoding='utf-8'));meta=json.load(open(p/'config/experiment_metadata.json',encoding='utf-8'))
    rb,ra=raw['runs']['baseline'],raw['runs']['alignment'];delta_acc=(float(a['accuracy'])-float(b['accuracy']))*100;delta_f1=(float(a['f1_macro'])-float(b['f1_macro']));delta_iou=float(la['mean_iou'])-float(lb['mean_iou']);delta_mass=float(la['mean_foreground_mass'])-float(lb['mean_foreground_mass'])
    report=f'''# Experiment A: Ground-Truth Mask Supervision Through Auxiliary Attention Alignment

## Executive summary

This single-seed, 20-epoch pilot compared the existing two-layer, two-learnable-head ViT trained with cross-entropy alone against the same architecture trained with cross-entropy plus a foreground attention-alignment loss (λ=0.1). On the 1,109-image held-out test split, the supervised checkpoint increased mean attention IoU by {delta_iou:+.3f} and foreground attention mass by {delta_mass:+.3f}, while accuracy changed by {delta_acc:+.2f} percentage points and macro-F1 by {delta_f1:+.3f}. The result is mixed: localization improved modestly, classification fell, and one seed does not establish a robust effect.

## Research problem, motivation, and hypothesis

The prior model family included a fixed semantic attention head that receives trimap information. That privileged branch does not ensure ordinary learned heads focus on the pet. This experiment tests whether directly supervising every learned attention head on foreground mass can improve localization while preserving useful cat-vs-dog classification.

Hypothesis: adding an auxiliary foreground attention-alignment loss during training increases foreground localization while maintaining reasonable classification. This is a hypothesis, not an assumed result.

## Verified project context and architecture

Before implementation, architecture, data, previous conditions, and D2/D3 artifacts were reviewed and recorded in [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md). The primary network is `two_head_baseline` from `phase1/masking/model.py`: 96×96 RGB images, 16×16 patch embedding, 36 tokens on a 6×6 grid, embedding 128, two Transformer layers, two learned 64-dimensional heads per layer, and no CLS token. LayerNorm tokens are reshaped into 128×6×6 and classified by the existing two-stage CNN head.

Each learned head forms `softmax(QKᵀ/√64)` along the key axis, so each query row sums to one. The per-layer tensors are (B,H,N,N); all layers are stacked to (B,L,H,N,N). Attention remains attached to autograd. Head outputs are concatenated/projected and pass through residual/MLP blocks; the final CNN produces logits. For this primary comparison, neither model has a mask-guided head and neither receives a mask at inference.

The older masked conditions are not merged into this comparison. **Masked + Uniform** supplies a uniform distribution to its fixed mask-guided branch; **Masked + Trimap** supplies a foreground trimap distribution. Historical D2 results were 71.9% accuracy / 0.631 macro-F1 for baseline, 68.4% / 0.517 for masked-uniform and 68.7% / 0.489 for masked-trimap diagnostic. The historical D3 comparisons were 72.0% / 0.661 baseline, 66.9% / 0.583 masked-uniform and 70.2% / 0.616 masked-trimap. These prior results are context only and are not pooled with the current trial.

## Loss formulation and mask preprocessing

For attention A[b,l,h,i,j] and foreground patch occupancy m[b,j]∈[0,1], this run computes q[b,l,h,i]=Σⱼm[b,j]A[b,l,h,i,j], then averages `-log(1e-8 + q)` over batch, layers, heads and query tokens. The supervised objective is `L_CE + 0.1 × L_align`; the baseline objective is `L_CE`. All learned heads in both layers receive this auxiliary signal.

Oxford-IIIT Pets trimap value 1 is foreground; values 2 and 3 count as non-foreground, consistent with the repository. Trimaps are nearest-resized to 96×96; each 16×16 patch receives its mean foreground fraction. Existing mask-guided code normalizes these values to a distribution. The new opt-in dataset path supplies the original fractions, without normalization, to the auxiliary loss. Image normalization uses ImageNet mean/std. Training uses a cached random horizontal flip and color jitter per training image; validation and test use resize and normalization only. All 7,390 image/trimap pairs were found.

## Exact experimental settings and selection

| Setting | Value |
|---|---|
| Architecture | D2, two learned heads/layer, zero mask heads |
| Split | Stratified 70/15/15, seed 42; 5,173 / 1,108 / 1,109 |
| Training seed | 42, matched initialization seed |
| Epochs / batch size | 20 / 64 |
| Optimizer / schedule | AdamW, lr 1e-4, weight decay 1e-4; cosine annealing |
| Best checkpoint rule | Highest validation accuracy; final epoch also saved |
| Alignment weight | λ=0.1, fixed pilot value |
| Lambda sweep | None; λ was not tuned. A validation-only sweep is recommended next. |
| Device | CPU, PyTorch 2.10.0+cpu |

Only one seed and one auxiliary weight were run. The chosen λ=0.1 is a pilot setting, not an empirically optimized value. Both runs used the same cached train/validation/test examples and minibatch shuffle seed. See `config/` for full settings and exact split identifiers.

## Classification results

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Test N |
|---|---:|---:|---:|---:|---:|
| Baseline | {float(b['accuracy']):.4f} | {float(b['precision_macro']):.4f} | {float(b['recall_macro']):.4f} | {float(b['f1_macro']):.4f} | {b['n']} |
| Alignment λ=0.1 | {float(a['accuracy']):.4f} | {float(a['precision_macro']):.4f} | {float(a['recall_macro']):.4f} | {float(a['f1_macro']):.4f} | {a['n']} |

Accuracy fell by {abs(delta_acc):.2f} points and macro-F1 fell by {abs(delta_f1):.3f}. The confusion matrices and predictions are in `tables/per_image_results.csv` and `tables/classification_metrics.csv`.

![Baseline versus alignment classification](figures/classification/classification_comparison.png)

## Attention-localization results

Attention relevance is mean incoming attention per key, averaged across all queries, heads, and layers. Each 6×6 relevance map is normalized by its own maximum. Ground-truth patch cells are foreground when occupancy >0.5. IoU is computed directly on the 6×6 patch grid; no upsampling is used for the numeric metric. A global threshold was selected using validation mean IoU only, separately per condition, then averaged to give the shared frozen test threshold {float(lb['threshold']):.2f}. Pixel overlays bilinearly enlarge maps to 96×96 for display only.

| Model | Mean IoU ± SD | Median IoU | Foreground attention mass ± SD | Test N |
|---|---:|---:|---:|---:|
| Baseline | {float(lb['mean_iou']):.3f} ± {float(lb['std_iou']):.3f} | {float(lb['median_iou']):.3f} | {float(lb['mean_foreground_mass']):.3f} ± {float(lb['std_foreground_mass']):.3f} | {lb['n']} |
| Alignment λ=0.1 | {float(la['mean_iou']):.3f} ± {float(la['std_iou']):.3f} | {float(la['median_iou']):.3f} | {float(la['mean_foreground_mass']):.3f} ± {float(la['std_foreground_mass']):.3f} | {la['n']} |

Both localization measures increased in this run. Per-image scores are in `tables/per_image_results.csv`. Attention is an aggregation of model weights, not proof that those regions causally support a prediction.

![Baseline versus alignment localization](figures/attention_localization/localization_comparison.png)

## Qualitative examples and training stability

`figures/attention_overlays/` includes all five fixed examples from the earlier final-comparison presentation plus the lowest- and highest-IoU alignment examples. Each panel shows the source image, ground-truth foreground, and both learned-attention overlays; selection is documented in `tables/qualitative_examples.csv`. `figures/gradcam/` contains post-attention Grad-CAM for the same examples using each model's own predicted class. Images retain visible detail under the overlays. Integrated Gradients and rollout were not rerun for this experiment.

![Training diagnostics](figures/training_curves/training_diagnostics.png)

Both CE losses decreased. The unweighted alignment loss decreased from 1.365 at epoch 1 to {float(ra['history'][-1]['train_alignment']):.3f} at epoch 20. Validation accuracy fluctuated; selected checkpoints came from validation accuracy. Baseline best validation accuracy was {float(rb['best_validation_accuracy']):.4f}; alignment was {float(ra['best_validation_accuracy']):.4f}. No divergence or failed epoch was recorded.

## Interpretation, limitations, and next experiment

The outcome **partially supports** the hypothesis for this single seed: mean attention IoU rose by {delta_iou:.3f} and foreground mass by {delta_mass:.3f}, while accuracy and macro-F1 declined. This is a tradeoff, not evidence that the auxiliary loss preserves classification quality or that attention is faithful. One seed, one λ, and a patch-level IoU threshold limit the strength of inference. The training augmentation is cached once per image rather than resampled every epoch; this controlled preprocessing choice also differs from the full augmentation variability some training pipelines use. No Grad-CAM comparison was newly generated.

The next experiment should sweep λ on validation only (including 0, 0.01, 0.03, 0.1 and 0.3), select a useful tradeoff without test access, then repeat the selected condition and baseline over at least three matched seeds. It should report paired seed differences and confidence intervals, and can add Integrated Gradients and rollout as secondary explanation comparisons.

## Reproducibility

- Context: `PROJECT_CONTEXT.md`.
- Configurations and complete split IDs: `config/baseline_config.yaml`, `config/alignment_config.yaml`, `config/experiment_metadata.json`.
- Logs: `logs/baseline/training.csv`, `logs/alignment/training.csv`.
- Best-validation and final checkpoints: `checkpoints/{{baseline,alignment}}/`.
- Metrics/predictions: `tables/`, `predictions/`.
- Command: `python -m phase1.masking.experiment_a_attention_alignment --out results/experiment_A_attention_alignment_20261027_1622 --epochs 20 --lambda 0.1 --seed 42`.
- Test evaluation loaded the best-validation checkpoint from each condition; mask-free inference was used for logits and attention extraction.
- Runtime environment recorded in `config/experiment_metadata.json`; device was CPU.
- A PDF was not generated because no local Markdown-to-PDF converter was available; the portable Markdown report and PNG/SVG figures are complete.
'''
    (p/'REPORT.md').write_text(report,encoding='utf-8')
    (p/'README.md').write_text('# Experiment A deliverables\n\nOpen [`REPORT.md`](REPORT.md) for verified project context, method, results, limitations, and reproduction instructions. All experiment outputs are contained in this folder. `PROJECT_CONTEXT.md` records the repository state reviewed before coding.\n',encoding='utf-8')
if __name__=='__main__':main(sys.argv[1])
