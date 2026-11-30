"""Single-seed multi-task D2 pilot on frozen train/validation IDs only."""
from __future__ import annotations
import argparse, csv, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageEnhance
from torchvision import transforms

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from results.next_research_phase.models.research_models import multitask_d2, multitask_loss

class FrozenSegDataset(Dataset):
    def __init__(self, ids, train=False): self.ids=ids; self.train=train; self.norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        stem=self.ids[i]; ip=ROOT/'images'/f'{stem}.jpg'; mp=ROOT/'trimaps'/f'{stem}.png'
        if not ip.exists(): ip=ROOT/'images'/f'{stem}.png'
        image=Image.open(ip).convert('RGB').resize((96,96),Image.Resampling.BILINEAR)
        mask=Image.open(mp).resize((96,96),Image.Resampling.NEAREST)
        if self.train and random.random()<.5:
            image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT); mask=mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.train:
            image=ImageEnhance.Brightness(image).enhance(random.uniform(.9,1.1))
            image=ImageEnhance.Contrast(image).enhance(random.uniform(.9,1.1))
            image=ImageEnhance.Color(image).enhance(random.uniform(.9,1.1))
        x=self.norm(transforms.ToTensor()(image))
        y=0 if stem.split('_')[0].lower() in {'abyssinian','bengal','birman','bombay','british','egyptian','maine','persian','ragdoll','russian','siamese','sphynx'} else 1
        # Full multiword breed prefix detection uses explicit Oxford breed list.
        cats={'abyssinian','bengal','birman','bombay','british_shorthair','egyptian_mau','maine_coon','persian','ragdoll','russian_blue','siamese','sphynx'}
        breed='_'.join(stem.split('_')[:-1]); y=0 if breed.lower() in cats else 1
        target=torch.from_numpy((np.asarray(mask)==1).astype(np.float32)).unsqueeze(0)
        return x,torch.tensor(y,dtype=torch.long),target

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--lambda-seg',type=float,default=.5); ap.add_argument('--batch-size',type=int,default=64); args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(4)
    split=json.loads((ROOT/'experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json').read_text(encoding='utf-8-sig'))
    train=DataLoader(FrozenSegDataset(split['train'],True),batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(args.seed),num_workers=0)
    val=DataLoader(FrozenSegDataset(split['validation'],False),batch_size=args.batch_size,shuffle=False,num_workers=0)
    model=multitask_d2(); opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    out=ROOT/'results/next_research_phase'; (out/'checkpoints/multitask_vit').mkdir(parents=True,exist_ok=True); (out/'training/histories').mkdir(parents=True,exist_ok=True)
    history=[]; best=-1; t0=time.perf_counter()
    for ep in range(1,args.epochs+1):
        model.train(); trloss=trcorrect=trn=0.
        for x,y,m in train:
            opt.zero_grad(set_to_none=True); logits,seg=model(x); loss,_=multitask_loss(logits,seg,y,m, args.lambda_seg); loss.backward(); opt.step()
            trloss+=float(loss.detach())*len(y); trcorrect+=(logits.argmax(1)==y).sum().item(); trn+=len(y)
        sch.step(); model.eval(); vloss=vcorrect=vn=intersection=union=0.
        with torch.no_grad():
            for x,y,m in val:
                logits,seg=model(x); loss,_=multitask_loss(logits,seg,y,m,args.lambda_seg); pred=seg.sigmoid()>=.5; truth=m>=.5
                vloss+=float(loss)*len(y); vcorrect+=(logits.argmax(1)==y).sum().item(); vn+=len(y); intersection+=(pred&truth).sum().item(); union+=(pred|truth).sum().item()
        row={'epoch':ep,'train_loss':trloss/trn,'train_accuracy':trcorrect/trn,'validation_loss':vloss/vn,'validation_accuracy':vcorrect/vn,'validation_foreground_iou':intersection/union if union else 1.0,'lambda_seg':args.lambda_seg}
        history.append(row); print(json.dumps(row),flush=True)
        ck={'epoch':ep,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'scheduler_state_dict':sch.state_dict(),'seed':args.seed,'lambda_seg':args.lambda_seg,'config':vars(args)}
        torch.save(ck,out/f'checkpoints/multitask_vit/epoch_{ep:02d}.pt')
        if row['validation_accuracy']>best:
            best=row['validation_accuracy']; torch.save(ck,out/'checkpoints/multitask_vit/best_validation.pt')
    (out/'training/histories/multitask_seed42_history.json').write_text(json.dumps(history,indent=2))
    cfg={'model':'multi-task D2 ViT','seed':args.seed,'epochs':args.epochs,'batch_size':args.batch_size,'optimizer':'AdamW','learning_rate':1e-4,'weight_decay':1e-4,'scheduler':'CosineAnnealingLR','lambda_seg':args.lambda_seg,'segmentation_loss':'BCEWithLogits + soft Dice','checkpoint_selection':'highest validation classification accuracy','training_seconds':time.perf_counter()-t0,'split_file':'experiment_A_lambda_alignment/configs/frozen_experiment_b_split_ids.json','test_used':False}
    (out/'training/configurations/multitask_seed42.json').write_text(json.dumps(cfg,indent=2))
    print('PILOT_DONE',json.dumps({'best_validation_accuracy':best,'best_epoch':max(history,key=lambda z:z['validation_accuracy'])['epoch'],'training_seconds':cfg['training_seconds']}),flush=True)
if __name__=='__main__': main()
