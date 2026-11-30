from __future__ import annotations
import csv, json, time
from pathlib import Path
import torch, torch.nn as nn
from . import experiment_a_matrix_alignment as exp
from . import dataset as ds

OUT=Path("results/experiment_A_complete_comparison_20261028_1430")
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    images,trimaps=ds.detect_dataset_dirs(str(Path(__file__).resolve().parents[2]))
    samples,pair=ds.pair_images_and_trimaps(images,trimaps)
    tr,va,te=ds.stratified_split(samples,seed=42)
    print("Caching fixed split for checkpoint replay",flush=True)
    train_ds=exp.CachedMatrixDataset(tr,True); val_ds=exp.CachedMatrixDataset(va,False)
    criterion=nn.CrossEntropyLoss()
    for name,lam in [("lambda_0p00",0.0),("lambda_0p05",.05),("lambda_0p10",.10),("lambda_0p20",.20)]:
        model=exp.model_new(42); frozen={k:v.clone() for k,v in model.mask_head_buffers().items()}
        opt=torch.optim.AdamW(model.parameters(),lr=exp.LR,weight_decay=exp.WD)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=exp.EPOCHS)
        trl=exp.make_loader(train_ds,42,True); val_loader=exp.make_loader(val_ds,42)
        ck=OUT/"checkpoints"/name; logs=OUT/"logs"/name
        ck.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
        hist=[]; best=-1.;best_ep=0;start=time.time()
        for ep in range(1,exp.EPOCHS+1):
            model.train(); total=align=correct=n=0.
            for x,m,y,_,_ in trl:
                x,m,y=x.to(DEVICE),m.to(DEVICE),y.to(DEVICE); opt.zero_grad(set_to_none=True)
                if lam:
                    logits,_=model(x,mask=m,return_attn=True); att=torch.stack(model.layer_attention_maps,dim=1)
                    la=exp.matrix_alignment_loss(att); ce=criterion(logits,y); loss=ce+lam*la
                else:
                    logits=model(x,mask=m); ce=criterion(logits,y); la=ce.new_zeros(());loss=ce
                loss.backward();opt.step();bs=len(y);n+=bs;total+=ce.item()*bs;align+=la.item()*bs;correct+=(logits.argmax(1)==y).sum().item()
            sched.step();v=exp.evaluate_class(model,val_loader,"uniform")
            row={"epoch":ep,"train_ce":total/n,"train_alignment":align/n,"weighted_alignment":lam*align/n,"train_total":total/n+lam*align/n,"train_accuracy":correct/n,"validation_accuracy":v["accuracy"],"validation_f1":v["macro_f1"],"learning_rate":opt.param_groups[0]["lr"]};hist.append(row)
            if ep in (5,10,15,20):torch.save({"epoch":ep,"model_state_dict":model.state_dict(),"seed":42,"lambda":lam,"replayed_for_progression":True},ck/f"epoch_{ep:02d}.pt")
            torch.save({"epoch":ep,"model_state_dict":model.state_dict(),"seed":42,"lambda":lam},ck/"final_epoch.pt")
            if v["accuracy"]>best:
                best=v["accuracy"];best_ep=ep;torch.save({"epoch":ep,"model_state_dict":model.state_dict(),"validation_accuracy":best,"seed":42,"lambda":lam},ck/"best_validation.pt")
            with (logs/"training.csv").open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(hist[0]));w.writeheader();w.writerows(hist)
            print(f"{name} {ep:02d}/20 ce={total/n:.4f} val_acc={v['accuracy']:.4f}",flush=True)
        assert all(torch.equal(v,frozen[k]) for k,v in model.mask_head_buffers().items())
        (logs/"run_metadata.json").write_text(json.dumps({"name":name,"lambda":lam,"seed":42,"best_epoch":best_ep,"best_validation_accuracy":best,"training_seconds":time.time()-start,"mask_head_buffers_unchanged":True,"note":"Replayed under the established seed-42 pipeline solely to retain epoch 5/10/15/20 checkpoints; prior experiment files remain untouched."},indent=2))
    print("Progression training complete",flush=True)

if __name__=="__main__":main()
