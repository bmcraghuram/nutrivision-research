"""CPU-feasible exploratory LoRA rank ablation; no confirmation evaluation/promotion."""
from datetime import datetime,timezone
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from research.phase3.peft import LoRALinear
from research.phase4.adapt import model,tail
from research.phase2.io import atomic_save
from research.phase4.common import ROOT,read,write,seal,sha
from research.phase4.metrics import evaluate


def run():
    torch.set_num_threads(4);os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());rows=read(ROOT/'adaptation/records.json');x=np.load(ROOT/'adaptation/prefix10.npy',mmap_mode='r');y=torch.tensor([r['label'] for r in rows]);train=np.flatnonzero([r['role']=='train' for r in rows]);valid=np.flatnonzero([r['role']=='select' for r in rows]);audit=np.flatnonzero([r['role']=='audit' for r in rows]);folder=ROOT/'rank_ablation';folder.mkdir(exist_ok=True)
    seal(folder/'protocol.json',dict(ranks=[2,8],existing_rank4_control='Main Phase4 lora_seed42/43/44, not retrained',seeds=[42,43,44],epochs=8,train_n=len(train),select_n=len(valid),audit_n=len(audit),alpha_over_rank=2,lr=.0003,weight_decay=.01,gradient_clip=10.,batch_rule='same balanced chunks, maximum16',records_sha256=sha(ROOT/'adaptation/records.json'),
        scope='Additional exploratory development ablation after confirmation inspection; no confirmation images/results used in fitting or selection, no independent confirmation/promotion claim.'))
    if not (folder/'seal.json').exists():write(folder/'seal.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(folder/'protocol.json')))
    for rank in (2,8):
        for seed in (42,43,44):
            out=folder/f'rank{rank}_seed{seed}';out.mkdir(exist_ok=True)
            if (out/'report.json').exists():continue
            torch.manual_seed(seed);generator=torch.Generator().manual_seed(seed);m=model()
            for p in m.encoder.parameters():p.requires_grad_(False)
            for block in list(m.encoder[0].blocks)[-2:]:block.attn.qkv=LoRALinear(block.attn.qkv,rank=rank,alpha=2*rank)
            params=[p for p in m.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=.0003,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=8);history=[];first=0;best=-1
            if (out/'last.pt').exists():
                state=torch.load(out/'last.pt',weights_only=True,map_location='cpu');m.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);generator.set_state(state['generator']);torch.set_rng_state(state['rng']);first=state['epoch']+1;history=state['history'];best=state['best']
            def predict(ids):
                m.eval();zz=[]
                with torch.inference_mode():
                    for start in range(0,len(ids),16):zz.append(tail(m,torch.from_numpy(np.array(x[ids[start:start+16]])),10).numpy())
                return np.concatenate(zz)
            for epoch in range(first,8):
                started=time.monotonic();m.eval();m.head.train();permutation=train[torch.randperm(len(train),generator=generator).numpy()];loss_total=0
                for ii in np.array_split(permutation,int(np.ceil(len(train)/16))):
                    optimizer.zero_grad(set_to_none=True);z=tail(m,torch.from_numpy(np.array(x[ii])),10);loss=nn.functional.cross_entropy(z,y[ii],label_smoothing=.1);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10.);optimizer.step();loss_total+=float(loss.detach())*len(ii)
                scheduler.step();z=predict(valid);metric=evaluate(z,y[valid].numpy(),np.ones(len(valid)),0.);history.append(dict(epoch=epoch+1,train_loss=loss_total/len(train),selection_macro_f1=metric['macro_f1'],selection_nll=metric['nll'],seconds=time.monotonic()-started))
                if metric['macro_f1']>best:best=metric['macro_f1'];atomic_save(m.state_dict(),out/'selected.pt')
                atomic_save(dict(model=m.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),generator=generator.get_state(),rng=torch.get_rng_state(),epoch=epoch,history=history,best=best),out/'last.pt');write(out/'history.json',history)
                print('Exploratory rank',rank,seed,epoch+1,round(metric['macro_f1'],4),flush=True)
            m.load_state_dict(torch.load(out/'selected.pt',weights_only=True,map_location='cpu'));z=predict(audit);np.savez_compressed(out/'audit_predictions.npz',logits=z,labels=y[audit].numpy(),sample_ids=np.array([rows[i]['sample_id'] for i in audit]),source_classes=np.array([rows[i]['source_class'] for i in audit]),image_sha256=np.array([rows[i]['sha256'] for i in audit]))
            write(out/'report.json',dict(rank=rank,alpha=2*rank,seed=seed,architecture='dinov2_vits14',epochs=8,trainable_parameters=sum(p.numel() for p in params),selected_macro_f1=best,audit=evaluate(z,y[audit].numpy(),np.ones(len(audit)),0.),selected_sha256=sha(out/'selected.pt'),last_sha256=sha(out/'last.pt'),history=history,protocol_sha256=sha(folder/'protocol.json'),scope='Post-confirmation exploratory rank ablation on development train/select/audit only; no test evaluation or promotion.'))


if __name__=='__main__':run()
