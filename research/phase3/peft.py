"""Exploratory LoRA/adapter stress comparison; confirmation candidate stays untouched."""
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from research.phase2.common import FeatureClassifier,Images,normalize
from research.phase2.io import atomic_save
from research.phase2.rejection import metrics
from research.phase3.common import ROOT,read,write,sha,frozen_identity


class LoRALinear(nn.Module):
    def __init__(self,base,rank=4,alpha=8):
        super().__init__();self.base=base;self.scale=alpha/rank
        self.lora_a=nn.Parameter(torch.empty(rank,base.in_features));self.lora_b=nn.Parameter(torch.zeros(base.out_features,rank))
        nn.init.kaiming_uniform_(self.lora_a,a=math.sqrt(5))
        for parameter in base.parameters():parameter.requires_grad_(False)
    def forward(self,x):return self.base(x)+nn.functional.linear(nn.functional.linear(x,self.lora_a),self.lora_b)*self.scale


class ResidualAdapter(nn.Module):
    """Simplified after-block bottleneck, not the full Houlsby placement recipe."""
    def __init__(self,base,dimension=384,rank=16):
        super().__init__();self.base=base;self.adapter_down=nn.Linear(dimension,rank);self.adapter_up=nn.Linear(rank,dimension)
        nn.init.zeros_(self.adapter_up.weight);nn.init.zeros_(self.adapter_up.bias)
        for parameter in base.parameters():parameter.requires_grad_(False)
    def forward(self,*args,**kwargs):
        x=self.base(*args,**kwargs);return x+self.adapter_up(nn.functional.gelu(self.adapter_down(x)))


def inject(model,method):
    for parameter in model.encoder.parameters():parameter.requires_grad_(False)
    blocks=model.encoder[0].blocks
    if method=='lora':
        for block in list(blocks)[-2:]:block.attn.qkv=LoRALinear(block.attn.qkv)
    elif method=='adapter':
        for index in range(len(blocks)-2,len(blocks)):blocks[index]=ResidualAdapter(blocks[index])
    else:raise ValueError('Unknown exploratory method')


@torch.inference_mode()
def predict(model,loader):
    model.eval();z=[];y=[]
    for x,t in loader:z.append(model(x).numpy());y.append(t.numpy())
    return np.concatenate(z),np.concatenate(y)


def run():
    torch.set_num_threads(4);os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());identity=frozen_identity()
    protocol=read('research/results/phase2_v1/protocol.json');records=protocol['records'];source=Path('runs/phase2_v1/dinov2_vits14')
    train=[r for label in range(10) for r in [row for row in records if row['partition']=='train' and row['label']==label][:10]]
    valid=[r for label in range(10) for r in [row for row in records if row['partition']=='valid' and row['label']==label and row.get('development_role')=='select'][:10]]
    labels=np.array([r['label'] for r in valid]);validation=torch.utils.data.DataLoader(Images(valid),batch_size=8)
    for method in ('lora','adapter'):
        out=ROOT/'exploratory_peft'/method;out.mkdir(parents=True,exist_ok=True)
        configuration=dict(method=method,seed=42,epochs=8,train_ids=[r['sample_id'] for r in train],selection_ids=[r['sample_id'] for r in valid],
                           head_lr=.0003,peft_lr=.0003,weight_decay=.01,label_smoothing=.1,batch_size=8,encoder_statistics='eval',
                           lora_rank=4,lora_alpha=8,adapter_rank=16,blocks='last2',initial_encoder_sha256=sha(source/'encoder.pt'),initial_head_sha256=sha(source/'head_seed42/head.pt'),
                           confirmation_data_used=False,eligible_for_confirmation=False)
        if (out/'configuration.json').exists() and read(out/'configuration.json')!=configuration:raise ValueError('Exploratory configuration changed')
        write(out/'configuration.json',configuration)
        if (out/'report.json').exists():continue
        torch.manual_seed(42);generator=torch.Generator().manual_seed(42);model=FeatureClassifier('dinov2_vits14',False,protocol['dino_revision'])
        model.encoder.load_state_dict(torch.load(source/'encoder.pt',map_location='cpu',weights_only=True));model.head.load_state_dict(torch.load(source/'head_seed42/head.pt',map_location='cpu',weights_only=True))
        initial,_=predict(model,validation);inject(model,method);wrapped,_=predict(model,validation)
        np.testing.assert_allclose(initial,wrapped,rtol=0,atol=1e-6)
        parameters=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(parameters,lr=.0003,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=8);history=[];best=-1.;first=0
        if (out/'last.pt').exists():
            state=torch.load(out/'last.pt',weights_only=True,map_location='cpu');model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
            generator.set_state(state['generator']);torch.set_rng_state(state['rng']);history=state['history'];best=state['best'];first=state['epoch']+1
        for epoch in range(first,8):
            started=time.monotonic();model.eval();model.head.train();permutation=torch.randperm(len(train),generator=generator)
            loader=torch.utils.data.DataLoader(torch.utils.data.Subset(Images(train),permutation.tolist()),batch_size=8,shuffle=False);total=0.;gradients={}
            for batch,(x,t) in enumerate(loader):
                optimizer.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x),t,label_smoothing=.1)
                if not torch.isfinite(loss):raise ValueError('Nonfinite exploratory loss')
                loss.backward()
                if batch==0:gradients={name:float(p.grad.norm()) for name,p in model.named_parameters() if p.requires_grad and p.grad is not None}
                optimizer.step();total+=float(loss.detach())*len(t)
            scheduler.step();z,_=predict(model,validation);value=metrics(z,labels,1.,np.ones(len(labels)),0.)
            history.append(dict(epoch=epoch+1,train_loss=total/len(train),selection_macro_f1=value['macro_f1'],selection_nll=value['nll'],
                                trainable_parameters=sum(p.numel() for p in parameters),first_batch_gradient_norms=gradients,seconds=time.monotonic()-started))
            if value['macro_f1']>best:best=value['macro_f1'];atomic_save(model.state_dict(),out/'model.pt');np.savez_compressed(out/'selected_predictions.npz',logits=z,labels=labels)
            atomic_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),generator=generator.get_state(),rng=torch.get_rng_state(),epoch=epoch,history=history,best=best),out/'last.pt')
            write(out/'history.json',history);print('PEFT',method,'epoch',epoch+1,'selection F1',round(value['macro_f1'],4),flush=True)
        z,_=predict(model,validation);np.savez_compressed(out/'predictions.npz',initial=initial,final=z,labels=labels,sample_ids=np.array([r['sample_id'] for r in valid]))
        write(out/'report.json',dict(configuration=configuration,initial=metrics(initial,labels,1.,np.ones(len(labels)),0.),final=metrics(z,labels,1.,np.ones(len(labels)),0.),
                                   selected_macro_f1=best,trainable_parameters=sum(p.numel() for p in parameters),selected_weights_sha256=sha(out/'model.pt'),history=history,
                                   scope='One-seed100-image exploratory adaptation; compare same-recipe Phase2 frozen/partial baselines. No new rejection bank/calibration and no candidate replacement.'))
    if frozen_identity()!=identity:raise ValueError('Confirmation model changed during exploration')


if __name__=='__main__':run()
