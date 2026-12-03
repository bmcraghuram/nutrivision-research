"""Export actual trained PEFT/head tensors and verify resumable state structure."""
import numpy as np
import torch
from research.phase3.common import ROOT,PUBLIC,read,write,sha


def run():
    checks=[]
    for method in ('lora','adapter'):
        folder=ROOT/'exploratory_peft'/method;published=PUBLIC/'exploratory_peft'/method;report=read(folder/'report.json')
        last=torch.load(folder/'last.pt',weights_only=True,map_location='cpu')
        if last['epoch']!=7 or len(last['history'])!=8 or not last['optimizer']['state']:raise ValueError('Incomplete recovery state')
        if not all(k in last for k in ('rng','generator','scheduler')):raise ValueError('Missing recovery state')
        selected=torch.load(folder/'model.pt',weights_only=True,map_location='cpu')
        paths=[]
        for name,weights in [('selected',selected),('last',last['model'])]:
            tensors={k:v.numpy() for k,v in weights.items() if k.startswith('head.') or 'lora_a' in k or 'lora_b' in k or 'adapter_down' in k or 'adapter_up' in k}
            if sum(v.size for v in tensors.values())!=report['trainable_parameters']:raise ValueError('PEFT parameter count mismatch')
            if not all(np.isfinite(v).all() for v in tensors.values()):raise ValueError('Nonfinite trained tensors')
            path=published/(name+'_trainable_weights.npz');np.savez_compressed(path,**tensors);paths.append(dict(path=path.as_posix(),sha256=sha(path),parameters=sum(v.size for v in tensors.values())))
        # Rank-A/down projections have zero initial gradients by design, but must
        # receive nonzero gradient after the zero-up/B projection learns.
        history=report['history'];lastgrad=history[-1]['first_batch_gradient_norms'];key='lora_a' if method=='lora' else 'adapter_down.weight'
        if not any(value>0 for name,value in lastgrad.items() if key in name):raise ValueError('Missing actual PEFT gradient flow')
        checks.append(dict(method=method,epoch=8,optimizer_states=len(last['optimizer']['state']),rng_states_present=True,actual_gradient_flow=True,exports=paths,
                           reconstruction='Instantiate pinned DINOv2 + same trained head; inject method with research.phase3.peft.inject; overlay these named trainable tensors on the frozen base. Exploratory only; no calibrated rejection bundle.'))
    write(PUBLIC/'peft_checkpoint_validation.json',dict(status='passed',checks=checks));print('PEFT recovery states and compact learned weights verified',flush=True)


if __name__=='__main__':run()
