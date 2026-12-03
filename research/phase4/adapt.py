"""Exact frozen-prefix caching for matched multi-seed DINO adaptation on CPU."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from research.phase2.common import FeatureClassifier,Images
from research.phase2.adapt import configure
from research.phase2.io import atomic_save
from research.phase3.peft import inject
from research.phase4.common import ROOT,read,write,seal,sha,arrays,frozen_identity


def model():
    p=read('research/results/phase2_v1/protocol.json');m=FeatureClassifier('dinov2_vits14',False,p['dino_revision'])
    m.encoder.load_state_dict(torch.load('runs/phase2_v1/dinov2_vits14/encoder.pt',weights_only=True,map_location='cpu'))
    m.head.load_state_dict(torch.load('runs/phase2_v1/dinov2_vits14/head_seed42/head.pt',weights_only=True,map_location='cpu'));return m.eval()


def tail(m,tokens,first):
    b=m.encoder[0]
    for block in list(b.blocks)[first:]:tokens=block(tokens)
    return m.head(nn.functional.normalize(b.norm(tokens)[:,0],dim=1))


def run():
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());torch.set_num_threads(4);identity=frozen_identity();plan=read(ROOT/'protocol.json')['adaptation']
    p=read('research/results/phase2_v1/protocol.json');source=p['records'];rows=[]
    for role in ('train','select','audit'):
        for c in range(10):
            eligible=[r for r in source if r['label']==c and (r['partition']=='train' if role=='train' else r.get('development_role')==role and r['partition']=='valid')]
            rows.extend([{**r,'role':role} for r in eligible[:plan['train_per_class'] if role=='train' else plan['selection_per_class'] if role=='select' else len(eligible)]])
    out=ROOT/'adaptation';out.mkdir(exist_ok=True);seal(out/'records.json',rows);n=len(rows);y=torch.tensor([r['label'] for r in rows]);train=np.flatnonzero([r['role']=='train' for r in rows]);valid=np.flatnonzero([r['role']=='select' for r in rows]);audit=np.flatnonzero([r['role']=='audit' for r in rows])
    tokens={}
    for depth in (6,10):
        path=out/f'prefix{depth}.npy';tokens[depth]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float32',shape=(n,257,384))
    features_path=out/'frozen_features.npy';features=np.lib.format.open_memmap(features_path,mode='r+' if features_path.exists() else 'w+',dtype='float32',shape=(n,384))
    progress=read(out/'cache_progress.json')['completed'] if (out/'cache_progress.json').exists() else 0
    m=model();b=m.encoder[0];loader=torch.utils.data.DataLoader(Images(rows),batch_size=16)
    started=time.monotonic()
    with torch.inference_mode():
        for batch,(x,_) in enumerate(loader):
            first=batch*16
            if first<progress:continue
            t=b.prepare_tokens_with_masks(x)
            for index,block in enumerate(b.blocks):
                t=block(t)
                if index+1 in tokens:tokens[index+1][first:first+len(x)]=t.numpy();tokens[index+1].flush()
            f=nn.functional.normalize(b.norm(t)[:,0],dim=1);features[first:first+len(x)]=f.numpy();features.flush()
            if first==0:torch.testing.assert_close(f,m.embed(x),rtol=1e-5,atol=1e-6)
            write(out/'cache_progress.json',dict(completed=first+len(x),records_sha256=sha(out/'records.json')))
            if first%160==0:print('Prefix cache',first+len(x),'/',n,flush=True)
        # Exact partial-tail output equivalence, not a performance experiment.
        z=m.head(torch.from_numpy(np.array(features[:16])));expected=tail(m,torch.from_numpy(np.array(tokens[10][:16])),10)
        torch.testing.assert_close(z,expected,rtol=1e-5,atol=1e-6)
    write(out/'cache_validation.json',dict(status='passed',n=n,dimensions=[257,384],depths=[6,10],seconds_this_resume=time.monotonic()-started,maximum_logit_difference=float((z-expected).abs().max()),scope='Frozen prefix caching is numerically equivalent before adaptation; cache reused only for blocks that remain frozen.'))
    del m
    cached=torch.from_numpy(np.array(features));validation_y=y[valid].numpy();audit_y=y[audit].numpy()
    for method in plan['methods']:
        for seed in plan['seeds']:
            folder=out/f'{method}_seed{seed}';folder.mkdir(exist_ok=True);configuration=dict(**plan,method=method,seed=seed,records_sha256=sha(out/'records.json'),train_n=len(train),select_n=len(valid),audit_n=len(audit),selection='Maximum development select macro-F1; ties earliest epoch; no confirmation use')
            seal(folder/'configuration.json',configuration)
            if (folder/'report.json').exists():continue
            torch.manual_seed(seed);generator=torch.Generator().manual_seed(seed);m=model()
            if method in ('lora','adapter'):inject(m,method)
            late={id(q) for block in list(m.encoder[0].blocks)[-2:]+[m.encoder[0].norm] for q in block.parameters()}
            groups=[dict(params=list(m.head.parameters()),lr=plan['head_lr'])]
            groups.append(dict(params=[q for q in m.encoder.parameters() if id(q) in late],lr=plan['peft_lr'] if method in ('lora','adapter') else plan['late_lr']))
            groups.append(dict(params=[q for q in m.encoder.parameters() if id(q) not in late],lr=plan['early_lr']))
            optimizer=torch.optim.AdamW(groups,weight_decay=plan['weight_decay']);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=plan['epochs']);first=0;history=[];best=-1
            if (folder/'last.pt').exists():
                state=torch.load(folder/'last.pt',weights_only=True,map_location='cpu');m.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);generator.set_state(state['generator']);torch.set_rng_state(state['rng']);first=state['epoch']+1;history=state['history'];best=state['best']
            def predict(ids,depth):
                m.eval();zs=[]
                with torch.inference_mode():
                    if method=='discriminative':
                        for x,_ in torch.utils.data.DataLoader(Images([rows[i] for i in ids]),batch_size=16):zs.append(m(x).numpy())
                    else:
                        for start in range(0,len(ids),16):
                            ii=ids[start:start+16];zs.append((m.head(cached[ii]) if method=='frozen' else tail(m,torch.from_numpy(np.array(tokens[depth][ii])),depth)).numpy())
                return np.concatenate(zs)
            from research.phase2.analyze import performance
            for epoch in range(first,plan['epochs']):
                start=time.monotonic();depth=6 if method=='progressive' and epoch>=5 else 10
                if method in ('lora','adapter'):m.eval();m.head.train()
                else:configure(m,'dinov2_vits14',method,epoch)
                permutation=train[torch.randperm(len(train),generator=generator).numpy()];total=0
                if method=='discriminative':
                    # Match the exact balanced batch boundaries of cached methods.
                    sampler=[ii.tolist() for ii in np.array_split(np.arange(len(permutation)),int(np.ceil(len(train)/16)))]
                    batches=torch.utils.data.DataLoader(Images([rows[i] for i in permutation]),batch_sampler=sampler)
                else:batches=[(ii,y[ii]) for ii in np.array_split(permutation,int(np.ceil(len(train)/16)))]
                for x,t in batches:
                    optimizer.zero_grad(set_to_none=True)
                    logits=m(x) if method=='discriminative' else m.head(cached[x]) if method=='frozen' else tail(m,torch.from_numpy(np.array(tokens[depth][x])),depth)
                    loss=nn.functional.cross_entropy(logits,t,label_smoothing=plan['label_smoothing']);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10.);optimizer.step();total+=float(loss.detach())*len(t)
                scheduler.step();zs=predict(valid,depth);metrics=performance(zs,validation_y,1.,np.ones(len(valid)),0.)
                history.append(dict(epoch=epoch+1,train_loss=total/len(train),selection_macro_f1=metrics['macro_f1'],selection_nll=metrics['nll'],seconds=time.monotonic()-start,trainable_parameters=sum(q.numel() for q in m.parameters() if q.requires_grad)))
                if metrics['macro_f1']>best:
                    best=metrics['macro_f1'];atomic_save(m.state_dict(),folder/'selected.pt');np.savez_compressed(folder/'selected_select.npz',logits=zs,labels=validation_y,sample_ids=np.array([rows[i]['sample_id'] for i in valid]))
                atomic_save(dict(model=m.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),generator=generator.get_state(),epoch=epoch,history=history,best=best),folder/'last.pt');write(folder/'history.json',history)
                print('Adapt',method,seed,epoch+1,round(metrics['macro_f1'],4),'seconds',round(history[-1]['seconds'],1),flush=True)
            m.load_state_dict(torch.load(folder/'selected.pt',weights_only=True,map_location='cpu'));z=predict(audit,6 if method=='progressive' else 10)
            np.savez_compressed(folder/'audit_predictions.npz',logits=z,labels=audit_y,sample_ids=np.array([rows[i]['sample_id'] for i in audit]),source_classes=np.array([rows[i]['source_class'] for i in audit]),image_sha256=np.array([rows[i]['sha256'] for i in audit]))
            write(folder/'report.json',dict(configuration=configuration,history=history,selected_macro_f1=best,audit=performance(z,audit_y,1.,np.ones(len(audit)),0.),selected_sha256=sha(folder/'selected.pt'),last_sha256=sha(folder/'last.pt'),scope='Warm-start adaptation; previously inspected development audit only; not confirmation or converged full-data training.'))
    if frozen_identity()!=identity:raise ValueError('Selected model changed')


if __name__=='__main__':run()
