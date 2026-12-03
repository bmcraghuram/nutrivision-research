"""Matched, bounded adaptation stress study starting from larger-data learned heads."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from research.phase2.common import ROOT, ARCHITECTURES, Images, FeatureClassifier, normalize
from research.phase2.rejection import metrics, unit
from research.phase2.io import atomic_json, atomic_save
from research.fresh_benchmark.benchmark import sha

STRATEGIES=('frozen','partial','progressive','discriminative','full')


def stages(model,architecture,expanded=False):
    encoder=model.encoder
    if architecture=='dinov2_vits14':
        backbone=encoder[0]
        return list(backbone.blocks)[-(6 if expanded else 2):]+[backbone.norm]
    count=3 if expanded else 2 if architecture=='efficientnet_v2_s' else 1
    modules=list(encoder.features)[-count:]
    if architecture=='swin_t':modules.append(encoder.norm)
    if architecture=='convnext_tiny':modules.append(encoder.classifier)
    return modules


def configure(model,architecture,strategy,epoch):
    for p in model.encoder.parameters():p.requires_grad_(strategy in ('full','discriminative','full_train_bn'))
    for p in model.head.parameters():p.requires_grad_(True)
    if strategy=='partial' or (strategy=='progressive' and epoch>=2):
        for module in stages(model,architecture,expanded=strategy=='progressive' and epoch>=5):
            for p in module.parameters():p.requires_grad_(True)
    # Main five isolate parameter/LR policies with inference normalization and no stochastic-depth noise.
    model.eval();model.head.train()
    if strategy=='full_train_bn':
        for layer in model.encoder.modules():
            if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.train()


@torch.inference_mode()
def predict(model,loader):
    model.eval();z=[];y=[];features=[]
    for x,t in loader:
        f=model.embed(x);z.append(model.head(f).numpy());features.append(f.numpy());y.append(t.numpy())
    return np.concatenate(z),np.concatenate(y),np.concatenate(features)


def run(architecture,epochs=8,per_class=10):
    protocol=json.loads((ROOT/'protocol.json').read_text());folder=ROOT/architecture
    records=protocol['records'];cache=normalize(np.load(folder/'features.npy')).astype('float32')
    train_ids=[i for label in range(10) for i in [j for j,r in enumerate(records) if r['partition']=='train' and r['label']==label][:per_class]]
    valid_ids=[i for label in range(10) for i in [j for j,r in enumerate(records) if r['partition']=='valid' and r['label']==label and r.get('development_role')=='select'][:10]]
    train_rows=[records[i] for i in train_ids];valid_rows=[records[i] for i in valid_ids]
    dataset=Images(train_rows);validation=torch.utils.data.DataLoader(Images(valid_rows),batch_size=8,shuffle=False)
    y=np.array([r['label'] for r in valid_rows]);x_cached=torch.from_numpy(cache[train_ids]);y_cached=torch.tensor([r['label'] for r in train_rows])
    v_cached=torch.from_numpy(cache[valid_ids])
    modes=STRATEGIES+(('full_train_bn',) if architecture=='efficientnet_v2_s' else ())
    summaries=[]
    for strategy in modes:
        out=ROOT/'adaptation'/f'{architecture}_{strategy}_seed42';out.mkdir(parents=True,exist_ok=True)
        configuration=dict(architecture=architecture,strategy=strategy,seed=42,epochs=epochs,training_images=len(train_ids),validation_images=len(valid_ids),
                           initial_encoder_sha256=sha(folder/'encoder.pt'),initial_head_sha256=sha(folder/'head_seed42/head.pt'),
                           protocol_sha256=sha(ROOT/'protocol.json'),head_lr=.0003,backbone_lr=.00003,early_discriminative_lr=.000003,
                           augmentation=False,main_five_bn_statistics='fixed',selection_role='known development select only')
        if (out/'configuration.json').exists():
            if json.loads((out/'configuration.json').read_text())!=configuration:raise ValueError('Adaptation configuration changed')
        else:atomic_json(out/'configuration.json',configuration)
        if (out/'report.json').exists():summaries.append(json.loads((out/'report.json').read_text()));continue
        torch.manual_seed(42);generator=torch.Generator().manual_seed(42)
        model=FeatureClassifier(architecture,False,protocol['dino_revision'])
        model.encoder.load_state_dict(torch.load(folder/'encoder.pt',map_location='cpu',weights_only=True))
        model.head.load_state_dict(torch.load(folder/'head_seed42/head.pt',map_location='cpu',weights_only=True))
        model.eval()
        with torch.no_grad():initial=model.head(v_cached).numpy()
        late={id(p) for module in stages(model,architecture) for p in module.parameters()}
        groups=[dict(params=list(model.head.parameters()),lr=.0003,name='head'),
                dict(params=[p for p in model.encoder.parameters() if id(p) in late],lr=.00003,name='late'),
                dict(params=[p for p in model.encoder.parameters() if id(p) not in late],lr=.000003 if strategy=='discriminative' else .00003,name='early')]
        optimizer=torch.optim.AdamW(groups,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
        history=[];best=-1.;first=0
        if (out/'last.pt').exists():
            state=torch.load(out/'last.pt',weights_only=True,map_location='cpu');model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);generator.set_state(state['generator'])
            torch.set_rng_state(state['torch_rng']);history=state['history'];best=state['best'];first=state['epoch']+1
        for epoch in range(first,epochs):
            started=time.monotonic();configure(model,architecture,strategy,epoch)
            learning_rates={g['name']:g['lr'] for g in optimizer.param_groups}
            permutation=torch.randperm(len(train_ids),generator=generator);total=0.;gradients={}
            if strategy=='frozen':batches=[(x_cached[ids],y_cached[ids]) for ids in permutation.split(8)]
            else:batches=torch.utils.data.DataLoader(torch.utils.data.Subset(dataset,permutation.tolist()),batch_size=8,shuffle=False)
            for batch,(x,t) in enumerate(batches):
                optimizer.zero_grad(set_to_none=True);z=model.head(x) if strategy=='frozen' else model(x)
                loss=nn.functional.cross_entropy(z,t,label_smoothing=.1)
                if not torch.isfinite(loss):raise ValueError('Nonfinite adaptation loss')
                loss.backward()
                if batch==0:
                    gradients={g['name']:float(sum(p.grad.detach().float().square().sum().item() for p in g['params'] if p.grad is not None)**.5) for g in optimizer.param_groups}
                optimizer.step();total+=loss.item()*len(t)
            scheduler.step();model.eval()
            if strategy=='frozen':
                with torch.no_grad():z=model.head(v_cached).numpy()
                embedding=cache[valid_ids]
            else:z,y,embedding=predict(model,validation)
            result=metrics(z,y,1.,np.ones(len(y)),0.)
            row=dict(epoch=epoch+1,train_loss=total/len(train_ids),selection_macro_f1=result['macro_f1'],selection_nll=result['nll'],
                     trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),learning_rates=learning_rates,
                     first_batch_gradient_norms=gradients,seconds=time.monotonic()-started)
            history.append(row)
            if result['macro_f1']>best:best=result['macro_f1'];atomic_save(model.state_dict(),out/'model.pt');np.savez_compressed(out/'selected_predictions.npz',logits=z,labels=y,features=embedding)
            atomic_json(out/'history.json',history)
            atomic_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),generator=generator.get_state(),
                             torch_rng=torch.get_rng_state(),history=history,best=best,epoch=epoch),out/'last.pt')
            print('Adaptation',architecture,strategy,row,flush=True)
        # Also handles interruption after the final epoch checkpoint but before report creation.
        model.eval()
        if strategy=='frozen':
            with torch.no_grad():z=model.head(v_cached).numpy()
            embedding=cache[valid_ids]
        else:z,y,embedding=predict(model,validation)
        result=metrics(z,y,1.,np.ones(len(y)),0.)
        np.savez_compressed(out/'predictions.npz',initial=initial,final=z,labels=y,sample_ids=np.array([r['sample_id'] for r in valid_rows]),
                            source_classes=np.array([r['source_class'] for r in valid_rows]),
                            image_sha256=np.array([r['sha256'] for r in valid_rows]),final_feature_cosine=np.sum(unit(embedding)*unit(cache[valid_ids]),axis=1))
        report=dict(**configuration,initial=metrics(initial,y,1.,np.ones(len(y)),0.),final=result,selected_macro_f1=best,
                    selected_model_sha256=sha(out/'model.pt'),last_state_sha256=sha(out/'last.pt'),history=history,
                    scope='One-seed, 100-image adaptation stress study initialized from a head trained on 5,993 images; not large-data backbone convergence or final architecture selection. Frozen encoder statistics/stochastic modules held in eval for the main five strategies.')
        atomic_json(out/'report.json',report);summaries.append(report)
    atomic_json(ROOT/'adaptation'/f'{architecture}_summary.json',summaries)


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--epochs',type=int,default=8);p.add_argument('--per-class',type=int,default=10);a=p.parse_args()
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());torch.set_num_threads(4)
    for architecture in ARCHITECTURES:
        if a.wait:
            while not (ROOT/architecture/'heads_summary.json').exists():time.sleep(5)
        run(architecture,a.epochs,a.per_class)


if __name__=='__main__':main()
