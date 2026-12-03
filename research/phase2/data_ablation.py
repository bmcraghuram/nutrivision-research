"""Nested training-size ablation: fixed encoders/recipe, three fresh heads per size.

Starts only after the primary candidate is frozen. No ablation model can replace it.
"""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from research.phase2.common import ROOT, ARCHITECTURES, normalize
from research.phase2.io import atomic_json, atomic_save
from research.phase2.rejection import metrics, classifier_scores, threshold
from research.fresh_benchmark.benchmark import fit_temperature, sha


def run():
    torch.set_num_threads(4);protocol=json.loads((ROOT/'protocol.json').read_text());records=protocol['records']
    y=np.array([r['label'] for r in records]);training=np.array([r['partition']=='train' for r in records]);cal=np.array([r['partition']=='calibration' for r in records])
    select=np.array([r.get('development_role')=='select' for r in records]);audit=np.array([r.get('development_role')=='audit' for r in records]);evaluation=cal|select|audit
    roles=np.array(['calibration' if c else 'select' if s else 'audit' for c,s in zip(cal[evaluation],select[evaluation])])
    subsets={};rng=np.random.default_rng(20261208)
    shuffled={label:rng.permutation(np.flatnonzero(training&(y==label))) for label in range(10)}
    for per_class in (10,50,150):subsets[per_class*10]=np.sort(np.concatenate([shuffled[label][:per_class] for label in range(10)]))
    summary=[]
    for architecture in ARCHITECTURES:
        folder=ROOT/architecture;cache_info=json.loads((folder/'cache.json').read_text());features=normalize(np.load(folder/'features.npy')).astype('float32')
        for count,indices in subsets.items():
            for seed in protocol['seeds']:
                out=ROOT/'data_ablation'/f'{architecture}_n{count}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
                configuration=dict(architecture=architecture,seed=seed,training_images=count,epochs=100,
                                   cache_sha256=cache_info['features_sha256'],subset_ids=[records[i]['sample_id'] for i in indices],
                                   lr=.003,weight_decay=.01,label_smoothing=.1,batch_size=256,torch_threads=4,selection_frozen_sha256=sha(ROOT/'selection.json'))
                if (out/'configuration.json').exists() and json.loads((out/'configuration.json').read_text())!=configuration:raise ValueError('Ablation configuration changed')
                atomic_json(out/'configuration.json',configuration)
                if (out/'report.json').exists():summary.append(json.loads((out/'report.json').read_text()));continue
                torch.manual_seed(seed);generator=torch.Generator().manual_seed(seed)
                head=nn.Linear(features.shape[1],10);optimizer=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01)
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=100)
                x=torch.from_numpy(features[indices]);t=torch.from_numpy(y[indices]);v=torch.from_numpy(features[select&(y>=0)]);vy=y[select&(y>=0)]
                history=[];first=0;best=-1.
                if (out/'last.pt').exists():
                    state=torch.load(out/'last.pt',map_location='cpu',weights_only=True);head.load_state_dict(state['head']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
                    generator.set_state(state['generator']);torch.set_rng_state(state['torch_rng']);history=state['history'];first=state['epoch']+1;best=state['best']
                for epoch in range(first,100):
                    head.train();permutation=torch.randperm(len(x),generator=generator);total=0.
                    for ids in permutation.split(256):
                        optimizer.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(head(x[ids]),t[ids],label_smoothing=.1)
                        if not torch.isfinite(loss):raise ValueError('Nonfinite data ablation loss')
                        loss.backward();optimizer.step();total+=loss.item()*len(ids)
                    scheduler.step();head.eval()
                    with torch.no_grad():z=head(v).numpy()
                    score=metrics(z,vy,1.,np.ones(len(z)),0.)['macro_f1']
                    history.append(dict(epoch=epoch+1,train_loss=total/len(x),selection_macro_f1=score))
                    if score>best:best=score;atomic_save(head.state_dict(),out/'head.pt')
                    atomic_save(dict(head=head.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),generator=generator.get_state(),torch_rng=torch.get_rng_state(),history=history,epoch=epoch,best=best),out/'last.pt')
                    atomic_json(out/'history.json',history)
                head.load_state_dict(torch.load(out/'head.pt',weights_only=True));head.eval()
                with torch.no_grad():logits=head(torch.from_numpy(features[evaluation])).numpy().astype(float)
                local_cal=cal[evaluation];temperature=fit_temperature(logits[local_cal],y[evaluation][local_cal]);score=classifier_scores(logits,temperature)['confidence'];cutoff=threshold(score[local_cal])
                results={role:metrics(logits[roles==role],y[evaluation][roles==role],temperature,score[roles==role],cutoff) for role in ('select','audit')}
                np.savez_compressed(out/'predictions.npz',logits=logits,labels=y[evaluation],role=roles,sample_ids=np.array([r['sample_id'] for i,r in enumerate(records) if evaluation[i]]),confidence=score)
                result=dict(**configuration,temperature=temperature,threshold=cutoff,results=results,head_sha256=sha(out/'head.pt'),
                            scope='Secondary nested-data ablation, equal epochs and recipe, unequal optimization steps; no primary candidate reselection.')
                atomic_json(out/'report.json',result);summary.append(result)
                print('Data ablation',architecture,count,seed,'selection F1',round(results['select']['macro_f1'],4),flush=True)
    atomic_json(ROOT/'data_ablation/summary.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    if args.wait:
        while not (ROOT/'selection.json').exists():time.sleep(5)
    if not (ROOT/'selection.json').exists():raise ValueError('Freeze the primary candidate first')
    run()
