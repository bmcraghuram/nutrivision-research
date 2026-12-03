"""Independent 100-epoch linear probes and controlled rejection-score comparisons."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from research.phase2.common import ROOT, ARCHITECTURES, normalize
from research.phase2.rejection import METHODS, fit_geometry, geometry_scores, classifier_scores, threshold, metrics
from research.fresh_benchmark.benchmark import fit_temperature, sha
from .io import atomic_json, atomic_save, read_json


def train(architecture):
    protocol=json.loads((ROOT/'protocol.json').read_text());folder=ROOT/architecture
    cache=read_json(folder/'cache.json')
    if not cache['complete'] or sha(folder/'features.npy')!=cache['features_sha256']:raise ValueError('Incomplete/changed feature cache')
    records=protocol['records'];features=np.load(folder/'features.npy',allow_pickle=False)
    features=normalize(features).astype('float32');y=np.array([r['label'] for r in records])
    masks={name:np.array([r['partition']==name for r in records]) for name in ('train','valid','calibration','ood_dev')}
    cal=masks['calibration'];training=masks['train']
    select=np.array([r.get('development_role')=='select' for r in records])
    audit=np.array([r.get('development_role')=='audit' for r in records])
    valid_select=select&masks['valid'];evaluation=select|audit|cal
    indices=np.flatnonzero(evaluation)
    geom_path=folder/'geometry.npz'
    if not geom_path.exists():np.savez_compressed(geom_path,**fit_geometry(features[training],y[training]))
    with np.load(geom_path,allow_pickle=False) as data:geometry={k:data[k] for k in data.files}
    geometry_path=folder/'geometry_scores.npz'
    if geometry_path.exists():
        with np.load(geometry_path,allow_pickle=False) as data:geo={k:data[k] for k in data.files}
    else:
        geo=geometry_scores(features[evaluation],geometry);np.savez_compressed(geometry_path,**geo)
    x=torch.from_numpy(features[training]);t=torch.from_numpy(y[training])
    v=torch.from_numpy(features[valid_select]);vy=y[valid_select]
    reports=[]
    for seed in protocol['seeds']:
        out=folder/f'head_seed{seed}';out.mkdir(exist_ok=True)
        if (out/'report.json').exists():
            existing=json.loads((out/'report.json').read_text())
            if sha(out/'head.pt')!=existing['head_sha256']:raise ValueError('Changed completed head')
            reports.append(existing);continue
        torch.manual_seed(seed);generator=torch.Generator().manual_seed(seed)
        head=nn.Linear(features.shape[1],10);optimizer=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=100)
        history=[];best=-1.;first=0
        if (out/'last.pt').exists():
            state=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
            if state['cache_sha256']!=cache['features_sha256']:raise ValueError('Resume cache changed')
            head.load_state_dict(state['head']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
            generator.set_state(state['generator']);torch.set_rng_state(state['torch_rng'])
            first=state['epoch']+1;history=state['history'];best=state['best']
        for epoch in range(first,100):
            head.train();permutation=torch.randperm(len(x),generator=generator);total=0.
            for start in range(0,len(x),256):
                ids=permutation[start:start+256];optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(head(x[ids]),t[ids],label_smoothing=.1)
                if not torch.isfinite(loss):raise ValueError('Nonfinite cached-head loss')
                loss.backward();optimizer.step();total+=loss.item()*len(ids)
            scheduler.step();head.eval()
            with torch.no_grad():z=head(v).numpy()
            score=float(f1_score(vy,z.argmax(1),labels=range(10),average='macro',zero_division=0))
            history.append(dict(epoch=epoch+1,train_loss=total/len(x),selection_macro_f1=score,training_images=len(x)))
            if score>best:best=score;atomic_save(head.state_dict(),out/'head.pt')
            atomic_json(out/'history.json',history)
            atomic_save(dict(head=head.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),generator=generator.get_state(),
                             torch_rng=torch.get_rng_state(),epoch=epoch,best=best,history=history,cache_sha256=cache['features_sha256']),out/'last.pt')
            if (epoch+1)%20==0:print(architecture,seed,'head epoch',epoch+1,'selection F1',round(score,4),flush=True)
        head.load_state_dict(torch.load(out/'head.pt',weights_only=True));head.eval()
        with torch.inference_mode():logits=head(torch.from_numpy(features[evaluation])).numpy().astype('float64')
        local_cal=cal[evaluation];local_select=select[evaluation];local_audit=audit[evaluation]
        temperature=fit_temperature(logits[local_cal],y[evaluation][local_cal])
        scores={**classifier_scores(logits,temperature),**geo};results={};thresholds={}
        for method in METHODS:
            cutoff=threshold(scores[method][local_cal]);thresholds[method]=cutoff
            results[method]={role:metrics(logits[take],y[evaluation][take],temperature,scores[method][take],cutoff)
                             for role,take in [('select',local_select),('audit',local_audit)]}
        # Audit predictions are saved but not used by the selector; report separately.
        np.savez_compressed(out/'predictions.npz',logits=logits,labels=y[evaluation],indices=indices,
                            sample_ids=np.array([records[i]['sample_id'] for i in indices]),
                            source_classes=np.array([records[i]['source_class'] for i in indices]),
                            image_sha256=np.array([records[i]['sha256'] for i in indices]),
                            role=np.array(['calibration' if local_cal[j] else 'select' if local_select[j] else 'audit' for j in range(len(indices))]),
                            **scores)
        np.savez_compressed(out/'linear_head.npz',weight=head.weight.detach().numpy(),bias=head.bias.detach().numpy())
        report=dict(architecture=architecture,seed=seed,temperature=temperature,thresholds=thresholds,results=results,
                    head_sha256=sha(out/'head.pt'),encoder_sha256=cache['encoder_sha256'],cache_sha256=cache['features_sha256'],
                    geometry_sha256=sha(geom_path),history=history,scope='100-epoch fixed-encoder linear probe; not full fine-tuning')
        atomic_json(out/'report.json',report);reports.append(report)
    atomic_json(folder/'heads_summary.json',reports)


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args();torch.set_num_threads(4)
    for architecture in ARCHITECTURES:
        if a.wait:
            print('Waiting for cache',architecture,flush=True)
            while not (ROOT/architecture/'cache.json').exists() or not read_json(ROOT/architecture/'cache.json').get('complete'):
                time.sleep(5)
        train(architecture)


if __name__=='__main__':main()
