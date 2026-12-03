"""Verify/publish actual exploratory rank fits and paired development-only intervals."""
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from research.phase4.common import ROOT,PUBLIC,read,write,arrays,sha
from research.phase4.analyze import table,scalar
from research.phase4.metrics import evaluate
from research.phase2.analyze import grouped_samples,f1,interval


def run():
    rows=[];bundle={};weights=[];initial=torch.load('runs/phase2_v1/dinov2_vits14/encoder.pt',weights_only=True,map_location='cpu')
    for rank in (2,4,8):
        bundle[rank]=[]
        for seed in (42,43,44):
            folder=ROOT/'rank_ablation'/f'rank{rank}_seed{seed}' if rank!=4 else ROOT/'adaptation'/f'lora_seed{seed}'
            while not (folder/'report.json').exists():time.sleep(5)
            report=read(folder/'report.json');a=arrays(folder/'audit_predictions.npz');bundle[rank].append(a);target=PUBLIC/'rank_ablation'/f'rank{rank}_seed{seed}';target.mkdir(exist_ok=True,parents=True)
            for file in ('report.json','audit_predictions.npz','history.json'):shutil.copy2(folder/file,target/file)
            if rank!=4:
                for name in ('selected','last'):
                    source=folder/(name+'.pt');state=torch.load(source,weights_only=True,map_location='cpu');state=state['model'] if name=='last' else state
                    learned={k:v.numpy() for k,v in state.items() if k.startswith('head.') or 'lora_a' in k or 'lora_b' in k};np.savez_compressed(target/(name+'_trainable_weights.npz'),**learned)
                    for k,v in state.items():
                        if not k.startswith('encoder.') or 'lora_' in k:continue
                        base=k.removeprefix('encoder.').replace('.base.','.')
                        if base in initial and not torch.equal(v,initial[base]):raise ValueError('Frozen base changed in exploratory rank fit')
                    weights.append(dict(path=source.as_posix(),sha256=sha(source),bytes=source.stat().st_size))
            metric=evaluate(a['logits'],a['labels'],np.ones(len(a['labels'])),0.)
            rows.append(dict(experiment='phase4_exploratory_rank_ablation',dataset='phase2_known_development_audit380',architecture='dinov2_vits14',seed=seed,rank=rank,alpha=2*rank,method='lora_rank'+str(rank),temperature=1.,cutoff=0.,
                trainable_parameters=3850+3072*rank,existing_control_reused=rank==4,evaluation_scope='Exploratory development-only after confirmation inspection; no new confirmation or promotion',evidence=(target/'audit_predictions.npz').as_posix(),configuration=(PUBLIC/'rank_ablation/protocol.json').as_posix(),**scalar(metric)))
    target=PUBLIC/'rank_ablation'
    for file in ('protocol.json','seal.json'):shutil.copy2(ROOT/'rank_ablation'/file,target/file)
    table(PUBLIC/'rank_ablation_results.csv',rows);rng=np.random.default_rng(20261225);samples={rank:[] for rank in bundle};ref=bundle[4][0]
    for _ in range(2000):
        ids=grouped_samples(ref['source_classes'],rng)
        for rank,aa in bundle.items():samples[rank].append(np.mean([f1(a['labels'][ids],a['logits'][ids].argmax(1)) for a in aa]))
    results=[];base=np.mean([f1(a['labels'],a['logits'].argmax(1)) for a in bundle[4]])
    for rank,aa in bundle.items():
        values=[f1(a['labels'],a['logits'].argmax(1)) for a in aa];mean=float(np.mean(values));results.append(dict(rank=rank,mean_macro_f1=mean,seed_sd=float(np.std(values,ddof=1)),seed_values=values,
            difference_vs_rank4=interval(np.asarray(samples[rank])-np.asarray(samples[4]),mean-base),scope='Three optimization seeds; class-stratified paired image intervals, inspected development only; rank4 reused, not retrained.'))
    write(PUBLIC/'rank_ablation_statistics.json',dict(results=results,checkpoints=weights,actual_additional_fits=6,rank4_control_fits_reused=3));print('Six actual exploratory rank fits verified',flush=True)


if __name__=='__main__':run()
