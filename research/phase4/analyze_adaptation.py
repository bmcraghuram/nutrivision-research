"""Verify frozen-prefix validity, weights and same-image multi-seed comparisons."""
from pathlib import Path
import shutil
import time
import numpy as np
from research.phase4.common import ROOT,PUBLIC,read,write,sha,arrays
from research.phase4.metrics import evaluate
from research.phase4.analyze import table,scalar
from research.phase2.analyze import grouped_samples,f1,interval


def run():
    import torch
    plan=read(ROOT/'protocol.json')['adaptation'];root=ROOT/'adaptation';reports={};rows=[];checks=[];weights=[];epochrows=[]
    initial=torch.load('runs/phase2_v1/dinov2_vits14/encoder.pt',weights_only=True,map_location='cpu');initial={'encoder.'+k:v for k,v in initial.items()}
    for method in plan['methods']:
        reports[method]=[]
        for seed in plan['seeds']:
            folder=root/f'{method}_seed{seed}'
            while not (folder/'report.json').exists():time.sleep(5)
            r=read(folder/'report.json');a=arrays(folder/'audit_predictions.npz');metric=evaluate(a['logits'],a['labels'],np.ones(len(a['labels'])),0.,1.);target=PUBLIC/'adaptation'/folder.name;target.mkdir(exist_ok=True,parents=True)
            for file in ('report.json','configuration.json','history.json','audit_predictions.npz','selected_select.npz'):shutil.copy2(folder/file,target/file)
            for file in ('selected.pt','last.pt'):weights.append(dict(path=(folder/file).as_posix(),bytes=(folder/file).stat().st_size,sha256=sha(folder/file)))
            selected=torch.load(folder/'selected.pt',weights_only=True,map_location='cpu');last=torch.load(folder/'last.pt',weights_only=True,map_location='cpu')
            if last['epoch']!=7 or len(last['history'])!=8 or any(k not in last for k in ('optimizer','scheduler','rng','generator')):raise ValueError('Incomplete resumable adaptation state')
            verified=0
            for key,value in selected.items():
                normalized=key.replace('.base.','.')
                if normalized not in initial:continue
                if method in ('frozen','lora','adapter'):frozen=True
                elif method in ('partial','progressive'):
                    prefix=10 if method=='partial' else 6
                    frozen=not ('.norm.' in normalized and '.blocks.' not in normalized) and not any(f'.blocks.{j}.' in normalized for j in range(prefix,12))
                else:frozen=False
                if frozen:
                    if not torch.equal(value,initial[normalized]):raise ValueError('Cached prefix parameter changed: '+folder.name+' '+key)
                    verified+=1
            checks.append(dict(method=method,seed=seed,unchanged_frozen_tensors_verified=verified,recovery_epoch=8,optimizer_states=len(last['optimizer']['state'])))
            if method in ('lora','adapter','frozen'):
                for state_name,state in [('selected',selected),('last',last['model'])]:
                    learned={k:v.numpy() for k,v in state.items() if k.startswith('head.') or 'lora_a' in k or 'lora_b' in k or 'adapter_down' in k or 'adapter_up' in k}
                    np.savez_compressed(target/(state_name+'_trainable_weights.npz'),**learned)
            rows.append(dict(experiment='phase4_warm_start_adaptation',dataset='phase2_known_development_audit380',architecture='dinov2_vits14',seed=seed,initial_head_seed=42,method=method,training_images=250,selection_images=150,epochs=8,
                evaluation_scope='Previously inspected development audit, raw probabilities; not calibrated deployment or independent confirmation',evidence=(target/'audit_predictions.npz').as_posix(),configuration=(target/'configuration.json').as_posix(),epoch_seconds=sum(h['seconds'] for h in r['history']),**scalar(metric)))
            epochrows.extend(dict(method=method,seed=seed,**h) for h in r['history']);reports[method].append(a)
            del selected,last
    summaries=[];reference=reports['frozen'][0];groups=reference['source_classes'];rng=np.random.default_rng(20261222);samples={m:[] for m in plan['methods']}
    for _ in range(2000):
        ids=grouped_samples(groups,rng)
        for method in plan['methods']:samples[method].append(np.mean([f1(a['labels'][ids],a['logits'][ids].argmax(1)) for a in reports[method]]))
    for method in plan['methods']:
        fs=[f1(a['labels'],a['logits'].argmax(1)) for a in reports[method]];baseline=np.mean([f1(a['labels'],a['logits'].argmax(1)) for a in reports['frozen']]);mean=float(np.mean(fs))
        summaries.append(dict(method=method,optimization_seeds=plan['seeds'],mean_audit_macro_f1=mean,seed_standard_deviation=float(np.std(fs,ddof=1)),seed_values=fs,
            paired_image_interval=interval(samples[method],mean),paired_difference_vs_frozen=interval(np.asarray(samples[method])-np.asarray(samples['frozen']),mean-baseline),
            scope='Paired image resampling with all three optimization seeds kept together; no pseudo-replication. Shared pretrained encoder/head initialization; seeds change ordering/PEFT init, not pretraining.'))
    table(PUBLIC/'adaptation_results.csv',rows);table(PUBLIC/'adaptation_epochs.csv',epochrows);write(PUBLIC/'adaptation_statistics.json',summaries);write(PUBLIC/'checkpoint_registry.json',dict(checkpoints=weights,storage='Large full selected and last optimizer/RNG checkpoints remain local/ignored; require separate backup. Compact frozen/LoRA/adapter learned weights are committed.'))
    write(PUBLIC/'adaptation_validation.json',dict(status='passed',checks=checks,cache_validation=read(root/'cache_validation.json'),interruption='Controlled interruption after partial-seed42 epoch3, resumed at epoch4 after fixing full-backbone batching before that comparator started. Not a bitwise uninterrupted-control comparison.'))
    for file in ('records.json','cache_validation.json'):
        target=PUBLIC/'adaptation'/file;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(root/file,target)
    print('All18 actual adaptation runs and frozen-prefix invariants verified',flush=True)


if __name__=='__main__':run()
