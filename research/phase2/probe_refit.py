"""Post-selection ridge readout recovery on archived pilot feature extractors.

Refitting can test linear accessibility; it cannot prove information destruction.
The frozen reference is shared across the three fine-tuning seeds.
"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torchvision.datasets import Food101
from research.phase2.common import ROOT, Images, DIMENSIONS
from research.phase2.io import atomic_json
from research.phase2.rejection import unit
from research.phase2.analyze import f1
from research.fresh_benchmark.benchmark import make_model,sha,KNOWN


def ridge(features,labels,regularization=.01):
    x=np.asarray(features,dtype=np.float64);targets=np.eye(10)[labels]
    center=x.mean(0);target_mean=targets.mean(0);centered=x-center
    dual=np.linalg.solve(centered@centered.T+regularization*np.eye(len(x)),targets-target_mean)
    weight=centered.T@dual;bias=target_mean-center@weight
    return weight,bias


def run():
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());torch.set_num_threads(4)
    frozen_selection=sha(ROOT/'selection.json');protocol=json.loads(Path('runs/cpu_pilot_v1/protocol.json').read_text())
    audit=json.loads(Path('runs/cpu_pilot_v1/dataset_validation.json').read_text());hashes={r['id']:r['sha256'] for r in audit['images_manifest']}
    base=Food101('data',split='train');records=[]
    for role in ('train','valid'):
        for index in protocol['split'][role]:
            identifier=base._image_files[index].relative_to(base._images_folder).as_posix();label=KNOWN.index(base.classes[base._labels[index]])
            records.append(dict(sample_id=identifier,sha256=hashes[identifier[:-4]],label=label,role=role))
    training=np.array([r['role']=='train' for r in records]);labels=np.array([r['label'] for r in records]);summary=[]
    for architecture in ('efficientnet_v2_s','dinov2_vits14'):
        model,head=make_model(architecture,False,protocol['args']['dino_revision'])
        conditions=[('frozen',42,'model.pt')]+[(f'fine_seed{seed}',seed,'last.pt') for seed in (42,43,44)]
        for condition,seed,name in conditions:
            source=Path('runs/cpu_pilot_v1')/f'{architecture}_seed{seed}'/name
            folder=ROOT/'probe_refit'/f'{architecture}_{condition}';folder.mkdir(parents=True,exist_ok=True)
            configuration=dict(architecture=architecture,condition=condition,source_sha256=sha(source),selection_sha256=frozen_selection,
                               training_images=int(training.sum()),validation_images=int((~training).sum()),ridge_lambda=.01,
                               normalization='unit features; training-only feature/one-hot centering',preprocessing='EXIF RGB resize256 center224 ImageNet')
            if (folder/'configuration.json').exists() and json.loads((folder/'configuration.json').read_text())!=configuration:raise ValueError('Readout configuration changed')
            atomic_json(folder/'configuration.json',configuration)
            if (folder/'report.json').exists():summary.append(json.loads((folder/'report.json').read_text()));continue
            state=torch.load(source,map_location='cpu',weights_only=name=='model.pt')
            model.load_state_dict(state if name=='model.pt' else state['model']);model.eval();del state
            status=json.loads((folder/'cache.json').read_text()) if (folder/'cache.json').exists() else dict(completed_rows=0)
            start=status['completed_rows'];path=folder/'features.npy'
            if start and not path.exists():raise ValueError('Readout cache missing')
            features=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float32',shape=(len(records),DIMENSIONS[architecture]))
            captured=[];hook=head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().numpy()))
            try:
                with torch.inference_mode():
                    for images,_ in torch.utils.data.DataLoader(Images(records[start:]),batch_size=16,shuffle=False):
                        captured.clear();model(images);value=captured[0]
                        if not np.isfinite(value).all():raise ValueError('Nonfinite readout features')
                        features[start:start+len(value)]=value;features.flush();start+=len(value)
                        atomic_json(folder/'cache.json',dict(completed_rows=start,source_sha256=configuration['source_sha256']))
            finally:hook.remove()
            x=unit(features);weight,bias=ridge(x[training],labels[training]);logits=x[~training]@weight+bias;prediction=logits.argmax(1)
            np.savez_compressed(folder/'evidence.npz',features=x,labels=labels,training=training,weight=weight,bias=bias,logits_validation=logits,
                                sample_ids=np.array([r['sample_id'] for r in records]),source_classes=np.array([KNOWN[r['label']] for r in records]),
                                image_sha256=np.array([r['sha256'] for r in records]))
            result=dict(**configuration,macro_f1=f1(labels[~training],prediction),accuracy=float((labels[~training]==prediction).mean()),
                        raw_cache_sha256=sha(path),evidence_sha256=sha(folder/'evidence.npz'),
                        scope='Fixed post hoc ridge readout on 100 original training/100 inspected validation images. Not a new benchmark, probability model, or candidate for primary selection.')
            atomic_json(folder/'report.json',result);summary.append(result)
            print('Readout refit',architecture,condition,'macro-F1',round(result['macro_f1'],4),flush=True)
    if sha(ROOT/'selection.json')!=frozen_selection:raise ValueError('Selection changed during readout refit')
    atomic_json(ROOT/'probe_refit/summary.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    if args.wait:
        while not (ROOT/'selection.json').exists():time.sleep(5)
    if not (ROOT/'selection.json').exists():raise ValueError('Freeze primary selection before inspecting additional pilot readouts')
    run()
