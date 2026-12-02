"""Matched CPU training ablations, reusing a verified full-dataset audit.

Rehash every selected source image and all official metadata before reusing the
baseline split. No full-dataset image decoding is repeated; no test scoring occurs.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import torch
from torchvision.datasets import Food101
from benchmark import train_one, atomic_json, sha


def main():
    original=Path('runs/cpu_pilot_v1')
    protocol=json.loads((original/'protocol.json').read_text())
    if not (original/'development_summary.json').exists():raise RuntimeError('Complete the baseline pilot first')
    audit=original/'dataset_validation.json'
    if sha(audit)!=protocol['dataset_validation_sha256']:raise ValueError('Baseline audit changed')
    for filename,digest in protocol['source_sha256'].items():
        if sha(Path(__file__).with_name(filename))!=digest:raise ValueError('Training/validation source changed since baseline')
    snapshot=Path('research/results/cpu_pilot/dataset_metadata_sha256.json')
    metadata=json.loads(snapshot.read_text())['files']
    for filename,digest in metadata.items():
        if sha(Path('data/food-101/meta')/filename)!=digest:raise ValueError('Official metadata changed')
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());torch.set_num_threads(4)
    base=Food101(protocol['args']['data'],split='train');test=Food101(protocol['args']['data'],split='test')
    validation=json.loads(audit.read_text());lookup={r['id']:r['sha256'] for r in validation['images_manifest']}
    selected=[(base,i) for indices in protocol['split'].values() for i in indices]+[(test,i) for i in protocol['test_ids']]
    for ds,index in selected:
        path=ds._image_files[index];identifier=path.relative_to(ds._images_folder).with_suffix('').as_posix()
        if sha(path)!=lookup[identifier]:raise ValueError('Selected image changed')
    print('Reverified selected image bytes and official metadata against the completed baseline audit.',flush=True)
    for name,noaug,smoothing in [('noaug',True,.1),('nols',False,0.)]:
        root=Path(f'runs/cpu_pilot_{name}_v1');args=copy.deepcopy(protocol['args'])
        args.update(output=str(root),architectures=['efficientnet_v2_s'],no_augmentation=noaug,label_smoothing=smoothing,resume=root.exists())
        root.mkdir(parents=True,exist_ok=args['resume'])
        if (root/'protocol.json').exists():
            prior=json.loads((root/'protocol.json').read_text())['args']
            if {k:v for k,v in prior.items() if k!='resume'}!={k:v for k,v in args.items() if k!='resume'}:raise ValueError('Ablation resume arguments changed')
        else:
            meta=copy.deepcopy(protocol);meta['args']=args
            meta['cached_validation']=dict(source=audit.as_posix(),sha256=sha(audit),rehashed_selected_images=len(selected),metadata_snapshot_sha256=sha(snapshot))
            shutil.copy2(audit,root/'dataset_validation.json');atomic_json(root/'protocol.json',meta)
        reports=[train_one(SimpleNamespace(**args),'efficientnet_v2_s',seed,base,protocol['split'],test) for seed in args['seeds']]
        atomic_json(root/'development_summary.json',reports)
        print('Completed development ablation:',name,flush=True)


if __name__=='__main__':main()
