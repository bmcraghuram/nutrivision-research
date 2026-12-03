"""Reconstruct the published frozen candidate from official weights and compact head.

No Food-101 images, feature extraction or optimization are required. A new binary
serialization may have a different file hash; tensor identity and source lineage
are verified, and the new deployment records its own model/policy hashes.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import numpy as np
from research.phase2.analyze import load


def reconstruct(bundle,output):
    import torch
    from research.phase2.common import FeatureClassifier
    from research.phase2.io import atomic_json,atomic_save,replace_with_retry
    from research.fresh_benchmark.benchmark import sha
    from nutrivision.feature_inference import encoder_digest,FeatureModelService
    bundle=Path(bundle);output=Path(output)
    if output.exists():raise ValueError('Use a new reconstruction directory; existing artifacts are preserved')
    metadata=load(bundle/'deployment.json');lineage=load(bundle/'reconstruction.json')
    if sha(bundle/'deployment.json')!=lineage['source_deployment_sha256'] or sha(bundle/'linear_head.npz')!=lineage['linear_head_sha256'] or sha(bundle/'geometry.npz')!=metadata['geometry_sha256']:raise ValueError('Published reconstruction bundle changed')
    if metadata['stage']!='development_candidate' or metadata['final_test_evaluated']:raise ValueError('Unexpected reconstruction scope')
    if 'TORCH_HOME' not in os.environ and Path('data/pretrained').is_dir():os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve())
    model=FeatureClassifier(metadata['architecture'],True,metadata['dino_revision'])
    if encoder_digest(model)!=metadata['encoder_tensor_sha256']:raise ValueError('Official encoder tensors do not match the published candidate')
    with np.load(bundle/'linear_head.npz',allow_pickle=False) as data:
        if data['weight'].shape!=tuple(model.head.weight.shape) or data['bias'].shape!=tuple(model.head.bias.shape):raise ValueError('Head dimensions changed')
        if not np.isfinite(data['weight']).all() or not np.isfinite(data['bias']).all():raise ValueError('Nonfinite head weights')
        model.head.load_state_dict(dict(weight=torch.from_numpy(data['weight'].copy()),bias=torch.from_numpy(data['bias'].copy())))
    staging=output.with_name(output.name+'.building');staging.mkdir(parents=True,exist_ok=True)
    atomic_save(model.state_dict(),staging/'model.pt');shutil.copy2(bundle/'geometry.npz',staging/'geometry.npz')
    atomic_json(staging/'deployment.json',{**metadata,'model_sha256':sha(staging/'model.pt'),
                                         'reconstruction_source_model_sha256':metadata['model_sha256'],
                                         'reconstruction_source_deployment_sha256':lineage['source_deployment_sha256'],
                                         'reconstruction_linear_head_sha256':lineage['linear_head_sha256']})
    shutil.copy2(bundle/'provenance.json',staging/'provenance.json')
    service=FeatureModelService(staging);service.load()
    if not service.status()['ready']:raise ValueError('Reconstructed deployment failed its load contract')
    replace_with_retry(staging,output);print('Reconstructed published development candidate',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,default=Path('research/results/phase2_v1/candidate'));p.add_argument('--output',type=Path,required=True);args=p.parse_args();reconstruct(args.bundle,args.output)
