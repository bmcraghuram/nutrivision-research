"""Verify split boundaries, official frozen weights and saved head predictions."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from research.phase2.common import ROOT, ARCHITECTURES, normalize, encoder
from research.phase2.io import atomic_json
from research.fresh_benchmark.benchmark import sha


def verify():
    torch.set_num_threads(2);os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve())
    protocol=json.loads((ROOT/'protocol.json').read_text());records=protocol['records'];selection=json.loads((ROOT/'selection.json').read_text())
    if sha(ROOT/'protocol.json')!=selection['protocol_sha256'] or protocol['test_predictions_allowed']:raise ValueError('Protocol changed or test enabled')
    train_ids=set(Path('data/food-101/meta/train.txt').read_text().splitlines());test_ids=set(Path('data/food-101/meta/test.txt').read_text().splitlines())
    if len({r['sample_id'] for r in records})!=len(records):raise ValueError('Repeated source image')
    if any(r['sample_id'][:-4] not in train_ids or r['sample_id'][:-4] in test_ids for r in records):raise ValueError('Non-training-source development image')
    by_hash={}
    for r in records:
        role=r['partition'];previous=by_hash.setdefault(r['sha256'],role)
        if previous!=role:raise ValueError('Byte overlap across partitions')
        if role in ('train','calibration') and r['label']<0:raise ValueError('Unfamiliar fitting data')
    checks=[];training=np.array([r['partition']=='train' for r in records])
    for architecture in ARCHITECTURES:
        folder=ROOT/architecture;cache=json.loads((folder/'cache.json').read_text())
        if not cache['complete'] or sha(folder/'features.npy')!=cache['features_sha256'] or sha(folder/'encoder.pt')!=cache['encoder_sha256']:raise ValueError('Cache or encoder changed')
        expected=encoder(architecture,True,protocol['dino_revision']).state_dict();actual=torch.load(folder/'encoder.pt',weights_only=True,map_location='cpu')
        if expected.keys()!=actual.keys() or any(not torch.equal(expected[k],actual[k]) for k in expected):raise ValueError('Frozen encoder differs from official initialization')
        del expected,actual
        features=normalize(np.load(folder/'features.npy')).astype('float32')
        with np.load(folder/'geometry.npz',allow_pickle=False) as geometry:
            # Reference bank must contain exactly the training-only unit features.
            ref=normalize(features[training]).astype('float32');np.testing.assert_array_equal(geometry['references'],ref)
        for seed in protocol['seeds']:
            out=folder/f'head_seed{seed}';report=json.loads((out/'report.json').read_text())
            state=torch.load(out/'head.pt',weights_only=True,map_location='cpu')
            if sha(out/'head.pt')!=report['head_sha256']:raise ValueError('Head weights changed')
            with np.load(out/'predictions.npz',allow_pickle=False) as saved:
                ids=saved['indices'];z=features[ids]@state['weight'].numpy().T+state['bias'].numpy()
                np.testing.assert_allclose(z,saved['logits'],rtol=3e-5,atol=5e-6)
                if not np.array_equal(saved['sample_ids'],[records[i]['sample_id'] for i in ids]):raise ValueError('Prediction lineage mismatch')
            checks.append(dict(architecture=architecture,seed=seed,official_encoder_equal=True,predictions_recomputed=True,training_only_geometry=True))
    result=dict(status='passed',test_pixels_read=False,all_development_images_official_train=True,records=len(records),checks=checks)
    atomic_json(ROOT/'evidence_verification.json',result);print('Evidence/official encoder verification passed',flush=True)


if __name__=='__main__':verify()
