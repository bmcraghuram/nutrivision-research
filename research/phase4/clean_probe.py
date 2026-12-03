"""Run from outside the checkout with the fresh environment's installed wheel."""
import argparse
from pathlib import Path
import sys
import time
import os
import json
from unittest.mock import patch
import numpy as np
import torch
from research.phase3.common import read,write,sha
from research.phase2.analyze import probabilities


def run(root,output):
    import nutrivision
    from nutrivision.feature_inference import FeatureModelService
    from nutrivision.core import read_image
    from research.phase2.reconstruct import reconstruct
    root=Path(root);output=Path(output);torch.set_num_threads(2)
    if 'site-packages' not in str(Path(nutrivision.__file__)):raise ValueError('Probe imported checkout instead of installed wheel')
    started=time.monotonic();bundle=root/'research/results/phase2_v1/candidate';candidate=output.parent/'reconstructed_model'
    if not candidate.exists():reconstruct(bundle,candidate)
    service=FeatureModelService(candidate);service.load()
    if not service.status()['ready']:raise ValueError(service.error)
    source=read(bundle/'deployment.json');assert service.data['temperature']==source['temperature'] and service.data['rejection_threshold']==source['rejection_threshold']
    records=read(root/'research/results/phase3_v1/external_manifest.json');a=np.load(root/'research/results/phase3_v1/external/predictions.npz',allow_pickle=False);checks=[]
    for kind in ('known','unfamiliar','nonfood'):
        index=next(i for i,r in enumerate(records) if r['kind']==kind);row=records[index];image,digest=read_image((root/row['path']).read_bytes());actual=service.predict(image)
        np.testing.assert_allclose(actual['probabilities'],probabilities(a['logits'][index:index+1],source['temperature'])[0],atol=4e-6,rtol=4e-5)
        np.testing.assert_allclose(actual['acceptance_score'],a['embedding_distance'][index],atol=2e-5,rtol=2e-5)
        checks.append(dict(kind=kind,sample_id=row['sample_id'],decision=actual['decision'],image_sha256=digest))
    geometry=candidate/'geometry.npz';original=geometry.read_bytes()
    try:
        geometry.write_bytes(bytes([original[0]^1])+original[1:]);broken=FeatureModelService(candidate);broken.load()
        if broken.status()['ready']:raise ValueError('Tampered geometry accepted')
    finally:geometry.write_bytes(original)
    metadata=candidate/'deployment.json';original_metadata=metadata.read_bytes();expected_policy=sha(metadata)
    try:
        changed=json.loads(original_metadata);changed['rejection_threshold']+=.01;metadata.write_text(json.dumps(changed),encoding='utf-8')
        with patch.dict(os.environ,{'NUTRIVISION_EXPECTED_POLICY_SHA256':expected_policy}):
            altered=FeatureModelService(candidate);altered.load()
            if altered.status()['ready']:raise ValueError('Changed decision policy accepted despite configured hash pin')
    finally:metadata.write_bytes(original_metadata)
    write(output,dict(status='passed',installed_from_wheel=True,imported_module=str(Path(nutrivision.__file__).relative_to(Path(sys.prefix))),python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__,
        reconstruction_seconds=time.monotonic()-started,checks=checks,tamper_rejected=True,pinned_policy_tamper_rejected=True,source_model_sha256=source['model_sha256'],reconstructed_model_sha256=sha(candidate/'model.pt'),
        scope='Fresh virtualenv, installed wheel, execution outside source checkout, original official encoder + published trained head/geometry; three real-photo parity checks. Serialization/policy digest may differ; numerical policy preserved.'))
    print('Clean installed-wheel reconstruction and real-photo parity passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.root,a.output)
