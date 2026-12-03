"""Real-photo parity of the portable frozen candidate; no test evaluation."""
from pathlib import Path
import numpy as np
import torch
from nutrivision.core import read_image
from nutrivision.torch_inference import model_service
from research.phase2.analyze import load,write
from research.phase2.common import ROOT
from research.phase2.reconstruct import reconstruct
from research.fresh_benchmark.benchmark import sha


def verify(public):
    torch.set_num_threads(4);public=Path(public);output=ROOT/'reconstructed_deployment'
    if not output.exists():reconstruct(public/'candidate',output)
    original=model_service(ROOT/'deployment');rebuilt=model_service(output);original.load();rebuilt.load()
    if not original.status()['ready'] or not rebuilt.status()['ready']:raise ValueError('Reconstruction parity model failed to load')
    if any(not torch.equal(value,rebuilt.model.head.state_dict()[name]) for name,value in original.model.head.state_dict().items()):raise ValueError('Reconstructed learned head tensors differ')
    rows={r['sample_id']:r for r in load(ROOT/'application_verification.json')['checks']};checks=[]
    for sample_id,row in rows.items():
        raw=(Path('data/food-101/images')/sample_id).read_bytes();image,digest=read_image(raw)
        if digest!=row['image_sha256']:raise ValueError('Changed reconstruction verification photo')
        before=original.predict(image);after=rebuilt.predict(image)
        np.testing.assert_allclose(before['probabilities'],after['probabilities'],atol=1e-7,rtol=1e-7)
        np.testing.assert_allclose(before['acceptance_score'],after['acceptance_score'],atol=1e-7,rtol=1e-7)
        if before['decision']!=after['decision']:raise ValueError('Reconstructed decision changed')
        checks.append(dict(sample_id=sample_id,image_sha256=digest,decision=after['decision']))
    write(public/'reconstruction_verification.json',dict(status='passed',real_development_images=len(checks),test_images_used=False,
                                                       original_model_sha256=sha(ROOT/'deployment/model.pt'),reconstructed_model_sha256=sha(output/'model.pt'),
                                                       scope='Same official encoder and trained head tensors/policy; binary serialization and deployment hashes may differ.',checks=checks))
    print('Portable candidate real-photo parity verified',flush=True)
