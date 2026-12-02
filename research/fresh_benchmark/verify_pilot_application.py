"""Real checkpoint/image integration check, without deploying a pilot as a winner."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
from fastapi.testclient import TestClient
from nutrivision.api import create_app
from nutrivision.policy import sha256
from nutrivision.research_utils import softmax
from nutrivision.torch_inference import TorchModelService


def verify(root,output):
    os.environ.setdefault('TORCH_HOME',str(Path('data/pretrained').resolve()))
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    runs=json.loads((root/'development_summary.json').read_text());checks=[]
    # Each independently trained architecture is exercised through the real HTTP route.
    for arch in protocol['args']['architectures']:
        run=next(r for r in runs if r['architecture']==arch)
        folder=root/f"{arch}_seed{run['seed']}"
        with np.load(folder/'development_predictions.npz',allow_pickle=False) as a:
            selected=[int(np.flatnonzero(a['labels']>=0)[0]),int(np.flatnonzero(a['labels']<0)[0])]
            examples=[(str(a['sample_ids'][i]),softmax(a['logits'][i:i+1],run['temperature'])[0],bool(a['labels'][i]>=0)) for i in selected]
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp);shutil.copy2(folder/'model.pt',target/'model.pt')
            data=dict(schema_version=1,architecture=arch,classes=protocol['known'],temperature=run['temperature'],
                      threshold=run['threshold'],model_sha256=run['checkpoint_sha256'],calibration_sha256=sha256(folder/'frozen_policy.json'),
                      dino_revision=protocol['args']['dino_revision'],preprocessing='torchvision-resize256-centercrop224-imagenet-v1',
                      selection='Temporary pilot integration check; not the final selected model')
            (target/'deployment.json').write_text(json.dumps(data))
            service=TorchModelService(target)
            with TestClient(create_app(service,target/'history.sqlite3')) as client:
                assert client.get('/api/health').json()['model']['ready']
                for sample,expected,known in examples:
                    image=Path(protocol['args']['data'])/'food-101/images'/sample
                    response=client.post('/api/predict',files={'image':('food.jpg',image.read_bytes(),'image/jpeg')})
                    if response.status_code!=200:raise RuntimeError(response.text)
                    result=response.json();np.testing.assert_allclose(result['probabilities'],expected,rtol=1e-4,atol=1e-5)
                    assert result['decision']==('accepted' if expected.max()>=run['threshold'] else 'abstained')
                    checks.append(dict(architecture=arch,seed=run['seed'],sample_id=sample,known=known,image_sha256=sha256(image),
                                       model_sha256=run['checkpoint_sha256'],http_status=response.status_code,
                                       max_probability_difference=float(np.max(np.abs(expected-result['probabilities']))),
                                       decision=result['decision']))
                assert len(client.get('/api/history').json()['items'])==len(examples)
    Path(output).write_text(json.dumps(dict(status='passed',scope='Real pilot weights and validation images; temporary app integration only, no final winner deployment or test inference',checks=checks),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('output');a=p.parse_args();verify(a.root,a.output)
