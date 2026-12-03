"""Real development-image parity through research scores and FastAPI; never test."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
import torch
from fastapi.testclient import TestClient
from nutrivision.api import create_app
from nutrivision.core import read_image
from nutrivision.feature_inference import FeatureModelService
from nutrivision.torch_inference import model_service
from research.phase2.common import ROOT
from research.phase2.io import atomic_json
from research.phase2.rejection import METHODS, classifier_scores
from research.phase2.analyze import probabilities
from research.fresh_benchmark.benchmark import sha


def verify():
    torch.set_num_threads(4);os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve())
    frozen=sha(ROOT/'selection.json');selection=json.loads((ROOT/'selection.json').read_text());arch=selection['architecture'];seed=selection['seed']
    head=ROOT/arch/f'head_seed{seed}';report=json.loads((head/'report.json').read_text())
    with np.load(head/'predictions.npz',allow_pickle=False) as source:a={k:source[k] for k in source.files}
    method=selection['method'];chosen=[]
    for known in (True,False):
        ids=np.flatnonzero((a['role']=='audit')&((a['labels']>=0)==known))
        chosen.extend([ids[np.argmin(a[method][ids])],ids[np.argmax(a[method][ids])]])
    run=ROOT/'deployment';service=model_service(run)
    if not isinstance(service,FeatureModelService):raise ValueError('Application did not discover the schema-2 feature candidate')
    service.load()
    if not service.status()['ready']:raise RuntimeError(service.error)
    original=dict(service.data);checks=[]
    for index in chosen:
        raw=(Path('data/food-101/images')/str(a['sample_ids'][index])).read_bytes();image,digest=read_image(raw)
        if digest!=a['image_sha256'][index]:raise ValueError('Changed real verification photo')
        expected=probabilities(a['logits'][index:index+1],report['temperature'])[0]
        for score in METHODS:
            service.data={**original,'rejection_method':score,'rejection_threshold':report['thresholds'][score]}
            actual=service.predict(image)
            np.testing.assert_allclose(actual['probabilities'],expected,atol=3e-6,rtol=3e-5)
            np.testing.assert_allclose(actual['acceptance_score'],a[score][index],atol=2e-4,rtol=3e-5)
            desired='accepted' if a[score][index]>=report['thresholds'][score] else 'abstained'
            if actual['decision']!=desired:raise ValueError('Research/API decision mismatch')
            checks.append(dict(sample_id=str(a['sample_ids'][index]),image_sha256=digest,method=score,decision=actual['decision'],
                               saved_score=float(a[score][index]),api_score=actual['acceptance_score']))
    service.data=original
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        temporary=Path(temporary)
        with TestClient(create_app(service,database=temporary/'history.sqlite3')) as client:
            if not client.get('/api/health').json()['model']['ready']:raise ValueError('HTTP model not ready')
            for index in chosen:
                raw=(Path('data/food-101/images')/str(a['sample_ids'][index])).read_bytes()
                response=client.post('/api/predict',files={'image':('food.jpg',raw,'image/jpeg')})
                if response.status_code!=200:raise ValueError(response.text)
                actual=response.json()
                np.testing.assert_allclose(actual['acceptance_score'],a[method][index],atol=2e-4,rtol=3e-5)
                desired='accepted' if a[method][index]>=report['thresholds'][method] else 'abstained'
                if actual['acceptance_method']!=method or actual['decision']!=desired:raise ValueError('HTTP schema changed decision')
            if len(client.get('/api/history').json()['items'])!=4:raise ValueError('HTTP history missing predictions')
        # Check fail-closed integrity on a disposable bundle, never the real weights.
        corrupted=temporary/'corrupted';corrupted.mkdir()
        for name in ('deployment.json','model.pt','geometry.npz'):shutil.copy2(run/name,corrupted/name)
        for name in ('geometry.npz','model.pt'):
            path=corrupted/name
            with path.open('r+b') as stream:
                first=stream.read(1);stream.seek(0);stream.write(bytes([first[0]^1]))
            invalid=FeatureModelService(corrupted);invalid.load()
            if invalid.status()['ready']:raise ValueError('Tampered artifact was accepted')
            shutil.copy2(run/name,path)
    if sha(ROOT/'selection.json')!=frozen:raise ValueError('Selection changed during verification')
    service.verify_artifacts()
    result=dict(status='passed',scope='Four real development-audit photos, six score contracts and four selected-policy HTTP predictions; not an accuracy estimate or test evaluation.',
                direct_score_checks=24,http_predictions=4,history_checks=True,tamper_checks=['geometry.npz','model.pt'],
                final_test_used=False,selection_sha256=frozen,deployment_sha256=sha(run/'deployment.json'),checks=checks)
    atomic_json(ROOT/'application_verification.json',result)
    print('Real-image API verification passed',flush=True)


if __name__=='__main__':verify()
