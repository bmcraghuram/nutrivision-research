"""Actual localhost HTTP checks using real evaluation photographs and frozen weights."""
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import httpx
from research.phase3.common import ROOT,PUBLIC,read,write,frozen_identity
from research.phase2.analyze import probabilities


def verify():
    identity=frozen_identity();env=os.environ.copy();env.update(NUTRIVISION_PORT='18763',NUTRIVISION_DATABASE=str(ROOT/'http_validation.sqlite3'))
    database=Path(env['NUTRIVISION_DATABASE'])
    if database.exists():env['NUTRIVISION_DATABASE']=str(ROOT/f'http_validation_{time.time_ns()}.sqlite3')
    creation=getattr(subprocess,'CREATE_NO_WINDOW',0);log=(ROOT/'http_server.log').open('w',encoding='utf-8')
    process=subprocess.Popen([sys.executable,'-m','research.phase3.serve'],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=creation)
    checks=[]
    try:
        with httpx.Client(base_url='http://127.0.0.1:18763',timeout=60) as client:
            for _ in range(120):
                if process.poll() is not None:raise RuntimeError('Local server failed; inspect http_server.log')
                try:
                    health=client.get('/api/health')
                    if health.status_code==200 and health.json()['model']['ready']:break
                except httpx.TransportError:pass
                time.sleep(.5)
            else:raise RuntimeError('Local server startup timeout')
            assert health.json()['model']['policy_sha256']==identity['deployment_sha256']
            for route in ('/','/assets/app.js','/docs'):
                assert client.get(route).status_code==200;checks.append(dict(route=route,status='passed'))
            entries=client.get('/api/evaluations').json()['items'];assert {e['name'] for e in entries}=={'official','external'}
            for entry in entries:
                assert entry['policy_sha256']==identity['deployment_sha256'];assert client.get(entry['report_url']).status_code==200
            for name in ('official','external'):
                records=read(ROOT/('official_manifest.json' if name=='official' else 'external_manifest.json'))
                with np.load(ROOT/name/'predictions.npz',allow_pickle=False) as a:
                    y=a['labels'];score=a['embedding_distance'];chosen=[]
                    for kind in ('known','unfamiliar','nonfood'):
                        indices=np.array([i for i,r in enumerate(records) if r['kind']==kind])
                        if len(indices):chosen.extend([int(indices[np.argmin(score[indices])]),int(indices[np.argmax(score[indices])])])
                    for index in chosen:
                        row=records[index];response=client.post('/api/predict?explain=true',files={'image':('real_photo.jpg',Path(row['path']).read_bytes(),'image/jpeg')})
                        if response.status_code!=200:raise ValueError(response.text)
                        actual=response.json();expected=probabilities(a['logits'][index:index+1],identity['temperature'])[0]
                        np.testing.assert_allclose(actual['probabilities'],expected,atol=4e-6,rtol=4e-5)
                        np.testing.assert_allclose(actual['acceptance_score'],score[index],atol=2e-5,rtol=2e-5)
                        assert actual['policy_sha256']==identity['deployment_sha256'] and actual['image_sha256']==row['sha256']
                        assert actual['acceptance_threshold']==identity['cutoff'] and actual['acceptance_method']==identity['method']
                        assert actual['decision']==('accepted' if score[index]>=identity['cutoff'] else 'abstained')
                        assert actual['heatmap_png'] is None
                        checks.append(dict(cohort=name,sample_id=row['sample_id'],kind=row['kind'],decision=actual['decision'],saved_score=float(score[index]),http_score=actual['acceptance_score'],latency_ms=actual['latency_ms']))
            predictions=[c for c in checks if 'sample_id' in c];assert len(client.get('/api/history').json()['items'])==len(predictions)
            assert client.post('/api/predict',files={'image':('bad.jpg',b'not a photo','image/jpeg')}).status_code==422
            assert client.get('/api/evaluations/missing/report').status_code==404
            assert client.get('/api/history?limit=0').status_code==422
        assert frozen_identity()==identity
        result=dict(status='passed',transport='Actual uvicorn subprocess and localhost HTTP, not TestClient',http_predictions=len(predictions),checks=checks,
                    model_and_policy_changed=False,external_nutrition_service='Not queried; food recognition does not infer nutrient quantities',scope='Prediction parity and application behavior on real images, not additional independent accuracy evidence')
        write(ROOT/'application_validation.json',result);write(PUBLIC/'application_validation.json',result)
        print('Actual HTTP application validation passed',len(predictions),'real-image predictions',flush=True)
    finally:
        process.terminate()
        try:process.wait(timeout=15)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        log.close()


if __name__=='__main__':verify()
