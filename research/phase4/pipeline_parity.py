"""All newly confirmed real photos through the actual selected-model HTTP pipeline."""
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import httpx
from research.phase4.common import ROOT,PUBLIC,read,write,arrays,frozen_identity
from research.phase2.analyze import probabilities


def run():
    folder=ROOT/'pipeline_parity';folder.mkdir(exist_ok=True);env=os.environ.copy();env.update(NUTRIVISION_PORT='18766',NUTRIVISION_DATABASE=str(folder/f'history_{time.time_ns()}.sqlite3'),NUTRIVISION_OFFLINE='1');log=(folder/'server.log').open('w',encoding='utf-8')
    process=subprocess.Popen([sys.executable,'-m','research.phase4.server'],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));rows=read(ROOT/'external_confirmation.json');a=arrays(PUBLIC/'external_confirmation/predictions.npz');identity=frozen_identity();scores=[];pp=[];latencies=[];decisions=[]
    try:
        with httpx.Client(base_url='http://127.0.0.1:18766',timeout=90) as client:
            for _ in range(240):
                if process.poll() is not None:raise RuntimeError('Parity server exited')
                try:
                    r=client.get('/api/health')
                    if r.status_code==200 and r.json()['model']['ready']:break
                except httpx.TransportError:pass
                time.sleep(.5)
            else:raise RuntimeError('Parity startup timeout')
            for i,row in enumerate(rows):
                r=client.post('/api/predict',files={'image':('real.jpg',Path(row['path']).read_bytes(),'image/jpeg')})
                if r.status_code!=200:raise ValueError(r.text)
                response=r.json();expected=probabilities(a['logits'][i:i+1],identity['temperature'])[0]
                np.testing.assert_allclose(response['probabilities'],expected,atol=4e-6,rtol=4e-5);np.testing.assert_allclose(response['acceptance_score'],a['embedding_distance'][i],atol=2e-5,rtol=2e-5)
                if response['image_sha256']!=row['sha256'] or response['policy_sha256']!=identity['deployment_sha256']:raise ValueError('HTTP identity changed')
                accepted=response['decision']=='accepted'
                if accepted!=bool(a['embedding_distance'][i]>=identity['cutoff']):raise ValueError('Numerical batch-size difference changed acceptance')
                pp.append(response['probabilities']);scores.append(response['acceptance_score']);latencies.append(response['latency_ms']);decisions.append(accepted)
                if i%25==0:print('Real HTTP confirmation parity',i+1,'/',len(rows),flush=True)
        np.savez_compressed(folder/'http_predictions.npz',probabilities=np.array(pp),acceptance_score=np.array(scores),accepted=np.array(decisions),latency_ms=np.array(latencies),sample_ids=np.array([r['sample_id'] for r in rows]),image_sha256=np.array([r['sha256'] for r in rows]))
        write(folder/'report.json',dict(status='passed',n=len(rows),all_real_images=True,policy_sha256=identity['deployment_sha256'],max_probability_absolute_difference=float(np.max(np.abs(np.array(pp)-probabilities(a['logits'],identity['temperature'])))),
            max_score_absolute_difference=float(np.max(np.abs(np.array(scores)-a['embedding_distance']))),all_decisions_identical=True,latency_median_ms=float(np.median(latencies)),latency_p95_ms=float(np.quantile(latencies,.95)),
            scope='Actual localhost HTTP over every new confirmation photo, with original selected model/policy and explicit offline nutrition mode; under concurrent research CPU workload.'))
    finally:
        process.terminate()
        try:process.wait(timeout=15)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        log.close()


if __name__=='__main__':run()
