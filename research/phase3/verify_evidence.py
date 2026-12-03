"""Offline NumPy reanalysis and byte-integrity checks; no images or Torch needed."""
from pathlib import Path
import numpy as np
from research.phase3.common import PUBLIC,read,write,sha
from research.phase2.analyze import performance,probabilities


def verify():
    manifest=read(PUBLIC/'evidence_manifest.json');checked=0
    for row in manifest['files']:
        path=Path(row['path'])
        if sha(path)!=row['sha256']:raise ValueError('Evidence bytes changed: '+str(path))
        checked+=1
    protocol=read(PUBLIC/'protocol.json');identity=protocol['identity']
    if sha(PUBLIC/'official_manifest.json')!=protocol['official_manifest_sha256']:raise ValueError('Official manifest changed')
    seal=read(PUBLIC/'external_manifest.seal.json')
    if sha(PUBLIC/'external_manifest.json')!=seal['manifest_sha256']:raise ValueError('External manifest changed')
    head=np.load('research/results/phase2_v1/candidate/linear_head.npz',allow_pickle=False);geometry=np.load('research/results/phase2_v1/candidate/geometry.npz',allow_pickle=False)
    count=0
    for name in ('official','external'):
        report=read(PUBLIC/name/'report.json');path=PUBLIC/name/'predictions.npz'
        if sha(path)!=report['predictions_sha256']:raise ValueError('Predictions changed')
        with np.load(path,allow_pickle=False) as a:
            count+=len(a['labels']);np.testing.assert_allclose(a['features']@head['weight'].T+head['bias'],a['logits'],atol=3e-6,rtol=3e-5)
            x=a['features'].astype(float);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
            np.testing.assert_allclose(np.max(x@geometry['prototypes'].T,axis=1),a['embedding_distance'],atol=1e-10,rtol=1e-10)
            np.testing.assert_allclose(probabilities(a['logits'],identity['temperature']).max(1),a['confidence'],atol=1e-12,rtol=1e-12)
            for key,score,cut in [('primary',a['embedding_distance'],identity['cutoff']),('fixed_confidence_secondary',a['confidence'],identity['confidence_cutoff'])]:
                actual=performance(a['logits'],a['labels'],identity['temperature'],score,cut)
                for k,v in actual.items():
                    if v is not None and not np.isclose(v,report[key][k],atol=1e-12):raise ValueError('Metric mismatch')
    print(f'Verified {checked} evidence files and {count} real-image head/score/metric records without model downloads',flush=True)


if __name__=='__main__':verify()
