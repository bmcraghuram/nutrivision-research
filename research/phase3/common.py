import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path('runs/phase3_v1')
PUBLIC=Path('research/results/phase3_v1')
CANDIDATE=Path('runs/phase2_v1/deployment')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+chr(10),encoding='utf-8',newline=chr(10))
    for attempt in range(100):
        try:os.replace(temporary,path);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.1)


def frozen_identity():
    metadata=read(CANDIDATE/'deployment.json');selection=read('research/results/phase2_v1/selection.json')
    for name,key in [('model.pt','model_sha256'),('geometry.npz','geometry_sha256')]:
        if sha(CANDIDATE/name)!=metadata[key]:raise ValueError('Frozen artifact changed: '+name)
    if sha(CANDIDATE/'deployment.json')!=sha('research/results/phase2_v1/candidate/deployment.json'):raise ValueError('Phase2 deployment changed')
    if metadata['selection_sha256']!=sha('research/results/phase2_v1/selection.json'):raise ValueError('Selection lineage changed')
    if (metadata['architecture'],metadata['seed'],metadata['rejection_method'])!=('dinov2_vits14',42,'embedding_distance'):raise ValueError('Unexpected candidate')
    if selection['test_used'] or selection['audit_used_for_selection']:raise ValueError('Selection used forbidden results')
    return dict(deployment_sha256=sha(CANDIDATE/'deployment.json'),model_sha256=metadata['model_sha256'],geometry_sha256=metadata['geometry_sha256'],
                selection_sha256=metadata['selection_sha256'],temperature=metadata['temperature'],method=metadata['rejection_method'],cutoff=metadata['rejection_threshold'],
                confidence_cutoff=metadata['threshold'],encoder_tensor_sha256=metadata['encoder_tensor_sha256'],classes=metadata['classes'])
