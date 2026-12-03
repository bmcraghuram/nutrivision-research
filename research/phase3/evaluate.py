"""Resumable frozen-model inference. No fitting or metric feedback before completion."""
import argparse
from datetime import datetime,timezone
import io
import os
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from research.phase3.common import ROOT,PUBLIC,CANDIDATE,read,write,sha,frozen_identity


def evaluate(manifest,name,batch_size=16):
    import torch
    from nutrivision.torch_inference import model_service
    from nutrivision.core import read_image
    from research.phase2.rejection import classifier_scores,unit
    from research.phase3.statistics import summarize
    torch.set_num_threads(4);os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve())
    protocol=read(ROOT/'protocol.json');identity=frozen_identity()
    if identity!=protocol['identity']:raise ValueError('Frozen candidate/policy changed')
    manifest=Path(manifest);records=read(manifest);manifest_sha=sha(manifest)
    if name=='official':
        if manifest_sha!=protocol['official_manifest_sha256']:raise ValueError('Reserved cohort changed')
    else:
        seal=read(manifest.with_suffix('.seal.json'))
        if seal['manifest_sha256']!=manifest_sha or not seal['labels_frozen_before_inference']:raise ValueError('External labels are not sealed')
    folder=ROOT/name;folder.mkdir(parents=True,exist_ok=True)
    configuration=dict(manifest_sha256=manifest_sha,protocol_sha256=sha(ROOT/'protocol.json'),identity=identity,batch_size=batch_size,images=len(records))
    if (folder/'configuration.json').exists() and read(folder/'configuration.json')!=configuration:raise ValueError('Evaluation configuration changed')
    write(folder/'configuration.json',configuration)
    if (folder/'report.json').exists():
        if sha(folder/'predictions.npz')!=read(folder/'report.json')['predictions_sha256']:raise ValueError('Completed predictions changed')
        print('Verified existing completed cohort',name,flush=True);return
    if not (folder/'inference_started.json').exists():write(folder/'inference_started.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),configuration=configuration))
    service=model_service(CANDIDATE);service.load()
    if not service.status()['ready']:raise ValueError(service.error)
    status=read(folder/'progress.json') if (folder/'progress.json').exists() else dict(completed_rows=0)
    start=status['completed_rows'];n=len(records)
    features=np.lib.format.open_memmap(folder/'features.npy',mode='r+' if (folder/'features.npy').exists() else 'w+',dtype='float32',shape=(n,384))
    logits=np.lib.format.open_memmap(folder/'logits.npy',mode='r+' if (folder/'logits.npy').exists() else 'w+',dtype='float32',shape=(n,10))
    with torch.inference_mode():
        for first in range(start,n,batch_size):
            rows=records[first:first+batch_size];images=[]
            for row in rows:
                raw=Path(row['path']).read_bytes();image,digest=read_image(raw)
                if digest!=row['sha256']:raise ValueError('Evaluation image bytes changed: '+row['sample_id'])
                images.append(service.transform(image))
            f=service.model.embed(torch.stack(images));z=service.model.head(f)
            if not torch.isfinite(f).all() or not torch.isfinite(z).all():raise ValueError('Nonfinite inference')
            features[first:first+len(rows)]=f.numpy();logits[first:first+len(rows)]=z.numpy();features.flush();logits.flush()
            write(folder/'progress.json',dict(completed_rows=first+len(rows),configuration=configuration))
            if (first+len(rows))%400<batch_size or first+len(rows)==n:print(name,'inferred',first+len(rows),'/',n,flush=True)
    score=np.max(unit(features)@service.geometry['prototypes'].T,axis=1);confidence=classifier_scores(logits,identity['temperature'])['confidence']
    np.savez_compressed(folder/'predictions.npz',logits=np.asarray(logits),features=np.asarray(features),labels=np.array([r['label'] for r in records]),
                        sample_ids=np.array([r['sample_id'] for r in records]),source_classes=np.array([r['source_class'] for r in records]),
                        image_sha256=np.array([r['sha256'] for r in records]),groups=np.array([r['group'] for r in records]),
                        kinds=np.array([r['kind'] for r in records]),embedding_distance=score,confidence=confidence)
    if frozen_identity()!=identity or sha(manifest)!=manifest_sha:raise ValueError('Identity or manifest changed during inference')
    result=summarize(folder/'predictions.npz',identity,protocol['bootstrap']['repetitions'],protocol['bootstrap']['seed'],external=name!='official')
    result.update(name=name,manifest_sha256=manifest_sha,protocol_sha256=configuration['protocol_sha256'],identity=identity,predictions_sha256=sha(folder/'predictions.npz'),
                  scope='Reserved official test: historically exposed dataset, frozen prospective evaluation' if name=='official' else 'Independently sourced external confirmation cohort; provenance and capture-date limitations apply')
    write(folder/'report.json',result);write(folder/'STATUS.json',dict(status='complete',model_and_policy_changed=False,images=n))
    print('Completed frozen evaluation',name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=ROOT/'official_manifest.json');p.add_argument('--name',default='official');p.add_argument('--batch-size',type=int,default=16)
    args=p.parse_args();evaluate(args.manifest,args.name,args.batch_size)
