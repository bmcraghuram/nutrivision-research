"""Paired, predeclared image perturbations: exploratory, never a new test set."""
import io
import os
from pathlib import Path
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter
from research.phase3.common import ROOT,read,write,frozen_identity,sha,CANDIDATE


def transform(image,condition):
    if condition=='clean':return image
    if condition=='dark_0.4':return ImageEnhance.Brightness(image).enhance(.4)
    if condition=='bright_1.6':return ImageEnhance.Brightness(image).enhance(1.6)
    if condition=='warm_light':return Image.fromarray(np.clip(np.asarray(image,dtype=float)*np.array([1.2,1.,.75]),0,255).astype('uint8'))
    if condition=='blur_radius2':return image.filter(ImageFilter.GaussianBlur(2))
    if condition=='jpeg_quality20':
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=20);stream.seek(0)
        with Image.open(stream) as source:return source.convert('RGB').copy()
    if condition=='downsample56':return image.resize((56,56),Image.Resampling.BILINEAR).resize(image.size,Image.Resampling.BILINEAR)
    raise ValueError('Unknown predeclared corruption')


def run():
    import torch
    from nutrivision.torch_inference import model_service
    from nutrivision.core import read_image
    from research.phase2.rejection import unit,classifier_scores
    from research.phase3.statistics import summarize
    torch.set_num_threads(4);os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());protocol=read(ROOT/'protocol.json');identity=frozen_identity()
    records=read(ROOT/'official_manifest.json');rng=np.random.default_rng(protocol['stress']['seed']);selected=[]
    for category in sorted({r['source_class'] for r in records}):
        group=sorted([r for r in records if r['source_class']==category],key=lambda r:r['sample_id']);selected.extend(group[i] for i in sorted(rng.choice(len(group),5,replace=False)))
    folder=ROOT/'exploratory_stress';folder.mkdir(exist_ok=True);write(folder/'manifest.json',selected)
    service=model_service(CANDIDATE);service.load()
    if not service.status()['ready']:raise ValueError(service.error)
    for condition in protocol['stress']['transformations']:
        out=folder/condition;out.mkdir(exist_ok=True)
        if (out/'report.json').exists():continue
        path=out/'features.npy';zpath=out/'logits.npy';n=len(selected)
        features=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float32',shape=(n,384))
        logits=np.lib.format.open_memmap(zpath,mode='r+' if zpath.exists() else 'w+',dtype='float32',shape=(n,10));first=read(out/'progress.json')['completed_rows'] if (out/'progress.json').exists() else 0
        with torch.inference_mode():
            for start in range(first,n,8):
                images=[]
                for row in selected[start:start+8]:
                    image,digest=read_image(Path(row['path']).read_bytes())
                    if digest!=row['sha256']:raise ValueError('Stress source changed')
                    images.append(service.transform(transform(image,condition)))
                f=service.model.embed(torch.stack(images));z=service.model.head(f);features[start:start+len(images)]=f.numpy();logits[start:start+len(images)]=z.numpy();features.flush();logits.flush()
                write(out/'progress.json',dict(completed_rows=start+len(images),protocol_sha256=sha(ROOT/'protocol.json')))
        score=np.max(unit(features)@service.geometry['prototypes'].T,axis=1);confidence=classifier_scores(logits,identity['temperature'])['confidence']
        np.savez_compressed(out/'predictions.npz',logits=np.asarray(logits),labels=np.array([r['label'] for r in selected]),sample_ids=np.array([r['sample_id'] for r in selected]),
                            source_classes=np.array([r['source_class'] for r in selected]),image_sha256=np.array([r['sha256'] for r in selected]),groups=np.array([r['sample_id'] for r in selected]),
                            kinds=np.array([r['kind'] for r in selected]),embedding_distance=score,confidence=confidence)
        report=summarize(out/'predictions.npz',identity,1000,protocol['stress']['seed']);report.update(condition=condition,scope='Exploratory paired perturbations; not independent external samples',predictions_sha256=sha(out/'predictions.npz'))
        write(out/'report.json',report);print('Completed stress condition',condition,flush=True)
    if frozen_identity()!=identity:raise ValueError('Frozen policy changed')


if __name__=='__main__':run()
