"""Predetermined severity sweep, paired real source photos; no optimization."""
import io
import os
from pathlib import Path
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter
from research.phase4.common import ROOT,read,write,seal,CANDIDATE,frozen_identity


def perturb(image,condition,seed):
    if condition=='clean':return image
    kind,value=condition.rsplit('_',1) if '_' in condition else (condition,'')
    if kind=='blur':return image.filter(ImageFilter.GaussianBlur(float(value)))
    if kind=='resolution':return image.resize((int(value),int(value)),Image.Resampling.BILINEAR).resize(image.size,Image.Resampling.BILINEAR)
    if kind=='jpeg':
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=int(value));stream.seek(0)
        with Image.open(stream) as source:return source.convert('RGB').copy()
    if kind=='brightness':return ImageEnhance.Brightness(image).enhance(float(value))
    if kind in ('warm','cool'):
        gain=np.array([1.1,1.,.9] if kind=='warm' else [.9,1.,1.1]);gain=1+(gain-1)*(2 if value=='strong' else 1)
        return Image.fromarray(np.clip(np.asarray(image,dtype=float)*gain,0,255).astype('uint8'))
    if kind=='occlusion':
        out=image.copy();w,h=out.size;fraction=float(value)**.5;cw,ch=int(w*fraction),int(h*fraction);x=(w-cw)//2;y=(h-ch)//2;out.paste((127,127,127),(x,y,x+cw,y+ch));return out
    if kind=='border':
        w,h=image.size;array=np.full((h,w,3),127,dtype='uint8') if value=='gray' else np.random.default_rng(seed).integers(0,256,(h,w,3),dtype='uint8')
        out=Image.fromarray(array);small=image.resize((int(w*.8),int(h*.8)));out.paste(small,((w-small.width)//2,(h-small.height)//2));return out
    raise ValueError(condition)


def run():
    import torch
    from nutrivision.torch_inference import model_service
    from nutrivision.core import read_image
    from research.phase2.rejection import unit
    torch.set_num_threads(3);os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());plan=read(ROOT/'protocol.json')['robustness'];identity=frozen_identity();source=read('research/results/phase3_v1/official_manifest.json');rng=np.random.default_rng(plan['seed']);rows=[]
    for c in sorted({r['source_class'] for r in source}):
        group=sorted([r for r in source if r['source_class']==c],key=lambda r:r['sample_id']);rows.extend(group[i] for i in sorted(rng.choice(len(group),5,replace=False)))
    folder=ROOT/'robustness';folder.mkdir(exist_ok=True);seal(folder/'records.json',rows);service=model_service(CANDIDATE);service.load()
    if not service.status()['ready']:raise ValueError(service.error)
    for condition in plan['conditions']:
        out=folder/(condition+'.npz')
        if out.exists():continue
        zz=[];ff=[]
        with torch.inference_mode():
            for start in range(0,len(rows),16):
                images=[]
                for i,row in enumerate(rows[start:start+16],start):
                    image,digest=read_image(Path(row['path']).read_bytes())
                    if digest!=row['sha256']:raise ValueError('Changed image')
                    images.append(service.transform(perturb(image,condition,plan['seed']+i)))
                f=service.model.embed(torch.stack(images));ff.append(f.numpy());zz.append(service.model.head(f).numpy())
        features=np.concatenate(ff);np.savez_compressed(out,logits=np.concatenate(zz),features=features,labels=np.array([r['label'] for r in rows]),sample_ids=np.array([r['sample_id'] for r in rows]),source_classes=np.array([r['source_class'] for r in rows]),embedding_distance=np.max(unit(features)@service.geometry['prototypes'].T,axis=1))
        print('Robustness',condition,'complete',flush=True)
    if frozen_identity()!=identity:raise ValueError('Model changed')


if __name__=='__main__':run()
