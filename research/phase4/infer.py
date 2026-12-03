"""Resumable real-image baseline, fixed multi-crop and spatial patch experiments."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image,ImageOps
from research.phase4.common import ROOT,read,write,seal,sha,CANDIDATE,arrays,frozen_identity


def extract(rows,name):
    is_confirmation='confirmation' in name or any(r.get('role')=='confirmation' for r in rows)
    if is_confirmation:
        if not (ROOT/'frozen_selection.json').exists():raise ValueError('Freeze development selection before confirmation inference')
        if any(r.get('role')!='confirmation' for r in rows):raise ValueError('Confirmation manifest includes development records')
        if read(ROOT/'external_confirmation.seal.json')['manifest_sha256']!=sha(ROOT/'external_confirmation.json'):raise ValueError('Confirmation label seal changed')
        if rows!=read(ROOT/'external_confirmation.json'):raise ValueError('Confirmation records differ from sealed cohort')
    import torch
    from nutrivision.torch_inference import model_service
    from nutrivision.core import read_image
    from research.phase2.rejection import geometry_scores,classifier_scores,unit
    torch.set_num_threads(3);os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());identity=frozen_identity();service=model_service(CANDIDATE);service.load()
    if not service.status()['ready']:raise ValueError(service.error)
    folder=ROOT/'inference'/name;folder.mkdir(parents=True,exist_ok=True);seal(folder/'records.json',rows);records_sha=sha(folder/'records.json')
    if not any(folder.glob('*.npz')) and not (folder/'inference_started.json').exists():
        from datetime import datetime,timezone
        write(folder/'inference_started.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),records_sha256=records_sha,selection_sha256=sha(ROOT/'frozen_selection.json') if 'confirmation' in name else None))
    for i,row in enumerate(rows):
        path=folder/f'{i:04d}.npz'
        if path.exists():continue
        image,digest=read_image(Path(row['path']).read_bytes())
        if digest!=row['sha256']:raise ValueError('Source image changed')
        w,h=image.size;cw,ch=int(.7*w),int(.7*h);boxes=[[0,0,w,h],[0,0,cw,ch],[w-cw,0,w,ch],[0,h-ch,cw,h],[w-cw,h-ch,w,h]]
        started=time.monotonic()
        with torch.inference_mode():
            inputs=torch.stack([service.transform(image.crop(box)) for box in boxes]);f=service.model.embed(inputs);z=service.model.head(f).numpy()
            tokens=service.model.encoder[0].forward_features(inputs[:1])['x_norm_patchtokens'][0]
            patch=unit(tokens.numpy());patch_cos=patch@service.geometry['prototypes'].T
            saliency=patch_cos.max(1).reshape(16,16);mask=saliency>=np.quantile(saliency,.8)
            # CPU connected components; select the component with largest summed score.
            visited=set();components=[]
            for yy,xx in zip(*np.where(mask)):
                if (yy,xx) in visited:continue
                stack=[(yy,xx)];component=[]
                while stack:
                    q=stack.pop()
                    if q in visited:continue
                    visited.add(q);component.append(q)
                    for t in ((q[0]-1,q[1]),(q[0]+1,q[1]),(q[0],q[1]-1),(q[0],q[1]+1)):
                        if 0<=t[0]<16 and 0<=t[1]<16 and mask[t] and t not in visited:stack.append(t)
                components.append(component)
            component=max(components,key=lambda c:sum(saliency[y,x] for y,x in c));ys,xs=zip(*component)
            # Map patch coordinates through the EXACT resize256/center224 transform.
            scale=256/min(w,h);rw,rh=int(w*scale),int(h*scale);left=round((rw-224)/2);top=round((rh-224)/2)
            box=[max(0,int((left+14*min(xs))/scale)),max(0,int((top+14*min(ys))/scale)),min(w,int((left+14*(max(xs)+1))/scale)),min(h,int((top+14*(max(ys)+1))/scale))]
            rf=service.model.embed(service.transform(image.crop(box)).unsqueeze(0));rz=service.model.head(rf).numpy()
        allf=np.concatenate([f.numpy(),rf.numpy()]);allz=np.concatenate([z,rz]);scores={**classifier_scores(allz,identity['temperature']),**geometry_scores(allf,service.geometry)}
        np.savez_compressed(path,features=allf,logits=allz,patch_cosine=patch_cos,region_box=np.array(box,dtype=float)/[w,h,w,h],crop_boxes=np.array(boxes,dtype=float)/[w,h,w,h],seconds=np.array(time.monotonic()-started),**scores)
        write(folder/'progress.json',dict(completed=i+1,total=len(rows),records_sha256=records_sha))
        if i%20==0:print('Region inference',name,i+1,'/',len(rows),flush=True)
    if frozen_identity()!=identity:raise ValueError('Frozen selected policy changed')
    write(folder/'STATUS.json',dict(status='complete',n=len(rows),records_sha256=records_sha))


def development():
    source=read('research/results/phase2_v1/protocol.json')['records'];rows=[]
    for category in sorted({r['source_class'] for r in source if r.get('development_role')=='select'}):
        group=[r for r in source if r.get('development_role')=='select' and r['source_class']==category][:5]
        rows.extend(dict(**r,path='data/food-101/images/'+r['sample_id'],kind='known' if r['label']>=0 else 'unfamiliar',group=r['sample_id']) for r in group)
    # Previously inspected external photos are DEVELOPMENT ONLY in this extension.
    extract(rows,'food101_development');extract(read('research/results/phase3_v1/external_manifest.json'),'prior_external_development')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path);p.add_argument('--name');a=p.parse_args()
    if a.manifest:extract(read(a.manifest),a.name)
    else:development()
