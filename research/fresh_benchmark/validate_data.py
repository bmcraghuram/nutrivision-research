"""Validate official counts, decode all images and audit exact split overlap."""
import argparse
import collections
import hashlib
import json
from pathlib import Path, PurePosixPath
from PIL import Image, ImageOps
import numpy as np


def validate(root, output):
    root=Path(root)/'food-101'
    rows=[];seen={};duplicates=[];identifiers=set()
    classes=(root/'meta/classes.txt').read_text().splitlines()
    if len(classes)!=101 or len(set(classes))!=101:raise ValueError('Expected 101 unique classes')
    for split,count in [('train',750),('test',250)]:
        ids=(root/f'meta/{split}.txt').read_text().splitlines()
        mapping=json.loads((root/f'meta/{split}.json').read_text())
        json_ids=[i for c,items in mapping.items() for i in items if i.split('/')[0]==c]
        if len(json_ids)!=len(ids) or set(json_ids)!=set(ids):raise ValueError('JSON/text metadata mismatch')
        counts=collections.Counter(i.split('/')[0] for i in ids)
        if set(counts)!=set(classes) or any(n!=count for n in counts.values()):raise ValueError('Official split counts invalid')
        for identifier in ids:
            parts=PurePosixPath(identifier)
            if len(parts.parts)!=2 or '..' in parts.parts or '\\' in identifier or identifier in identifiers:raise ValueError('Unsafe or overlapping identifier')
            identifiers.add(identifier);path=root/'images'/(identifier+'.jpg')
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as source:
                im=ImageOps.exif_transpose(source).convert('RGB');width,height=im.size
                pixels=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                gray=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
                dhash=sum(int(v)<<i for i,v in enumerate((gray[:,1:]>gray[:,:-1]).ravel()))
            if digest in seen and seen[digest]['split']!=split:duplicates.append([seen[digest]['id'],identifier])
            seen[digest]={'id':identifier,'split':split}
            rows.append(dict(id=identifier,split=split,sha256=digest,pixel_sha256=pixels,dhash=str(dhash),width=width,height=height))
    payload=dict(status='validated',images=len(rows),classes=len(classes),cross_split_exact_duplicates=duplicates,
                 limitations='Canonical RGB and dHash recorded. Capture groups, label noise and pretraining overlap remain unaudited.',images_manifest=rows)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2));temp.replace(output)
    return payload


def decontaminate(base,test,split,test_ids,validation):
    """Fixed pre-inference exclusion: test > calibration > valid > OOD dev > train.

    Reject exact RGB/byte matches and dHash distance <=4, including within groups.
    dHash is a conservative heuristic and changes the sampled population.
    """
    manifest={r['id']:r for r in validation['images_manifest']}
    seen_bytes=set();seen_pixels=set();buckets={};excluded=[];output={}
    for name,ds,indices in [('test',test,test_ids)]+[(k,base,split[k]) for k in ('calibration','valid','ood_dev','train')]:
        retained=[]
        for index in indices:
            identifier=ds._image_files[index].relative_to(ds._images_folder).with_suffix('').as_posix()
            row=manifest[identifier];dh=int(row['dhash'])
            keys=[(band,(dh>>(band*13))&8191) for band in range(5)]
            candidates={v for key in keys for v in buckets.get(key,[])}
            duplicate=row['sha256'] in seen_bytes or row['pixel_sha256'] in seen_pixels or any((dh^v).bit_count()<=4 for v in candidates)
            if duplicate:excluded.append(dict(split=name,id=identifier,reason='exact or dHash <=4 against a previously retained image'));continue
            retained.append(index);seen_bytes.add(row['sha256']);seen_pixels.add(row['pixel_sha256'])
            for key in keys:buckets.setdefault(key,[]).append(dh)
        output[name]=retained
    return {k:output[k] for k in split},output['test'],excluded


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=validate(a.data,a.output);print(json.dumps({k:v for k,v in result.items() if k!='images_manifest'}))
