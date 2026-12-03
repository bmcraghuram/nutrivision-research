"""Blinded contact sheets and immutable reviewed development/confirmation manifests."""
from datetime import datetime,timezone
import argparse
import hashlib
from pathlib import Path
import textwrap
from PIL import Image,ImageOps,ImageDraw,ImageFont
from research.phase4.common import ROOT,read,write,seal,sha


def galleries():
    rows=read(ROOT/'acquisition/candidates.json');folder=ROOT/'review';folder.mkdir(exist_ok=True);seal(folder/'ordered_candidates.json',rows);font=ImageFont.load_default(size=13)
    for start in range(0,len(rows),16):
        sheet=Image.new('RGB',(1280,1200),'white');draw=ImageDraw.Draw(sheet)
        for j,row in enumerate(rows[start:start+16]):
            with Image.open(row['path']) as source:im=ImageOps.contain(ImageOps.exif_transpose(source).convert('RGB'),(312,215))
            x=j%4*320;y=j//4*300;sheet.paste(im,(x+(320-im.width)//2,y))
            text=f'{start+j+1}: {row["source_class"]} / {row["sample_id"]}\n'+row['provenance']['title'][:90]+'\n'+row['provenance']['capture_date']
            draw.multiline_text((x+4,y+217),'\n'.join(textwrap.fill(line,width=43) for line in text.splitlines()),font=font,fill='black',spacing=1)
        sheet.save(folder/f'page_{start//16+1:02d}.jpg',quality=90)
    print('Blinded review pages',(len(rows)+15)//16,'images',len(rows),flush=True)


def freeze():
    folder=ROOT/'review';rows=read(folder/'ordered_candidates.json');annotations=read(folder/'annotations.json');classes=read(ROOT/'protocol.json')['identity']['classes'];retained=[]
    for row in rows:
        a=annotations[row['sample_id']]
        if a['status']=='exclude':continue
        if a['status']!='include' or not a.get('reason'):raise ValueError('Unreviewed annotation')
        if any(c not in classes for c in a['known_labels']):raise ValueError('Invalid multi-label mapping')
        if row['kind']=='known' and row['source_class'] not in a['known_labels']:raise ValueError('Primary class not visually confirmed')
        if sha(row['path'])!=row['sha256']:raise ValueError('Reviewed photo bytes changed')
        retained.append({**row,'annotation':a,'annotation_status':'blinded_before_new_inference'})
    for role in ('development','confirmation'):
        selection=[r for r in retained if r['role']==role];seal(ROOT/f'external_{role}.json',selection)
        p=ROOT/f'external_{role}.seal.json'
        if not p.exists():write(p,dict(created_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(ROOT/f'external_{role}.json'),annotations_sha256=sha(folder/'annotations.json'),labels_frozen_before_inference=True,n=len(selection),scope='Single AI-assisted visual/source-metadata annotation; not independent expert adjudication'))
    dev={r['group'] for r in retained if r['role']=='development'};confirm={r['group'] for r in retained if r['role']=='confirmation'}
    if dev&confirm:raise ValueError('Capture group leakage')
    write(folder/'summary.json',dict(candidates=len(rows),retained=len(retained),development=sum(r['role']=='development' for r in retained),confirmation=sum(r['role']=='confirmation' for r in retained),group_overlap=0,counts={c:sum(r['source_class']==c for r in retained) for c in sorted({r['source_class'] for r in rows})},annotations_sha256=sha(folder/'annotations.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seal',action='store_true');a=p.parse_args();freeze() if a.seal else galleries()
