"""Blinded local contact sheets and a pre-inference external label seal."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import textwrap
from PIL import Image,ImageOps,ImageDraw,ImageFont
from research.phase3.common import ROOT,read,write,sha


def galleries(remaining=False):
    if (ROOT/'external_manifest.seal.json').exists():raise ValueError('External labels already sealed; preserve review evidence')
    folder=ROOT/'external_acquisition_v2';candidates=read(folder/'candidates.json');target={r['source_class']:8 if r['kind']=='known' else 4 for r in candidates}
    proposed=[]
    for category in sorted(target):proposed.extend([r for r in candidates if r['source_class']==category][:target[category]])
    out=ROOT/'external_review';out.mkdir(exist_ok=True)
    if remaining:
        previous=read(out/'proposed.json');seen={r['sample_id'] for r in previous};proposed=[r for r in candidates if r['sample_id'] not in seen]
        write(out/'remaining.json',proposed)
    else:write(out/'proposed.json',proposed)
    font=ImageFont.load_default(size=13)
    for start in range(0,len(proposed),16):
        rows=proposed[start:start+16];sheet=Image.new('RGB',(1280,4*300),'white');draw=ImageDraw.Draw(sheet)
        for j,row in enumerate(rows):
            with Image.open(row['path']) as source:image=ImageOps.contain(ImageOps.exif_transpose(source).convert('RGB'),(310,215))
            x=(j%4)*320;y=(j//4)*300;sheet.paste(image,(x+(320-image.width)//2,y))
            caption=f'{start+j+1}: {row["source_class"]} / {row["sample_id"]}\n'+row['provenance']['title'][:75]+'\n'+row['provenance']['capture_date']+' / '+row['provenance']['capture_evidence']
            draw.multiline_text((x+4,y+217),'\n'.join(textwrap.fill(line,width=42) for line in caption.splitlines()),font=font,fill='black',spacing=1)
        sheet.save(out/f'{"remaining_" if remaining else ""}page_{start//16+1:02d}.jpg',quality=90)
    print('Blinded proposed images',len(proposed),'pages',(len(proposed)+15)//16,flush=True)


def seal():
    folder=ROOT/'external_review';proposed=read(folder/'proposed.json');annotations=read(folder/'annotations.json')
    if (ROOT/'external/report.json').exists():raise ValueError('External outcomes already exist; cannot relabel confirmation')
    records=[];excluded=[]
    for row in proposed:
        annotation=annotations[row['sample_id']]
        if annotation['status']=='exclude':excluded.append(dict(sample_id=row['sample_id'],reason=annotation['reason']));continue
        if annotation['status']!='include':raise ValueError('Unreviewed image')
        if sha(row['path'])!=row['sha256']:raise ValueError('Reviewed image changed')
        records.append({**row,'annotation':annotation,'review_status':'blinded_before_inference'})
    if not records or not any(r['kind']=='known' for r in records) or not any(r['kind']=='unfamiliar' for r in records):raise ValueError('Missing essential external cohorts')
    manifest=ROOT/'external_manifest.json'
    if manifest.exists() and read(manifest)!=records:raise ValueError('Refusing to modify sealed external labels')
    write(manifest,records);sealpath=manifest.with_suffix('.seal.json')
    if not sealpath.exists():write(sealpath,dict(created_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(manifest),annotations_sha256=sha(folder/'annotations.json'),labels_frozen_before_inference=True,
                                              n=len(records),counts={c:sum(r['source_class']==c for r in records) for c in sorted({r['source_class'] for r in proposed})},excluded=excluded,
                                              review='AI-assisted visual/metadata review, no model predictions; not independent expert recipe adjudication',
                                              independence='Own-work and post2023 capture-date metadata; matching camera year when available. Third-party dates are not cryptographically authenticated.'))
    print('Sealed external cohort',len(records),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seal',action='store_true');p.add_argument('--remaining',action='store_true');args=p.parse_args();seal() if args.seal else galleries(args.remaining)
