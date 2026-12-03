"""Local full-photo contact sheet; published metadata contains no dataset images."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from research.phase2.analyze import load,write


def gallery():
    root=Path('runs/phase2_v1');selection=load(root/'selection.json');classes=load(root/'protocol.json')['known']
    if selection['test_used'] or selection['audit_used_for_selection']:raise ValueError('Unexpected selection scope')
    folder=root/selection['architecture']/f'head_seed{selection["seed"]}';report=load(folder/'report.json');method=selection['method']
    with np.load(folder/'predictions.npz',allow_pickle=False) as data:a={k:data[k] for k in data.files}
    audit=a['role']=='audit';known=a['labels']>=0;predicted=a['logits'].argmax(1);accepted=a[method]>=report['thresholds'][method]
    indices=list(np.flatnonzero(audit&known&accepted&(predicted!=a['labels'])))
    for category in sorted(set(a['source_classes'][audit&~known])):
        group=np.flatnonzero(audit&~known&accepted&(a['source_classes']==category))
        if len(group):indices.append(int(group[np.argmax(a[method][group])]))
    cases=[];columns=4;tile_width,tile_height=310,310
    sheet=Image.new('RGB',(columns*tile_width,((len(indices)+columns-1)//columns)*tile_height),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.load_default(size=14)
    for number,index in enumerate(indices):
        raw=(Path('data/food-101/images')/str(a['sample_ids'][index])).read_bytes();digest=hashlib.sha256(raw).hexdigest()
        if digest!=a['image_sha256'][index]:raise ValueError('Review photo changed')
        import io
        with Image.open(io.BytesIO(raw)) as source:image=ImageOps.contain(ImageOps.exif_transpose(source).convert('RGB'),(300,215))
        x=(number%columns)*tile_width;y=(number//columns)*tile_height;sheet.paste(image,(x+(tile_width-image.width)//2,y))
        case=dict(sample_id=str(a['sample_ids'][index]),image_sha256=digest,source_class=str(a['source_classes'][index]),predicted_class=classes[int(predicted[index])],
                  kind='accepted_known_error' if known[index] else 'accepted_unfamiliar',score=float(a[method][index]),cutoff=report['thresholds'][method])
        caption=f'{number+1}. {case["sample_id"]}\nSource: {case["source_class"]}\nPredicted: {case["predicted_class"]}\nScore {case["score"]:.4f} >= {case["cutoff"]:.4f}'
        draw.multiline_text((x+5,y+220),caption,fill='black',font=font,spacing=2);cases.append(case)
    output=root/'visual_cases.png';sheet.save(output)
    public=Path('research/results/phase2_v1');public.mkdir(parents=True,exist_ok=True)
    write(public/'visual_cases.json',dict(scope='All selected-head accepted known errors, plus highest-scoring accepted unfamiliar image per category. Purposive inspected development examples, not prevalence estimates or corrected labels. Contact sheet shows full photos, not exact model crops; images remain local.',
                                        selection_architecture=selection['architecture'],seed=selection['seed'],method=method,cases=cases))
    print(output,flush=True)


if __name__=='__main__':gallery()
