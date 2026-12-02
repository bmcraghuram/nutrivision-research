"""Create a local, nonredistributed contact sheet for explicitly scoped review."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from PIL import Image, ImageOps, ImageDraw
from benchmark import KNOWN


def main():
    root=Path('runs/cpu_pilot_v1');protocol=json.loads((root/'protocol.json').read_text())
    runs=json.loads((root/'development_summary.json').read_text())
    sheet=Image.new('RGB',(1200,4*280),'white');draw=ImageDraw.Draw(sheet);review=[]
    for row,arch in enumerate(protocol['args']['architectures']):
        r=next(r for r in runs if r['architecture']==arch);folder=root/f"{arch}_seed{r['seed']}"
        with np.load(folder/'development_predictions.npz',allow_pickle=False) as a:
            p=softmax(a['logits']/r['temperature'],axis=1);y=a['labels'];ids=a['sample_ids'];classes=a['source_classes']
        confidence=p.max(1);pred=p.argmax(1)
        wrong=np.flatnonzero((y>=0)&(pred!=y));accepted_unknown=np.flatnonzero((y<0)&(confidence>=r['threshold']))
        selected=list(wrong[np.argsort(-confidence[wrong])][:2])+list(accepted_unknown[np.argsort(-confidence[accepted_unknown])][:2])
        for col,i in enumerate(selected):
            path=Path('data/food-101/images')/str(ids[i])
            with Image.open(path) as source:image=ImageOps.exif_transpose(source).convert('RGB');image.thumbnail((290,210))
            sheet.paste(image,(col*300,row*280))
            text=f"{arch} / seed {r['seed']}\ntrue: {classes[i]}\npred: {KNOWN[pred[i]]} / {confidence[i]:.3f}"
            draw.text((col*300+4,row*280+212),text,fill='black')
            review.append(dict(architecture=arch,seed=r['seed'],sample_id=str(ids[i]),source_class=str(classes[i]),prediction=KNOWN[pred[i]],confidence=float(confidence[i]),known=bool(y[i]>=0),annotation_status='pending visual inspection'))
    sheet.save(root/'failure_contact.png')
    Path('research/results/cpu_pilot/visual_review_scope.json').write_text(json.dumps(dict(scope='Two most confident known mistakes and two most confident accepted unfamiliar images, per architecture, first seed only; post-prediction convenience review, no prevalence or causal inference',images=review),indent=2))


if __name__=='__main__':main()
