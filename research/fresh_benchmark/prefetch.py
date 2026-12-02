"""Cache official pretrained weights and pin the DINOv2 source revision."""
import json
import os
import urllib.request
from pathlib import Path
from benchmark import ARCHS, make_model, sha


def main():
    root=Path('data/pretrained');root.mkdir(parents=True,exist_ok=True)
    os.environ['TORCH_HOME']=str(root.resolve())
    revision_file=root/'dinov2_revision.txt'
    if revision_file.exists():revision=revision_file.read_text().strip()
    else:
        req=urllib.request.Request('https://api.github.com/repos/facebookresearch/dinov2/commits/main',headers={'User-Agent':'NutriVision-research'})
        with urllib.request.urlopen(req,timeout=60) as response:revision=json.load(response)['sha']
        revision_file.write_text(revision+'\n')
    for name in ARCHS:
        print('Loading pretrained',name,flush=True)
        model,_=make_model(name,True,revision);del model
    payload=dict(dino_revision=revision,files={p.relative_to(root).as_posix():sha(p) for p in (root/'hub/checkpoints').glob('*') if p.is_file()})
    (root/'provenance.json').write_text(json.dumps(payload,indent=2));print(json.dumps(payload),flush=True)


if __name__=='__main__':main()
