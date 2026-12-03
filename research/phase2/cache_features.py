"""Resumable, byte-verified real Food-101 feature extraction; never reads test pixels."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from research.phase2.common import ROOT, ARCHITECTURES, DIMENSIONS, Images, encoder, plan
from research.fresh_benchmark.benchmark import sha
from .io import atomic_json, atomic_save


def extract(architecture, protocol, batch_size=16):
    rows = protocol['records']; folder = ROOT/architecture; folder.mkdir(exist_ok=True)
    configuration = dict(architecture=architecture, protocol_sha256=sha(ROOT/'protocol.json'),
                         pretrained_provenance_sha256=sha(Path('data/pretrained/provenance.json')),
                         rows=len(rows), dimensions=DIMENSIONS[architecture], dtype='float32')
    if (folder/'cache.json').exists():
        status=json.loads((folder/'cache.json').read_text())
        if status['configuration']!=configuration: raise ValueError('Cache configuration changed')
        if status.get('complete'):
            if sha(folder/'features.npy')!=status['features_sha256']:raise ValueError('Changed completed cache')
            print('Verified completed feature cache', architecture, flush=True);return
    else:status=dict(configuration=configuration, completed_rows=0, complete=False)
    model=encoder(architecture, not (folder/'encoder.pt').exists(), protocol['dino_revision'])
    if (folder/'encoder.pt').exists(): model.load_state_dict(torch.load(folder/'encoder.pt',weights_only=True,map_location='cpu'))
    else:atomic_save(model.state_dict(), folder/'encoder.pt')
    model.eval();start=status['completed_rows']
    path=folder/'features.npy'
    if start and not path.exists():raise ValueError('Partial cache matrix missing')
    features=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float32',shape=(len(rows),DIMENSIONS[architecture]))
    loader=torch.utils.data.DataLoader(Images(rows[start:]),batch_size=batch_size,num_workers=0,shuffle=False)
    began=time.monotonic()
    with torch.inference_mode():
        for x,_ in loader:
            values=model(x).float().numpy()
            if not np.isfinite(values).all():raise ValueError('Nonfinite features')
            features[start:start+len(values)]=values;features.flush();start+=len(values)
            status.update(completed_rows=start, elapsed_seconds_since_resume=time.monotonic()-began)
            atomic_json(folder/'cache.json',status)
            if start%400<batch_size or start==len(rows):print(architecture, 'cached', start,'/',len(rows),flush=True)
    status.update(complete=True,features_sha256=sha(path),encoder_sha256=sha(folder/'encoder.pt'))
    atomic_json(folder/'cache.json',status)


def main():
    p=argparse.ArgumentParser();p.add_argument('--architectures',nargs='+',default=list(ARCHITECTURES));a=p.parse_args()
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());torch.set_num_threads(4)
    protocol=plan();print('Larger data split',protocol['counts'],flush=True)
    for architecture in a.architectures:extract(architecture,protocol)


if __name__=='__main__':main()
