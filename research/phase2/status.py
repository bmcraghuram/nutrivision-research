"""Read-only execution progress; deliberately does not expose audit metrics."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from research.phase2.io import read_json


def status():
    root=Path('runs/phase2_v1');caches={};heads=[];running=[]
    for path in sorted(root.glob('*/cache.json')):
        data=read_json(path);caches[path.parent.name]=dict(rows=data['completed_rows'],complete=data['complete'])
    for path in sorted(root.glob('*/heads_summary.json')):heads.append(path.parent.name)
    for path in sorted((root/'adaptation').glob('*/history.json')):
        if not path.with_name('report.json').exists():
            history=read_json(path);running.append(dict(run=path.parent.name,epoch=history[-1]['epoch'] if history else 0))
    return dict(utc=datetime.now(timezone.utc).isoformat(),caches=caches,completed_head_architectures=heads,
                adaptation_complete=len(list((root/'adaptation').glob('*/report.json'))),adaptation_active=running,
                data_ablation_complete=len(list((root/'data_ablation').glob('*/report.json'))),selection_frozen=(root/'selection.json').exists(),
                publication_complete=Path('research/results/phase2_v1/STATUS.json').exists())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while True:
        value=status();print(json.dumps(value),flush=True)
        if not args.watch or value['publication_complete']:break
        time.sleep(50)
