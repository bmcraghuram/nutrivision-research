"""Recompute the public numeric bundle without image/checkpoint access."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import argparse


def main(scratch=None, result_path=None):
    output=Path('research/results/cpu_pilot')
    items=json.loads((output/'artifact_manifest.json').read_text())['artifacts'];verified=0
    for item in items:
        original=Path(item['path'])
        if original.suffix!='.npz':continue
        public=output/item['experiment']/original.parent.name/original.name
        raw=public.read_bytes()
        if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Published prediction copy mismatch')
        verified+=1
    scratch=Path(scratch or 'runs/published_numeric_reanalysis')
    if scratch.exists():raise FileExistsError('Preserve prior reanalysis; use a new scratch destination')
    shutil.copytree(output/'baseline',scratch)
    commands=[['research/fresh_benchmark/analyze_development.py',str(scratch)],
              ['research/fresh_benchmark/report.py',str(scratch),'--development','--replicates','1000']]
    for command in commands:subprocess.run([sys.executable,*command],check=True)
    names=['development_analysis.json','development_ablation.csv','development_paired_bootstrap.json','development_model_comparison.csv']
    checks=[]
    for name in names:
        actual=(scratch/name).read_bytes();expected=(output/'baseline'/name).read_bytes()
        if actual!=expected:raise ValueError(f'Numerical reanalysis differs: {name}')
        checks.append(dict(file=name,byte_identical=True,sha256=hashlib.sha256(actual).hexdigest()))
    result=dict(status='passed',published_prediction_arrays_verified=verified,numerical_reanalysis=checks,
                scope='Reanalysis uses only the versioned numeric bundle; no image, pretrained-weight or checkpoint reads/downloads. Python benchmark dependencies are still required.')
    destination=Path(result_path or 'runs/published_reanalysis_check.json');destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scratch');p.add_argument('--output');a=p.parse_args();main(a.scratch,a.output)
