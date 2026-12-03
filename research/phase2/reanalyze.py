"""Hash-check compact evidence and reproduce results in a scratch copy."""
import argparse
from pathlib import Path
import shutil
import tempfile
import numpy as np
from research.phase2.analyze import load, analyze
from research.phase2.publish import diagnosis, adaptation_analysis, readout_analysis, digest


def equivalent(actual,expected):
    if isinstance(expected,dict):
        if actual.keys()!=expected.keys():raise ValueError('Reanalysis keys changed')
        for key in expected:equivalent(actual[key],expected[key])
    elif isinstance(expected,list):
        if len(actual)!=len(expected):raise ValueError('Reanalysis length changed')
        for a,b in zip(actual,expected):equivalent(a,b)
    elif isinstance(expected,float):
        if not np.isclose(actual,expected,rtol=1e-10,atol=1e-12):raise ValueError(f'Numerical result changed: {actual} versus {expected}')
    elif actual!=expected:raise ValueError('Reanalysis metadata changed')


def verify(root):
    root=Path(root);manifest=root/'evidence_manifest.json';hashed=0
    if manifest.exists():
        for relative,expected in load(manifest)['files'].items():
            if digest(root/relative)!=expected:raise ValueError('Published artifact changed: '+relative)
            hashed+=1
    expected={name:load(root/name) for name in ('analysis.json','pilot_interventions.json','adaptation_analysis.json','readout_analysis.json','numerical_verification.json')}
    with tempfile.TemporaryDirectory() as temporary:
        scratch=Path(temporary)/'evidence';shutil.copytree(root,scratch,ignore=shutil.ignore_patterns('figures'))
        analyze(scratch);diagnosis(scratch);adaptation_analysis(scratch);readout_analysis(scratch)
        for name,data in expected.items():equivalent(load(scratch/name),data)
    return dict(status='passed',hashed_files=hashed,models_loaded=False,images_loaded=False,
                scope='Saved primary/secondary metrics and paired-bootstrap analyses independently reproduced from compact evidence in a scratch directory.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('research/results/phase2_v1'));args=p.parse_args();print(verify(args.root),flush=True)
