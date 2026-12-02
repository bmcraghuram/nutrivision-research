"""Record executed software checks separately from real research performance."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    output=Path('research/results/verification');output.mkdir(parents=True,exist_ok=True)
    commands=[['python','-m','unittest','discover','-s','tests','-v'],
              ['python','-m','unittest','discover','-s','research/fresh_benchmark','-p','test_benchmark.py','-v'],
              ['python','-m','compileall','-q','nutrivision','research','tests'],
              ['node','--check','nutrivision/web/app.js']]
    checks=[]
    for index,command in enumerate(commands):
        if command[0]=='python':command[0]=sys.executable
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace')
        raw=(result.stdout+result.stderr).replace(str(Path.cwd()),'<workspace>').replace(str(Path.home()),'<user>')
        (output/f'check_{index+1}.log').write_text(raw,encoding='utf-8')
        checks.append(dict(command=['python' if c==sys.executable else c for c in command],returncode=result.returncode,log=f'check_{index+1}.log'))
        print(command[1:],result.returncode,flush=True)
    names=['torch','torchvision','numpy','scipy','scikit-learn','Pillow','matplotlib','fastapi','uvicorn','httpx','python-multipart']
    versions={name:importlib.metadata.version(name) for name in names}
    (output/'requirements-executed.txt').write_text('\n'.join(f'{name}=={version}' for name,version in versions.items())+'\n')
    import torch
    state=dict(python=platform.python_version(),platform=platform.system(),logical_cpus=os.cpu_count(),cuda_available=torch.cuda.is_available(),torch_build=torch.__version__,packages=versions,
               checks=checks,scope='Software correctness checks include synthetic fixtures, which are not research performance evidence')
    (output/'software_checks.json').write_text(json.dumps(state,indent=2))
    if any(c['returncode'] for c in checks):raise SystemExit(1)


if __name__=='__main__':main()
