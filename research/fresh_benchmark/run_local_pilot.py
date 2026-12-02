"""Run bounded real-data CPU experiments after acquisition completes.

This driver does not start or provision paid computing. It never scores test data.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-acquisition',action='store_true')
    a=parser.parse_args()
    if a.wait_for_acquisition:
        print('Waiting for the active official acquisition to finish.',flush=True)
        deadline=time.monotonic()+3600
        while not Path('data/acquisition.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('Acquisition not complete; resume acquisition separately')
            time.sleep(5)
    if not Path('data/acquisition.json').exists():raise RuntimeError('Run acquire.py first')
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve())
    revision=Path('data/pretrained/dinov2_revision.txt').read_text().strip()
    root=Path('runs/cpu_pilot_v1');logs=Path('research/results/cpu_pilot');logs.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'research/fresh_benchmark/benchmark.py','--data','data','--output',str(root),
             '--architectures','efficientnet_v2_s','convnext_tiny','swin_t','dinov2_vits14','--dino-revision',revision,
             '--seeds','42','43','44','--head-epochs','1','--epochs','1','--batch-size','8','--workers','0',
             '--threads','4','--device','cpu','--development-only','--pilot-per-class','10']
    if root.exists():command.append('--resume')
    started=time.monotonic()
    with (logs/'training.log').open('a',encoding='utf-8') as log:
        print('Executing bounded CPU pilot:', ' '.join(command[1:]),flush=True)
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as proc:
            for line in proc.stdout:
                # Preserve useful diagnostics without publishing machine-local user paths.
                clean=line.replace(str(Path.cwd()),'<workspace>').replace(str(Path.home()),'<user>')
                log.write(clean);log.flush();print(clean,end='',flush=True)
            code=proc.wait()
    (logs/'execution_status.json').write_text(json.dumps(dict(returncode=code,elapsed_seconds=time.monotonic()-started,
                  scope='Real-data CPU pilot only; no final test or final model selection',command=command[1:]),indent=2))
    if code:raise SystemExit(code)


if __name__=='__main__':main()
