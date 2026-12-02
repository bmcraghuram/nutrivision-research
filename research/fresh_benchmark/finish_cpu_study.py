"""Complete local pilot ablations and evidence packaging after baseline training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait-for-baseline',action='store_true');a=p.parse_args()
    output=Path('research/results/cpu_pilot');output.mkdir(parents=True,exist_ok=True)
    if a.wait_for_baseline:
        deadline=time.monotonic()+14400
        print('Waiting for the active baseline CPU pilot.',flush=True)
        while not Path('runs/cpu_pilot_v1/development_summary.json').exists():
            status=output/'execution_status.json'
            if status.exists() and json.loads(status.read_text())['returncode']!=0:raise RuntimeError('Baseline failed; inspect saved logs')
            if time.monotonic()>deadline:raise TimeoutError('Baseline is not complete; resume it before finishing analyses')
            time.sleep(5)
    os.environ['PYTHONPATH']=str(Path.cwd())+os.pathsep+os.environ.get('PYTHONPATH','')
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve())
    steps=[['research/fresh_benchmark/run_cpu_ablations.py']]
    steps += [['research/fresh_benchmark/analyze_development.py',root] for root in ('runs/cpu_pilot_v1','runs/cpu_pilot_noaug_v1','runs/cpu_pilot_nols_v1')]
    steps += [['research/fresh_benchmark/verify_pilot_application.py','runs/cpu_pilot_v1',str(output/'real_application_check.json')],
              ['research/fresh_benchmark/failure_contact.py'],['research/fresh_benchmark/summarize_pilot.py']]
    checks=[]
    with (output/'followup_execution.log').open('a',encoding='utf-8') as log:
        for step in steps:
            print('Executing',step,flush=True);started=time.monotonic()
            with subprocess.Popen([sys.executable,*step],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as proc:
                for line in proc.stdout:
                    clean=line.replace(str(Path.cwd()),'<workspace>').replace(str(Path.home()),'<user>')
                    log.write(clean);log.flush();print(clean,end='',flush=True)
                code=proc.wait()
            checks.append(dict(command=['python',*step],returncode=code,elapsed_seconds=time.monotonic()-started))
            (output/'followup_status.json').write_text(json.dumps(dict(steps=checks,status='failed' if code else 'in_progress'),indent=2))
            if code:raise SystemExit(code)
    (output/'followup_status.json').write_text(json.dumps(dict(steps=checks,status='complete'),indent=2))


if __name__=='__main__':main()
