"""Targeted real upstream retry and explicit offline local-model validation."""
import os
from pathlib import Path
import subprocess
import sys
import time
import httpx
from PIL import Image
from unittest.mock import patch
from research.phase4.common import ROOT,read,write


def run():
    checks=[];folder=ROOT/'application';rows=read('research/results/phase3_v1/external_manifest.json')
    for offline in (False,True):
        env=os.environ.copy();env.update(NUTRIVISION_PORT='18765',NUTRIVISION_DATABASE=str(folder/f'services_{offline}_{time.time_ns()}.sqlite3'),NUTRIVISION_OFFLINE='1' if offline else '0')
        log=(folder/f'services_{offline}.log').open('w',encoding='utf-8');p=subprocess.Popen([sys.executable,'-m','research.phase4.server'],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            with httpx.Client(base_url='http://127.0.0.1:18765',timeout=90) as client:
                for _ in range(240):
                    try:
                        r=client.get('/api/health')
                        if r.status_code==200 and r.json()['model']['ready']:break
                    except httpx.TransportError:pass
                    if p.poll() is not None:raise RuntimeError('Service validation server exited')
                    time.sleep(.5)
                else:raise RuntimeError('Service validation startup timeout')
                if not offline:
                    for code in ('3017620422003','5449000000996'):
                        r=client.get('/api/products/'+code);checks.append(dict(name='actual_http_nutrition_retry',status='passed' if r.status_code==200 else 'failed',code=code,status_code=r.status_code,response=r.json()))
                else:
                    r=client.get('/api/products/3017620422003');checks.append(dict(name='offline_nutrition_behavior',status='passed' if r.status_code==502 and 'offline' in r.json().get('detail','').lower() else 'failed',response=r.json()))
                    r=client.post('/api/predict',files={'image':('real.jpg',Path(rows[0]['path']).read_bytes(),'image/jpeg')});checks.append(dict(name='offline_actual_food_prediction',status='passed' if r.status_code==200 else 'failed',status_code=r.status_code,note='Explicit application offline flag + cached model. No OS-wide network blockade was applied.'))
        finally:
            p.terminate()
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
            log.close()
    # Exercise the actual fallback decoder while disabling only the optional ZBar import.
    from nutrivision.barcode import decode_barcodes
    with Image.open(folder/'barcode_fixture.png') as image,patch.dict(sys.modules,{'pyzbar.pyzbar':None}):
        codes=decode_barcodes(image);checks.append(dict(name='opencv_actual_decoder_fixture',status='passed' if '3017620422003' in codes else 'failed',codes=codes,scope='Generated barcode software fixture; actual OpenCV algorithm, not a mocked decoder or food-performance experiment.'))
    write(folder/'service_validation.json',dict(checks=checks,scope='Original upstream failure retained in application/result.json; these are separate actual retry/offline checks.'))
    print('Targeted live/offline checks completed',flush=True)


if __name__=='__main__':run()
