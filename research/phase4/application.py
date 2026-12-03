"""Actual CPU-model HTTP/browser/resource checks; service failures recorded honestly."""
import concurrent.futures
from datetime import datetime,timezone
import io
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import httpx
import psutil
from research.phase4.common import ROOT,PUBLIC,read,write,sha,frozen_identity,arrays


def run():
    folder=ROOT/'application';folder.mkdir(exist_ok=True);env=os.environ.copy();env.update(NUTRIVISION_PORT='18764',NUTRIVISION_DATABASE=str(folder/f'history_{time.time_ns()}.sqlite3'))
    env['PLAYWRIGHT_BROWSERS_PATH']=str(Path('.research_browsers').resolve());log=(folder/'server.log').open('w',encoding='utf-8');start=time.monotonic()
    process=subprocess.Popen([sys.executable,'-m','research.phase4.server'],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));checks=[];resources=[];identity=frozen_identity()
    def check(name,passed,**details):checks.append(dict(name=name,status='passed' if passed else 'failed',**details));write(folder/'progress.json',checks)
    def memory():return psutil.Process(process.pid).memory_info().rss/(1024**2)
    try:
        with httpx.Client(base_url='http://127.0.0.1:18764',timeout=90) as client:
            for _ in range(240):
                if process.poll() is not None:raise RuntimeError('Server exited before readiness')
                try:
                    health=client.get('/api/health')
                    if health.status_code==200 and health.json()['model']['ready']:break
                except httpx.TransportError:pass
                time.sleep(.5)
            else:raise RuntimeError('Startup timeout')
            startup=time.monotonic()-start;resources.append(dict(name='startup',seconds=startup,rss_mb=memory()));check('model_loading',health.json()['model']['policy_sha256']==identity['deployment_sha256'],seconds=startup)
            rows=read('research/results/phase3_v1/external_manifest.json');bundle=arrays('research/results/phase3_v1/external/predictions.npz');selected=[0,10,25,40,65,85] if len(rows)>85 else list(range(6));latencies=[]
            from research.phase2.analyze import probabilities
            for index in selected:
                row=rows[index];raw=Path(row['path']).read_bytes();then=time.monotonic();r=client.post('/api/predict',files={'image':('real.jpg',raw,'image/jpeg')});wall=time.monotonic()-then
                if r.status_code!=200:check('real_photo_prediction',False,status_code=r.status_code,body=r.text[:200]);continue
                actual=r.json();expected=probabilities(bundle['logits'][index:index+1],identity['temperature'])[0]
                parity=np.allclose(actual['probabilities'],expected,atol=4e-6,rtol=4e-5) and np.isclose(actual['acceptance_score'],bundle['embedding_distance'][index],atol=2e-5)
                check('real_photo_prediction',bool(parity),sample_id=row['sample_id'],decision=actual['decision'],image_sha256=actual['image_sha256']);latencies.append(wall);resources.append(dict(name='prediction',seconds=wall,rss_mb=memory(),service_ms=actual['latency_ms']))
            def upload(_):
                with httpx.Client(timeout=120) as concurrent:
                    return concurrent.post('http://127.0.0.1:18764/api/predict',files={'image':('real.jpg',Path(rows[0]['path']).read_bytes(),'image/jpeg')}).status_code
            before=time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:statuses=list(pool.map(upload,range(6)))
            check('concurrent_requests',all(s in (200,429) for s in statuses) and 200 in statuses,status_codes=statuses,seconds=time.monotonic()-before,rss_mb=memory(),note='Admission limited to two; model lock serializes accepted predictions; 429 is intentional backpressure.')
            check('history',len(client.get('/api/history').json()['items'])>=len(selected));check('invalid_image',client.post('/api/predict',files={'image':('bad.jpg',b'invalid','image/jpeg')}).status_code==422)
            check('oversized_upload',client.post('/api/predict',files={'image':('bad.jpg',b'x'*(8*1024*1024+1),'image/jpeg')}).status_code==422)
            check('evaluation_reports',{r['name'] for r in client.get('/api/evaluations').json()['items']}=={'official','external','external_phase4'} and client.get('/api/evaluations/external_phase4/report').status_code==200)
            check('invalid_barcode',client.get('/api/products/not-a-barcode').status_code==422)
            # Genuine external API calls: retain success or the actual failure, never replace with mocks.
            for name,route in [('live_nutrition_lookup','/api/products/3017620422003'),('live_product_search','/api/products/search?q=Nutella')]:
                r=client.get(route);payload=r.json();check(name,r.status_code==200,status_code=r.status_code,response=payload,scope='Actual public Open Food Facts request; availability and source correctness not guaranteed.')
            # A generated standards barcode is a software-decoder fixture, not real-photo ML evidence.
            try:
                import barcode
                from barcode.writer import ImageWriter
                code=barcode.get('ean13','301762042200',writer=ImageWriter());stream=io.BytesIO();code.write(stream,options={'module_width':.4,'module_height':25,'quiet_zone':8});raw=stream.getvalue();(folder/'barcode_fixture.png').write_bytes(raw)
                r=client.post('/api/barcodes/decode',files={'image':('ean.png',raw,'image/png')});check('optical_barcode_decoder_fixture',r.status_code==200 and '3017620422003' in r.json().get('codes',[]),status_code=r.status_code,response=r.json(),scope='Generated EAN-13 software fixture; no camera-photographed package barcode validated.')
            except Exception as error:check('optical_barcode_decoder_fixture',False,error=str(error))
        # Real Chromium execution, desktop + mobile, including upload and network loss.
        from playwright.sync_api import sync_playwright
        os.environ['PLAYWRIGHT_BROWSERS_PATH']=env['PLAYWRIGHT_BROWSERS_PATH']
        screenshots=PUBLIC/'application';screenshots.mkdir(exist_ok=True,parents=True)
        with sync_playwright() as p:
            browser=p.chromium.launch(headless=True,args=['--disable-gpu']);context=browser.new_context(viewport={'width':1440,'height':1000});page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto('http://127.0.0.1:18764');page.wait_for_function("document.getElementById('status').textContent.includes('classes')")
            page.locator('#image-input').set_input_files(str(Path(rows[0]['path']).resolve()));page.locator('#analyze').click();page.wait_for_selector('#result:not([hidden])',timeout=90000);check('browser_actual_upload',page.locator('#prediction').inner_text()!='',javascript_errors=errors)
            with page.expect_download() as downloaded:page.locator('#export').click()
            exported=downloaded.value;exported.save_as(str(folder/'browser_export.json'));check('browser_prediction_export',read(folder/'browser_export.json')['model_sha256']==identity['model_sha256'])
            page.screenshot(path=str(screenshots/'desktop.png'),full_page=True)
            page.locator('#barcode').fill('invalid');page.locator('#barcode-form button').click();page.wait_for_selector('#message:not([hidden])');check('browser_invalid_input_message',page.locator('#message').inner_text()!='')
            context.set_offline(True);page.locator('#refresh').click();page.wait_for_timeout(300);check('browser_network_loss_message',page.locator('#message').inner_text()!='');context.set_offline(False)
            for width in (375,390,768):
                page.set_viewport_size({'width':width,'height':844});overflow=page.evaluate('document.documentElement.scrollWidth > window.innerWidth + 2');check('mobile_horizontal_overflow',not overflow,viewport_width=width,scroll_width=page.evaluate('document.documentElement.scrollWidth'))
            page.set_viewport_size({'width':390,'height':844});page.screenshot(path=str(screenshots/'mobile.png'),full_page=True)
            check('browser_javascript',not errors,errors=errors);browser.close()
        write(folder/'result.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),checks=checks,resources=resources,startup_seconds=startup,latency_median_seconds=float(np.median(latencies)),latency_p95_seconds=float(np.quantile(latencies,.95)),peak_sampled_rss_mb=max(r['rss_mb'] for r in resources),
                scope='Resources observed during concurrent research workload; sampled RSS is not a continuously measured peak. Local CPU deployment, not public hosting.',identity=identity))
    finally:
        process.terminate()
        try:process.wait(timeout=15)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        log.close()


if __name__=='__main__':run()
