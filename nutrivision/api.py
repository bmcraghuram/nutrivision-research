import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import BoundedSemaphore
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from .core import MAX_BYTES, read_image
from .torch_inference import model_service as build_model_service
from .barcode import decode_barcodes
import json
import re
from .store import HistoryStore
from .schemas import Prediction
from .nutrition_api import product_by_barcode, search_products, nutrient_rows, LookupError

logger = logging.getLogger(__name__)


def create_app(service=None, database=None):
    model_service = service or build_model_service(os.getenv('NUTRIVISION_RUN', 'runs/historical_seed42'), os.getenv('NUTRIVISION_POLICY'))
    store = HistoryStore(database or os.getenv('NUTRIVISION_DATABASE', 'var/history.sqlite3'))
    admission = BoundedSemaphore(2)

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(model_service.load)
        yield

    app = FastAPI(title='NutriVision Research API', version='3.0.0', lifespan=lifespan)

    @app.get('/api/health')
    def health():
        return {'service': 'ok', 'model': model_service.status()}

    @app.post('/api/predict', response_model=Prediction)
    async def predict(image: UploadFile = File(...), explain: bool = Query(False)):
        if not admission.acquire(blocking=False):
            await image.close()
            raise HTTPException(429, 'Inference capacity reached. Retry shortly.')
        try:
            if not model_service.status()['ready']:
                raise HTTPException(503, 'Train a model and configure NUTRIVISION_RUN before inference.')
            data = await image.read(MAX_BYTES + 1)
            decoded, digest = await run_in_threadpool(read_image, data)
            start = time.perf_counter()
            result = await run_in_threadpool(model_service.predict, decoded, explain)
            result.update(request_id=str(uuid.uuid4()), created_at=datetime.now(timezone.utc).isoformat(),
                          image_sha256=digest, latency_ms=round((time.perf_counter() - start) * 1000, 1))
            await run_in_threadpool(store.add, result)
            return result
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception('Prediction failed')
            raise HTTPException(500, 'Prediction failed. See server logs.') from exc
        finally:
            await image.close()
            admission.release()

    @app.get('/api/history')
    def history(limit: int = Query(20, ge=1, le=100)):
        return {'items': store.recent(limit)}

    @app.get('/api/products/search')
    def search(q: str = Query(..., min_length=2, max_length=100)):
        try:
            products = search_products(q)
            return {'items': [{'code': p.get('code'), 'name': p.get('product_name'), 'brand': p.get('brands')} for p in products]}
        except LookupError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.get('/api/products/{barcode}')
    def product(barcode: str):
        try:
            p = product_by_barcode(barcode)
            if p is None:
                raise HTTPException(404, 'Product not found.')
            return {'code': p.get('code', barcode), 'name': p.get('product_name'), 'brand': p.get('brands'),
                    'nutrients': nutrient_rows(p), 'basis': 'per 100 g or 100 ml as recorded; verify package label'}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post('/api/barcodes/decode')
    async def barcode_image(image: UploadFile = File(...)):
        try:
            data = await image.read(MAX_BYTES + 1)
            decoded, digest = await run_in_threadpool(read_image, data)
            codes = await run_in_threadpool(decode_barcodes, decoded)
            return {'codes': codes, 'image_sha256': digest}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        finally:
            await image.close()

    evaluation_root = Path(os.getenv('NUTRIVISION_EVALUATIONS', 'evaluation')).resolve()

    @app.get('/api/evaluations')
    def evaluations():
        items = []
        if evaluation_root.is_dir():
            for folder in sorted(evaluation_root.iterdir(), reverse=True):
                if not folder.is_dir() or not re.fullmatch(r'[A-Za-z0-9_-]+', folder.name):
                    continue
                try:
                    status = json.loads((folder / 'STATUS.json').read_text())
                    if status['status'] != 'complete':
                        continue
                    result = json.loads((folder / 'report.json').read_text())
                    items.append({'name': folder.name, 'created_at': result['created_at'],
                                  'policy_sha256': result['policy_sha256'], 'method': result['policy']['method'],
                                  'metrics': result['metrics'], 'report_url': '/api/evaluations/' + folder.name + '/report'})
                except (OSError, ValueError, KeyError):
                    continue
        return {'items': items[:50]}

    @app.get('/api/evaluations/{name}/report', include_in_schema=False)
    def evaluation_report(name: str):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise HTTPException(404, 'Evaluation not found.')
        folder = (evaluation_root / name).resolve()
        if not folder.is_relative_to(evaluation_root):
            raise HTTPException(404, 'Evaluation not found.')
        try:
            if json.loads((folder / 'STATUS.json').read_text())['status'] != 'complete':
                raise HTTPException(404, 'Evaluation is incomplete.')
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(404, 'Evaluation not found.') from exc
        if not (folder / 'report.html').is_file():
            raise HTTPException(404, 'Report not found.')
        return FileResponse(folder / 'report.html')

    web = Path(__file__).resolve().parent / 'web'
    app.mount('/assets', StaticFiles(directory=web), name='assets')

    @app.get('/', include_in_schema=False)
    def index():
        return FileResponse(web / 'index.html')

    return app


app = create_app()
