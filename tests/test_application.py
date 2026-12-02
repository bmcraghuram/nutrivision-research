import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from nutrivision.api import create_app
from nutrivision.core import Calibration, prepare, read_image, summarize, MAX_BYTES
from nutrivision.store import HistoryStore
from nutrivision.prepare_food101 import select_rows, prepare as prepare_archive
from nutrivision.research_utils import validate_manifest, fit_temperature, nll, select_threshold
from nutrivision.report import bootstrap


def png():
    stream = io.BytesIO()
    Image.new('RGB', (30, 20), (100, 150, 200)).save(stream, format='PNG')
    return stream.getvalue()


class StubService:
    def load(self):
        pass
    def status(self):
        return {'ready': True, 'classes': ['a', 'b']}
    def predict(self, image, explain):
        c = Calibration(('a', 'b'), 1., .8, '0' * 64)
        return {**summarize([[2., 0.]], c), 'model_sha256': c.model_sha256, 'heatmap_png': None}


class CoreTests(unittest.TestCase):
    def test_decode_and_efficientnet_input(self):
        image, digest = read_image(png())
        self.assertEqual(len(digest), 64)
        array = prepare(image)
        self.assertEqual(array.shape, (1, 224, 224, 3))
        self.assertEqual(array.dtype, np.float32)
        self.assertEqual(float(array[0, 0, 0, 0]), 100)

    def test_bad_and_oversized_uploads(self):
        for data in (b'', b'not an image', b'x' * (MAX_BYTES + 1)):
            with self.assertRaises(ValueError):
                read_image(data)

    def test_calibration_registry_validation(self):
        valid = {'classes': ['a', 'b'], 'temperature': 1, 'threshold': .8, 'model_sha256': '0' * 64}
        self.assertEqual(Calibration.parse(valid).classes, ('a', 'b'))
        for update in ({'classes': ['a', 'a']}, {'temperature': 0}, {'threshold': float('nan')}, {'model_sha256': 'bad'}):
            with self.assertRaises(ValueError):
                Calibration.parse({**valid, **update})

    def test_abstention_entropy_and_output_shape(self):
        c = Calibration(('a', 'b'), 2, .8, '0' * 64)
        r = summarize([[0, 0]], c)
        self.assertEqual(r['decision'], 'abstained')
        self.assertAlmostEqual(r['normalized_entropy'], 1)
        self.assertEqual(summarize([[10, 0]], c)['decision'], 'accepted')
        with self.assertRaises(ValueError):
            summarize([[1, 2, 3]], c)

    def test_temperature_and_exact_target_coverage(self):
        z, y = [[8, 0], [8, 0], [0, 8], [0, 8]], [0, 1, 1, 0]
        t, _ = fit_temperature(z, y)
        self.assertLessEqual(nll(z, y, t), nll(z, y, 1))
        p = np.array([[.51+i*.04, .49-i*.04] for i in range(10)])
        threshold = select_threshold(p, .8)
        self.assertEqual(int(np.sum(p.max(axis=1) >= threshold)), 8)

    def test_bootstrap_reproducibility_and_degenerate_perfect_case(self):
        rows = [{'is_id': True, 'truth': 'a', 'probs': [.9, .1], 'confidence': .9, 'correct': True},
                {'is_id': False, 'truth': '', 'probs': [.5, .5], 'confidence': .5, 'correct': False}]
        result = bootstrap(rows, ['a', 'b'], .8, 20, 42)
        self.assertEqual(result, bootstrap(rows, ['a', 'b'], .8, 20, 42))
        self.assertEqual(result['accuracy_id']['lower_95'], 1)
        self.assertEqual(result['id_ood_auroc_max_probability']['lower_95'], 1)
        with self.assertRaises(ValueError):
            bootstrap(rows[:1], ['a', 'b'], .8, 20)


class APITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.client = TestClient(create_app(StubService(), Path(self.tmp.name) / 'history.db'))
    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def test_prediction_and_metadata_only_history(self):
        response = self.client.post('/api/predict?explain=true', files={'image': ('image.png', png(), 'image/png')})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result['decision'], 'accepted')
        history = self.client.get('/api/history').json()['items']
        self.assertEqual(history[0]['request_id'], result['request_id'])
        self.assertNotIn('heatmap_png', history[0])
        self.assertEqual(self.client.get('/api/history?limit=101').status_code, 422)

    def test_invalid_upload_and_missing_model(self):
        self.assertEqual(self.client.post('/api/predict', files={'image': ('bad.png', b'bad', 'image/png')}).status_code, 422)
        with patch.object(StubService, 'status', return_value={'ready': False}):
            self.assertEqual(self.client.post('/api/predict', files={'image': ('image.png', png(), 'image/png')}).status_code, 503)

    def test_static_health_and_openapi(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.get('/assets/app.js').status_code, 200)
        self.assertTrue(self.client.get('/api/health').json()['model']['ready'])
        self.assertIn('Prediction', self.client.get('/openapi.json').json()['components']['schemas'])

    def test_nutrition_notfound_and_external_failure(self):
        with patch('nutrivision.api.product_by_barcode', return_value=None):
            self.assertEqual(self.client.get('/api/products/12345678').status_code, 404)
        self.assertEqual(self.client.get('/api/products/bad').status_code, 422)
        from nutrivision.nutrition_api import LookupError
        with patch('nutrivision.api.search_products', side_effect=LookupError('offline')):
            self.assertEqual(self.client.get('/api/products/search?q=pizza').status_code, 502)


class DatasetTests(unittest.TestCase):
    def ids(self):
        return ([f'{c}/{i}' for c in ['a', 'b'] for i in range(20)],
                [f'{c}/test{i}' for c in ['a', 'b', 'c'] for i in range(4)])

    def test_reproducible_official_test_isolation(self):
        train, test = self.ids()
        rows = select_rows(train, test, ['a', 'b'], ['c'], 42, 20, 4)
        self.assertEqual(rows, select_rows(train, test, ['a', 'b'], ['c'], 42, 20, 4))
        self.assertTrue(all(r['split'] == 'test' for r in rows if r['source_split'] == 'official_test'))
        self.assertTrue(all(r['split'] == 'test' for r in rows if r['class_name'] == 'c'))
        self.assertEqual(sum(r['split'] == 'train' for r in rows), 32)

    def test_overlap_and_path_traversal_rejected(self):
        train, test = self.ids()
        for bad_train in (train + [test[0]], train + ['../outside'], train + [train[0]]):
            with self.assertRaises(ValueError):
                select_rows(bad_train, test, ['a', 'b'], ['c'], 42)

    def test_archive_to_real_manifest(self):
        import tarfile
        train, test = self.ids()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            archive = path / 'fixture.tar.gz'
            with tarfile.open(archive, 'w:gz') as tar:
                for name, content in [('food-101/meta/train.txt', '\n'.join(train).encode()), ('food-101/meta/test.txt', '\n'.join(test).encode())]:
                    info = tarfile.TarInfo(name); info.size = len(content); tar.addfile(info, io.BytesIO(content))
                for index, identifier in enumerate(train + test):
                    b = io.BytesIO(); Image.new('RGB', (8, 8), (index, 0, 0)).save(b, format='PNG'); content = b.getvalue()
                    info = tarfile.TarInfo('food-101/images/' + identifier + '.jpg'); info.size = len(content); tar.addfile(info, io.BytesIO(content))
            prepare_archive(archive, path / 'output', known=['a', 'b'], unknown=['c'], train_cap=20, test_cap=4)
            rows, classes = validate_manifest(path / 'output/manifest.csv')
            self.assertEqual(len(rows), 52)
            self.assertEqual(classes, ['a', 'b'])


if __name__ == '__main__':
    unittest.main()
