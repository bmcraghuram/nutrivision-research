"""Contract checks; synthetic pixels here are not research performance data."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from nutrivision.api import create_app
from nutrivision.core import read_image, prepare_views
from nutrivision.evaluate import evaluate, read_manifest, bootstrap
from nutrivision.inference import ModelService
from nutrivision.policy import freeze, resolve_policy, sha256, Policy


class PixelModel:
    def __call__(self, pixels, training=False):
        means = pixels.mean(axis=(1, 2))
        return np.stack([means[:, 0] / 50, means[:, 1] / 50], axis=1)


class FixtureService(ModelService):
    def load(self):
        self.policy = resolve_policy(self.run_dir, self.policy_path)
        self.calibration, self.model, self.error = self.policy, PixelModel(), None


class FinalPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run = self.root / 'run'; self.run.mkdir()
        (self.run / 'model.keras').write_bytes(b'synthetic fixture, not a Keras model')
        (self.run / 'calibration.json').write_text(json.dumps({'classes': ['a', 'b'], 'temperature': 2.,
            'threshold': .6, 'model_sha256': sha256(self.run / 'model.keras')}))
        self.rows = []
        for i, (label, color) in enumerate([('a', (200, 30, 0)), ('b', (20, 200, 0)), ('c', (90, 90, 0))]):
            path = self.root / f'{i}.png'; Image.new('RGB', (40, 31), color).save(path)
            self.rows.append({'sample_id': str(i), 'path': path.name, 'class_name': label, 'split': 'test', 'sha256': sha256(path)})
        self.manifest = self.root / 'manifest.csv'
        self.write_manifest(self.rows)

    def tearDown(self):
        self.tmp.cleanup()

    def write_manifest(self, rows):
        with self.manifest.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    def test_api_and_evaluator_export_identical_probabilities_and_decisions(self):
        for method in ['full', 'average']:
            policy = resolve_policy(self.run)
            path = self.run / (method + '.json')
            path.write_text(json.dumps({**policy.payload(), 'method': method}))
            service = FixtureService(self.run, path)
            with TestClient(create_app(service, self.root / (method + '.db'))) as client:
                responses = [client.post('/api/predict', files={'image': ('image.png', (self.root / row['path']).read_bytes(), 'image/png')}).json() for row in self.rows]
                evaluate(self.run, self.manifest, self.root / method, path, repetitions=20, service=service, progress=False)
                with (self.root / method / 'predictions.csv').open() as f:
                    exported = list(csv.DictReader(f))
                for api, row in zip(responses, exported):
                    np.testing.assert_array_equal(api['probabilities'], [float(row['prob_a']), float(row['prob_b'])])
                    self.assertEqual(api['decision'], row['decision'])
                    self.assertEqual(api['policy_sha256'], row['policy_sha256'])
                report = json.loads((self.root / method / 'report.json').read_text())
                self.assertEqual(report['metrics']['accuracy_id'], 1)
                self.assertEqual(report['metrics']['acceptance_rate_ood'], 0)

    def test_average_is_mean_of_probabilities_not_logits(self):
        s = FixtureService(self.run);s.load()
        s.policy = Policy.parse({**s.policy.payload(), 'method': 'average'})
        s.calibration = s.policy
        image = Image.new('RGB', (40, 30), (255, 0, 0))
        image.paste((0, 160, 0), (4, 3, 36, 27))
        from nutrivision.research_utils import softmax
        logits = s.model(prepare_views(image, 'average'))
        expected = softmax(logits, s.policy.temperature).mean(axis=0)
        np.testing.assert_allclose(s.predict(image)['probabilities'], expected)
        self.assertFalse(np.allclose(expected, softmax(logits.mean(axis=0)[None], s.policy.temperature)[0]))

    def test_changed_model_calibration_policy_rejected(self):
        path = self.run / 'policy.json';freeze(self.run, path)
        with self.assertRaises(FileExistsError):freeze(self.run, path)
        original = (self.run / 'calibration.json').read_text()
        (self.run / 'calibration.json').write_text(original + '\n')
        with self.assertRaises(ValueError):resolve_policy(self.run)
        (self.run / 'calibration.json').write_text(original)
        (self.run / 'model.keras').write_bytes(b'changed')
        with self.assertRaises(ValueError):resolve_policy(self.run)

    def test_manifest_ids_hashes_overlap_and_traversal(self):
        for rows in [self.rows + [self.rows[0]],
                     [{**self.rows[0], 'path': '../outside.png'}],
                     [{**self.rows[0], 'sha256': '0' * 64}],
                     self.rows + [{**self.rows[0], 'sample_id': 'train_copy', 'split': 'train'}]]:
            self.write_manifest(rows)
            with self.assertRaises(ValueError):read_manifest(self.manifest, ('a', 'b'))
        self.write_manifest(self.rows)
        with self.assertRaises(ValueError):read_manifest(self.manifest, ('a', 'b'), split='development')
        with self.assertRaises(ValueError):read_manifest(self.manifest, ('a', 'b'), forbidden_hashes=[self.rows[0]['sha256']])

    def test_failed_evaluation_and_existing_output_are_not_reported_complete(self):
        service = FixtureService(self.run)
        with patch.object(service, 'predict', side_effect=RuntimeError('failure')):
            with self.assertRaises(RuntimeError):evaluate(self.run, self.manifest, self.root / 'failed', service=service)
        self.assertEqual(json.loads((self.root / 'failed/STATUS.json').read_text())['status'], 'failed')
        with self.assertRaises(ValueError):evaluate(self.run, self.manifest, self.root / 'failed', service=service)

    def test_optical_barcode_route_and_missing_dependency(self):
        with TestClient(create_app(FixtureService(self.run), self.root / 'history.db')) as client:
            with patch('nutrivision.api.decode_barcodes', return_value=['12345678']):
                r = client.post('/api/barcodes/decode', files={'image': ('a.png', (self.root / '0.png').read_bytes(), 'image/png')})
                self.assertEqual(r.json()['codes'], ['12345678'])
            with patch('nutrivision.api.decode_barcodes', side_effect=RuntimeError('missing ZBar')):
                r = client.post('/api/barcodes/decode', files={'image': ('a.png', (self.root / '0.png').read_bytes(), 'image/png')})
                self.assertEqual(r.status_code, 503)

    def test_only_complete_evaluations_are_visible(self):
        service = FixtureService(self.run)
        with patch.dict('os.environ', {'NUTRIVISION_EVALUATIONS': str(self.root / 'reports')}):
            evaluate(self.run, self.manifest, self.root / 'reports/good', service=service, repetitions=10, progress=False)
            failed = self.root / 'reports/bad';failed.mkdir()
            (failed / 'STATUS.json').write_text('{"status":"failed"}')
            with TestClient(create_app(service, self.root / 'history.db')) as client:
                items = client.get('/api/evaluations').json()['items']
                self.assertEqual([i['name'] for i in items], ['good'])
                self.assertEqual(client.get(items[0]['report_url']).status_code, 200)
                self.assertEqual(client.get('/api/evaluations/bad/report').status_code, 404)


if __name__ == '__main__':
    unittest.main()
