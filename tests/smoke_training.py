"""Integration smoke test using synthetic pixels and random model initialization.

This verifies execution and artifact compatibility, not predictive performance.
Run explicitly: python -m tests.smoke_training
"""
import csv
import json
import tempfile
from argparse import Namespace
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from nutrivision.train import run
from nutrivision.inference import ModelService
from nutrivision.api import create_app
from nutrivision.report import run as statistical_report


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = []
        rng = np.random.default_rng(42)
        for split in ('train', 'calibration', 'validation', 'test'):
            for label in ('a', 'b'):
                name = f'{split}_{label}.png'
                Image.fromarray(rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(root / name)
                rows.append([name, name, label, split])
        Image.fromarray(rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(root / 'unknown.png')
        rows.append(['unknown', 'unknown.png', 'c', 'test'])
        manifest = root / 'manifest.csv'
        with manifest.open('w', newline='') as handle:
            writer = csv.writer(handle); writer.writerow(['sample_id', 'path', 'class_name', 'split']); writer.writerows(rows)
        run(Namespace(manifest=str(manifest), output=str(root / 'run'), head_epochs=1, fine_epochs=1,
                      batch_size=2, seed=42, coverage=.8, random_weights=True))
        registry = json.loads((root / 'run/calibration.json').read_text())
        assert registry['classes'] == ['a', 'b']
        statistical_report(root / 'run', 20, 42)
        assert len(json.loads((root / 'run/statistical_report.json').read_text())['results']) == 8
        service = ModelService(root / 'run')
        with TestClient(create_app(service, root / 'history.db')) as client:
            assert client.get('/api/health').json()['model']['ready']
            result = client.post('/api/predict?explain=true', files={'image': ('image.png', (root / 'test_a.png').read_bytes(), 'image/png')})
            assert result.status_code == 200, result.text
            assert result.json()['heatmap_png'].startswith('data:image/png;base64,')
            assert len(client.get('/api/history').json()['items']) == 1
        # Registry/model disagreement must never silently serve a model.
        registry['model_sha256'] = '0' * 64
        (root / 'run/calibration.json').write_text(json.dumps(registry))
        broken = ModelService(root / 'run'); broken.load()
        assert not broken.status()['ready']
        print('PASS: two training stages, calibration, test exports, serialization, API inference, Grad-CAM, history, hash mismatch rejection.')


if __name__ == '__main__':
    main()
