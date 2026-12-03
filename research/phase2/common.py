"""Shared, versioned feature and data contracts for the second study."""
import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageOps
from research.fresh_benchmark.benchmark import KNOWN, OOD_DEV, OOD_TEST, make_model, tfms, split_indices, sha
from .io import atomic_json
from research.fresh_benchmark.validate_data import decontaminate

ARCHITECTURES = ('swin_t', 'convnext_tiny', 'efficientnet_v2_s', 'dinov2_vits14')
ROOT = Path('runs/phase2_v1')
DIMENSIONS = dict(efficientnet_v2_s=1280, convnext_tiny=768, swin_t=768, dinov2_vits14=384)


def encoder(architecture, pretrained, revision):
    model, _ = make_model(architecture, pretrained, revision)
    if architecture == 'efficientnet_v2_s': model.classifier = nn.Identity()
    elif architecture == 'convnext_tiny': model.classifier[-1] = nn.Identity()
    elif architecture == 'swin_t': model.head = nn.Identity()
    else: model[1] = nn.Identity()
    return model


class FeatureClassifier(nn.Module):
    def __init__(self, architecture, pretrained=False, revision=None):
        super().__init__()
        self.encoder = encoder(architecture, pretrained, revision)
        self.head = nn.Linear(DIMENSIONS[architecture], len(KNOWN))

    def embed(self, x):
        return nn.functional.normalize(self.encoder(x), dim=1)

    def forward(self, x):
        return self.head(self.embed(x))


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class Images(torch.utils.data.Dataset):
    def __init__(self, rows, augment=False):
        self.rows = rows
        self.transform = tfms(augment)

    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = (Path('data/food-101/images') / row['sample_id']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Image bytes changed: ' + row['sample_id'])
        with Image.open(io.BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
            return self.transform(image), row['label']


def plan():
    """Reuse the completed all-image audit; pin metadata and selected bytes."""
    from torchvision.datasets import Food101
    ROOT.mkdir(parents=True, exist_ok=True)
    snapshot = json.loads(Path('research/results/cpu_pilot/dataset_metadata_sha256.json').read_text())
    for filename, digest in snapshot['files'].items():
        if sha(Path('data/food-101/meta') / filename) != digest: raise ValueError('Changed official metadata')
    audit_path = Path('runs/cpu_pilot_v1/dataset_validation.json')
    old = json.loads(Path('runs/cpu_pilot_v1/protocol.json').read_text())
    if sha(audit_path) != old['dataset_validation_sha256']: raise ValueError('Changed full image audit')
    audit = json.loads(audit_path.read_text())
    base, test = Food101('data', split='train'), Food101('data', split='test')
    split = split_indices(base._labels, base.classes)
    test_ids = [i for i, y in enumerate(test._labels) if test.classes[y] in KNOWN + OOD_TEST]
    split, test_ids, excluded = decontaminate(base, test, split, test_ids, audit)
    hashes = {r['id']: r['sha256'] for r in audit['images_manifest']}
    rows = []
    for partition, indices in split.items():
        for i in indices:
            identifier = base._image_files[i].relative_to(base._images_folder).as_posix()
            cls = base.classes[base._labels[i]]
            rows.append(dict(sample_id=identifier, sha256=hashes[identifier[:-4]], source_class=cls,
                             label=KNOWN.index(cls) if cls in KNOWN else -1, partition=partition))
    # Selection/audit separation stays within development; final official test is closed.
    rng = np.random.default_rng(20261204)
    for partition in ('valid', 'ood_dev'):
        for cls in sorted({r['source_class'] for r in rows if r['partition'] == partition}):
            ids = [i for i, r in enumerate(rows) if r['partition'] == partition and r['source_class'] == cls]
            shuffled = rng.permutation(ids)
            for j, index in enumerate(shuffled):
                rows[index]['development_role'] = 'select' if j < len(shuffled)//2 else 'audit'
    revision = Path('data/pretrained/dinov2_revision.txt').read_text().strip()
    payload = dict(schema_version=2, study='phase2_v1', known=KNOWN, ood_dev=OOD_DEV, ood_test=OOD_TEST,
                   architectures=ARCHITECTURES, seeds=[42,43,44], feature_head_epochs=100,
                   head_lr=.003, head_weight_decay=.01, batch_size=256, label_smoothing=.1,
                   geometry=dict(pca_dimensions=64, covariance='LedoitWolf', knn_k=10),
                   selection=dict(target_calibration_coverage=.8, minimum_selection_coverage=.75,
                                  maximum_selection_accepted_error=.10,
                                  criterion='architecture mean known selection macro-F1; feasible score minimizing unfamiliar selection acceptance; lexical ties'),
                   dino_revision=revision, metadata_sha256=snapshot['files'], audit_sha256=sha(audit_path),
                   records=rows, counts={k:len(v) for k,v in split.items()},
                   excluded=excluded, reserved_test_indices=test_ids, test_predictions_allowed=False,
                   scope='Larger frozen-feature development study, not the full fine-tuning benchmark. Known/unknown selection and audit images are split within class. Audit uses previously inspected development categories, not independent new classes.',
                   preprocessing='EXIF RGB; resize256 center224 ImageNet normalization; L2 normalized encoder vector')
    path = ROOT/'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(payload)): raise ValueError('Phase 2 protocol changed')
    else: atomic_json(path, payload)
    return payload
