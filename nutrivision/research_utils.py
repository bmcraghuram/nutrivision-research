"""Data validation and calibration helpers independently testable without TensorFlow."""
import csv
import hashlib
from pathlib import Path
import numpy as np


def validate_manifest(path):
    path = Path(path).resolve()
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        required = {'sample_id', 'path', 'class_name', 'split'}
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError('Manifest needs sample_id,path,class_name,split')
        rows = list(reader)
    if not rows:
        raise ValueError('Empty manifest')
    identifiers, hashes = set(), set()
    for row in rows:
        if None in row or any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError('Blank manifest field')
        if row['split'] not in ('train', 'calibration', 'validation', 'test'):
            raise ValueError('Unknown split')
        if row['sample_id'] in identifiers:
            raise ValueError('Duplicate sample_id')
        identifiers.add(row['sample_id'])
        image = (path.parent / row['path']).resolve()
        if not image.is_relative_to(path.parent):
            raise ValueError('Image path escapes manifest directory.')
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError('Duplicate image bytes; remove or group related images before splitting')
        hashes.add(digest)
        row['absolute_path'], row['sha256'] = str(image), digest
    classes = sorted({r['class_name'] for r in rows if r['split'] == 'train'})
    if len(classes) < 2:
        raise ValueError('At least two training classes required')
    for split in ('calibration', 'validation', 'test'):
        present = {r['class_name'] for r in rows if r['split'] == split}
        if not set(classes).issubset(present):
            raise ValueError(f'{split} must contain every known class')
    if any(r['class_name'] not in classes for r in rows if r['split'] in ('train', 'calibration')):
        raise ValueError('Calibration must use known-class images only')
    if not any(r['class_name'] not in classes for r in rows if r['split'] == 'test'):
        raise ValueError('Include held-out class images in test for OOD evaluation')
    return rows, classes


def softmax(logits, temperature=1.0):
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2 or not np.isfinite(logits).all() or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Finite 2-D logits and a positive finite temperature required')
    shifted = logits / temperature
    shifted -= shifted.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(logits, labels, temperature):
    raw = np.asarray(logits, dtype=float)
    if raw.ndim != 2 or not np.isfinite(raw).all() or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Finite logits and positive temperature required')
    z = raw / temperature
    labels = np.asarray(labels, dtype=int)
    if z.ndim != 2 or labels.shape != (len(z),) or not len(z) or np.any(labels < 0) or np.any(labels >= z.shape[1]):
        raise ValueError('Invalid calibration labels')
    m = z.max(axis=1)
    return float(np.mean(m + np.log(np.exp(z - m[:, None]).sum(axis=1)) - z[np.arange(len(z)), labels]))


def fit_temperature(logits, labels):
    temperatures = np.concatenate(([1.0], np.geomspace(.2, 5.0, 161)))
    losses = [nll(logits, labels, t) for t in temperatures]
    best = int(np.argmin(losses))
    return float(temperatures[best]), {'method': 'calibration_grid_search', 'range': [.2, 5.0],
                                     'at_boundary': bool(temperatures[best] in (.2, 5.0)),
                                     'calibration_nll_before': losses[0], 'calibration_nll_after': losses[best]}


def select_threshold(probabilities, target_coverage=.8):
    if not 0 < target_coverage <= 1:
        raise ValueError('Coverage must be in (0,1]')
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or not len(p) or p.shape[1] < 2 or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1):
        raise ValueError('Valid nonempty probability matrix required')
    confidence = p.max(axis=1)
    if not len(confidence):
        raise ValueError('Empty validation set')
    index = len(confidence) - int(np.ceil(target_coverage * len(confidence)))
    return float(np.sort(confidence)[index])
