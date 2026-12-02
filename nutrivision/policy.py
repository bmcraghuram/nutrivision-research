"""Artifact-bound inference policies. Evaluation never fits a policy."""
import argparse
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
from .core import Calibration

PREPROCESSING = 'exif-rgb-lanczos224-pixels255-v1'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Policy:
    schema_version: int
    method: str
    classes: tuple
    temperature: float
    threshold: float
    model_sha256: str
    calibration_sha256: str
    preprocessing: str = PREPROCESSING
    center_fraction: float = 0.8
    source: str = 'calibration_registry'

    def payload(self):
        return asdict(self)

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.payload(), sort_keys=True, separators=(',', ':'),
                                         allow_nan=False).encode()).hexdigest()

    @classmethod
    def parse(cls, data):
        p = cls(**{**data, 'classes': tuple(data['classes'])})
        Calibration.parse({'classes': list(p.classes), 'temperature': p.temperature,
                           'threshold': p.threshold, 'model_sha256': p.model_sha256})
        if p.schema_version != 1 or p.method not in ('full', 'average') or p.preprocessing != PREPROCESSING:
            raise ValueError('Unsupported policy version, method or preprocessing.')
        if not math.isfinite(p.center_fraction) or p.center_fraction != 0.8:
            raise ValueError('Only the recorded 80% center crop is supported.')
        if len(p.calibration_sha256) != 64 or any(c not in '0123456789abcdef' for c in p.calibration_sha256):
            raise ValueError('Invalid calibration hash.')
        return p


def resolve_policy(run_dir, policy_path=None):
    run = Path(run_dir)
    raw = json.loads((run / 'calibration.json').read_text(encoding='utf-8'))
    cal = Calibration.parse(raw)
    model_hash, cal_hash = sha256(run / 'model.keras'), sha256(run / 'calibration.json')
    if model_hash != cal.model_sha256:
        raise ValueError('Model hash does not match calibration registry.')
    candidate = Path(policy_path) if policy_path else run / 'policy.json'
    if candidate.is_file():
        p = Policy.parse(json.loads(candidate.read_text(encoding='utf-8')))
    elif policy_path:
        raise FileNotFoundError(candidate)
    else:
        p = Policy(1, 'full', cal.classes, cal.temperature, cal.threshold, model_hash, cal_hash)
    if (p.model_sha256 != model_hash or p.calibration_sha256 != cal_hash or
            p.classes != cal.classes or p.temperature != cal.temperature):
        raise ValueError('Policy does not match this model/calibration pair.')
    return p


def freeze(run_dir, output, followup=None, seed=None, method='full'):
    """Copy a previously selected threshold; never select one from test labels."""
    p = resolve_policy(run_dir)
    raw = Calibration.parse(json.loads((Path(run_dir) / 'calibration.json').read_text(encoding='utf-8')))
    p = Policy.parse({**p.payload(), 'method': 'full', 'threshold': raw.threshold, 'source': 'calibration_registry'})
    if followup:
        data = json.loads(Path(followup).read_text(encoding='utf-8'))
        key = str(seed)
        if (data['model_hashes'].get(key) != p.model_sha256 or
                data['calibration_hashes'].get(key) != p.calibration_sha256):
            raise ValueError('Frozen follow-up identities do not match this run/seed.')
        if data['protocol']['center_fraction'] != 0.8:
            raise ValueError('Unexpected crop protocol.')
        p = Policy.parse({**p.payload(), 'method': method, 'threshold': data['policies'][key][method],
                          'source': f'frozen_followup:{sha256(followup)}:seed{seed}'})
    elif method != 'full':
        raise ValueError('Average requires the recorded frozen follow-up policy.')
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as f:
        json.dump(p.payload(), f, indent=2, allow_nan=False)
        f.write('\n')
    return p


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--run', required=True)
    a.add_argument('--output', required=True)
    a.add_argument('--followup')
    a.add_argument('--seed', type=int)
    a.add_argument('--method', choices=['full', 'average'], default='full')
    args = a.parse_args()
    print('Frozen policy:', freeze(args.run, args.output, args.followup, args.seed, args.method).digest)


if __name__ == '__main__':
    main()
