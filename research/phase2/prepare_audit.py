"""Restore the historical audit dependency without rerunning model optimization.

On a new machine this decodes the complete dataset for integrity fingerprints,
including test images, but performs no model inference or test-based fitting.
"""
import json
from pathlib import Path
import shutil
from research.fresh_benchmark.benchmark import sha
from research.fresh_benchmark.validate_data import validate


def prepare():
    published=Path('research/results/cpu_pilot/baseline/protocol.json');prior=json.loads(published.read_text())
    folder=Path('runs/cpu_pilot_v1');folder.mkdir(parents=True,exist_ok=True);audit=folder/'dataset_validation.json'
    if not audit.exists():
        validate('data',audit)
        if sha(audit)!=prior['dataset_validation_sha256']:
            # Preserve the original Windows serialization for cross-platform hashes.
            text=audit.read_text(encoding='utf-8');candidates=[text.encode('utf-8'),text.replace('\n','\r\n').encode('utf-8')]
            import hashlib
            matching=[raw for raw in candidates if hashlib.sha256(raw).hexdigest()==prior['dataset_validation_sha256']]
            if not matching:raise ValueError('Recomputed image fingerprints differ; use the pinned Pillow/NumPy environment and investigate data changes')
            audit.write_bytes(matching[0])
    if sha(audit)!=prior['dataset_validation_sha256']:raise ValueError('Existing historical audit changed')
    destination=folder/'protocol.json'
    if destination.exists():
        if json.loads(destination.read_text())!=prior:raise ValueError('Existing historical protocol differs')
    else:shutil.copy2(published,destination)
    print('Verified original audit/protocol dependency; no model or test predictions made',flush=True)


if __name__=='__main__':prepare()
