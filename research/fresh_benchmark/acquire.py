"""Acquire the official archive with HTTP resume; validate before safe extraction."""
import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

URL = 'https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz'
MD5 = '85eeb15f3717b99a5da872d97d918f87'


def acquire(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'food-101.tar.gz'
    partial = root / 'food-101.tar.gz.part'
    if not archive.exists():
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(URL, headers={'Range': f'bytes={offset}-'} if offset else {})
        with urllib.request.urlopen(request, timeout=60) as response:
            resumed = response.status == 206
            if resumed and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                raise ValueError('Invalid resume response')
            with partial.open('ab' if resumed else 'wb') as target:
                shutil.copyfileobj(response, target, 1024 * 1024)
        partial.replace(archive)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with archive.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            md5.update(block); sha.update(block)
    if md5.hexdigest() != MD5:
        raise ValueError('Official archive MD5 mismatch; preserve and inspect archive')
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter='data')
    result = {'url': URL, 'bytes': archive.stat().st_size, 'md5': md5.hexdigest(),
              'sha256': sha.hexdigest(), 'status': 'archive_verified'}
    (root / 'acquisition.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    acquire(parser.parse_args().data)
