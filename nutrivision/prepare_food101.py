"""Build a deterministic Food-101 image/label CSV from the official archive."""
import argparse
import csv
import hashlib
import json
import random
import tarfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

ARCHIVE_URL = 'https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz'
KNOWN = ['apple_pie', 'caesar_salad', 'chicken_curry', 'french_fries', 'hamburger',
         'ice_cream', 'omelette', 'pizza', 'spaghetti_bolognese', 'sushi']
UNKNOWN = ['baklava', 'edamame', 'escargots', 'foie_gras', 'seaweed_salad']


def download(destination, url=ARCHIVE_URL):
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Archive already exists; pass --archive to reuse it.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.partial')
    try:
        with urlopen(Request(url, headers={'User-Agent': 'NutriVisionResearch/2.0'}), timeout=60) as response, partial.open('wb') as handle:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 6 * 1024 ** 3:
                    raise ValueError('Archive exceeded expected size budget.')
                handle.write(chunk)
                if total % (100 * 1024 ** 2) < len(chunk):
                    print(f'Downloaded {total / 1024 ** 2:.0f} MiB', flush=True)
        partial.rename(destination)
    finally:
        if partial.exists():
            partial.unlink()


def select_rows(train_ids, test_ids, known, unknown, seed, train_cap=None, test_cap=None):
    if len(known) < 2 or not unknown or set(known) & set(unknown) or len(set(known)) != len(known) or len(set(unknown)) != len(unknown):
        raise ValueError('Use >=2 unique known classes and >=1 disjoint unknown class.')
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids) or set(train_ids) & set(test_ids):
        raise ValueError('Official source has duplicate or overlapping image identifiers.')
    for identifier in train_ids + test_ids:
        path = PurePosixPath(identifier)
        if len(path.parts) != 2 or '..' in path.parts or path.is_absolute() or not identifier:
            raise ValueError('Unsafe image identifier in metadata.')
    rng = random.Random(seed)
    rows = []
    for label in known:
        candidates = sorted(i for i in train_ids if i.split('/')[0] == label)
        rng.shuffle(candidates)
        if train_cap:
            candidates = candidates[:train_cap]
        if len(candidates) < 10:
            raise ValueError(f'Need at least 10 training-source images for {label}.')
        n_cal = max(1, len(candidates) // 10)
        for index, image in enumerate(candidates):
            split = 'calibration' if index < n_cal else 'validation' if index < 2 * n_cal else 'train'
            rows.append({'sample_id': image, 'path': 'images/' + image + '.jpg', 'class_name': label,
                         'split': split, 'source_split': 'official_train'})
    for label in known + unknown:
        candidates = sorted(i for i in test_ids if i.split('/')[0] == label)
        rng.shuffle(candidates)
        if test_cap:
            candidates = candidates[:test_cap]
        if not candidates:
            raise ValueError(f'No official test images for {label}.')
        rows.extend({'sample_id': i, 'path': 'images/' + i + '.jpg', 'class_name': label,
                     'split': 'test', 'source_split': 'official_test'} for i in candidates)
    return rows


def prepare(archive, output, seed=42, known=KNOWN, unknown=UNKNOWN, train_cap=None, test_cap=None):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be a new or empty directory.')
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as tar:
        def read_ids(name):
            member = tar.getmember('food-101/meta/' + name + '.txt')
            if not member.isfile() or member.size > 5_000_000:
                raise ValueError('Invalid metadata member.')
            return tar.extractfile(member).read().decode('utf-8').splitlines()
        train_ids, test_ids = read_ids('train'), read_ids('test')
        rows = select_rows(train_ids, test_ids, known, unknown, seed, train_cap, test_cap)
        # Never extract arbitrary archive paths, symlinks, or unselected files.
        for row in rows:
            member = tar.getmember('food-101/' + row['path'])
            if not member.isfile() or member.size > 10_000_000:
                raise ValueError('Invalid image member.')
            data = tar.extractfile(member).read()
            path = output / row['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            row['sha256'] = hashlib.sha256(data).hexdigest()
    with (output / 'manifest.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sample_id', 'path', 'class_name', 'split', 'source_split', 'sha256'])
        writer.writeheader()
        writer.writerows(rows)
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'calibration', 'validation', 'test')}
    (output / 'dataset_provenance.json').write_text(json.dumps({
        'dataset': 'Food-101', 'source': ARCHIVE_URL, 'seed': seed, 'known': known, 'unknown': unknown,
        'counts': counts, 'train_cap': train_cap, 'test_cap': test_cap,
        'policy': '80/10/10 official train -> train/calibration/validation; official test -> test only; held-out classes excluded from training',
        'license_note': 'Foodspotting image ownership; scientific-use terms apply; see dataset card.'}, indent=2) + '\n')
    print(json.dumps({'manifest': str(output / 'manifest.csv'), 'counts': counts}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', help='Existing food-101.tar.gz')
    source.add_argument('--download', action='store_true', help='Download the approximately 5 GB archive first')
    parser.add_argument('--archive-path', default='data/food-101.tar.gz')
    parser.add_argument('--output', default='data/food101_pilot')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-per-class', type=int, default=60)
    parser.add_argument('--test-per-class', type=int, default=20)
    parser.add_argument('--known', nargs='+', default=KNOWN)
    parser.add_argument('--unknown', nargs='+', default=UNKNOWN)
    args = parser.parse_args()
    if args.train_per_class < 10 or args.test_per_class < 1:
        parser.error('Use at least 10 training-source and 1 test image per class.')
    if args.download:
        download(args.archive_path)
    prepare(args.archive or args.archive_path, args.output, args.seed, args.known, args.unknown,
            args.train_per_class, args.test_per_class)
