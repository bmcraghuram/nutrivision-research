"""Evaluate the exact application pipeline on an image manifest, without fitting."""
import argparse
import csv
from datetime import datetime, timezone
import html
import json
import platform
from pathlib import Path
import numpy as np
from .core import read_image
from .evaluate_predictions import metrics
from .inference import ModelService
from .torch_inference import model_service as build_model_service
from .policy import sha256, resolve_policy


def read_manifest(manifest, classes, split='test', data_root=None, forbidden_hashes=()):
    manifest = Path(manifest).resolve()
    root = Path(data_root).resolve() if data_root else manifest.parent
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if not {'sample_id', 'path', 'class_name', 'split'}.issubset(names) or len(names) != len(set(names)):
            raise ValueError('Manifest requires unique sample_id,path,class_name,split columns.')
        all_rows = list(reader)
    if split not in ('test', 'fresh_test'):
        raise ValueError('Evaluation only accepts test or fresh_test; no development fitting.')
    ids, hashes, selected, fitting_hashes = set(), set(), [], set(forbidden_hashes)
    for row in all_rows:
        if None in row or any(not row.get(k, '').strip() for k in ('sample_id', 'path', 'class_name', 'split')):
            raise ValueError('Malformed or blank manifest entry.')
        if row['sample_id'] in ids:
            raise ValueError('Duplicate manifest sample ID.')
        ids.add(row['sample_id'])
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing image or path outside data root: {row['path']}")
        digest = sha256(path)
        if row.get('sha256') and row['sha256'] != digest:
            raise ValueError(f"Image checksum mismatch: {row['sample_id']}")
        if row['split'] in ('train', 'calibration', 'validation', 'development'):
            fitting_hashes.add(digest)
        if row['split'] != split:
            continue
        if digest in hashes:
            raise ValueError('Duplicate evaluation image bytes.')
        hashes.add(digest)
        known = row['class_name'] in classes
        if row.get('is_id') not in (None, '', str(int(known))):
            raise ValueError('is_id disagrees with frozen model class registry.')
        selected.append({**row, 'absolute_path': str(path), 'sha256': digest, 'known': known})
    if not selected:
        raise ValueError('No images in the selected test split.')
    if hashes & fitting_hashes:
        raise ValueError('Evaluation image bytes overlap fitting/development images.')
    return selected


def bootstrap(rows, classes, threshold, repetitions=1000, seed=42):
    """Resample within source class; conditions and policy remain fixed."""
    rng = np.random.default_rng(seed)
    groups = {}
    for row in rows:
        groups.setdefault(row['source_class'], []).append(row)
    keys = ['accuracy_id', 'coverage_id', 'error_rate_accepted_id', 'acceptance_rate_ood']
    values = {k: [] for k in keys}
    for _ in range(repetitions):
        sample = [group[i] for group in groups.values()
                  for i in rng.integers(0, len(group), len(group))]
        m = metrics(sample, classes, threshold=threshold)
        for key in keys:
            if m[key] is not None:
                values[key].append(m[key])
    return {k: {'lower_95': float(np.quantile(v, .025)) if v else None,
                'upper_95': float(np.quantile(v, .975)) if v else None,
                'valid_replicates': len(v)} for k, v in values.items()}


def diagnostics(rows, classes, threshold):
    score = lambda row: row.get('acceptance_score', row['confidence'])
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    known = [r for r in rows if r['is_id']]
    for row in known:
        matrix[classes.index(row['truth']), int(np.argmax(row['probs']))] += 1
    class_rows = []
    for label in sorted({r['source_class'] for r in rows}):
        subset = [r for r in rows if r['source_class'] == label]
        accepted = [r for r in subset if score(r) >= threshold]
        class_rows.append({'class': label, 'n': len(subset), 'known': subset[0]['is_id'],
                           'acceptance': len(accepted) / len(subset),
                           'accuracy': sum(r['correct'] for r in subset) / len(subset) if subset[0]['is_id'] else None})
    reliability = []
    for i in range(10):
        group = [r for r in known if min(int(r['confidence'] * 10), 9) == i]
        reliability.append({'lower': i / 10, 'upper': (i + 1) / 10, 'n': len(group),
                            'confidence': np.mean([r['confidence'] for r in group]).item() if group else None,
                            'accuracy': np.mean([r['correct'] for r in group]).item() if group else None})
    ordered = sorted(known, key=lambda r: -score(r))
    curve, wrong = [], 0
    for i, row in enumerate(ordered, 1):
        wrong += int(not row['correct'])
        if i == len(ordered) or score(ordered[i]) != score(row):
            curve.append({'threshold': score(row), 'coverage': i / len(ordered), 'risk': wrong / i})
    return {'confusion_matrix': matrix.tolist(), 'per_class': class_rows,
            'reliability_bins': reliability, 'risk_coverage_diagnostic': curve}


def write_csv(path, rows):
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_html(path, report):
    def table(rows):
        if not rows:
            return '<p>No rows</p>'
        fields = list(rows[0])
        return '<table><thead><tr>' + ''.join('<th>' + html.escape(k) + '</th>' for k in fields) + '</tr></thead><tbody>' + ''.join(
            '<tr>' + ''.join('<td>' + html.escape(str(r[k])) + '</td>' for k in fields) + '</tr>' for r in rows) + '</tbody></table>'
    m = report['metrics']
    summary = [{'metric': k, 'value': v} for k, v in m.items() if not isinstance(v, dict)]
    text = '<!doctype html><meta charset="utf-8"><title>NutriVision evaluation</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px;color:#18232b}table{border-collapse:collapse;width:100%;margin:24px 0}td,th{border:1px solid #dbe1e6;padding:10px;text-align:left}th{background:#edf3f6}code{overflow-wrap:anywhere}</style>'
    text += '<h1>NutriVision application evaluation</h1><p>Model and policy are frozen. These results describe this sample; an inspected sample is not a new independent confirmation.</p>'
    text += '<p>Policy <code>' + report['policy_sha256'] + '</code></p><h2>Metrics</h2>' + table(summary)
    text += '<h2>Class stratified bootstrap intervals</h2>' + table([{'metric': k, **v} for k, v in report['intervals'].items()])
    text += '<h2>Per class results</h2>' + table(report['diagnostics']['per_class'])
    text += '<h2>Confidence reliability</h2>' + table(report['diagnostics']['reliability_bins'])
    text += '<h2>Confusion matrix</h2>' + table([{'true_class': c, **dict(zip(report['classes'], row))}
                                                         for c, row in zip(report['classes'], report['diagnostics']['confusion_matrix'])])
    text += '<p>Row labels are truth; columns are predicted class. Risk coverage values in report.json are descriptive diagnostics and do not refit the deployed threshold.</p>'
    Path(path).write_text(text, encoding='utf-8')


def evaluate(run, manifest, output, policy=None, split='test', data_root=None, repetitions=1000,
             seed=42, service=None, progress=True):
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError('Bootstrap repetitions must be positive.')
    run, manifest, output = Path(run).resolve(), Path(manifest).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new evaluation directory; existing evaluations are preserved.')
    service = service or build_model_service(run, policy)
    service.load()
    if not service.status()['ready']:
        raise RuntimeError(service.status()['detail'])
    frozen = service.policy
    manifest_hash = sha256(manifest)
    forbidden = set()
    provenance = run / 'provenance.json'
    if provenance.is_file():
        for r in json.loads(provenance.read_text()).get('images', []):
            if r.get('split') in ('train', 'calibration', 'validation', 'development') and r.get('sha256'):
                forbidden.add(r['sha256'])
    source = read_manifest(manifest, frozen.classes, split, data_root, forbidden)
    output.mkdir(parents=True)
    (output / 'STATUS.json').write_text(json.dumps({'status': 'running', 'policy_sha256': frozen.digest}))
    export, metric_rows = [], []
    try:
        for i, row in enumerate(source, 1):
            image, image_hash = read_image(Path(row['absolute_path']).read_bytes())
            if image_hash != row['sha256']:
                raise ValueError('Image changed after manifest validation.')
            prediction = service.predict(image, False)
            p = prediction['probabilities']
            metric_rows.append({'sample_id': row['sample_id'], 'source_class': row['class_name'],
                                'is_id': row['known'], 'truth': row['class_name'] if row['known'] else '',
                                'correct': row['known'] and prediction['predicted_class'] == row['class_name'],
                                'confidence': prediction['confidence'], 'probs': p})
            if prediction.get('acceptance_score') is not None:
                metric_rows[-1]['acceptance_score'] = prediction['acceptance_score']
            export.append({'sample_id': row['sample_id'], 'source_class': row['class_name'], 'split': split,
                           'is_id': int(row['known']), 'image_sha256': image_hash,
                           'predicted_class': prediction['predicted_class'], 'decision': prediction['decision'],
                           'confidence': prediction['confidence'], 'threshold': frozen.threshold,
                           'model_sha256': frozen.model_sha256, 'policy_sha256': frozen.digest,
                           **dict(zip(['prob_' + c for c in frozen.classes], p))})
            if prediction.get('acceptance_score') is not None:
                export[-1].update(acceptance_score=prediction['acceptance_score'],acceptance_method=prediction['acceptance_method'],
                                  probability_threshold=prediction['threshold'])
            if progress and (i % 25 == 0 or i == len(source)):
                print(f'Evaluated {i}/{len(source)}', flush=True)
        if (run / 'deployment.json').is_file():
            current_digest = sha256(run / 'deployment.json')
            if sha256(run / 'model.pt') != frozen.model_sha256:
                raise ValueError('PyTorch checkpoint changed during evaluation.')
        else:
            current_digest = resolve_policy(run, policy).digest
        if sha256(manifest) != manifest_hash or current_digest != frozen.digest:
            raise ValueError('Manifest/model/calibration/policy changed during evaluation.')
        if hasattr(service, 'verify_artifacts'):
            service.verify_artifacts()
        if any(sha256(row['absolute_path']) != row['sha256'] for row in source):
            raise ValueError('Image bytes changed during evaluation.')
        summary = metrics(metric_rows, list(frozen.classes), threshold=frozen.threshold)
        report = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
                  'classes': list(frozen.classes), 'policy': frozen.payload(), 'policy_sha256': frozen.digest,
                  'manifest_sha256': manifest_hash, 'split': split,
                  'pipeline': 'ModelService.predict used by POST /api/predict',
                  'metrics': summary, 'intervals': bootstrap(metric_rows, list(frozen.classes), frozen.threshold, repetitions, seed),
                  'bootstrap': {'repetitions': repetitions, 'seed': seed, 'unit': 'image within source class',
                                'scope': 'single fixed model; group/seed uncertainty not estimated'},
                  'diagnostics': diagnostics(metric_rows, list(frozen.classes), frozen.threshold),
                  'software': {'python': platform.python_version(), 'numpy': np.__version__},
                  'limits': 'Byte overlap screening only; related photos and pretraining overlap remain unaudited. No threshold fitting, nutrient estimation or new confirmation is implied.'}
        write_csv(output / 'predictions.csv', export)
        (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (output / 'policy.json').write_text(json.dumps(frozen.payload(), indent=2), encoding='utf-8')
        write_html(output / 'report.html', report)
        (output / 'STATUS.json').write_text(json.dumps({'status': 'complete', 'n': len(source), 'policy_sha256': frozen.digest}))
        return report
    except Exception:
        (output / 'STATUS.json').write_text(json.dumps({'status': 'failed', 'policy_sha256': frozen.digest}))
        raise


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--run', required=True)
    a.add_argument('--manifest', required=True)
    a.add_argument('--output', required=True)
    a.add_argument('--policy')
    a.add_argument('--split', choices=['test', 'fresh_test'], default='test')
    a.add_argument('--data-root')
    a.add_argument('--bootstrap', type=int, default=1000)
    a.add_argument('--seed', type=int, default=42)
    args = a.parse_args()
    evaluate(args.run, args.manifest, args.output, args.policy, args.split, args.data_root, args.bootstrap, args.seed)


if __name__ == '__main__':
    main()
