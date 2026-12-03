"""Evaluate exported classifier probabilities. Python standard library only.

All inputs must be held-out test predictions. This script does not train models,
choose thresholds, establish novelty, or validate explanation quality.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def auroc(positives, negatives):
    """Rank-based AUROC, with half credit for ties; None if a class is absent."""
    if not positives or not negatives:
        return None
    rows = sorted([(x, 1) for x in positives] + [(x, 0) for x in negatives])
    rank_sum = 0.0
    i = 0
    while i < len(rows):
        j = i + 1
        while j < len(rows) and rows[j][0] == rows[i][0]:
            j += 1
        mean_rank = ((i + 1) + j) / 2
        rank_sum += mean_rank * sum(label for _, label in rows[i:j])
        i = j
    n, m = len(positives), len(negatives)
    return (rank_sum - n * (n + 1) / 2) / (n * m)


def load_predictions(path):
    groups = defaultdict(list)
    seen = set()
    with open(path, newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        required = {'model', 'condition', 'sample_id', 'split', 'is_id', 'y_true'}
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError('Missing required columns or duplicate column names')
        columns = [name for name in fields if name.startswith('prob_')]
        labels = [name[5:] for name in columns]
        if len(labels) < 2 or any(not label for label in labels):
            raise ValueError('Provide at least two named prob_CLASS columns')
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'Line {line}: malformed CSV row')
            if row['split'] != 'test':
                raise ValueError(f'Line {line}: only held-out test predictions are allowed')
            if row['is_id'] not in ('0', '1'):
                raise ValueError(f'Line {line}: is_id must be 0 or 1')
            if any(not row[key].strip() for key in ('model', 'condition', 'sample_id')):
                raise ValueError(f'Line {line}: blank identifier')
            key = (row['model'], row['condition'], row['sample_id'])
            if key in seen:
                raise ValueError(f'Line {line}: duplicate sample within model and condition')
            seen.add(key)
            probs = [float(row[column]) for column in columns]
            if any(not math.isfinite(x) or x < 0 or x > 1 for x in probs):
                raise ValueError(f'Line {line}: probabilities must be finite and in [0,1]')
            if not math.isclose(sum(probs), 1, abs_tol=1e-6):
                raise ValueError(f'Line {line}: probabilities must sum to one')
            is_id = row['is_id'] == '1'
            truth = row['y_true']
            if is_id and truth not in labels:
                raise ValueError(f'Line {line}: unknown in-distribution class label')
            if not is_id and truth:
                raise ValueError(f'Line {line}: leave y_true blank for out-of-distribution inputs')
            prediction = max(range(len(probs)), key=probs.__getitem__)
            groups[key[:2]].append({'sample_id': row['sample_id'], 'is_id': is_id, 'confidence': probs[prediction],
                                    'correct': labels[prediction] == truth,
                                    'truth': truth, 'probs': probs})
    if not groups:
        raise ValueError('No prediction rows')
    return groups, labels


def metrics(rows, labels, bins=10, threshold=0.8):
    score_flags = ['acceptance_score' in r for r in rows]
    scored = bool(score_flags) and all(score_flags)
    if any(score_flags) and not scored:
        raise ValueError('Do not mix probability and arbitrary-score acceptance rows')
    if not isinstance(bins, int) or bins <= 0 or not math.isfinite(threshold) or (not scored and not 0 <= threshold <= 1):
        raise ValueError('Positive bins and a valid finite decision threshold required')
    if scored and any(not math.isfinite(r['acceptance_score']) for r in rows):
        raise ValueError('Decision scores must be finite')
    score = lambda row: row['acceptance_score'] if scored else row['confidence']
    known = [row for row in rows if row['is_id']]
    unknown = [row for row in rows if not row['is_id']]
    output = {'n_id': len(known), 'n_ood': len(unknown),
              'accuracy_id': None, 'nll_id': None, 'brier_id': None,
              'ece_id': None, 'class_recall_id': {},
              'id_ood_auroc_max_probability': auroc(
                  [r['confidence'] for r in known], [r['confidence'] for r in unknown]),
              'threshold_from_validation': threshold,
              'coverage_id': None, 'error_rate_accepted_id': None,
              'acceptance_rate_ood': None}
    if scored:
        output['id_ood_auroc_acceptance_score'] = auroc([score(r) for r in known], [score(r) for r in unknown])
    if known:
        n = len(known)
        output['accuracy_id'] = sum(r['correct'] for r in known) / n
        output['nll_id'] = sum(-math.log(max(r['probs'][labels.index(r['truth'])], 1e-15))
                               for r in known) / n
        output['brier_id'] = sum(sum((p - int(label == r['truth'])) ** 2
                                    for label, p in zip(labels, r['probs']))
                                 for r in known) / n
        buckets = defaultdict(list)
        for row in known:
            buckets[min(int(row['confidence'] * bins), bins - 1)].append(row)
        output['ece_id'] = sum(abs(sum(r['correct'] for r in bucket) / len(bucket)
                                   - sum(r['confidence'] for r in bucket) / len(bucket))
                                 * len(bucket) / n for bucket in buckets.values())
        for label in labels:
            subset = [r for r in known if r['truth'] == label]
            output['class_recall_id'][label] = (sum(r['correct'] for r in subset) / len(subset)
                                               if subset else None)
        accepted = [r for r in known if score(r) >= threshold]
        output['coverage_id'] = len(accepted) / n
        output['error_rate_accepted_id'] = (sum(not r['correct'] for r in accepted)
                                             / len(accepted) if accepted else None)
    if unknown:
        output['acceptance_rate_ood'] = sum(score(r) >= threshold for r in unknown) / len(unknown)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions')
    parser.add_argument('--output', required=True)
    parser.add_argument('--bins', type=int, default=10)
    parser.add_argument('--threshold', type=float, required=True,
                        help='Choose and freeze on validation data before test evaluation')
    args = parser.parse_args()
    groups, labels = load_predictions(args.predictions)
    result = {'warning': 'Metrics only; not a completed research study. AUROC positive class is ID.',
              'classes': labels, 'ece_bins': args.bins,
              'results': [{'model': model, 'condition': condition,
                           **metrics(rows, labels, args.bins, args.threshold)}
                          for (model, condition), rows in sorted(groups.items())]}
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
