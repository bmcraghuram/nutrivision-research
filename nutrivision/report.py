"""Bootstrap uncertainty and confusion matrices from a frozen run's test exports."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
from .evaluate_predictions import load_predictions, metrics


def bootstrap(rows, labels, threshold, repetitions=500, seed=42):
    if repetitions < 20:
        raise ValueError('Use at least 20 bootstrap repetitions.')
    known = [r for r in rows if r['is_id']]
    unknown = [r for r in rows if not r['is_id']]
    if not known or not unknown:
        raise ValueError('Bootstrap report requires known and unknown test examples.')
    rng = random.Random(seed)
    keys = ['accuracy_id', 'ece_id', 'nll_id', 'brier_id', 'id_ood_auroc_max_probability',
            'coverage_id', 'error_rate_accepted_id', 'acceptance_rate_ood']
    values = {k: [] for k in keys}
    for _ in range(repetitions):
        draw = rng.choices(known, k=len(known)) + rng.choices(unknown, k=len(unknown))
        result = metrics(draw, labels, threshold=threshold)
        for key in keys:
            if result[key] is not None:
                values[key].append(result[key])
    return {key: {'lower_95': float(np.quantile(v, .025)) if v else None,
                  'upper_95': float(np.quantile(v, .975)) if v else None,
                  'defined_replicates': len(v)} for key, v in values.items()}


def run(run_directory, repetitions, seed):
    directory = Path(run_directory)
    registry = json.loads((directory / 'calibration.json').read_text())
    groups, labels = load_predictions(directory / 'predictions.csv')
    results = []
    for (model, condition), rows in sorted(groups.items()):
        threshold = registry['comparison_thresholds'][model]
        confusion = [[0] * len(labels) for _ in labels]
        for row in rows:
            if row['is_id']:
                prediction = int(np.argmax(row['probs']))
                confusion[labels.index(row['truth'])][prediction] += 1
        results.append({'model': model, 'condition': condition, 'point_estimates': metrics(rows, labels, threshold=threshold),
                        'confidence_intervals': bootstrap(rows, labels, threshold, repetitions, seed),
                        'confusion_matrix_true_rows_predicted_columns': confusion})
    output = {'method': 'ID/OOD-stratified image bootstrap; percentile 95% intervals',
              'seed': seed, 'repetitions': repetitions, 'classes': labels, 'results': results,
              'limitations': 'Intervals assume independent images. Related captures require group bootstrap. '
                             'One-seed intervals do not measure training-seed variation or establish significance of method differences.'}
    (directory / 'statistical_report.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory')
    parser.add_argument('--repetitions', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run(args.run_directory, args.repetitions, args.seed)
