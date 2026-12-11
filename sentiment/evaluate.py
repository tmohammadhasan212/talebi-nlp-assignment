"""Evaluate five fixed held-out prediction files, with strict review-ID alignment.

No model fitting or selection occurs here. Label 0 is negative; label 1 positive.
Precision is TP/(TP+FP), recall TP/(TP+FN), F1 their harmonic mean;
zero denominators return zero. Macro scores average the two class scores.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .data import read_split

CLASSICAL_MODELS = ('nb_bow', 'nb_tfidf', 'lr_bow', 'lr_tfidf')
MODELS = CLASSICAL_MODELS + ('word2vec_gru',)
METRIC_FIELDS = ('model', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
                 'negative_precision', 'negative_recall', 'negative_f1', 'negative_support',
                 'positive_precision', 'positive_recall', 'positive_f1', 'positive_support',
                 'tn', 'fp', 'fn', 'tp')


def aligned_predictions(path: str | Path, test_ids: list[str]) -> list[int]:
    """Reject duplicate/missing/extra IDs; return predictions in test-file order."""
    if len(set(test_ids)) != len(test_ids) or any(not value for value in test_ids):
        raise ValueError('Test IDs must be nonempty and unique')
    predictions = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'id', 'prediction'}.issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: expected id,prediction columns')
        for row in reader:
            review_id = row['id']
            if not review_id or review_id in predictions:
                raise ValueError(f'{path}: empty or duplicate prediction ID {review_id!r}')
            raw = (row['prediction'] or '').strip()
            if raw not in {'0', '1'}:
                raise ValueError(f'{path}: nonbinary prediction {raw!r}')
            predictions[review_id] = int(raw)
    missing = set(test_ids) - predictions.keys()
    extra = predictions.keys() - set(test_ids)
    if missing or extra:
        raise ValueError(f'{path}: ID mismatch (missing={len(missing)}, extra={len(extra)})')
    return [predictions[review_id] for review_id in test_ids]


def compute_metrics(labels: list[int], predictions: list[int]) -> dict:
    if len(labels) != len(predictions) or not labels:
        raise ValueError('Expected nonempty labels and predictions of equal length')
    if any(value not in (0, 1) for value in labels + predictions):
        raise ValueError('Labels and predictions must be binary 0/1')
    tn = sum(true == 0 and pred == 0 for true, pred in zip(labels, predictions))
    fp = sum(true == 0 and pred == 1 for true, pred in zip(labels, predictions))
    fn = sum(true == 1 and pred == 0 for true, pred in zip(labels, predictions))
    tp = sum(true == 1 and pred == 1 for true, pred in zip(labels, predictions))
    result = {'accuracy': (tp + tn) / len(labels), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
    for name, correct, false_positive, false_negative in (('negative', tn, fn, fp), ('positive', tp, fp, fn)):
        precision = correct / (correct + false_positive) if correct + false_positive else 0.0
        recall = correct / (correct + false_negative) if correct + false_negative else 0.0
        result[f'{name}_precision'] = precision
        result[f'{name}_recall'] = recall
        result[f'{name}_f1'] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[f'{name}_support'] = correct + false_negative
    for metric in ('precision', 'recall', 'f1'):
        result[f'macro_{metric}'] = (result[f'negative_{metric}'] + result[f'positive_{metric}']) / 2
    return result


def _charts(rows: list[dict], output_dir: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(11, 5))
    metrics = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')
    for index, metric in enumerate(metrics):
        axis.bar([position + (index - 1.5) * .19 for position in range(len(rows))],
                 [row[metric] for row in rows], width=.19, label=metric.replace('_', ' '))
    axis.set_xticks(range(len(rows)), [row['model'] for row in rows])
    axis.set_ylim(0, 1.08)
    axis.set_ylabel('Held-out score (0 to 1)')
    axis.set_title('Fixed models on the same held-out test reviews')
    axis.legend(loc='lower left', ncol=2)
    figure.text(.5, .01, 'Macro = unweighted mean across negative (0) and positive (1); undefined class scores = 0.', ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .04, 1, 1))
    figure.savefig(output_dir / 'model_comparison.png', dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(12, 8))
    largest = max(max(row[key] for key in ('tn', 'fp', 'fn', 'tp')) for row in rows)
    for axis, row in zip(axes.flat, rows):
        matrix = [[row['tn'], row['fp']], [row['fn'], row['tp']]]
        axis.imshow(matrix, cmap='Blues', vmin=0, vmax=largest)
        for true in range(2):
            for pred in range(2):
                value = matrix[true][pred]
                axis.text(pred, true, str(value), ha='center', va='center', color='white' if value > largest / 2 else 'black', fontsize=12)
        axis.set_xticks((0, 1), ('Negative (0)', 'Positive (1)'))
        axis.set_yticks((0, 1), ('Negative (0)', 'Positive (1)'))
        axis.set_xlabel('Predicted label')
        axis.set_ylabel('True label')
        axis.set_title(row['model'])
    for axis in list(axes.flat)[len(rows):]:
        axis.set_axis_off()
    figure.suptitle('Held-out confusion matrices: rows = true, columns = predicted')
    figure.text(.5, .01, 'Cells: top-left TN, top-right FP, bottom-left FN, bottom-right TP. Counts; shared color scale.', ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .04, 1, .95))
    figure.savefig(output_dir / 'confusion_matrices.png', dpi=160)
    plt.close(figure)


def evaluate(split_dir: str | Path, classical_dir: str | Path, neural_dir: str | Path, output_dir: str | Path, *, charts: bool = True) -> list[dict]:
    test = read_split(split_dir, 'test')
    ids, labels = [review.id for review in test], [review.label for review in test]
    rows, errors = [], []
    for model in MODELS:
        root = Path(classical_dir) if model in CLASSICAL_MODELS else Path(neural_dir)
        predictions = aligned_predictions(root / 'predictions' / f'{model}.csv', ids)
        rows.append({'model': model, **compute_metrics(labels, predictions)})
        errors.extend((model, review_id, true, pred) for review_id, true, pred in zip(ids, labels, predictions) if true != pred)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'metrics.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (output / 'errors.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('model', 'id', 'true_label', 'prediction'))
        writer.writerows(errors)
    if charts:
        _charts(rows, output)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=Path('data/splits'))
    parser.add_argument('--classical-dir', type=Path, default=Path('runs/classical'))
    parser.add_argument('--neural-dir', type=Path, default=Path('runs/neural'))
    parser.add_argument('--output-dir', type=Path, default=Path('runs/evaluation'))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.split_dir, args.classical_dir, args.neural_dir, args.output_dir), indent=2))


if __name__ == '__main__':
    main()
