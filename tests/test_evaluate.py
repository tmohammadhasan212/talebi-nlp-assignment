import csv
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
from pathlib import Path
import unittest
from sentiment.evaluate import MODELS, aligned_predictions, compute_metrics, evaluate


class EvaluationTests(unittest.TestCase):
    def test_known_binary_metrics(self):
        result = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual([result[key] for key in ('tn', 'fp', 'fn', 'tp')], [1, 1, 0, 2])
        self.assertEqual(result['accuracy'], .75)
        self.assertAlmostEqual(result['macro_precision'], 5 / 6)
        self.assertAlmostEqual(result['macro_recall'], .75)
        self.assertAlmostEqual(result['macro_f1'], (2 / 3 + .8) / 2)
        self.assertEqual(result['negative_support'], 2)
        self.assertEqual(result['positive_support'], 2)
        self.assertEqual(compute_metrics([0], [1])['macro_f1'], 0)

    def _csv(self, path, header, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    def test_reversed_order_is_joined_by_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'predictions.csv'
            self._csv(path, ('id', 'prediction'), [('b', 1), ('a', 0)])
            self.assertEqual(aligned_predictions(path, ['a', 'b']), [0, 1])

    def test_bad_ids_and_labels_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'predictions.csv'
            for rows in ([('a', 0), ('a', 1)], [('a', 0)], [('a', 0), ('c', 1)], [('a', 2), ('b', 0)], [('a', '1.0'), ('b', 0)]):
                with self.subTest(rows=rows):
                    self._csv(path, ('id', 'prediction'), rows)
                    with self.assertRaises(ValueError):
                        aligned_predictions(path, ['a', 'b'])
            with self.assertRaises(ValueError):
                aligned_predictions(path, ['a', 'a'])
        for true, pred in (([], []), ([0], []), ([2], [0]), ([0], [-1])):
            with self.assertRaises(ValueError):
                compute_metrics(true, pred)

    def test_all_five_models_and_error_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._csv(root / 'splits/test.csv', ('id', 'text', 'label'), [('a', 'خوب', 1), ('b', 'بد', 0)])
            for model in MODELS:
                subdir = 'neural' if model == 'word2vec_gru' else 'classical'
                self._csv(root / subdir / 'predictions' / f'{model}.csv', ('id', 'prediction'), [('b', 1), ('a', 1)])
            rows = evaluate(root / 'splits', root / 'classical', root / 'neural', root / 'out', charts=False)
            self.assertEqual([row['model'] for row in rows], list(MODELS))
            self.assertTrue(all(row['accuracy'] == .5 for row in rows))
            with (root / 'out/errors.csv').open(encoding='utf-8') as handle:
                errors = list(csv.DictReader(handle))
            self.assertEqual(len(errors), 5)
            self.assertEqual(set(errors[0]), {'model', 'id', 'true_label', 'prediction'})
            self.assertTrue(all(row['id'] == 'b' for row in errors))

    def test_prediction_cli_loads_only_requested_kind(self):
        from sentiment.predict import main
        output = io.StringIO()
        selected = SimpleNamespace(predict=lambda path, texts: [1])
        with patch('sys.argv', ['predict', '--kind', 'classical', '--model', 'chosen.joblib', 'غذای خوب']):
            with patch('sentiment.predict.importlib.import_module', return_value=selected) as load:
                with contextlib.redirect_stdout(output):
                    main()
        load.assert_called_once_with('sentiment.classical')
        self.assertIn('positive', output.getvalue())
        self.assertIn('label=1', output.getvalue())
