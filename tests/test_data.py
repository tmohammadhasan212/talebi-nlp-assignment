import csv
from dataclasses import FrozenInstanceError
import tempfile
from pathlib import Path
import unittest
from sentiment.data import prepare, read_split


class DataTests(unittest.TestCase):
    def test_blanks_duplicates_precedence_and_semantic_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, out = root / 'raw', root / 'splits'
            raw.mkdir()
            rows = {
                'train': [('كِتاب\u200cها', 'HAPPY', '0'), ('کتاب ها', 'SAD', '1'), ('  ', 'SAD', '1'), ('عالی', 'HAPPY', '0')],
                'validation': [('کتاب ها', 'SAD', '1'), ('بد', 'SAD', '1'), ('بد', 'SAD', '1')],
                'test': [('عالی', 'HAPPY', '0'), ('تازه', 'HAPPY', '0')],
            }
            for split, values in rows.items():
                with (raw / f'{split}.csv').open('w', encoding='utf-8', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(('comment', 'label', 'label_id'))
                    writer.writerows(values)
            manifest = prepare(raw, out, chart=False)
            train = read_split(out, 'train')
            self.assertEqual([(r.id, r.label) for r in train], [('train-000000', 1), ('train-000003', 1)])
            self.assertEqual([r.text for r in read_split(out, 'validation')], ['بد'])
            self.assertEqual([r.text for r in read_split(out, 'test')], ['تازه'])
            stats = manifest['splits']
            self.assertEqual(stats['train']['blank_count'], 1)
            self.assertEqual(stats['train']['duplicate_within_split_count'], 1)
            self.assertEqual(stats['validation']['duplicate_across_split_count'], 1)
            self.assertEqual(stats['validation']['duplicate_within_split_count'], 1)
            self.assertEqual(stats['validation']['conflicting_duplicate_label_count'], 1)
            with self.assertRaises(FrozenInstanceError):
                train[0].label = 0
            self.assertEqual(manifest, prepare(raw, out, chart=False))

    def test_unknown_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'train.csv').write_text('comment,label\nمتن,UNKNOWN\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unknown label'):
                prepare(root, root / 'out', chart=False)
