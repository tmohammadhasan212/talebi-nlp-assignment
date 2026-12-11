"""Small CPU fixtures cover train-only fitting and recurrent sequence boundaries."""
import tempfile
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sentiment.neural import (Config, GRUClassifier, encode_batch, fit,
                              initialize_embeddings, load_checkpoint, predict, predict_tokens, run)


class NeuralTests(unittest.TestCase):
    def test_min_count_empty_vocabulary(self):
        with self.assertRaisesRegex(ValueError, 'min_count'):
            initialize_embeddings([['rare']], Config(min_count=2, word2vec_epochs=1))

    def test_unknown_empty_and_truncation(self):
        padded, lengths = encode_batch([[], ['new'], ['good', 'bad', 'new']],
                                       {'good': 2, 'bad': 3}, 2)
        self.assertEqual(lengths.tolist(), [1, 1, 2])
        self.assertEqual(padded.tolist(), [[1, 0], [1, 0], [2, 3]])

    def test_last_real_token_and_padding(self):
        torch.manual_seed(8)
        model = GRUClassifier(torch.randn(5, 6), 4).eval()
        # A short sequence gets the same state alone and in a longer padded batch.
        alone = model(torch.tensor([[2]]), torch.tensor([1]))
        batch = model(torch.tensor([[2, 0, 0], [2, 3, 4]]), torch.tensor([1, 3]))
        torch.testing.assert_close(alone[0], batch[0], atol=1e-6, rtol=1e-5)
        # Confirm GRU uses the last real token rather than the first token.
        different = model(torch.tensor([[2, 3], [2, 4]]), torch.tensor([2, 2]))
        self.assertFalse(torch.allclose(different[0], different[1]))

    def test_train_only_fit_checkpoint_and_prediction(self):
        train = [SimpleNamespace(id=f'train-{i}', text=text, label=label)
                 for i, (text, label) in enumerate([('خوب عالی', 1), ('بد سرد', 0)] * 4)]
        validation = [SimpleNamespace(id='val-1', text='ناشناخته عالی', label=1),
                      SimpleNamespace(id='val-2', text='', label=0)]
        config = Config(embedding_dim=8, hidden_dim=6, epochs=2,
                        word2vec_epochs=1, min_count=1, batch_size=4, threads=1)
        model, checkpoint, metadata = fit(train, validation, config)
        self.assertNotIn('ناشناخته', checkpoint['vocab'])
        self.assertEqual(len(metadata['history']), 2)
        self.assertIn(metadata['chosen_epoch'], [1, 2])
        labels = predict_tokens(model, [[], ['ناشناخته']], checkpoint['vocab'], config)
        self.assertEqual(len(labels), 2)
        self.assertTrue(all(label in [0, 1] for label in labels))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            torch.save(checkpoint, path)
            loaded, vocab, loaded_config = load_checkpoint(path)
            self.assertEqual(labels, predict_tokens(loaded, [[], ['ناشناخته']], vocab, loaded_config))
            self.assertEqual(labels, predict(path, ['', 'ناشناخته']))
            self.assertEqual(predict(path, []), [])

    def test_run_writes_each_test_id_once(self):
        splits = {
            'train': [SimpleNamespace(id=f't{i}', text=text, label=label)
                      for i, (text, label) in enumerate([('خوب', 1), ('بد', 0)] * 2)],
            'validation': [SimpleNamespace(id='v1', text='خوب', label=1),
                           SimpleNamespace(id='v2', text='بد', label=0)],
            'test': [SimpleNamespace(id='heldout-2', text='', label=0),
                     SimpleNamespace(id='heldout-1', text='ناشناخته', label=1)]}
        config = Config(embedding_dim=4, hidden_dim=4, epochs=1,
                        word2vec_epochs=1, min_count=1, batch_size=4, threads=1)
        with tempfile.TemporaryDirectory() as directory:
            with patch('sentiment.data.read_split', side_effect=lambda _, split: splits[split]) as reader:
                result = run(Path(directory), Path(directory) / 'output', config)
            self.assertEqual([call.args[1] for call in reader.call_args_list],
                             ['train', 'validation', 'test'])
            output = Path(directory) / 'output'
            with (output / 'predictions' / 'word2vec_gru.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(list(rows[0]), ['id', 'prediction'])
            self.assertEqual([row['id'] for row in rows], ['heldout-2', 'heldout-1'])
            self.assertEqual(result['test_prediction_passes'], 1)
            metadata = json.loads((output / 'experiments.json').read_text())
            self.assertEqual(metadata['tokens']['test']['oov_count'], 1)


if __name__ == '__main__':
    unittest.main()
