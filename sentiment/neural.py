"""Train-only Word2Vec initialization and a CPU GRU sentiment classifier."""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import gensim
import sklearn
import torch
from gensim.models import Word2Vec
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from sentiment.text import tokenize

PAD, UNK = 0, 1


@dataclass(frozen=True)
class Config:
    seed: int = 42
    embedding_dim: int = 64
    hidden_dim: int = 48
    max_tokens: int = 64
    batch_size: int = 128
    epochs: int = 6
    word2vec_epochs: int = 5
    min_count: int = 2
    learning_rate: float = 0.002
    threads: int = 4

    def __post_init__(self):
        for key in ('embedding_dim', 'hidden_dim', 'max_tokens', 'batch_size',
                    'epochs', 'word2vec_epochs', 'min_count', 'threads'):
            if getattr(self, key) < 1:
                raise ValueError(f'{key} must be positive')
        if self.batch_size > 512 or self.max_tokens > 512 or self.threads > 8:
            raise ValueError('CPU limits: batch_size/max_tokens <= 512; threads <= 8')
        if self.learning_rate <= 0:
            raise ValueError('learning_rate must be positive')


def stable_hash(word: str) -> int:
    """Avoid Python's process-randomized hash in Gensim initialization."""
    return int.from_bytes(hashlib.sha256(word.encode('utf-8')).digest()[:8], 'little')


def prepare_tokens(records):
    # Keep function words, negation, and surface forms for embedding context.
    return [tokenize(row.text, normalization=True, stopwords='none', stemming=False)
            for row in records]


def initialize_embeddings(tokens, config):
    if not any(tokens):
        raise ValueError('Training text contains no tokens')
    vectors = Word2Vec(vector_size=config.embedding_dim,
                       window=5, min_count=config.min_count, sg=1, workers=1,
                       negative=5, hs=0, sample=1e-3,
                       seed=config.seed, hashfxn=stable_hash,
                       epochs=config.word2vec_epochs, sorted_vocab=1)
    vectors.build_vocab(tokens)
    vocab = {word: index + 2 for index, word in enumerate(vectors.wv.index_to_key)}
    if not vocab:
        raise ValueError('No training words survive min_count; lower --min-count')
    vectors.train(tokens, total_examples=len(tokens), epochs=config.word2vec_epochs)
    rng = np.random.default_rng(config.seed)
    weights = rng.normal(0, 0.05, (len(vocab) + 2, config.embedding_dim)).astype('float32')
    weights[PAD] = 0
    for word, index in vocab.items():
        weights[index] = vectors.wv[word]
    return vocab, torch.from_numpy(weights)


def encode_batch(tokens, vocab, max_tokens):
    """Unknown and empty inputs use UNK; padding never supplies a final state."""
    encoded = [[vocab.get(word, UNK) for word in row[:max_tokens]] or [UNK]
               for row in tokens]
    lengths = torch.tensor([len(row) for row in encoded], dtype=torch.long)
    padded = torch.full((len(encoded), int(lengths.max())), PAD, dtype=torch.long)
    for index, row in enumerate(encoded):
        padded[index, :len(row)] = torch.tensor(row)
    return padded, lengths


class GRUClassifier(nn.Module):
    def __init__(self, weights, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=False, padding_idx=PAD)
        self.gru = nn.GRU(weights.shape[1], hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, 2)

    def forward(self, inputs, lengths):
        packed = pack_padded_sequence(self.embedding(inputs), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.output(hidden[-1])


def predict_tokens(model, tokens, vocab, config):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(tokens), config.batch_size):
            inputs, lengths = encode_batch(tokens[start:start + config.batch_size],
                                           vocab, config.max_tokens)
            predictions.extend(model(inputs, lengths).argmax(1).tolist())
    return predictions


def scores(labels, predictions):
    return {'accuracy': float(accuracy_score(labels, predictions)),
            'macro_f1': float(f1_score(labels, predictions, labels=[0, 1],
                                      average='macro', zero_division=0))}


def token_statistics(tokens, vocab, max_tokens):
    total = sum(map(len, tokens))
    unknown = sum(word not in vocab for row in tokens for word in row)
    return {'oov_count': unknown, 'token_count': total,
            'oov_rate': unknown / total if total else 0.0,
            'truncated_documents': sum(len(row) > max_tokens for row in tokens),
            'discarded_tokens': sum(max(0, len(row) - max_tokens) for row in tokens),
            'empty_documents': sum(not row for row in tokens)}


def fit(train, validation, config=Config()):
    """Select an epoch by validation macro F1; this function never sees test data."""
    if not train or not validation:
        raise ValueError('Training and validation splits must be nonempty')
    if any(row.label not in (0, 1) for row in [*train, *validation]):
        raise ValueError('Labels must be 0 or 1')
    ids = [row.id for row in [*train, *validation]]
    if len(set(ids)) != len(ids):
        raise ValueError('Train and validation IDs must be unique and disjoint')
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    train_tokens, validation_tokens = prepare_tokens(train), prepare_tokens(validation)
    vocab, weights = initialize_embeddings(train_tokens, config)
    model = GRUClassifier(weights, config.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    labels = torch.tensor([row.label for row in train], dtype=torch.long)
    generator = torch.Generator().manual_seed(config.seed)
    history, best_score, checkpoint = [], -1.0, None
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator).tolist()
        loss_sum = 0.0
        for start in range(0, len(order), config.batch_size):
            indices = order[start:start + config.batch_size]
            inputs, lengths = encode_batch([train_tokens[i] for i in indices],
                                           vocab, config.max_tokens)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs, lengths), labels[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
        metrics = scores([row.label for row in validation],
                         predict_tokens(model, validation_tokens, vocab, config))
        history.append({'epoch': epoch, 'train_loss': loss_sum / len(train),
                        'validation': metrics})
        print(json.dumps(history[-1]), flush=True)
        if metrics['macro_f1'] > best_score:
            best_score = metrics['macro_f1']
            checkpoint = {'state_dict': copy.deepcopy(model.state_dict()),
                          'vocab': vocab, 'config': asdict(config), 'chosen_epoch': epoch}
    model.load_state_dict(checkpoint['state_dict'])
    metadata = {'model': 'word2vec_gru', 'hyperparameters': asdict(config),
                'device': 'cpu', 'history': history,
                'chosen_epoch': checkpoint['chosen_epoch'],
                'selection': 'highest validation macro F1; earliest epoch wins ties',
                'preprocessing': {'normalization': True, 'stopwords': 'none', 'stemming': False,
                                  'reason': 'Preserve context, function words, negation and surface forms for Word2Vec.'},
                'embedding_fit_split': 'train', 'vocabulary_size': len(vocab),
                'word2vec': {'sg': 1, 'window': 5, 'workers': 1,
                             'negative': 5, 'hs': 0, 'sample': 1e-3,
                             'hash': 'sha256 first 8 bytes little endian'},
                'gradient_clip_max_norm': 5.0,
                'token_statistics_scope': 'All pre-truncation tokens; synthetic empty-input UNK excluded.',
                'padding_id': PAD, 'unknown_id': UNK,
                'tokens': {'train': token_statistics(train_tokens, vocab, config.max_tokens),
                           'validation': token_statistics(validation_tokens, vocab, config.max_tokens)},
                'split_sizes': {'train': len(train), 'validation': len(validation)},
                'test_policy': 'Test is read and predicted only after epoch selection; no test tuning.'}
    metadata['library_notes'] = ([
        {'package': 'gensim 4.4.0',
         'issue': 'Rare exact -1 BLAS dot products may be replaced by 0 with an ignored-exception message.',
         'source': 'https://github.com/piskvorky/gensim/issues/3665'}
    ] if gensim.__version__ == '4.4.0' else [])
    return model, checkpoint, metadata


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = Config(**checkpoint['config'])
    weights = checkpoint['state_dict']['embedding.weight']
    model = GRUClassifier(torch.zeros_like(weights), config.hidden_dim)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint['vocab'], config


def predict(model_path, texts):
    """Load a weights-only checkpoint and return integer labels in input order."""
    model, vocab, config = load_checkpoint(model_path)
    torch.set_num_threads(config.threads)
    tokens = [tokenize(text, normalization=True, stopwords='none', stemming=False)
              for text in texts]
    return predict_tokens(model, tokens, vocab, config)


def run(split_dir, output_dir, config=Config()):
    from sentiment.data import read_split
    started = time.monotonic()
    train = read_split(split_dir, 'train')
    validation = read_split(split_dir, 'validation')
    model, checkpoint, metadata = fit(train, validation, config)
    test = read_split(split_dir, 'test')
    if not test or len({row.id for row in test}) != len(test):
        raise ValueError('Test split must be nonempty with unique IDs')
    if {row.id for row in test} & {row.id for row in [*train, *validation]}:
        raise ValueError('Test IDs must be disjoint from training and validation')
    if any(row.label not in (0, 1) for row in test):
        raise ValueError('Test labels must be 0 or 1')
    test_tokens = prepare_tokens(test)
    predictions = predict_tokens(model, test_tokens, checkpoint['vocab'], config)
    output_dir = Path(output_dir)
    (output_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    with (output_dir / 'predictions' / 'word2vec_gru.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id', 'prediction'])
        writer.writerows((row.id, prediction) for row, prediction in zip(test, predictions, strict=True))
    torch.save(checkpoint, output_dir / 'word2vec_gru.pt')
    metadata['test'] = scores([row.label for row in test], predictions)
    metadata['tokens']['test'] = token_statistics(test_tokens, checkpoint['vocab'], config.max_tokens)
    metadata['split_sizes']['test'] = len(test)
    metadata['test_prediction_passes'] = 1
    metadata['elapsed_seconds'] = time.monotonic() - started
    metadata['versions'] = {'numpy': np.__version__, 'torch': str(torch.__version__),
                            'gensim': gensim.__version__, 'scikit-learn': sklearn.__version__}
    (output_dir / 'experiments.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=Path('data/splits'))
    parser.add_argument('--output-dir', type=Path, default=Path('runs/neural'))
    for name in ('seed', 'embedding_dim', 'hidden_dim', 'max_tokens', 'batch_size',
                 'epochs', 'word2vec_epochs', 'min_count', 'threads'):
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=getattr(Config(), name))
    parser.add_argument('--learning-rate', type=float, default=Config().learning_rate)
    args = vars(parser.parse_args())
    split_dir, output_dir = args.pop('split_dir'), args.pop('output_dir')
    metadata = run(split_dir, output_dir, Config(**args))
    print(json.dumps({'chosen_epoch': metadata['chosen_epoch'], 'test': metadata['test']}))


if __name__ == '__main__':
    main()
