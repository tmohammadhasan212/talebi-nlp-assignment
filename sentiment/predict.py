"""Predict one Persian review using a selected saved classical or neural model."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', required=True, choices=('classical', 'neural'))
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('text', help='Persian review text (quote multiword reviews)')
    args = parser.parse_args()
    module = importlib.import_module(f'sentiment.{args.kind}')
    prediction = module.predict(args.model, [args.text])[0]
    if prediction not in (0, 1):
        raise ValueError(f'Model returned nonbinary prediction: {prediction!r}')
    print(f'{"positive (مثبت)" if prediction == 1 else "negative (منفی)"} [label={prediction}]')


if __name__ == '__main__':
    main()
