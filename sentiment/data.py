"""Pinned SnappFood input acquisition and leakage-safe deterministic preparation."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import urllib.request

from .text import canonical_key

REVISION = 'd5e98012d86c2e368f8e72f636208dae347dec11'
SOURCE = 'https://huggingface.co/datasets/ParsiAI/snappfood-sentiment-analysis'
SPLITS = ('train', 'validation', 'test')
SHA256 = {
    'train': '00a7254d74895d6860c2878fbb2942fffbac171d4ddf6aced109372c4edb50df',
    'validation': '5a98e875d08e8a22db934904a3bf7a4bd21ab4208f074a0a590206b69c8a4d44',
    'test': '1358a285632d0d1a322054fa23837d8f883b96878b0d0b1447b15fb04b153eec',
}
LABELS = {'SAD': 0, 'HAPPY': 1}


@dataclass(frozen=True)
class Review:
    id: str
    text: str
    label: int


def read_split(split_dir: str | Path, split: str) -> list[Review]:
    if split not in SPLITS:
        raise ValueError(f'Unknown split: {split}')
    with (Path(split_dir) / f'{split}.csv').open(encoding='utf-8', newline='') as handle:
        return [Review(row['id'], row['text'], int(row['label'])) for row in csv.DictReader(handle)]


def download(raw_dir: str | Path) -> None:
    root = Path(raw_dir)
    root.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        target = root / f'{split}.csv'
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256[split]:
            continue
        temporary = target.with_suffix('.csv.download')
        try:
            with urllib.request.urlopen(f'{SOURCE}/resolve/{REVISION}/{split}.csv', timeout=120) as response:
                temporary.write_bytes(response.read())
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256[split]:
                raise ValueError(f'SHA256 mismatch for downloaded {split}.csv')
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def prepare(raw_dir: str | Path, split_dir: str | Path, *, chart: bool = True) -> dict:
    raw_dir, split_dir = Path(raw_dir), Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'source': SOURCE, 'revision': REVISION, 'label_mapping': LABELS,
                'deduplication': 'label-independent NFKC, script/diacritic/ZWNJ and whitespace normalized keys; first row wins, train > validation > test',
                'splits': {}}
    seen: dict[str, str] = {}
    labels_seen: dict[str, int] = {}
    for split in SPLITS:
        source = raw_dir / f'{split}.csv'
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        stats = {'input_sha256': digest, 'matches_pinned_sha256': digest == SHA256[split],
                 'raw_count': 0, 'blank_count': 0, 'duplicate_within_split_count': 0,
                 'duplicate_across_split_count': 0, 'conflicting_duplicate_label_count': 0,
                 'clean_count': 0, 'class_counts': {'0': 0, '1': 0}}
        records = []
        with source.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            if not {'comment', 'label'}.issubset(reader.fieldnames or []):
                raise ValueError(f'{source}: expected comment and label columns')
            for index, row in enumerate(reader):
                stats['raw_count'] += 1
                text = (row['comment'] or '').strip()
                key = canonical_key(text)
                if not key:
                    stats['blank_count'] += 1
                    continue
                semantic_label = (row['label'] or '').strip().upper()
                if semantic_label not in LABELS:
                    raise ValueError(f'{source}: row {index + 2} unknown label {semantic_label!r}')
                label = LABELS[semantic_label]
                if key in seen:
                    kind = 'within' if seen[key] == split else 'across'
                    stats[f'duplicate_{kind}_split_count'] += 1
                    if key in labels_seen and labels_seen[key] != label:
                        stats['conflicting_duplicate_label_count'] += 1
                    continue
                seen[key] = split
                labels_seen[key] = label
                records.append(Review(f'{split}-{index:06d}', text, label))
                stats['class_counts'][str(label)] += 1
        stats['clean_count'] = len(records)
        with (split_dir / f'{split}.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('id', 'text', 'label'))
            writer.writerows((record.id, record.text, record.label) for record in records)
        stats['output_sha256'] = hashlib.sha256((split_dir / f'{split}.csv').read_bytes()).hexdigest()
        manifest['splits'][split] = stats
    (split_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if chart:
        _chart(manifest, split_dir / 'class_distribution.png')
    return manifest


def _chart(manifest: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(7, 4))
    positions = range(len(SPLITS))
    for offset, label, name, color in ((-.18, '0', 'Negative (SAD)', '#c95f50'), (.18, '1', 'Positive (HAPPY)', '#258a7d')):
        values = [manifest['splits'][split]['class_counts'][label] for split in SPLITS]
        bars = axis.bar([value + offset for value in positions], values, width=.36, label=name, color=color)
        axis.bar_label(bars, padding=3, fontsize=8)
    axis.set_xticks(list(positions), SPLITS)
    axis.set_ylabel('Retained reviews')
    axis.set_title('SnappFood class distribution after deduplication')
    axis.legend()
    axis.margins(y=.18)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=Path('data/raw'))
    parser.add_argument('--split-dir', type=Path, default=Path('data/splits'))
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.download:
        download(args.raw_dir)
    print(json.dumps(prepare(args.raw_dir, args.split_dir), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
