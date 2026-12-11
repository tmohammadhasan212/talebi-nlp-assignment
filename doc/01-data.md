# Persian sentiment data and preprocessing

This experiment uses the [ParsiAI SnappFood mirror](https://huggingface.co/datasets/ParsiAI/snappfood-sentiment-analysis/tree/d5e98012d86c2e368f8e72f636208dae347dec11), pinned to revision `d5e98012d86c2e368f8e72f636208dae347dec11`. [Hooshvare Lab](https://hooshvare.github.io/docs/datasets/sa) describes the original SnappFood collection as 70,000 online food-delivery comments, evenly split into Happy and Sad, and requests citation of [Farahani et al., *ParsBERT* (2020)](https://arxiv.org/abs/2005.12515). The downloaded mirror has **69,480 rows**; its measured sizes below must not be confused with the original collection's published size. No dataset-license grant is asserted here: public availability alone does not establish a license.

## Reproduction and integrity

Run `python -m sentiment.data --download` after installing the project requirements. The downloader uses Python's standard library, HTTPS URLs pinned to the revision, and verifies all downloaded bytes before replacing local files. Existing local CSVs are supported with `python -m sentiment.data --raw-dir PATH --split-dir PATH`; their measured hashes and whether they match the pinned originals are always recorded. Locally supplied files must have `comment` and semantic `label` columns.

| Original file | SHA256 |
| --- | --- |
| [train.csv](https://huggingface.co/datasets/ParsiAI/snappfood-sentiment-analysis/resolve/d5e98012d86c2e368f8e72f636208dae347dec11/train.csv) | `00a7254d74895d6860c2878fbb2942fffbac171d4ddf6aced109372c4edb50df` |
| [validation.csv](https://huggingface.co/datasets/ParsiAI/snappfood-sentiment-analysis/resolve/d5e98012d86c2e368f8e72f636208dae347dec11/validation.csv) | `5a98e875d08e8a22db934904a3bf7a4bd21ab4208f074a0a590206b69c8a4d44` |
| [test.csv](https://huggingface.co/datasets/ParsiAI/snappfood-sentiment-analysis/resolve/d5e98012d86c2e368f8e72f636208dae347dec11/test.csv) | `1358a285632d0d1a322054fa23837d8f883b96878b0d0b1447b15fb04b153eec` |

All three measured input hashes match these values. `data/splits/manifest.json` records complete input hashes, retained-output hashes, raw/clean counts, filtering counts and class counts. Outputs are UTF-8 `id,text,label` CSV files. IDs consist of the original split plus its zero-based data-row ordinal, padded to six digits, e.g. `train-000004`; they remain stable when earlier rows are filtered. Input hashes identify original bytes, while output hashes identify retained records. `read_split` returns immutable `Review` objects.

The target mapping is **SAD → 0 (negative), HAPPY → 1 (positive)**. The source `label_id` uses the opposite convention and is deliberately ignored.

## Filtering and measured distribution

Blank canonical text is removed. Exact/canonical duplicates are removed without consulting their labels: Unicode NFKC, Arabic/Persian script variants, diacritics, ZWNJ and whitespace normalize for the duplicate key. The earliest original row wins, with **train, then validation, then test** precedence. Retained rows keep their original split. This prevents identical reviews from appearing in more than one split without moving evaluation reviews into training. The canonical key retains punctuation and emoji, so near duplicates and punctuation variants can remain; it is not semantic deduplication.

| Split | Raw | Blank | Within-split duplicates | Earlier-split duplicates | Retained | Negative | Positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 52,110 | 0 | 13 | 0 | 52,097 | 25,870 | 26,227 |
| Validation | 8,337 | 0 | 1 | 2 | 8,334 | 4,143 | 4,191 |
| Test | 9,033 | 0 | 0 | 4 | 9,029 | 4,547 | 4,482 |
| Total | 69,480 | 0 | 14 | 6 | 69,460 | 34,560 | 34,900 |

One removed test duplicate disagrees with the retained earlier row's label; the deterministic earlier-row policy applies even to contrary labels. There are no conflicting duplicates removed within training or validation. Duplicate checks may inspect evaluation strings solely to prevent leakage; no test examples were used for preprocessing choices or the examples below.

Training is nearly balanced: positive 50.34%, negative 49.66%. The majority/minority ratio is 1.014; substantial imbalance correction is not indicated by these counts. Validation and test class totals above describe the prepared data, not a basis for tuning.

![Retained negative and positive reviews in each split](results/class_distribution.png)

The preparation CLI generates this chart at `data/splits/class_distribution.png`; the report publishes a copy at `doc/results/class_distribution.png`.

## Training examples and annotation issues

The following are brief **English paraphrases of real retained training rows**, checked against their original Persian text. They are explanatory annotations, not relabeling decisions. Only source IDs and paraphrases are published; names, addresses, contact details and other identifying details are excluded from examples. No test review was selected or quoted.

| Source ID | Source class | Brief paraphrase | Annotation |
| --- | --- | --- | --- |
| `train-000004` | Positive | Thanks for the service. | Explicit gratitude. |
| `train-000005` | Positive | Delivery arrived quickly; thanks. | Satisfaction with speed. |
| `train-000006` | Positive | Few toppings and high price, but fresh, tasty pizza. | Mixed aspects under a positive label. |
| `train-000009` | Positive | Good overall; too expensive without a discount. | Praise, price complaint and smile marker coexist. |
| `train-000019` | Positive | Fast and accurate as usual. | Service praise. |
| `train-000000` | Negative | Food arrived cold despite a short distance. | Temperature complaint. |
| `train-000002` | Negative | Bad food; the writer feels ill afterward. | Strong negative emotion and elongated spelling. |
| `train-000003` | Negative | Packaging quality declined and accessories were missing. | Multiple concrete complaints. |
| `train-000008` | Negative | Chicken smelled stale. | Sensory complaint and exclamation. |
| `train-000010` | Negative | Doughy food, missing sides; dissatisfied. | Repeated negation. |

Training inspection also finds label ambiguity: `train-000007` is labeled HAPPY despite a negative quality statement. Labels are preserved rather than corrected by intuition. Typos, joined colloquial forms, repeated letters, half-spaces, mixed sentiment and restaurant/delivery aspects make a bag of words imperfect. Sarcasm can reverse literal positive words; it is a plausible limitation, not an automatically identified category here. Exclamation/question marks, emoji and ASCII emoticons can encode emotion and are retained as tokens. This inspection is limited to training examples and does not establish rates of noise or sarcasm.

## Persian text processing

`tokenize(text, *, normalization=True, stopwords='safe', stemming=True)` is deterministic and needs no downloaded language resources. Normalization applies NFKC, Arabic-to-Persian letter mappings, diacritic removal and whitespace folding. ZWNJ becomes a space so a common separated plural marker can be removed. It does not repair spelling or collapse repeated letters.

Word tokens, `!`, `?` (including normalized Persian question marks), common ASCII emoticons and emoji codepoints are retained. Consecutive identical `!`/`?` tokens collapse to one; dots and most other punctuation are discarded. Emoji sequences may become separate codepoint tokens rather than full grapheme clusters. With normalization disabled, raw text enters the token regex; combining diacritics may fragment words, so this ablation changes more than letter spelling.

Stopword policies are exact strings: `none` removes nothing; `safe` uses a fixed small function-word list while preserving explicit negators such as نه, نیست and نمی; `all` contains the same safe list plus a fixed negator list, intentionally testing the cost of discarding negation. The fixed list cannot enumerate every colloquial attached negative verb. No stopword list is learned from evaluation data.

Conservative stemming removes only the plural suffixes ها, های and هایی when at least four characters remain; known negators are protected. It avoids verb-root guessing and short-word truncation. This is a transparent heuristic, not a full morphological analyzer; it can miss valid stems or occasionally remove a lexical suffix. Tests cover script/ZWNJ normalization, signal retention, negation policies, stemming, semantic label mapping, immutable IDs, blank filtering, contradictory cross-split duplicate handling and deterministic re-preparation.
