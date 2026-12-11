"""Deterministic Persian tokenization without downloads or learned preprocessing.

ZWNJ becomes a space; Arabic letter variants and Persian diacritics normalize.
Repeated !/? are capped at one token each; emoji codepoints remain tokens. Safe
stopwords deliberately retain negators. Stemming only removes common plural
suffixes from sufficiently long words, avoiding aggressive verb/root guessing.
"""
from __future__ import annotations

import re
import unicodedata

_TRANSLATION = str.maketrans({'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ة': 'ه', 'ۀ': 'ه', 'ؤ': 'و', 'إ': 'ا', 'أ': 'ا', 'ٱ': 'ا', 'ـ': '', '\u200c': ' ', '\u200d': '', '\u200e': '', '\u200f': '', '؟': '?'})
_DIACRITICS = re.compile(r'[\u064b-\u065f\u0670\u06d6-\u06ed]')
_TOKEN = re.compile(r'[:;=][-^]?[)(DPpd]|<3|[\w]+|[!?]|[\U0001F000-\U0001FAFF\u2600-\u27bf]', re.UNICODE)
SAFE_STOPWORDS = frozenset('از به با در که و یا این آن را رو برای تا هم یک یه ها های است هست بود شده شود می خیلی واقعا واقعاً'.split())
NEGATORS = frozenset('نه ن نیست نیستم نیستن نبود نبودن نباش نباشد نمی نمیشه نمیشود نمیخوام نکرد نکرده نداشت نداره ندارم هرگز هیچ بدون نکن بدونه'.split())
ALL_STOPWORDS = SAFE_STOPWORDS | NEGATORS


def normalize(text: str) -> str:
    """Normalize script variants and whitespace without discarding affect signals."""
    text = unicodedata.normalize('NFKC', str(text)).translate(_TRANSLATION)
    return ' '.join(_DIACRITICS.sub('', text).casefold().split())


def canonical_key(text: str) -> str:
    """Label-independent exact canonical review key used solely for deduplication."""
    return normalize(text)


def _stem(token: str) -> str:
    if token in NEGATORS:
        return token
    for suffix in ('هایی', 'های', 'ها'):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[:-len(suffix)]
    return token


def tokenize(text: str, *, normalization: bool = True, stopwords: str = 'safe', stemming: bool = True) -> list[str]:
    """Tokenize with fixed ``none``, negation-preserving ``safe``, or ``all`` policy.

    ``all`` is an intentional negation-removal ablation. Normalization off sends
    raw text to the token regex; combining diacritics may fragment words.
    """
    if stopwords not in {'none', 'safe', 'all'}:
        raise ValueError('stopwords must be one of: none, safe, all')
    value = normalize(text) if normalization else str(text)
    tokens = _TOKEN.findall(value)
    excluded = {'none': frozenset(), 'safe': SAFE_STOPWORDS, 'all': ALL_STOPWORDS}[stopwords]
    result = []
    for token in tokens:
        if token in excluded:
            continue
        token = _stem(token) if stemming else token
        if token in {'!', '?'} and result and result[-1] == token:
            continue
        result.append(token)
    return result
