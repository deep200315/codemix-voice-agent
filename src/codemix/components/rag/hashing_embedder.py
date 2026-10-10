"""Deterministic, model-free embedder for tests and CI.

Text goes through `normalize(..., for_scoring=True)`, so Devanagari/Telugu and
romanized spellings of a word share features ('कल' ~ 'kal'). Each word is padded with
spaces and split into character n-grams, which are hashed (blake2b, signed) into `dim`
buckets with sublinear tf weights. It is a lexical baseline, not a semantic model:
it only matches queries that share word pieces with the KB.
"""

import hashlib
import math
from collections import Counter
from collections.abc import Iterator, Sequence

import numpy as np

from codemix.components.rag.embedder import l2_normalize
from codemix.text.normalize import normalize


class HashingEmbedder:
    def __init__(self, dim: int = 2048, ngrams: tuple[int, int] = (3, 5)) -> None:
        lo, hi = ngrams
        if not 1 <= lo <= hi:
            raise ValueError(f"bad n-gram range {ngrams}")
        self.dim = dim
        self.ngrams = ngrams
        self.name = f"hashing:char{lo}-{hi}:d{dim}"

    def _grams(self, text: str) -> Iterator[str]:
        lo, hi = self.ngrams
        for word in normalize(text, for_scoring=True).split():
            padded = f" {word} "
            for n in range(lo, hi + 1):
                for i in range(len(padded) - n + 1):
                    yield padded[i : i + n]

    def _bucket(self, gram: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if h >> 63 else -1.0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for gram, count in Counter(self._grams(text)).items():
                idx, sign = self._bucket(gram)
                out[row, idx] += sign * (1.0 + math.log(count))
        return l2_normalize(out)
