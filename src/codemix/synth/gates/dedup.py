"""Near-duplicate gate: MinHash + LSH over word 3-shingles, confirmed by exact Jaccard.

Stateful: remembers every row it lets through, so it must run last in the gate chain.
"""

import hashlib
from collections import defaultdict

import numpy as np

from codemix.domain.enums import Speaker
from codemix.domain.synth import Rejection, SynthRow
from codemix.text.normalize import normalize
from codemix.text.unicode import strip_punctuation

Shingle = tuple[str, ...]
_PRIME = (1 << 61) - 1


def shingles(text: str, n: int = 3) -> set[Shingle]:
    words = strip_punctuation(normalize(text)).split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set[Shingle], b: set[Shingle]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def _row_key(row: SynthRow) -> str:
    """The caller's last turn plus the reply: what the model actually learns from."""
    last_user = next((t.text for t in reversed(row.history) if t.speaker is Speaker.USER), "")
    return f"{last_user} || {row.reply.text}"


class DedupGate:
    def __init__(self, threshold: float = 0.8, bands: int = 16, rows_per_band: int = 4) -> None:
        self.threshold = threshold
        self.bands, self.rows_per_band = bands, rows_per_band
        rng = np.random.default_rng(0)
        k = bands * rows_per_band
        self._a = rng.integers(1, _PRIME, size=k, dtype=np.uint64)
        self._b = rng.integers(0, _PRIME, size=k, dtype=np.uint64)
        self._buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
        self._kept: list[tuple[str, set[Shingle]]] = []

    def _signature(self, sh: set[Shingle]) -> np.ndarray:
        hashes = np.array(
            [
                int.from_bytes(hashlib.blake2b(" ".join(s).encode(), digest_size=7).digest())
                for s in sh
            ],
            dtype=np.uint64,
        )
        # Universal hashing (a*x + b) mod p; uint64 wraps, which is fine for bucketing.
        sig: np.ndarray = ((np.outer(self._a, hashes) + self._b[:, None]) % _PRIME).min(axis=1)
        return sig

    def _band_keys(self, sh: set[Shingle]) -> list[tuple[int, bytes]]:
        if not sh:
            return [(-1, b"")]
        sig = self._signature(sh).reshape(self.bands, self.rows_per_band)
        return [(i, band.tobytes()) for i, band in enumerate(sig)]

    def check(self, row: SynthRow) -> Rejection | None:
        """Compare against remembered rows without remembering this one."""
        sh = shingles(_row_key(row))
        candidates = {i for key in self._band_keys(sh) for i in self._buckets.get(key, ())}
        for i in sorted(candidates):
            other_id, other = self._kept[i]
            if jaccard(sh, other) >= self.threshold:
                return Rejection(reason="duplicate", detail=f"near-duplicate of {other_id}")
        return None

    def __call__(self, row: SynthRow) -> Rejection | None:
        rejection = self.check(row)
        if rejection is None:
            sh = shingles(_row_key(row))
            for key in self._band_keys(sh):
                self._buckets[key].append(len(self._kept))
            self._kept.append((row.dialogue_id, sh))
        return rejection
