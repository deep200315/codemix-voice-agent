"""Clips to rate, from one or more `tts_samples` manifests, in a per-rater random order."""

import hashlib
import random
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from codemix.domain.tts_eval import TtsSampleRow


def clip_key(system: str, clip_id: str) -> str:
    return f"{system}/{clip_id}"


@dataclass(frozen=True)
class MosClip:
    row: TtsSampleRow
    audio_path: Path  # resolved against its manifest

    @property
    def key(self) -> str:
        return clip_key(self.row.system, self.row.id)


def load_clips(manifests: Sequence[str | Path]) -> list[MosClip]:
    """Rows of every manifest; a row without `system` takes its manifest folder's name."""
    clips: list[MosClip] = []
    for manifest in map(Path, manifests):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = TtsSampleRow.model_validate_json(line)
            if not row.system:
                row = row.model_copy(update={"system": manifest.parent.name})
            clips.append(MosClip(row, manifest.parent / row.audio_path))
    dupes = [k for k, n in Counter(c.key for c in clips).items() if n > 1]
    if dupes:
        raise ValueError(f"duplicate (system, clip id) across manifests: {dupes[:5]}")
    return clips


def rater_order(
    clips: Sequence[MosClip], rater_id: str, *, done: Collection[str] = (), seed: str = ""
) -> list[MosClip]:
    """A shuffle seeded by the rater id (systems interleaved), minus clips already rated.

    The same rater always gets the same order, so a resumed session continues it.
    """
    digest = hashlib.sha256(f"{seed}:{rater_id}".encode()).digest()
    order = list(clips)
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(order)
    return [c for c in order if c.key not in done]
