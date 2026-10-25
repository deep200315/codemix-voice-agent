"""Append-only ratings JSONL, safe to share between concurrent rater sessions."""

from pathlib import Path
from threading import Lock

from codemix.apps.mos.clips import clip_key
from codemix.domain.mos import MosRating
from codemix.evals.stage.mos import read_ratings


class RatingStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = Lock()

    def append(self, rating: MosRating) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(rating.model_dump_json() + "\n")

    def rated_keys(self, rater_id: str) -> set[str]:
        """`clip_key`s this rater has already rated (to resume a session)."""
        with self._lock:
            rows = read_ratings(self.path)
        return {clip_key(r.system, r.clip_id) for r in rows if r.rater_id == rater_id}
