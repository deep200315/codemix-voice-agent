from datetime import UTC, datetime
from pathlib import Path

from codemix.apps.mos.store import RatingStore
from codemix.domain.enums import Emotion
from codemix.domain.mos import MosRating


def _rating(rater: str, clip: str, system: str = "improved") -> MosRating:
    return MosRating(
        rater_id=rater,
        clip_id=clip,
        system=system,
        mos=4,
        emotion_guess=Emotion.FIRM,
        intended_emotion=Emotion.FIRM,
        ts=datetime(2026, 10, 25, tzinfo=UTC),
    )


def test_append_writes_validated_jsonl_and_tracks_rated_clips(tmp_path: Path) -> None:
    store = RatingStore(tmp_path / "mos" / "ratings.jsonl")
    assert store.rated_keys("alice") == set()
    store.append(_rating("alice", "c1"))
    store.append(_rating("alice", "c1", system="baseline"))
    store.append(_rating("bob", "c2"))

    lines = store.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert MosRating.model_validate_json(lines[0]) == _rating("alice", "c1")
    assert store.rated_keys("alice") == {"improved/c1", "baseline/c1"}
    assert store.rated_keys("bob") == {"improved/c2"}
