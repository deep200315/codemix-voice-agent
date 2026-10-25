from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from codemix.apps.mos.clips import load_clips
from codemix.apps.mos.store import RatingStore
from codemix.apps.mos.study import MosStudy, RaterState
from codemix.components.stubs.tts import StubTTS
from codemix.config.stages import StubTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.domain.tts_eval import TtsLine
from codemix.evals.stage.mos import aggregate_ratings, read_ratings
from codemix.evals.stage.tts_samples import render_samples

T0 = datetime(2026, 10, 25, tzinfo=UTC)


@pytest.fixture
def study(manifests: list[Path], tmp_path: Path, make_loader: Callable[[], Any]) -> MosStudy:
    store = RatingStore(tmp_path / "ratings.jsonl")
    return MosStudy(load_clips(manifests), store, load=make_loader(), now=lambda: T0)


def test_start_needs_a_rater_id(study: MosStudy) -> None:
    state, view = study.start("   ")
    assert state == RaterState() and view.audio is None and "rater id" in view.message


def test_views_are_blind_to_system_clip_and_emotion(study: MosStudy) -> None:
    _, view = study.start("alice")
    assert view.progress == "Clip 1 of 20" and view.audio is not None
    sr, audio = view.audio
    assert sr == 8_000 and audio.dtype == np.int16 and audio[0] == round(0.25 * 32767)
    shown = view.progress + view.message
    for secret in ("baseline", "improved", "hi-en", *(c.row.emotion for c in study.clips.values())):
        assert secret not in shown


def test_submit_records_a_rating_and_advances(study: MosStudy) -> None:
    state, _ = study.start("alice")
    same, view = study.submit(state, 4, None)
    assert same == state and "Pick" in view.message
    assert not study.store.path.exists()

    current = study.clips[state.current or ""]
    nxt, view = study.submit(state, 4, "empathetic")
    assert nxt.index == 1 and view.progress == "Clip 2 of 20"
    [row] = read_ratings(study.store.path)
    assert (row.rater_id, row.clip_id, row.system) == ("alice", current.row.id, current.row.system)
    assert row.mos == 4 and row.emotion_guess == "empathetic" and row.ts == T0
    assert row.intended_emotion is current.row.emotion


def test_resume_skips_rated_clips_and_finishes(study: MosStudy, tmp_path: Path) -> None:
    state, _ = study.start("alice")
    for _ in range(3):
        state, _ = study.submit(state, 3, "neutral")

    resumed, view = study.start("alice")
    assert resumed.rated_before == 3 and len(resumed.queue) == 17
    assert resumed.queue == state.queue[3:] and view.progress == "Clip 4 of 20"
    for _ in range(17):
        resumed, view = study.submit(resumed, 5, "firm")
    assert resumed.current is None and view.audio is None
    assert "All 20 clips rated" in view.progress
    assert study.submit(resumed, 5, "firm")[0] == resumed  # nothing left to rate

    report = aggregate_ratings(study.store.path)
    assert report.n_raters == 1 and sum(c.mos.n for c in report.systems) == 20


def test_study_needs_clips(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        MosStudy([], RatingStore(tmp_path / "r.jsonl"))


def test_default_loader_reads_rendered_wavs(tmp_path: Path) -> None:
    pytest.importorskip("soundfile")
    pytest.importorskip("soxr")
    line = TtsLine(
        id="firm-hi-en-01", text="EMI kal due hai", emotion=Emotion.FIRM, lang=Lang.HI_EN
    )
    tts = StubTTS(StubTTSConfig(sample_rate=8_000))
    manifest = render_samples(tts, [line], tmp_path / "improved", system="improved")
    study = MosStudy(load_clips([manifest]), RatingStore(tmp_path / "r.jsonl"))
    _, view = study.start("alice")
    assert view.audio is not None
    assert view.audio[0] == 8_000 and view.audio[1].size == int(8_000 * 0.3 * 4)
