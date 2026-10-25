"""Rater session logic for the blind MOS app: start, show a clip, record a rating. No Gradio.

Raters never see the system, the clip id or the intended emotion. Audio is handed to the
UI as samples rather than a file path, so the file name can't leak them either.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from codemix.apps.mos.clips import MosClip, rater_order
from codemix.apps.mos.store import RatingStore
from codemix.audio.io import float_to_pcm16, load_audio
from codemix.domain.enums import Emotion
from codemix.domain.mos import MosRating

GradioAudio = tuple[int, np.ndarray]
AudioLoader = Callable[[Path, int], np.ndarray]


def _load(path: Path, sr: int) -> np.ndarray:
    return load_audio(path, sr=sr)


@dataclass(frozen=True)
class RaterState:
    rater_id: str = ""
    queue: tuple[str, ...] = ()  # clip keys still to rate, in this rater's order
    index: int = 0
    rated_before: int = 0  # from earlier sessions of the same rater

    @property
    def current(self) -> str | None:
        return self.queue[self.index] if self.index < len(self.queue) else None


@dataclass(frozen=True)
class ClipView:
    progress: str
    audio: GradioAudio | None
    message: str = ""


class MosStudy:
    def __init__(
        self,
        clips: Sequence[MosClip],
        store: RatingStore,
        *,
        seed: str = "",
        load: AudioLoader = _load,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not clips:
            raise ValueError("no clips to rate")
        self.clips = {c.key: c for c in clips}
        self.store = store
        self.seed = seed
        self._load = load
        self._now = now

    def view(self, state: RaterState, message: str = "") -> ClipView:
        key = state.current
        if not state.rater_id:
            return ClipView("", None, message or "Enter your rater id and press **Start**.")
        if key is None:
            return ClipView(f"All {len(self.clips)} clips rated.", None, "Thank you!")
        clip = self.clips[key]
        audio = self._load(clip.audio_path, clip.row.sample_rate)
        pcm = np.frombuffer(float_to_pcm16(audio), dtype="<i2")
        n = state.rated_before + state.index + 1
        return ClipView(f"Clip {n} of {len(self.clips)}", (clip.row.sample_rate, pcm), message)

    def start(self, rater_id: str) -> tuple[RaterState, ClipView]:
        rater_id = rater_id.strip()
        if not rater_id:
            return RaterState(), self.view(RaterState(), "**Enter a rater id first.**")
        done = self.store.rated_keys(rater_id) & self.clips.keys()
        order = rater_order(list(self.clips.values()), rater_id, done=done, seed=self.seed)
        state = RaterState(rater_id, tuple(c.key for c in order), 0, len(done))
        return state, self.view(state)

    def submit(
        self, state: RaterState, mos: int | None, emotion: str | None
    ) -> tuple[RaterState, ClipView]:
        """Record one rating and advance; an incomplete answer keeps the same clip."""
        key = state.current
        if key is None:
            return state, self.view(state)
        if mos is None or not emotion:
            return state, self.view(state, "**Pick a naturalness score and an emotion.**")
        clip = self.clips[key]
        self.store.append(
            MosRating(
                rater_id=state.rater_id,
                clip_id=clip.row.id,
                system=clip.row.system,
                mos=int(mos),
                emotion_guess=Emotion(emotion),
                intended_emotion=clip.row.emotion,
                ts=self._now(),
            )
        )
        nxt = RaterState(state.rater_id, state.queue, state.index + 1, state.rated_before)
        return nxt, self.view(nxt)
