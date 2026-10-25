"""Per-connection state: which call and config this socket is on, and the utterance buffer."""

import uuid
from dataclasses import dataclass, field

import numpy as np

from codemix.apps.server.errors import ErrorCode, ProtocolError
from codemix.audio.io import TARGET_SR, pcm16_to_float

DEFAULT_MAX_UTTERANCE_S = 30.0


def new_session_id() -> str:
    return uuid.uuid4().hex


@dataclass
class Session:
    config: str
    max_utterance_s: float = DEFAULT_MAX_UTTERANCE_S
    sample_rate: int = TARGET_SR
    session_id: str = field(default_factory=new_session_id)
    utterances: int = 0
    _pcm: bytearray = field(default_factory=bytearray, repr=False)
    _overflowed: bool = False

    @property
    def max_bytes(self) -> int:
        return 2 * int(self.max_utterance_s * self.sample_rate)

    @property
    def buffered_ms(self) -> float:
        return 1000 * (len(self._pcm) // 2) / self.sample_rate

    def add_audio(self, data: bytes) -> None:
        """Buffer PCM16; past the length guard the utterance is dropped, not grown."""
        if self._overflowed:
            return
        if len(self._pcm) + len(data) > self.max_bytes:
            self._pcm.clear()
            self._overflowed = True
            return
        self._pcm += data

    def take_utterance(self) -> np.ndarray:
        """The buffered utterance as float32 at `sample_rate`; the buffer is reset either way."""
        pcm, overflowed = bytes(self._pcm), self._overflowed
        self._pcm.clear()
        self._overflowed = False
        if overflowed:
            raise ProtocolError(
                ErrorCode.UTTERANCE_TOO_LONG,
                f"utterance longer than {self.max_utterance_s:g} s; its audio was discarded",
            )
        if not pcm:
            raise ProtocolError(ErrorCode.NO_AUDIO, "end_of_utterance with no audio")
        if len(pcm) % 2:
            raise ProtocolError(ErrorCode.BAD_AUDIO, f"{len(pcm)} bytes is not 16-bit PCM")
        self.utterances += 1
        return pcm16_to_float(pcm)

    def restart(self, *, session_id: str | None = None, config: str | None = None) -> None:
        """A new call (or a resumed one, when `session_id` names an earlier call)."""
        self._pcm.clear()
        self._overflowed = False
        self.utterances = 0
        self.session_id = session_id or new_session_id()
        if config is not None:
            self.config = config
